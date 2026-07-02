"""
Cognitive Talent Matrix (CTM) — Intelligent Candidate Ranking API
=================================================================

A FastAPI service that ranks job candidates against a target Job Description (JD)
using a fusion of three independent scoring signals:

    1. Semantic similarity  (PyTorch + sentence-transformers all-MiniLM-L6-v2)  — 60% weight
    2. Deterministic metadata score  (years_of_experience threshold)           — 25% weight
    3. Behavioral signal  (number_of_projects threshold)                       — 15% weight

Final fused score (weights sum to 1.0 so output stays in [0, 1]):

    final_score = 0.60 * semantic_score
                + 0.25 * metadata_score
                + 0.15 * behavioral_score

The 60/25/15 split deliberately privileges semantic fit (a candidate whose
skills/projects actually match the JD matters more than tenure), while still
giving experience and project-volume a meaningful tie-breaking contribution.

POST /rank-candidates/ accepts a JSON body containing the JD text (and optionally
an inline candidate list or a path to a CSV/JSON file). It returns a downloadable
.xlsx file of candidates sorted by final_score descending.

POST /rank-candidates/upload accepts multipart form-data: a `jd_text` form field
plus a `file` UploadFile (.csv or .json). Useful when the caller doesn't want
to stage the candidate file on the server's filesystem.

Ranking is deterministic under ties: candidates are sorted by
(final_score desc, semantic_score desc, years_of_experience desc) so two
candidates with identical final_scores always resolve to a stable order.

Run with:
    uvicorn main:app --reload --port 8000
"""

# =============================================================================
# Standard library imports
# =============================================================================
import asyncio
import hashlib
import io
import logging
import os
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

# =============================================================================
# Third-party imports
# =============================================================================
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

# -----------------------------------------------------------------------------
# Prometheus metrics (Iter 6)
# -----------------------------------------------------------------------------
# We use prometheus_client directly (instead of prometheus-fastapi-instrumentator)
# to keep the dependency surface small and to expose only the three custom
# metrics that matter for this service:
#   * jd_cache_hits_total    - counter, incremented on JD cache hit
#   * jd_cache_misses_total  - counter, incremented on JD cache miss
#   * rank_pipeline_seconds  - histogram, observes full pipeline latency
# The default FastAPI HTTP metrics (request count, latency by route) are NOT
# exported here to keep /metrics focused. Add prometheus-fastapi-instrumentator
# if you want the full default set.
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

# Use a fresh registry so unit tests can re-import the module without colliding
# with already-registered collectors from a previous import.
_REGISTRY = CollectorRegistry()

JD_CACHE_HITS = Counter(
    "jd_cache_hits_total",
    "Total number of JD embedding cache hits.",
    registry=_REGISTRY,
)
JD_CACHE_MISSES = Counter(
    "jd_cache_misses_total",
    "Total number of JD embedding cache misses (cache cold, encoder invoked).",
    registry=_REGISTRY,
)
RANK_PIPELINE_SECONDS = Histogram(
    "rank_pipeline_seconds",
    "Wall-clock time spent in the ranking pipeline (load + encode + fuse + export).",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    registry=_REGISTRY,
)

# =============================================================================
# Configuration constants
# =============================================================================

# Sentence-transformers model — all-MiniLM-L6-v2 produces 384-dim dense vectors
# trained on paraphrase + Natural Questions data. It is fast (~8ms/sentence on
# CPU) and matches the quality of much larger models for short-document
# semantic similarity. Output dim = 384.
MODEL_NAME = "all-MiniLM-L6-v2"

# Hardcoded heuristic thresholds (per task spec).
# In the graduated curve, these thresholds are the point at which the score
# saturates at 1.0 (i.e. credit is fully earned at >= threshold). Below the
# threshold the score ramps linearly from the 0.5 floor.
MIN_EXPERIENCE_YEARS = 3   # years_of_experience >= 3 -> metadata_score saturates at 1.0
PROJECTS_THRESHOLD = 3     # number_of_projects   >= 3 -> behavioral_score saturates at 1.0

# Score fusion weights — must sum to 1.0 to keep final_score in [0, 1]
# These are the DEFAULTS used when the request doesn't override them (Iter 5).
WEIGHT_SEMANTIC = 0.60     # strongest signal — actual content match
WEIGHT_METADATA = 0.25     # experience threshold
WEIGHT_BEHAVIORAL = 0.15   # project throughput
assert abs((WEIGHT_SEMANTIC + WEIGHT_METADATA + WEIGHT_BEHAVIORAL) - 1.0) < 1e-9, \
    "Default fusion weights must sum to 1.0"

# Tolerance for request-supplied weight sums. Floating-point arithmetic means
# 0.5 + 0.3 + 0.2 can produce 0.9999999..., so we allow a small epsilon
# rather than demanding bit-exact equality.
WEIGHT_SUM_TOLERANCE = 1e-6

# Default candidate source if none is provided in the request payload.
# This lets you POST just {"jd_text": "..."} and the API will read candidates.csv
# from the working directory.
DEFAULT_CANDIDATES_PATH = "sample_candidates.csv"

# Required columns in the candidate dataset. The preprocessor relies on these.
REQUIRED_COLUMNS = {
    "skills",
    "role_titles",
    "project_descriptions",
    "years_of_experience",
    "number_of_projects",
}

# =============================================================================
# Logging
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("ctm")

# =============================================================================
# FastAPI app initialization
# =============================================================================
app = FastAPI(
    title="Cognitive Talent Matrix",
    description="Semantic + heuristic candidate ranking API. POST a JD, get a ranked .xlsx back.",
    version="1.0.0",
)

# Permissive CORS so the service can be called from any frontend / dev tool.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Pydantic request schema
# =============================================================================
class FusionWeights(BaseModel):
    """
    Optional per-request fusion weights (Iter 5).

    Allows recruiters to A/B test different weighting strategies without
    redeploying. All three fields must be supplied together (we enforce this
    at the RankRequest level via a model_validator) and must sum to ~1.0
    (within WEIGHT_SUM_TOLERANCE) to keep final_score in [0, 1].

    Example: {"semantic": 0.5, "metadata": 0.3, "behavioral": 0.2}
    """
    semantic: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weight for the semantic similarity score.",
    )
    metadata: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weight for the experience-based metadata score.",
    )
    behavioral: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weight for the project-throughput behavioral score.",
    )

    @model_validator(mode="after")
    def _check_sum(self) -> "FusionWeights":
        """Validate that weights sum to 1.0 (within tolerance)."""
        total = self.semantic + self.metadata + self.behavioral
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise ValueError(
                f"Fusion weights must sum to 1.0 (within {WEIGHT_SUM_TOLERANCE}). "
                f"Got semantic={self.semantic}, metadata={self.metadata}, "
                f"behavioral={self.behavioral}, sum={total:.6f}."
            )
        return self


class RankRequest(BaseModel):
    """
    Payload for POST /rank-candidates/.

    At minimum, supply `jd_text`. Candidates can be supplied three ways
    (in priority order):

        1. `candidates` — inline list of dicts (great for ad-hoc API calls)
        2. `candidates_file_path` — absolute or relative path to a CSV/JSON file
        3. neither — falls back to `DEFAULT_CANDIDATES_PATH` (sample_candidates.csv)

    Optionally supply `weights` (Iter 5) to override the default 0.60/0.25/0.15
    fusion weights for this request only.
    """
    jd_text: str = Field(..., description="The target Job Description text.")
    candidates: Optional[List[Dict[str, Any]]] = Field(
        None, description="Inline list of candidate dicts. Each dict must contain the REQUIRED_COLUMNS keys."
    )
    candidates_file_path: Optional[str] = Field(
        None, description="Path to a CSV or JSON file of candidates."
    )
    weights: Optional[FusionWeights] = Field(
        None,
        description=(
            "Optional per-request fusion weights. If omitted, defaults to "
            f"semantic={WEIGHT_SEMANTIC}, metadata={WEIGHT_METADATA}, "
            f"behavioral={WEIGHT_BEHAVIORAL}. If supplied, all three fields "
            "are required and must sum to 1.0."
        ),
    )


# =============================================================================
# Embedding model — lazily loaded singleton
# =============================================================================
# Loading all-MiniLM-L6-v2 takes ~1-2 seconds on first import. We defer it
# until first use AND pre-warm it on FastAPI startup so the first request
# isn't slow.
_model: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    """Return the cached sentence-transformers model, loading it on first call."""
    global _model
    if _model is None:
        logger.info("Loading sentence-transformers model '%s'...", MODEL_NAME)
        _model = SentenceTransformer(MODEL_NAME)
        logger.info(
            "Model loaded. Embedding dimension = %d",
            _model.get_sentence_embedding_dimension(),
        )
    return _model


# -----------------------------------------------------------------------------
# JD embedding cache (Iter 3)
# -----------------------------------------------------------------------------
# Encoding the JD text is ~8ms on CPU, but the same JD is often re-ranked
# against multiple candidate pools (e.g. iterative recruiter searches). We
# cache JD embeddings keyed by SHA256(jd_text) so repeat calls skip the
# encoder entirely.
#
# Thread-safety: the cache is read/written from `asyncio.to_thread` workers,
# so concurrent requests can hit it simultaneously. We guard with a
# `threading.Lock`. CPython's GIL would make a bare dict mostly safe, but
# the lock also protects the FIFO eviction check-and-pop from races.
_JD_EMBEDDING_CACHE: "OrderedDict[str, torch.Tensor]" = OrderedDict()
_JD_CACHE_LOCK = threading.Lock()
_JD_CACHE_MAX_SIZE = 128  # bound memory; 128 * 384 * 4 bytes ~= 192 KB


def _jd_cache_key(jd_text: str) -> str:
    """Stable cache key for a JD text. SHA256 avoids collisions on long text."""
    return hashlib.sha256(jd_text.encode("utf-8")).hexdigest()


def get_jd_embedding(jd_text: str) -> torch.Tensor:
    """
    Return the dense embedding of `jd_text`, using the cache when possible.

    Cache miss path: encode the JD (outside the lock so other readers aren't
    blocked), then insert under the lock with FIFO eviction if at capacity.
    Cache hit path: read under the lock and return.

    Args:
        jd_text: The Job Description string.

    Returns:
        torch.Tensor of shape (D,) — the JD embedding.
    """
    key = _jd_cache_key(jd_text)

    # --- Fast path: cache hit ---
    with _JD_CACHE_LOCK:
        cached = _JD_EMBEDDING_CACHE.get(key)
        if cached is not None:
            # Move-to-end so LRU-ish behavior emerges even without explicit eviction.
            _JD_EMBEDDING_CACHE.move_to_end(key)
            logger.debug("JD embedding cache HIT (key=%s...)", key[:12])
            JD_CACHE_HITS.inc()  # Iter 6 - Prometheus counter
            return cached

    # --- Slow path: cache miss - encode OUTSIDE the lock ---
    logger.debug("JD embedding cache MISS (key=%s...) - encoding", key[:12])
    JD_CACHE_MISSES.inc()  # Iter 6 - Prometheus counter
    embedding = generate_embeddings([jd_text])[0]

    # --- Insert under the lock, evicting oldest if needed ---
    with _JD_CACHE_LOCK:
        # Re-check: another thread may have inserted while we encoded.
        if key in _JD_EMBEDDING_CACHE:
            _JD_EMBEDDING_CACHE.move_to_end(key)
            return _JD_EMBEDDING_CACHE[key]

        if len(_JD_EMBEDDING_CACHE) >= _JD_CACHE_MAX_SIZE:
            evicted_key, _ = _JD_EMBEDDING_CACHE.popitem(last=False)
            logger.debug("JD cache full — evicted oldest entry (key=%s...)", evicted_key[:12])

        _JD_EMBEDDING_CACHE[key] = embedding

    return embedding


@app.on_event("startup")
async def _warmup_model() -> None:
    """Pre-load the embedding model on app startup so the first request is fast."""
    # Offload to a thread so we don't block the asyncio event loop on startup.
    await asyncio.to_thread(get_model)


# =============================================================================
# 1. DATA INGESTION & ENGINEERING
# =============================================================================

def load_candidates(source: Any) -> pd.DataFrame:
    """
    Load candidates from a file path (.csv / .json) or an inline list of dicts.

    Args:
        source: Either a string file path or a list[dict].

    Returns:
        pd.DataFrame with at least the REQUIRED_COLUMNS.

    Raises:
        HTTPException: If the source is invalid, missing, or lacks required columns.
    """
    if source is None:
        raise HTTPException(status_code=400, detail="No candidate source provided.")

    # --- Branch A: file path ---
    if isinstance(source, str):
        if not os.path.exists(source):
            raise HTTPException(
                status_code=404,
                detail=f"Candidates file not found: {source}",
            )
        ext = os.path.splitext(source)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(source)
        elif ext == ".json":
            df = pd.read_json(source)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension '{ext}'. Use .csv or .json.",
            )

    # --- Branch B: inline list of dicts ---
    elif isinstance(source, list):
        if len(source) == 0:
            raise HTTPException(status_code=400, detail="Empty candidates list.")
        df = pd.DataFrame(source)

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid candidate source type: {type(source).__name__}",
        )

    # --- Schema validation ---
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Candidate data is missing required columns: {sorted(missing)}",
        )

    logger.info("Loaded %d candidates. Columns: %s", len(df), list(df.columns))
    return df


def preprocess_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean missing values and build the 'master_profile' string for each candidate.

    The master_profile concatenates `skills`, `role_titles`, and
    `project_descriptions` into a single natural-language passage. We use
    short textual connectors ("Role titles:", "Skills:", "Projects:") because
    the sentence-transformers model is trained on natural language — labeled
    spans behave better than bare comma-separated tokens.

    Args:
        df: Raw candidate DataFrame (must already pass REQUIRED_COLUMNS check).

    Returns:
        A copy of df with:
          - text columns NaN-filled and stripped
          - numeric columns coerced to float with NaN -> 0
          - a new `master_profile` column (str)
          - a `name` column guaranteed to exist
    """
    df = df.copy()

    # --- Text columns: NaN -> "" and strip whitespace ---
    text_cols = ["skills", "role_titles", "project_descriptions"]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # --- Numeric columns: coerce + fill NaN with 0 ---
    # `errors='coerce'` turns unparseable strings into NaN, which we then fill.
    df["years_of_experience"] = (
        pd.to_numeric(df["years_of_experience"], errors="coerce").fillna(0.0)
    )
    df["number_of_projects"] = (
        pd.to_numeric(df["number_of_projects"], errors="coerce").fillna(0.0)
    )

    # --- Build master_profile: natural-language concatenation ---
    # We construct one sentence per axis so the encoder sees a coherent passage
    # rather than a token soup. This measurably improves cosine ranking quality.
    df["master_profile"] = df.apply(
        lambda r: (
            f"Role titles: {r['role_titles']}. "
            f"Skills: {r['skills']}. "
            f"Project descriptions: {r['project_descriptions']}."
        ),
        axis=1,
    )

    # --- Ensure a name column exists for the export view ---
    if "name" not in df.columns:
        df["name"] = [f"Candidate_{i + 1:03d}" for i in range(len(df))]
    df["name"] = df["name"].fillna("Unknown").astype(str)

    logger.info("Preprocessed %d candidates. Built master_profile strings.", len(df))
    return df


# =============================================================================
# 2. SEMANTIC ENGINE (PyTorch + sentence-transformers)
# =============================================================================

def generate_embeddings(texts: List[str], batch_size: int = 32) -> torch.Tensor:
    """
    Generate dense vector embeddings for a list of texts.

    Uses sentence-transformers' `encode` with `convert_to_tensor=True` so we
    get a torch.Tensor on the default device (CPU or CUDA if available).
    We deliberately set `normalize_embeddings=False` and normalize manually
    in `compute_semantic_scores` to make the cosine math explicit and auditable.

    Args:
        texts: List of input strings.
        batch_size: Encode batch size. 32 is a good CPU default; bump on GPU.

    Returns:
        torch.Tensor of shape (N, 384) and dtype float32.
    """
    if len(texts) == 0:
        return torch.empty((0, 384), dtype=torch.float32)

    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    # Ensure float32 for downstream matmul stability
    return embeddings.to(torch.float32)


def compute_semantic_scores(
    jd_embedding: torch.Tensor,
    candidate_embeddings: torch.Tensor,
) -> np.ndarray:
    """
    Cosine similarity between the JD vector and every candidate vector.

    Math:
        cos(a, b) = (a · b) / (||a|| * ||b||)

    Implementation:
        1. L2-normalize both the JD and candidate matrices along the feature dim.
           After normalization, ||x||_2 == 1, so the dot product of two
           normalized vectors equals their cosine.
        2. Matrix-multiply: (N, D) @ (D, 1) -> (N, 1). Squeeze to (N,).

    Why clamp to [0, 1]?
        Cosine similarity ranges from -1 (opposite meaning) to +1 (identical).
        For candidate ranking, "opposite meaning" carries no actionable signal
        — a candidate with -0.2 similarity is not twice as bad as one with -0.1.
        We clamp negatives to 0 so they contribute zero to the fused score
        rather than dragging it below the heuristic floor.

    Args:
        jd_embedding: shape (D,) or (1, D).
        candidate_embeddings: shape (N, D).

    Returns:
        np.ndarray of shape (N,) with float32 values in [0.0, 1.0].
    """
    # Ensure JD is 2-D for matmul: (1, D)
    if jd_embedding.dim() == 1:
        jd_embedding = jd_embedding.unsqueeze(0)

    # Step 1: L2-normalize. F.normalize divides each row by its L2 norm.
    #   x_hat = x / ||x||_2
    jd_norm = F.normalize(jd_embedding, p=2, dim=1)              # (1, D)
    cand_norm = F.normalize(candidate_embeddings, p=2, dim=1)    # (N, D)

    # Step 2: dot product of normalized vectors == cosine similarity.
    #   (N, D) @ (D, 1) -> (N, 1)  ->  squeeze to (N,)
    sims = (cand_norm @ jd_norm.T).squeeze(-1)

    # Step 3: clamp to [0, 1] for ranking purposes.
    sims = torch.clamp(sims, min=0.0, max=1.0)

    return sims.detach().cpu().numpy().astype(np.float32)


# =============================================================================
# 3. DETERMINISTIC & BEHAVIORAL ENGINE (Heuristics)
# =============================================================================

def compute_metadata_score(df: pd.DataFrame) -> np.ndarray:
    """
    Graduated experience-score curve (Iter 1 — replaces the binary threshold).

    Curve:
        metadata_score = 0.5 + 0.5 * min(years / MIN_EXPERIENCE_YEARS, 1.0)

    Sample points (MIN_EXPERIENCE_YEARS = 3):
        years = 0    -> 0.50   (junior floor)
        years = 1    -> 0.667
        years = 1.5  -> 0.75
        years = 2    -> 0.833
        years = 3+   -> 1.00   (saturated — full credit)

    Why graduate the curve?
        The original binary threshold treated a 0-year junior identically to a
        2.9-year mid-level candidate (both scored 0.5). That collapsed useful
        ranking signal — a 2.9-year candidate is meaningfully more senior than
        a 0-year one. The linear ramp preserves that distinction while keeping
        the 0.5 floor so juniors are still rankable on semantic merit alone.

    Returns:
        np.ndarray of shape (N,), float32, values in [0.5, 1.0].
    """
    years = df["years_of_experience"].to_numpy().astype(np.float32)
    ramp = np.minimum(years / float(MIN_EXPERIENCE_YEARS), 1.0)
    return (0.5 + 0.5 * ramp).astype(np.float32)


def compute_behavioral_score(df: pd.DataFrame) -> np.ndarray:
    """
    Graduated project-throughput curve (Iter 1 — replaces the binary threshold).

    Curve:
        behavioral_score = 0.5 + 0.5 * min(projects / PROJECTS_THRESHOLD, 1.0)

    Sample points (PROJECTS_THRESHOLD = 3):
        projects = 0    -> 0.50
        projects = 1    -> 0.667
        projects = 2    -> 0.833
        projects = 3+   -> 1.00   (saturated)

    Why graduate the curve?
        A candidate with 3 projects has demonstrated repeatable delivery —
        the binary `> 3` rule treated them identically to a 0-project candidate.
        The linear ramp rewards incremental project throughput up to the
        threshold, then saturates.

    Returns:
        np.ndarray of shape (N,), float32, values in [0.5, 1.0].
    """
    projects = df["number_of_projects"].to_numpy().astype(np.float32)
    ramp = np.minimum(projects / float(PROJECTS_THRESHOLD), 1.0)
    return (0.5 + 0.5 * ramp).astype(np.float32)


# =============================================================================
# 4. SCORE FUSION
# =============================================================================

def compute_final_score(
    semantic: np.ndarray,
    metadata: np.ndarray,
    behavioral: np.ndarray,
    weights: Optional[FusionWeights] = None,
) -> np.ndarray:
    """
    Weighted linear fusion of the three score signals.

        final_score = w_sem * semantic_score
                    + w_meta * metadata_score
                    + w_beh * behavioral_score

    With the configured weights (default 0.60 / 0.25 / 0.15) the output stays
    in [0, 1] because each input is in [0, 1] and the weights sum to exactly 1.0.

    Iter 5: weights can now be overridden per-call. If `weights` is None, the
    module-level defaults (WEIGHT_SEMANTIC / WEIGHT_METADATA / WEIGHT_BEHAVIORAL)
    are used. If supplied, the FusionWeights pydantic model has already
    validated that they sum to ~1.0 (within WEIGHT_SUM_TOLERANCE), so the
    final_score stays bounded in [0, 1] regardless of the caller's choice.

    Design note - why linear fusion instead of, say, geometric mean?
        Linear fusion is interpretable: a 0.10 lift in semantic_score translates
        directly to a 0.06 lift in final_score (0.10 * 0.60). Geometric mean
        would punish weak signals more aggressively but loses this auditability.
        For an HR/ranking tool where stakeholders ask "why is candidate A above B?",
        linear weights are the right trade-off.

    Args:
        semantic: shape (N,), values in [0, 1].
        metadata: shape (N,), values in [0.5, 1.0].
        behavioral: shape (N,), values in [0.5, 1.0].
        weights: Optional FusionWeights override. Defaults to module constants.

    Returns:
        np.ndarray of shape (N,), values in [0, 1].
    """
    if weights is None:
        w_sem = WEIGHT_SEMANTIC
        w_meta = WEIGHT_METADATA
        w_beh = WEIGHT_BEHAVIORAL
    else:
        w_sem = weights.semantic
        w_meta = weights.metadata
        w_beh = weights.behavioral

    return (
        w_sem * semantic
        + w_meta * metadata
        + w_beh * behavioral
    ).astype(np.float32)


# =============================================================================
# 5. PIPELINE ORCHESTRATOR (sync — called from the async endpoint via to_thread)
# =============================================================================

def _rank_pipeline_sync(request: RankRequest) -> StreamingResponse:
    """
    Synchronous ranking pipeline. Wrapped by the async endpoint in
    `asyncio.to_thread` so the event loop is not blocked by CPU-bound PyTorch
    or pandas work.

    Steps:
        1. Resolve candidate source (inline > file path > default).
        2. Load + preprocess candidates.
        3. Generate JD and candidate embeddings.
        4. Compute semantic, metadata, and behavioral scores.
        5. Fuse into final_score (using request.weights if supplied, else defaults).
        6. Sort by final_score descending (with deterministic tie-breakers).
        7. Build a clean export DataFrame with a `rank` column.
        8. Write to an in-memory .xlsx and return as a StreamingResponse.

    Iter 6: the entire pipeline is wrapped in a Prometheus histogram
    (`RANK_PIPELINE_SECONDS`) so /metrics exposes p50/p95/p99 latency.
    """
    # --- Iter 6: observe full pipeline wall-clock time ---
    with RANK_PIPELINE_SECONDS.time():
        # --- Step 1: resolve candidate source ---
        source = (
            request.candidates
            or request.candidates_file_path
            or DEFAULT_CANDIDATES_PATH
        )
        logger.info("Ranking pipeline started. Source type: %s", type(source).__name__)

        # --- Step 2: load + preprocess ---
        df = load_candidates(source)
        df = preprocess_candidates(df)

        # --- Step 3: embeddings ---
        # JD embedding: shape (D,) - uses the cache (Iter 3) so repeat JDs skip encoding.
        jd_embedding = get_jd_embedding(request.jd_text)
        # Candidate embeddings: shape (N, D) - candidate pool changes per request,
        # so caching here would have a poor hit ratio. Encode fresh each time.
        candidate_embeddings = generate_embeddings(df["master_profile"].tolist())

        # --- Step 4: compute the three score axes ---
        semantic_scores = compute_semantic_scores(jd_embedding, candidate_embeddings)
        metadata_scores = compute_metadata_score(df)
        behavioral_scores = compute_behavioral_score(df)

        # --- Step 5: fuse (Iter 5 - pass request.weights or None for defaults) ---
        final_scores = compute_final_score(
            semantic_scores,
            metadata_scores,
            behavioral_scores,
            weights=request.weights,
        )

        # Attach all scores back to the DataFrame for transparency in the export.
        df["semantic_score"] = semantic_scores
        df["metadata_score"] = metadata_scores
        df["behavioral_score"] = behavioral_scores
        df["final_score"] = final_scores

        # --- Step 6: deterministic multi-key sort (Iter 4) ---
        # Sort by final_score desc, with tie-breakers on semantic_score desc, then
        # years_of_experience desc. The `kind="stable"` ensures that candidates
        # tied on ALL three keys retain their original ingestion order, so the
        # output is fully reproducible across runs.
        df = df.sort_values(
            by=["final_score", "semantic_score", "years_of_experience"],
            ascending=[False, False, False],
            kind="stable",
        ).reset_index(drop=True)

        # --- Step 7: build clean export view ---
        # Prepend a 1-indexed rank column.
        df.insert(0, "rank", df.index + 1)

        export_columns = [
            "rank",
            "name",
            "role_titles",
            "skills",
            "years_of_experience",
            "number_of_projects",
            "semantic_score",
            "metadata_score",
            "behavioral_score",
            "final_score",
        ]
        # Keep only the columns that actually exist (e.g. name may have been synthesized).
        export_columns = [c for c in export_columns if c in df.columns]
        export_df = df[export_columns].copy()

        # Round floats to 4 decimals for readability in Excel.
        for col in ("semantic_score", "metadata_score", "behavioral_score", "final_score"):
            if col in export_df.columns:
                export_df[col] = export_df[col].round(4)

        # --- Step 8: write .xlsx to an in-memory buffer ---
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            export_df.to_excel(writer, index=False, sheet_name="Ranked Candidates")
        output.seek(0)

        logger.info(
            "Ranking pipeline complete. Top candidate: %s (final_score=%.4f). Returning .xlsx (%d bytes).",
            export_df.iloc[0]["name"] if len(export_df) else "N/A",
            float(export_df.iloc[0]["final_score"]) if len(export_df) else 0.0,
            len(output.getvalue()),
        )

        # --- Return as a downloadable attachment ---
        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": 'attachment; filename="ranked_candidates.xlsx"',
            },
        )


# =============================================================================
# 6. FASTAPI ENDPOINTS (async)
# =============================================================================

@app.get("/health")
async def health() -> dict:
    """Liveness probe. Returns model name and weight config for sanity checks."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "weights": {
            "semantic": WEIGHT_SEMANTIC,
            "metadata": WEIGHT_METADATA,
            "behavioral": WEIGHT_BEHAVIORAL,
        },
        "thresholds": {
            "min_experience_years": MIN_EXPERIENCE_YEARS,
            "projects_threshold": PROJECTS_THRESHOLD,
        },
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    """
    Prometheus metrics endpoint (Iter 6).

    Exposes three custom metrics in Prometheus text exposition format:
        * jd_cache_hits_total    - counter
        * jd_cache_misses_total  - counter
        * rank_pipeline_seconds  - histogram (with _bucket, _sum, _count series)

    Scrape this from Prometheus with a scrape config like:
        - job_name: 'ctm'
          static_configs:
            - targets: ['localhost:8000']
    """
    return generate_latest(_REGISTRY).decode("utf-8")


@app.post("/rank-candidates/")
async def rank_candidates(request: RankRequest) -> StreamingResponse:
    """
    Rank candidates against the supplied JD and return a ranked .xlsx file.

    The endpoint is async, but all CPU-bound work (model encoding, pandas
    manipulation, Excel serialization) is offloaded to a thread pool via
    `asyncio.to_thread` so the event loop stays responsive for other requests.
    """
    if not request.jd_text or not request.jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text must be a non-empty string.")

    return await asyncio.to_thread(_rank_pipeline_sync, request)


@app.post("/rank-candidates/upload")
async def rank_candidates_upload(
    jd_text: str = Form(
        ...,
        description="The target Job Description text.",
    ),
    file: UploadFile = File(
        ...,
        description="CSV or JSON file of candidates. Must contain the required columns: "
                    "skills, role_titles, project_descriptions, years_of_experience, "
                    "number_of_projects.",
    ),
) -> StreamingResponse:
    """
    Multipart-form variant of /rank-candidates/ (Iter 2).

    Accepts a JD text form field plus a candidate file uploaded directly by the
    client. The file is parsed by extension (.csv / .json), validated against
    the required schema, then routed through the same ranking pipeline as the
    JSON endpoint. Useful when the caller does not want to stage the candidate
    file on the server's filesystem.

    Example cURL:
        curl -X POST http://localhost:8000/rank-candidates/upload \\
            -F "jd_text=Senior Python backend engineer with FastAPI experience" \\
            -F "file=@candidates.csv" \\
            --output ranked.xlsx
    """
    # --- Validate JD ---
    if not jd_text or not jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text must be a non-empty string.")

    # --- Read upload into memory ---
    # Candidate files are small (typically <1MB), so reading fully is fine.
    # For very large files, switch to streaming parse (e.g. pd.read_csv(chunksize=...)).
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # --- Parse by extension, with content-type fallback ---
    filename = (file.filename or "").lower()
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        elif filename.endswith(".json"):
            df = pd.read_json(io.BytesIO(content))
        else:
            ctype = (file.content_type or "").lower()
            if "csv" in ctype:
                df = pd.read_csv(io.BytesIO(content))
            elif "json" in ctype:
                df = pd.read_json(io.BytesIO(content))
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported file type: filename='{file.filename}', "
                        f"content_type='{file.content_type}'. Use .csv or .json."
                    ),
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to parse uploaded file: {exc}",
        ) from exc

    # --- Schema validation ---
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded data is missing required columns: {sorted(missing)}",
        )

    logger.info(
        "Upload endpoint received file='%s' (%d bytes, %d candidates).",
        file.filename,
        len(content),
        len(df),
    )

    # --- Reuse the JSON pipeline by converting DataFrame -> inline candidates ---
    # This is cheap (microseconds) for typical candidate counts (<10k rows)
    # and avoids duplicating the ranking logic.
    candidates = df.to_dict(orient="records")
    request = RankRequest(jd_text=jd_text, candidates=candidates)
    return await asyncio.to_thread(_rank_pipeline_sync, request)


# =============================================================================
# Entry point — `python main.py` starts uvicorn directly.
# =============================================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
