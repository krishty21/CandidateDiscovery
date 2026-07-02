"""
End-to-end integration tests for the FastAPI endpoints (Iter 7).

These tests use FastAPI's TestClient and exercise the FULL pipeline:
CSV/JSON loading -> preprocessing -> embedding -> fusion -> .xlsx export.

They require the sentence-transformers model to be loaded (handled by the
session-scoped `model_loaded` fixture in conftest.py).

Test philosophy:
  * Assert STRUCTURAL properties (status code, content-type, column order,
    rank monotonicity, deterministic re-ranking) rather than absolute scores.
    Absolute scores depend on the exact embedding model version and would
    make tests brittle across model updates.
  * Use a tiny 3-candidate fixture so failures are easy to diagnose.
"""
import io

import pandas as pd
import pytest

from main import WEIGHT_SEMANTIC, WEIGHT_METADATA, WEIGHT_BEHAVIORAL


# =============================================================================
# /health
# =============================================================================

class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model"] == "all-MiniLM-L6-v2"

    def test_health_exposes_default_weights(self, client):
        resp = client.get("/health")
        body = resp.json()
        assert body["weights"]["semantic"] == WEIGHT_SEMANTIC
        assert body["weights"]["metadata"] == WEIGHT_METADATA
        assert body["weights"]["behavioral"] == WEIGHT_BEHAVIORAL


# =============================================================================
# /metrics
# =============================================================================

class TestMetricsEndpoint:
    def test_metrics_returns_text(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "text/plain" in resp.headers.get("content-type", "")

    def test_metrics_exposes_jd_cache_counters(self, client):
        # Initially the counters may be 0 or have prior values from earlier tests;
        # we just assert the metric NAME is present.
        resp = client.get("/metrics")
        text = resp.text
        assert "jd_cache_hits_total" in text
        assert "jd_cache_misses_total" in text

    def test_metrics_exposes_pipeline_histogram(self, client):
        resp = client.get("/metrics")
        text = resp.text
        assert "rank_pipeline_seconds" in text
        # Histograms emit _bucket, _sum, _count series
        assert "rank_pipeline_seconds_bucket" in text
        assert "rank_pipeline_seconds_count" in text


# =============================================================================
# /rank-candidates/  (JSON body)
# =============================================================================

class TestRankCandidatesJSON:
    def test_rank_returns_xlsx(self, client, fixture_jd, fixture_candidates):
        """Happy path: should return a 200 with .xlsx content-type."""
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        assert resp.status_code == 200
        assert "spreadsheetml" in resp.headers["content-type"]
        # Body should be parseable as an xlsx
        df = pd.read_excel(io.BytesIO(resp.content))
        assert len(df) == 3

    def test_rank_columns_in_expected_order(self, client, fixture_jd, fixture_candidates):
        """Exported xlsx must have the documented column order with `rank` first."""
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        df = pd.read_excel(io.BytesIO(resp.content))
        expected = [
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
        assert list(df.columns) == expected

    def test_rank_is_monotonically_decreasing(self, client, fixture_jd, fixture_candidates):
        """final_score column must be sorted descending."""
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        df = pd.read_excel(io.BytesIO(resp.content))
        final_scores = df["final_score"].tolist()
        assert all(final_scores[i] >= final_scores[i + 1] for i in range(len(final_scores) - 1))

    def test_rank_column_starts_at_one(self, client, fixture_jd, fixture_candidates):
        """Rank column should be 1-indexed."""
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        df = pd.read_excel(io.BytesIO(resp.content))
        assert df["rank"].tolist() == [1, 2, 3]

    def test_top_candidate_is_alice_for_python_jd(self, client, fixture_jd, fixture_candidates):
        """
        For a Python/FastAPI JD, Alice (who has Python + FastAPI + senior exp)
        should rank #1. This is the canonical 'does it actually work?' test.
        """
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        df = pd.read_excel(io.BytesIO(resp.content))
        top = df.iloc[0]
        assert top["name"] == "Alice Ace"
        assert top["rank"] == 1

    def test_ranking_is_deterministic(self, client, fixture_jd, fixture_candidates):
        """Same input twice must produce identical output (Iter 4 tie-breaker)."""
        resp1 = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        # Second call: JD is now cached, but output must be identical
        resp2 = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        df1 = pd.read_excel(io.BytesIO(resp1.content))
        df2 = pd.read_excel(io.BytesIO(resp2.content))
        pd.testing.assert_frame_equal(df1, df2)

    def test_empty_jd_rejected(self, client, fixture_candidates):
        """Empty JD text should return 400."""
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": "", "candidates": fixture_candidates},
        )
        assert resp.status_code == 400

    def test_whitespace_jd_rejected(self, client, fixture_candidates):
        """Whitespace-only JD should return 400."""
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": "   ", "candidates": fixture_candidates},
        )
        assert resp.status_code == 400

    def test_missing_required_columns_rejected(self, client, fixture_jd):
        """Candidate dicts missing required columns should return 400."""
        bad_candidates = [{"name": "X", "skills": "python"}]  # missing most columns
        resp = client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": bad_candidates},
        )
        assert resp.status_code == 400
        assert "missing required columns" in resp.json()["detail"].lower()


# =============================================================================
# /rank-candidates/  with custom weights (Iter 5)
# =============================================================================

class TestRankCandidatesCustomWeights:
    def test_custom_weights_accepted(self, client, fixture_jd, fixture_candidates):
        """A valid custom weight set should be accepted and produce a 200."""
        resp = client.post(
            "/rank-candidates/",
            json={
                "jd_text": fixture_jd,
                "candidates": fixture_candidates,
                "weights": {"semantic": 0.5, "metadata": 0.3, "behavioral": 0.2},
            },
        )
        assert resp.status_code == 200

    def test_custom_weights_change_ranking(self, client, fixture_candidates):
        """
        Switching to all-metadata weights should reorder candidates by
        years_of_experience (since semantic becomes 0).

        With weights={semantic:0, metadata:1, behavioral:0}, final_score
        depends ONLY on metadata_score. We construct the test so the metadata
        scores are strictly distinct (no ties that would invoke the semantic
        tie-breaker):
            Alice: 7 years  -> metadata_score = 1.0 (saturated)
            Bob:   2 years  -> metadata_score = 0.833 (below threshold)
            Carol: 1 year   -> metadata_score = 0.667 (below threshold)
        So expected order is: Alice > Bob > Carol.
        """
        # Tweak Bob's experience so metadata scores are all distinct
        candidates = [dict(c) for c in fixture_candidates]
        candidates[1]["years_of_experience"] = 2  # Bob -> 0.833

        jd = "anything"  # JD text doesn't matter when semantic weight is 0
        resp = client.post(
            "/rank-candidates/",
            json={
                "jd_text": jd,
                "candidates": candidates,
                "weights": {"semantic": 0.0, "metadata": 1.0, "behavioral": 0.0},
            },
        )
        assert resp.status_code == 200
        df = pd.read_excel(io.BytesIO(resp.content))
        # Order should match years_of_experience descending:
        # Alice (7) > Bob (2) > Carol (1)
        assert df.iloc[0]["name"] == "Alice Ace"
        assert df.iloc[1]["name"] == "Bob Mid"
        assert df.iloc[2]["name"] == "Carol Junior"

    def test_invalid_weights_rejected(self, client, fixture_jd, fixture_candidates):
        """Weights not summing to 1.0 should return 422 (pydantic validation)."""
        resp = client.post(
            "/rank-candidates/",
            json={
                "jd_text": fixture_jd,
                "candidates": fixture_candidates,
                "weights": {"semantic": 0.5, "metadata": 0.5, "behavioral": 0.5},
            },
        )
        assert resp.status_code == 422  # Pydantic ValidationError -> 422


# =============================================================================
# /rank-candidates/upload  (Iter 2)
# =============================================================================

class TestRankCandidatesUpload:
    def test_upload_csv_returns_xlsx(self, client, fixture_jd, fixture_csv_bytes):
        """Multipart upload of a CSV should produce a ranked .xlsx."""
        resp = client.post(
            "/rank-candidates/upload",
            data={"jd_text": fixture_jd},
            files={"file": ("candidates.csv", fixture_csv_bytes, "text/csv")},
        )
        assert resp.status_code == 200
        assert "spreadsheetml" in resp.headers["content-type"]
        df = pd.read_excel(io.BytesIO(resp.content))
        assert len(df) == 3
        assert df.iloc[0]["name"] == "Alice Ace"

    def test_upload_empty_file_rejected(self, client, fixture_jd):
        """Empty upload should return 400."""
        resp = client.post(
            "/rank-candidates/upload",
            data={"jd_text": fixture_jd},
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()

    def test_upload_unsupported_extension_rejected(self, client, fixture_jd, fixture_csv_bytes):
        """Non-CSV/JSON files should return 400."""
        resp = client.post(
            "/rank-candidates/upload",
            data={"jd_text": fixture_jd},
            files={"file": ("candidates.txt", fixture_csv_bytes, "text/plain")},
        )
        assert resp.status_code == 400

    def test_upload_empty_jd_rejected(self, client, fixture_csv_bytes):
        """Empty JD form field should be rejected (400 or 422)."""
        resp = client.post(
            "/rank-candidates/upload",
            data={"jd_text": ""},
            files={"file": ("candidates.csv", fixture_csv_bytes, "text/csv")},
        )
        # FastAPI may return 400 (our explicit check) or 422 (pydantic form
        # validation). Both are valid rejections of empty input.
        assert resp.status_code in (400, 422)


# =============================================================================
# JD embedding cache (Iter 3) + Prometheus counters (Iter 6)
# =============================================================================

class TestJDCacheAndMetrics:
    def test_jd_cache_miss_then_hit(self, client, fixture_jd, fixture_candidates):
        """
        First call with a JD should be a cache MISS.
        Second call with the SAME JD should be a cache HIT.

        We assert via the /metrics endpoint: jd_cache_misses_total should
        increment by exactly 1, and jd_cache_hits_total by exactly 1.
        """
        # Snapshot counters BEFORE
        metrics_before = client.get("/metrics").text
        misses_before = _extract_counter(metrics_before, "jd_cache_misses_total")
        hits_before = _extract_counter(metrics_before, "jd_cache_hits_total")

        # First call -> MISS
        client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )
        # Second call -> HIT
        client.post(
            "/rank-candidates/",
            json={"jd_text": fixture_jd, "candidates": fixture_candidates},
        )

        # Snapshot counters AFTER
        metrics_after = client.get("/metrics").text
        misses_after = _extract_counter(metrics_after, "jd_cache_misses_total")
        hits_after = _extract_counter(metrics_after, "jd_cache_hits_total")

        assert misses_after - misses_before == 1, (
            f"Expected exactly 1 cache miss, got {misses_after - misses_before}"
        )
        assert hits_after - hits_before == 1, (
            f"Expected exactly 1 cache hit, got {hits_after - hits_before}"
        )


def _extract_counter(metrics_text: str, metric_name: str) -> float:
    """
    Parse a Prometheus counter value from the text exposition format.

    A counter line looks like:
        jd_cache_hits_total 5.0
    (possibly with a trailing newline or labels, but our counters have no
    labels so the simple parse works).
    """
    for line in metrics_text.splitlines():
        line = line.strip()
        if line.startswith(metric_name + " ") or line.startswith(metric_name + "\t"):
            parts = line.split()
            return float(parts[-1])
    return 0.0
