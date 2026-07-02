"""
Pytest configuration and shared fixtures for the Cognitive Talent Matrix (CTM)
test suite (Iter 7).

Design notes
------------
* We use FastAPI's `TestClient` (sync wrapper around Starlette's HTTPX-backed
  client). Even though the app's endpoints are `async def`, TestClient handles
  the event loop internally — no need for pytest-asyncio.
* Tests that hit /rank-candidates/ require the sentence-transformers model to
  be loaded. Loading takes ~1-2s; we do it ONCE in a session-scoped fixture
  so the full test suite stays fast.
* Each test gets a freshly reset JD embedding cache so cache-hit/miss tests
  are deterministic.
* We use a tiny 3-candidate fixture dataset so test assertions are stable and
  readable. The dataset is deliberately constructed so that:
    - Candidate A: strong semantic match + senior + many projects  -> rank 1
    - Candidate B: weak semantic match + senior + many projects    -> rank 2 or 3
    - Candidate C: weak semantic match + junior + few projects     -> rank 3 or 2
  The exact ordering depends on weights; we assert structural properties
  rather than absolute scores where possible.
"""
import os
import sys
from pathlib import Path

import pytest

# Make the project root importable so `import main` works from tests/.
# This avoids needing to install the package in editable mode for tests.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# Sample candidate fixtures
# =============================================================================

# A tiny 3-candidate dataset used by most tests. Designed so that candidate
# "Alice Ace" is the obvious top match for the test JD, "Bob Mid" is middle,
# and "Carol Junior" is last.
FIXTURE_CANDIDATES = [
    {
        "name": "Alice Ace",
        "role_titles": "Senior Backend Engineer; Backend Engineer",
        "skills": "Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, AWS",
        "project_descriptions": (
            "Built a multi-tenant SaaS billing service processing 2M invoices/month. "
            "Led migration from monolith to event-driven microservices using Kafka."
        ),
        "years_of_experience": 7,
        "number_of_projects": 8,
    },
    {
        "name": "Bob Mid",
        "role_titles": "Backend Engineer",
        "skills": "Java, Spring Boot, PostgreSQL, Docker",
        "project_descriptions": (
            "Built a customer-onboarding service processing 100k applications/week."
        ),
        "years_of_experience": 5,
        "number_of_projects": 3,
    },
    {
        "name": "Carol Junior",
        "role_titles": "Junior Python Developer",
        "skills": "Python, Django, MySQL",
        "project_descriptions": "Built a blog platform as a college capstone.",
        "years_of_experience": 1,
        "number_of_projects": 1,
    },
]

# A JD that should clearly favor Alice (Python + FastAPI + backend + senior).
FIXTURE_JD = (
    "Senior backend engineer with strong Python, FastAPI, PostgreSQL, and "
    "Kubernetes experience. Must have built high-throughput APIs."
)


@pytest.fixture
def fixture_candidates():
    """Return a copy of the 3-candidate fixture list."""
    return [dict(c) for c in FIXTURE_CANDIDATES]


@pytest.fixture
def fixture_jd():
    """Return the fixture JD string."""
    return FIXTURE_JD


@pytest.fixture
def fixture_csv_bytes(fixture_candidates):
    """Return the fixture candidates as CSV bytes (for /upload tests)."""
    import io
    import pandas as pd

    buf = io.BytesIO()
    pd.DataFrame(fixture_candidates).to_csv(buf, index=False)
    buf.seek(0)
    return buf.getvalue()


# =============================================================================
# FastAPI TestClient fixture
# =============================================================================

@pytest.fixture(scope="session")
def model_loaded():
    """
    Session-scoped: ensure the sentence-transformers model is downloaded
    and loaded ONCE before any test that needs it runs.

    This shaves ~1-2s off every subsequent test by avoiding repeated loads.
    """
    import main
    main.get_model()
    return main


@pytest.fixture
def client(model_loaded):
    """
    Function-scoped TestClient. The model is already warm (session fixture),
    but we reset the JD cache between tests so cache hit/miss assertions
    are deterministic.
    """
    from fastapi.testclient import TestClient
    import main

    # Reset JD embedding cache so each test starts from a known state.
    with main._JD_CACHE_LOCK:
        main._JD_EMBEDDING_CACHE.clear()

    with TestClient(main.app) as c:
        yield c

    # Tear down: clear cache again in case the test populated it.
    with main._JD_CACHE_LOCK:
        main._JD_EMBEDDING_CACHE.clear()
