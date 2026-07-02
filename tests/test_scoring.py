"""
Tests for the deterministic heuristic scoring functions (Iter 1 graduated curves).

These tests don't require the embedding model — they exercise pure numpy math
against known inputs. Fast and deterministic.
"""
import numpy as np
import pandas as pd
import pytest

import main


# =============================================================================
# compute_metadata_score — graduated experience curve
# =============================================================================

def test_metadata_score_floor_at_zero_years():
    """A 0-year candidate should hit the 0.5 floor."""
    df = pd.DataFrame({"years_of_experience": [0]})
    score = main.compute_metadata_score(df)
    assert score[0] == pytest.approx(0.5, abs=1e-6)


def test_metadata_score_saturation_at_threshold():
    """At MIN_EXPERIENCE_YEARS, score should saturate at 1.0."""
    df = pd.DataFrame({"years_of_experience": [main.MIN_EXPERIENCE_YEARS]})
    score = main.compute_metadata_score(df)
    assert score[0] == pytest.approx(1.0, abs=1e-6)


def test_metadata_score_saturation_above_threshold():
    """Above threshold, score should stay at 1.0 (no over-credit)."""
    df = pd.DataFrame({"years_of_experience": [main.MIN_EXPERIENCE_YEARS + 10]})
    score = main.compute_metadata_score(df)
    assert score[0] == pytest.approx(1.0, abs=1e-6)


def test_metadata_score_monotonic_below_threshold():
    """Score should be strictly increasing for years in [0, threshold]."""
    years = np.array([0, 1, 2, 3], dtype=np.float32)
    df = pd.DataFrame({"years_of_experience": years})
    scores = main.compute_metadata_score(df)
    # Strictly increasing
    assert all(scores[i + 1] > scores[i] for i in range(len(scores) - 1))


def test_metadata_score_midpoint():
    """At half the threshold, score should be 0.75 (0.5 + 0.5 * 0.5)."""
    df = pd.DataFrame(
        {"years_of_experience": [main.MIN_EXPERIENCE_YEARS / 2]}
    )
    score = main.compute_metadata_score(df)
    assert score[0] == pytest.approx(0.75, abs=1e-6)


# =============================================================================
# compute_behavioral_score — graduated project curve
# =============================================================================

def test_behavioral_score_floor_at_zero_projects():
    df = pd.DataFrame({"number_of_projects": [0]})
    score = main.compute_behavioral_score(df)
    assert score[0] == pytest.approx(0.5, abs=1e-6)


def test_behavioral_score_saturation_at_threshold():
    df = pd.DataFrame({"number_of_projects": [main.PROJECTS_THRESHOLD]})
    score = main.compute_behavioral_score(df)
    assert score[0] == pytest.approx(1.0, abs=1e-6)


def test_behavioral_score_saturation_above_threshold():
    df = pd.DataFrame({"number_of_projects": [main.PROJECTS_THRESHOLD + 100]})
    score = main.compute_behavioral_score(df)
    assert score[0] == pytest.approx(1.0, abs=1e-6)


def test_behavioral_score_monotonic_below_threshold():
    projects = np.array([0, 1, 2, 3], dtype=np.float32)
    df = pd.DataFrame({"number_of_projects": projects})
    scores = main.compute_behavioral_score(df)
    assert all(scores[i + 1] > scores[i] for i in range(len(scores) - 1))


# =============================================================================
# compute_final_score — fusion math
# =============================================================================

def test_final_score_uses_default_weights_when_none():
    """With weights=None, fusion should use module-level defaults."""
    sem = np.array([1.0], dtype=np.float32)
    meta = np.array([1.0], dtype=np.float32)
    beh = np.array([1.0], dtype=np.float32)
    result = main.compute_final_score(sem, meta, beh, weights=None)
    # All inputs = 1.0, weights sum to 1.0 -> output = 1.0
    assert result[0] == pytest.approx(1.0, abs=1e-6)


def test_final_score_uses_custom_weights_when_supplied():
    """Custom weights should override defaults."""
    from main import FusionWeights
    sem = np.array([1.0], dtype=np.float32)
    meta = np.array([1.0], dtype=np.float32)
    beh = np.array([1.0], dtype=np.float32)
    weights = FusionWeights(semantic=0.5, metadata=0.3, behavioral=0.2)
    result = main.compute_final_score(sem, meta, beh, weights=weights)
    assert result[0] == pytest.approx(1.0, abs=1e-6)


def test_final_score_respects_weight_ratio():
    """Verify weight ratio is applied correctly with mixed inputs."""
    from main import FusionWeights
    # semantic=1.0, metadata=0.0, behavioral=0.0
    sem = np.array([1.0], dtype=np.float32)
    meta = np.array([0.0], dtype=np.float32)
    beh = np.array([0.0], dtype=np.float32)
    # weights: 0.5 sem, 0.3 meta, 0.2 beh
    weights = FusionWeights(semantic=0.5, metadata=0.3, behavioral=0.2)
    result = main.compute_final_score(sem, meta, beh, weights=weights)
    # Only semantic contributes: 0.5 * 1.0 = 0.5
    assert result[0] == pytest.approx(0.5, abs=1e-6)


def test_final_score_output_in_unit_interval():
    """Fusion output must stay in [0, 1] for any valid input combination."""
    # Boundaries: all-min and all-max
    sem_min = np.array([0.0], dtype=np.float32)
    sem_max = np.array([1.0], dtype=np.float32)
    meta_min = np.array([0.5], dtype=np.float32)  # floor
    meta_max = np.array([1.0], dtype=np.float32)
    beh_min = np.array([0.5], dtype=np.float32)
    beh_max = np.array([1.0], dtype=np.float32)

    for sem, meta, beh in [
        (sem_min, meta_min, beh_min),
        (sem_max, meta_max, beh_max),
        (sem_min, meta_max, beh_max),
        (sem_max, meta_min, beh_min),
    ]:
        result = main.compute_final_score(sem, meta, beh)
        assert 0.0 <= result[0] <= 1.0, f"final_score={result[0]} out of [0,1]"
