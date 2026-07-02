"""
Tests for the FusionWeights pydantic model and RankRequest validation (Iter 5).

Verifies:
  * Weights summing to 1.0 are accepted (within tolerance).
  * Weights not summing to 1.0 raise ValidationError.
  * Out-of-range weights (negative, > 1.0) raise ValidationError.
  * Default weights are applied when `weights` is omitted.
"""
import math
import pytest
from pydantic import ValidationError

import main
from main import FusionWeights, RankRequest


# =============================================================================
# Valid weight combinations
# =============================================================================

def test_weights_default_sum_to_one():
    """The module-level default weights must sum to exactly 1.0."""
    total = main.WEIGHT_SEMANTIC + main.WEIGHT_METADATA + main.WEIGHT_BEHAVIORAL
    assert abs(total - 1.0) < 1e-9


def test_weights_valid_equal_split():
    """0.33/0.33/0.34 should be accepted (sums to 1.0)."""
    w = FusionWeights(semantic=0.34, metadata=0.33, behavioral=0.33)
    assert w.semantic == 0.34


def test_weights_valid_classic_split():
    """0.5/0.3/0.2 should be accepted."""
    w = FusionWeights(semantic=0.5, metadata=0.3, behavioral=0.2)
    assert w.semantic == 0.5
    assert w.metadata == 0.3
    assert w.behavioral == 0.2


def test_weights_valid_floating_point_drift():
    """0.1 + 0.2 + 0.7 may not bit-exactly equal 1.0 but should be within tolerance."""
    # In Python: 0.1 + 0.2 + 0.7 == 0.9999999999999999 (differs from 1.0 by 1e-16)
    w = FusionWeights(semantic=0.1, metadata=0.2, behavioral=0.7)
    assert abs((w.semantic + w.metadata + w.behavioral) - 1.0) < main.WEIGHT_SUM_TOLERANCE


def test_weights_valid_all_on_one_axis():
    """Extreme but valid: 1.0/0.0/0.0."""
    w = FusionWeights(semantic=1.0, metadata=0.0, behavioral=0.0)
    assert w.semantic == 1.0


# =============================================================================
# Invalid weight combinations — must raise ValidationError
# =============================================================================

def test_weights_reject_sum_above_one():
    """0.5/0.5/0.5 sums to 1.5, must be rejected."""
    with pytest.raises(ValidationError) as exc_info:
        FusionWeights(semantic=0.5, metadata=0.5, behavioral=0.5)
    assert "sum to 1.0" in str(exc_info.value)


def test_weights_reject_sum_below_one():
    """0.1/0.1/0.1 sums to 0.3, must be rejected."""
    with pytest.raises(ValidationError) as exc_info:
        FusionWeights(semantic=0.1, metadata=0.1, behavioral=0.1)
    assert "sum to 1.0" in str(exc_info.value)


def test_weights_reject_negative():
    """Negative weights must be rejected by the ge=0.0 constraint."""
    with pytest.raises(ValidationError):
        FusionWeights(semantic=-0.1, metadata=0.6, behavioral=0.5)


def test_weights_reject_above_one():
    """Individual weights > 1.0 must be rejected by the le=1.0 constraint."""
    with pytest.raises(ValidationError):
        FusionWeights(semantic=1.5, metadata=-0.25, behavioral=-0.25)


# =============================================================================
# RankRequest integration
# =============================================================================

def test_rank_request_accepts_no_weights():
    """RankRequest without `weights` should default to None."""
    req = RankRequest(jd_text="python engineer")
    assert req.weights is None


def test_rank_request_accepts_valid_weights():
    """RankRequest with valid weights should parse cleanly."""
    req = RankRequest(
        jd_text="python engineer",
        weights={"semantic": 0.5, "metadata": 0.3, "behavioral": 0.2},
    )
    assert req.weights is not None
    assert req.weights.semantic == 0.5
    assert req.weights.metadata == 0.3
    assert req.weights.behavioral == 0.2


def test_rank_request_rejects_invalid_weights():
    """RankRequest should propagate FusionWeights validation errors."""
    with pytest.raises(ValidationError):
        RankRequest(
            jd_text="python engineer",
            weights={"semantic": 0.5, "metadata": 0.5, "behavioral": 0.5},
        )
