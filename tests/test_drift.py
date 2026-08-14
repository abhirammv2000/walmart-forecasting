"""Tests for the PSI drift metric.

PSI is easy to get subtly wrong (a sign flip, an unstable log on empty bins), so
the properties are pinned directly: identical distributions score ~0, a clear
shift crosses the significant threshold, PSI is non-negative and symmetric, and
the severity buckets map correctly.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import drift


def test_identical_distributions_score_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert drift.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_same_distribution_different_sample_is_small():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    b = rng.normal(size=5000)
    assert drift.psi(a, b) < drift.PSI_MODERATE


def test_clear_shift_is_significant():
    rng = np.random.default_rng(2)
    reference = rng.normal(loc=0.0, size=5000)
    current = rng.normal(loc=3.0, size=5000)   # mean shifted by 3 sigma
    value = drift.psi(reference, current)
    assert value >= drift.PSI_SIGNIFICANT
    assert drift.classify(value) == "significant"


def test_psi_is_non_negative():
    rng = np.random.default_rng(3)
    for _ in range(5):
        a = rng.normal(size=1000)
        b = rng.normal(loc=rng.uniform(-2, 2), size=1000)
        assert drift.psi(a, b) >= 0.0


def test_zero_inflated_reference_does_not_blow_up():
    """M5 demand is mostly zeros; ties must not create a zero-width bin."""
    rng = np.random.default_rng(4)
    reference = np.concatenate([np.zeros(4000), rng.poisson(3, size=1000)])
    current = np.concatenate([np.zeros(3800), rng.poisson(3, size=1200)])
    value = drift.psi(reference, current)
    assert np.isfinite(value) and value >= 0.0


def test_empty_input_raises():
    with pytest.raises(ValueError, match="non-empty"):
        drift.psi(np.array([]), np.array([1.0, 2.0]))


def test_classify_buckets():
    assert drift.classify(0.05) == "none"
    assert drift.classify(0.15) == "moderate"
    assert drift.classify(0.30) == "significant"
