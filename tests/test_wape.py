"""Tests for the WAPE metric.

Pin the properties directly: a perfect forecast scores 0, a constant offset gives
a known ratio, WAPE is scale-consistent, and zero total demand is rejected rather
than silently dividing by zero.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.wape import wape


def test_perfect_forecast_is_zero():
    y = np.array([0.0, 3.0, 10.0, 0.0])
    assert wape(y, y) == 0.0


def test_constant_offset_ratio():
    # actual sums to 10; total abs error = 4 * 1 = 4 -> WAPE 0.4
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    forecast = actual + 1.0
    assert wape(actual, forecast) == pytest.approx(4.0 / 10.0)


def test_zero_actuals_rejected():
    with pytest.raises(ValueError, match="undefined"):
        wape(np.zeros(3), np.array([1.0, 2.0, 3.0]))


def test_handles_intermittent_zeros():
    actual = np.array([0.0, 0.0, 5.0, 0.0, 2.0])
    forecast = np.array([0.5, 0.5, 4.0, 0.3, 2.0])
    # total abs error = 0.5+0.5+1.0+0.3+0.0 = 2.3 ; sum|actual| = 7 -> 0.3286
    assert wape(actual, forecast) == pytest.approx(2.3 / 7.0)
