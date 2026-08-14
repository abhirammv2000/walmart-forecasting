"""Data- and prediction-drift metrics for post-run monitoring.

A model in production degrades quietly: the world moves, the input distribution
shifts away from what the model was trained on, and accuracy erodes with no error
in the logs. Drift monitoring is the check that catches this. The core metric is
the **Population Stability Index (PSI)**, the standard measure of how far a
current distribution has moved from a reference one, and exactly what tools like
Evidently and SageMaker Model Monitor compute under the hood.

PSI is implemented here directly (numpy only) to keep the batch image lean; the
same numbers can be rendered as an Evidently report or fed to SageMaker Model
Monitor without changing the metric. Rule-of-thumb thresholds:

* PSI < 0.10  no significant shift
* 0.10 - 0.25 moderate shift, worth watching
* PSI >= 0.25 significant shift, investigate / consider retraining
"""
from __future__ import annotations

import numpy as np

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10,
        epsilon: float = 1e-6) -> float:
    """Population Stability Index between a reference and current sample.

    Bins are quantile edges of the reference (so each reference bin holds a
    similar share), and PSI sums ``(c - r) * ln(c / r)`` over bins, where ``r``
    and ``c`` are the reference and current proportions. Symmetric and always
    non-negative; 0 means identical distributions. ``epsilon`` floors empty bins
    so the log stays finite.
    """
    reference = np.asarray(reference, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = np.asarray(current, dtype=float)
    current = current[~np.isnan(current)]
    if reference.size == 0 or current.size == 0:
        raise ValueError("psi needs non-empty reference and current samples")

    # Quantile edges of the reference; unique() collapses ties in skewed / zero
    # inflated data so we never create a zero-width bin.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if edges.size < 2:
        # Reference is effectively constant; fall back to two bins around it.
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf

    r_counts, _ = np.histogram(reference, bins=edges)
    c_counts, _ = np.histogram(current, bins=edges)
    r_prop = np.maximum(r_counts / r_counts.sum(), epsilon)
    c_prop = np.maximum(c_counts / c_counts.sum(), epsilon)

    return float(np.sum((c_prop - r_prop) * np.log(c_prop / r_prop)))


def classify(value: float) -> str:
    """Map a PSI value to a severity label."""
    if value >= PSI_SIGNIFICANT:
        return "significant"
    if value >= PSI_MODERATE:
        return "moderate"
    return "none"
