"""WSPL, the M5 uncertainty metric.

Grades a predictive distribution (nine quantiles) rather than one number per day.
The quantiles are 0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995.

Pinball loss for quantile u, actual y, forecast q::

    L = u * (y - q)        if y >= q      (under-forecast)
        (1 - u) * (q - y)  if y <  q      (over-forecast)

At u=0.5 it is symmetric. At u=0.995 under-forecasting costs about 200x more.

Scaled pinball divides by the naive one-step error on the training history. Note
the scaling uses mean ABSOLUTE first differences, not squared as in RMSSE::

    SPL_i,u = mean_t pinball_u(y_t, q_t) / mean_t |y_t - y_{t-1}|

Then, with the same dollar weights and 12 levels as WRMSSE::

    WSPL = (1/12) * sum_over_levels sum_over_series w_i * mean_over_u(SPL_i,u)

Quantiles are not additive, so the 0.99 quantile of a store total is not the sum
of its items' 0.99 quantiles. This evaluator sums whatever it is given, so the
caller has to supply coherent per-level forecasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hierarchy import N_LEVELS, HierarchicalEvaluator

# The nine quantiles M5 scores, in ascending order.
QUANTILES: tuple[float, ...] = (0.005, 0.025, 0.165, 0.250, 0.500,
                                0.750, 0.835, 0.975, 0.995)


def pinball_loss(y: np.ndarray, q: np.ndarray, u: float) -> np.ndarray:
    """Element-wise pinball loss for quantile ``u``.

    ``u*(y-q)`` when the actual exceeds the forecast, ``(1-u)*(q-y)`` otherwise.
    Written as a single expression: ``(u - 1{y<q}) * (y - q)``.
    """
    diff = y - q
    return np.where(diff >= 0, u * diff, (u - 1.0) * diff)


class WSPLEvaluator(HierarchicalEvaluator):
    """Scores nine-quantile forecasts with WSPL. See module docstring."""

    @staticmethod
    def _scale(diffs: np.ndarray) -> float:
        """Mean *absolute* first difference (MAE-style, unlike RMSSE)."""
        return float(np.abs(diffs).mean())

    def _spl(self, preds_grouped: pd.DataFrame, level: int, u: float) -> pd.Series:
        """Scaled pinball loss per series at one level and one quantile."""
        valid_y = getattr(self, f"lv{level}_valid")
        loss = pinball_loss(valid_y.values, preds_grouped.values, u).mean(axis=1)
        scale = getattr(self, f"lv{level}_scale")
        with np.errstate(divide="ignore", invalid="ignore"):
            spl = loss / scale
        return pd.Series(spl, index=valid_y.index)

    def score(self, preds_by_quantile: dict[float, pd.DataFrame],
              return_levels: bool = False,
              levels: tuple[int, ...] | None = None):
        """Score a dict of ``{quantile: wide prediction frame}``.

        Each frame needs the group columns (item_id/dept_id/cat_id/store_id/
        state_id) plus the 28 ``d_*`` columns. All nine quantiles are required.

        Parameters
        ----------
        levels:
            Which hierarchy levels to score. ``None`` scores all 12 (the official
            WSPL). Pass e.g. ``(12,)`` when you only have *bottom-level*
            quantiles - summing them to upper levels would be statistically
            invalid, because quantiles are not additive.

        Returns overall WSPL (mean over the scored levels), or
        ``(wspl, per_level_array)``.
        """
        missing = set(QUANTILES) - set(preds_by_quantile)
        if missing:
            raise ValueError(f"missing quantile forecasts for: {sorted(missing)}")

        prepped = {u: self._prep(preds_by_quantile[u]) for u in QUANTILES}
        levels = levels or tuple(range(1, N_LEVELS + 1))

        level_scores = []
        for level in levels:
            # Mean SPL across the nine quantiles, per series.
            spl_sum = None
            for u in QUANTILES:
                grouped = self._aggregate(prepped[u], level)
                spl_u = self._spl(grouped, level, u)
                spl_sum = spl_u if spl_sum is None else spl_sum + spl_u
            spl = spl_sum / len(QUANTILES)

            weight = getattr(self, f"lv{level}_weight")
            level_scores.append(float((weight * spl).sum()))

        wspl = float(np.mean(level_scores))
        if return_levels:
            return wspl, np.array(level_scores)
        return wspl
