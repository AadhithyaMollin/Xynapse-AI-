"""Deterministic bootstrap inference for assay-to-anchor orientation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import spearmanr

from .schema import LoopInputError


class DirectionInferenceError(LoopInputError):
    """Direction inputs or bootstrap settings violate the adapter contract."""


@dataclass(frozen=True)
class DirectionResult:
    rho: float | None
    ci_low: float | None
    ci_high: float | None
    state: str
    n_labels: int

    @property
    def confidence_interval(self) -> tuple[float, float] | None:
        if self.ci_low is None or self.ci_high is None:
            return None
        return self.ci_low, self.ci_high


def _spearman(y: np.ndarray, z: np.ndarray) -> float | None:
    if y.size < 2 or np.ptp(y) == 0 or np.ptp(z) == 0:
        return None
    value = float(spearmanr(y, z).statistic)
    return value if math.isfinite(value) else None


def infer_direction(
    y_lab: np.ndarray,
    z_lab: np.ndarray,
    *,
    B: int = 2000,
    seed: int = 0,
    min_labels_for_direction: int = 8,
) -> DirectionResult:
    """Estimate Spearman orientation and a paired percentile-bootstrap interval.

    ``y_lab`` contains assay measurements and ``z_lab`` the target's primary
    anchor (``ddg_pred`` for stability or clipped-logit ``p_impact`` for
    function). The interval is omitted when the statistic is undefined or no
    finite bootstrap correlations can be computed.
    """
    try:
        y = np.asarray(y_lab, dtype=np.float64).reshape(-1)
        z = np.asarray(z_lab, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DirectionInferenceError(f"assay and anchor inputs must be numeric: {exc}") from exc
    if y.size != z.size:
        raise DirectionInferenceError(f"assay and anchor lengths differ: {y.size} and {z.size}")
    if not np.isfinite(y).all():
        row = int(np.flatnonzero(~np.isfinite(y))[0])
        raise DirectionInferenceError(f"assay value at row {row} is not finite")
    if not np.isfinite(z).all():
        row = int(np.flatnonzero(~np.isfinite(z))[0])
        raise DirectionInferenceError(f"anchor value at row {row} is not finite")
    if type(B) is not int or B < 1:
        raise DirectionInferenceError(f"B must be a positive integer, got {B!r}")
    if type(min_labels_for_direction) is not int or min_labels_for_direction < 1:
        raise DirectionInferenceError(
            f"min_labels_for_direction must be a positive integer, got {min_labels_for_direction!r}"
        )
    if type(seed) is not int or seed < 0:
        raise DirectionInferenceError(f"seed must be a non-negative integer, got {seed!r}")

    rho = _spearman(y, z)
    bootstrap: list[float] = []
    if y.size >= 2 and rho is not None:
        rng = np.random.default_rng(seed)
        for _ in range(B):
            indices = rng.integers(0, y.size, size=y.size)
            value = _spearman(y[indices], z[indices])
            if value is not None:
                bootstrap.append(value)

    if bootstrap:
        ci_low, ci_high = (float(value) for value in np.quantile(bootstrap, (0.025, 0.975)))
    else:
        ci_low = ci_high = None

    if y.size < min_labels_for_direction:
        state = "insufficient_data"
    elif ci_low is None or ci_high is None or ci_low <= 0.0 <= ci_high:
        state = "ambiguous"
    elif ci_low > 0.0:
        state = "resolved_positive"
    else:
        state = "resolved_negative"
    return DirectionResult(rho, ci_low, ci_high, state, int(y.size))
