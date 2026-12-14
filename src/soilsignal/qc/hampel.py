from collections.abc import Sequence
import numpy as np


def hampel_flags(
    values: Sequence[float],
    *,
    window: int = 11,
    n_sigma: float = 3.0,
    minimum_deviation: float = 5.0,
    min_history: int = 5,
) -> np.ndarray:
    """Return causal spike flags using the preceding window only.

    This is a starter implementation. Thresholds are demonstration parameters,
    not validated sensor specifications. The current sample is excluded from
    its baseline to avoid allowing a spike to pull the rolling median toward it.
    """
    x = np.asarray(values, dtype=float)
    flags = np.zeros(x.size, dtype=bool)
    if window < 3 or n_sigma <= 0 or minimum_deviation < 0 or min_history < 2:
        raise ValueError("Invalid Hampel configuration")

    for idx in range(x.size):
        current = x[idx]
        if not np.isfinite(current):
            continue
        start = max(0, idx - window)
        history = x[start:idx]
        history = history[np.isfinite(history)]
        if history.size < min_history:
            continue
        median = float(np.median(history))
        mad = float(np.median(np.abs(history - median)))
        robust_sigma = 1.4826 * mad
        threshold = max(n_sigma * robust_sigma, minimum_deviation)
        flags[idx] = abs(current - median) > threshold
    return flags
