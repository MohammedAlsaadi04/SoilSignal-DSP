from collections.abc import Sequence
import numpy as np


def flatline_flags(values: Sequence[float], *, min_run: int = 12, tolerance: float = 0.05) -> np.ndarray:
    """Flag samples belonging to long runs of near-identical values.

    This indicates a suspicious plateau only; it does not prove sensor failure.
    """
    x = np.asarray(values, dtype=float)
    if min_run < 3 or tolerance < 0:
        raise ValueError("Invalid flatline configuration")
    flags = np.zeros(x.size, dtype=bool)
    if x.size == 0:
        return flags

    run_start = 0
    for idx in range(1, x.size + 1):
        same_run = (
            idx < x.size
            and np.isfinite(x[idx])
            and np.isfinite(x[idx - 1])
            and abs(x[idx] - x[idx - 1]) <= tolerance
        )
        if same_run:
            continue
        run_length = idx - run_start
        if run_length >= min_run:
            flags[run_start:idx] = True
        run_start = idx
    return flags
