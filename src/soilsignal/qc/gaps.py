from collections.abc import Sequence
import numpy as np
import pandas as pd


def gap_flags(timestamps: Sequence, *, expected_seconds: float, gap_factor: float = 1.5) -> np.ndarray:
    """Flag the observation immediately after a time gap larger than expected."""
    if expected_seconds <= 0 or gap_factor <= 1:
        raise ValueError("expected_seconds must be positive and gap_factor > 1")
    times = pd.to_datetime(pd.Series(timestamps), utc=True, errors="raise")
    flags = np.zeros(len(times), dtype=bool)
    if len(times) < 2:
        return flags
    delta_seconds = times.diff().dt.total_seconds().to_numpy()
    flags[1:] = delta_seconds[1:] > expected_seconds * gap_factor
    return flags
