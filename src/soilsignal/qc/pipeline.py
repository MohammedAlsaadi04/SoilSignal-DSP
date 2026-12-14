import pandas as pd
from .hampel import hampel_flags
from .flatline import flatline_flags
from .gaps import gap_flags


def analyze_demo(frame: pd.DataFrame, *, profile: dict | None = None) -> pd.DataFrame:
    """Run the current demo-only checks using an explicit profile."""
    if profile is None:
        raise ValueError("A versioned channel profile is required")
    result = frame.copy()
    values = result["soil_moisture_pct"].to_numpy(dtype=float)
    result["flag_spike"] = hampel_flags(values, **profile["hampel"])
    result["flag_flatline"] = flatline_flags(values, **profile["flatline"])
    result["flag_gap"] = gap_flags(
        result["timestamp"],
        expected_seconds=profile["sampling"]["expected_interval_seconds"],
        gap_factor=profile["sampling"]["gap_factor"],
    )

    result["quality_status"] = "GOOD"
    result.loc[result["flag_gap"], "quality_status"] = "NEEDS_REVIEW"
    result.loc[result["flag_spike"] | result["flag_flatline"], "quality_status"] = "SUSPECT"
    result["reason"] = "No configured check raised a flag"
    result.loc[result["flag_spike"], "reason"] = "Abrupt deviation from preceding robust baseline"
    result.loc[result["flag_flatline"], "reason"] = "Long run of nearly unchanged moisture values"
    result.loc[result["flag_gap"], "reason"] = "Timestamp gap exceeds configured sample interval"
    result.loc[result["flag_spike"] & result["flag_flatline"], "reason"] = "Spike and flatline checks raised a flag"
    return result
