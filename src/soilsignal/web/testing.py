"""Draw one course lab timeline using the existing chart geometry."""

import pandas as pd

from .chart import build_chart


def timeline(result):
    traces = list(result["traces"].values())
    chart = build_chart(
        traces[0],
        filtered=traces[1]["value"] if len(traces) == 2 else None,
        selected_id=result["sample_id"],
        mark_excluded=result["scenario"] == "irrigation",
    )
    firsts = []
    if result["scenario"] == "jump":
        for name, metrics in result["metrics"].items():
            if metrics["first_at_jump"]:
                firsts.append(
                    (metrics["first_at_jump"]["issue_utc"], f"{name} first flag")
                )
            if metrics["step_at_jump"]:
                firsts.append(
                    (metrics["step_at_jump"]["issue_utc"], f"{name} confirmation")
                )
    elif result["scenario"] == "irrigation":
        firsts.extend((stamp, "Expected request · Zone 1") for stamp in result["requests"])
    elif result["scenario"] == "field":
        first = next(
            (
                flag
                for flag in result["alerts"]["field"]
                if flag["reason"] != "INSUFFICIENT_SIGNAL_COVERAGE"
            ),
            None,
        )
        if first:
            firsts.append((first["issue_utc"], first["reason"]))
    else:
        firsts.extend(
            (item["issue_utc"], item["reason"])
            for item in result["alerts"]["availability"]
        )

    span = chart["end_seconds"] - chart["start_seconds"]
    markers = {}
    if span:
        for timestamp, label in firsts:
            offset = (
                pd.Timestamp(timestamp).timestamp() - chart["start_seconds"]
            ) / span
            if 0 <= offset <= 1:
                x = round(chart["left"] + offset * (chart["right"] - chart["left"]), 2)
                markers.setdefault(x, []).append(label)
    return chart | {"alert_markers": markers}
