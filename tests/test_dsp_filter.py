import re
import subprocess
import sys

import pandas as pd
import pytest

from soilsignal.runs import PROJECT_ROOT
from soilsignal.web.app import create_app
from soilsignal.web.chart import build_chart
from soilsignal.web.dsp_filter import filter_series, half_step_delay


def series(values, *, segments=None, minutes=None):
    count = len(values)
    return pd.DataFrame(
        {
            "timestamp_utc": pd.Timestamp("2026-10-01", tz="UTC")
            + pd.to_timedelta(
                minutes if minutes is not None else range(0, count * 10, 10), unit="min"
            ),
            "value": values,
            "segment_id": segments if segments is not None else ["a"] * count,
            "status": "GOOD",
            "observation_id": [str(i) for i in range(count)],
        }
    )


@pytest.mark.parametrize(
    "method, spike, step",
    [
        ("mean", [38, 38, 38], [38, 42, 46]),
        ("median", [34, 34, 34], [34, 46, 46]),
    ],
)
def test_known_spike_and_step_are_causal(method, spike, step):
    for tail, expected in (([46, 34, 34], spike), ([46] * 3, step)):
        frame = series([34] * 5 + tail)
        filtered = filter_series(frame, method)
        assert filtered.iloc[:2].isna().all()
        assert filtered.iloc[2:5].tolist() == [34] * 3
        assert filtered.iloc[5:].tolist() == expected
        changed_future = frame.copy()
        changed_future.loc[6:, "value"] = 99
        pd.testing.assert_series_equal(
            filter_series(changed_future, method).iloc[:6], filtered.iloc[:6]
        )


@pytest.mark.parametrize("method", ["mean", "median"])
def test_filter_restarts_at_segment_and_cadence_gaps(method):
    frame = series(
        [10] * 3 + [20] * 3 + [30] * 3,
        segments=["a"] * 3 + ["b"] * 6,
        minutes=[0, 10, 20, 30, 40, 50, 80, 90, 100],
    )
    filtered = filter_series(frame, method)
    assert filtered.dropna().to_dict() == {2: 10, 5: 20, 8: 30}
    assert len(build_chart(frame, filtered=filtered)["filter_paths"]) == 3


def test_step_without_crossing_is_unavailable():
    frame = series([34, 34, 46])
    filtered = filter_series(frame, "mean")
    assert half_step_delay(frame, filtered, 2, 40) is None


def test_zoom_uses_the_full_resolution_history():
    frame = series([34] * 5 + [46] * 3)
    filtered = filter_series(frame, "mean")
    crop = frame.iloc[5:]
    full = build_chart(frame, scale_frame=frame, filtered=filtered)
    zoom = build_chart(crop, scale_frame=frame, filtered=filtered)
    full_y = re.findall(r",([0-9.]+)", full["filter_paths"][0]["line"])
    zoom_y = re.findall(r",([0-9.]+)", zoom["filter_paths"][0]["line"])
    assert zoom_y == full_y[-3:]
    assert len(zoom_y) == 3
    assert zoom["grid_y"] == full["grid_y"]


def test_course_route_limits_overlay_and_preserves_export(tmp_path):
    script = PROJECT_ROOT / "scripts" / "dsp_course_demo.py"
    subprocess.run([sys.executable, script, "--run-dir", tmp_path], check=True)
    run = next(tmp_path.iterdir())
    client = create_app(tmp_path, educational=True).test_client()
    raw = client.get("/signal", query_string={"run": run.name})
    assert b"Filter comparison" in raw.data
    assert b"dsp-filter-line" not in raw.data
    assert (
        client.get("/", query_string={"run": run.name, "overlay": "mean"}).status_code
        == 200
    )
    assert (
        b"Filter comparison" not in client.get("/", query_string={"run": run.name}).data
    )
    teaching_demo = create_app(educational=True).test_client().get("/signal?overlay=median")
    assert teaching_demo.status_code == 200
    assert b"Filter comparison" not in teaching_demo.data
    assert (
        client.get(
            "/signal", query_string={"run": run.name, "overlay": "bogus"}
        ).status_code
        == 400
    )
    for method, amplitude in (("mean", "4"), ("median", "0")):
        params = {"run": run.name, "series": "03-sustained-step", "overlay": method}
        page = client.get("/signal", query_string=params)
        assert b"dsp-filter-line" in page.data and b"measurement-line" in page.data
        assert f"12 → {amplitude} points".encode() in page.data
        assert b"1 sample (10 min)" in page.data
        reply = client.get("/export/observations", query_string=params)
        assert reply.data == (run / "observations.csv").read_bytes()
