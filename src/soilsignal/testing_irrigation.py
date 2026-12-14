"""Field-based irrigation acceptance case; truth and telemetry stay outside the rule."""

from pandas import Timestamp

from soilsignal.irrigation_replay import DEMO_SENSOR, DEMO_THRESHOLD, replay_zone_decisions
from soilsignal.qc.engine import analyze, gap_threshold
from soilsignal.testing_lab import detector_input

SCENARIO = "irrigation"
LABEL = "Irrigation decision · Zone 1 replay only"
BACKGROUND = "SUT00001-controlled-1"
LOW_SEQUENCE = (20, 19, 18)
ONSET = 6


def irrigation_case(lab, consecutive, native_example):
    zone_1 = lab.windows.loc[lab.windows["background_id"].eq(BACKGROUND)].reset_index(drop=True)
    info = next(item for item in lab.source["segments"] if item["background_id"] == BACKGROUND)
    if zone_1["observation_id"].tolist() != info["observation_ids"] or native_example["sensor"] != DEMO_SENSOR:
        raise ValueError("The irrigation replay backgrounds are incomplete")
    stale_seconds = gap_threshold(lab.profile, DEMO_SENSOR)
    changed = list(range(ONSET, ONSET + len(LOW_SEQUENCE)))
    injected = zone_1.copy()
    injected.loc[changed, "value"] = LOW_SEQUENCE

    def evaluate(frame, required=consecutive):
        inputs = zip(frame["timestamp_utc"], frame["value"].where(frame["qc_eligible"]))
        return list(replay_zone_decisions(
            inputs, sensor=DEMO_SENSOR, profile=lab.profile, threshold=DEMO_THRESHOLD,
            consecutive=required,
        ))

    # Let the ingestion QC policy determine eligibility on the native and copied traces.
    injected.loc[changed, "raw_value"] = list(map(str, LOW_SEQUENCE))
    injected_trace, _ = analyze(detector_input(injected), lab.profile)
    native_trace, _ = analyze(detector_input(zone_1), lab.profile)
    invalid_copy = detector_input(zone_1.iloc[changed]).copy()
    invalid_copy["value"] = [19, -20, -20]
    invalid_copy["raw_value"] = ["19", "-20", "-20"]
    rejected_trace, _ = analyze(invalid_copy, lab.profile)
    invalid_requests = sum(item["expected_request"] for item in evaluate(rejected_trace, required=2))
    native = evaluate(native_trace)
    dry = evaluate(injected_trace)
    expected_time = zone_1.at[ONSET + consecutive - 1, "timestamp_utc"].isoformat()
    requests = [entry["sample_utc"] for entry in dry if entry["expected_request"]]
    native_requests = sum(entry["expected_request"] for entry in native)
    native_decisions = list(replay_zone_decisions(
        ((Timestamp(point["utc"]), float(point["raw_value"])) for point in native_example["samples"]),
        sensor=DEMO_SENSOR, profile=lab.profile, threshold=DEMO_THRESHOLD, consecutive=consecutive,
    ))
    field_requests = [item for item in native_decisions if item["expected_request"]]
    onset_time = zone_1.at[ONSET, "timestamp_utc"].isoformat()
    checks = [
        {"label": "Equality is dry", "expected": "The injected 20 is dry",
         "observed": f"{len(dry)} dry readings",
         "passed": any(item["sample_utc"] == onset_time and item["value"] == 20 for item in dry)},
        {"label": "Zone 1 request", "expected": f"One request on low reading {consecutive}",
         "observed": ", ".join(requests) if len(requests) != 1 else requests[0],
         "passed": requests == [expected_time]},
        {"label": "Invalid reading control (two consecutive required)", "expected": "0 simulated requests",
         "observed": invalid_requests, "passed": invalid_requests == 0},
    ]

    return {
        "scenario": SCENARIO, "label": LABEL, "background": info,
        "result": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "checks": checks, "threshold": DEMO_THRESHOLD, "consecutive": consecutive,
        "cadence_seconds": float(zone_1["timestamp_utc"].diff().dt.total_seconds().median()),
        "stale_seconds": stale_seconds, "native_dry": len(native), "native_requests": native_requests,
        "native_min": float(zone_1["value"].min()), "native_count": len(zone_1),
        "native_followup": float(zone_1.at[changed[-1] + 1, "value"]),
        "field_requests": field_requests, "field_dry": len(native_decisions),
        "field_window": {key: int(Timestamp(native_example[key]).timestamp()) for key in (
            "window_start_utc", "window_end_utc"
        )},
        "requests": requests,
        "invalid_requests": invalid_requests,
        "injections": [
            {"source_key": zone_1.at[index, "source_key"], "sample_utc": zone_1.at[index, "timestamp_utc"].isoformat(),
             "original": float(zone_1.at[index, "value"]), "injected": value}
            for index, value in zip(changed, LOW_SEQUENCE)
        ],
        "sample_id": zone_1.at[ONSET + consecutive - 1, "observation_id"],
        "traces": {"injected": injected_trace, "field": native_trace},
    }
