"""Generate deterministic synthetic demo data. Not a substitute for field data."""
from pathlib import Path
import csv, json, math, random
from datetime import datetime, timedelta, timezone

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261203)
start = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
rows, truth = [], []
base_values = []
for i in range(7 * 24 * 6):  # one observation every ten minutes for seven days
    daily = 1.2 * math.sin((i % 144) / 144 * 2 * math.pi)
    slow = -0.0025 * i
    value = 31.5 + daily + slow + rng.gauss(0, 0.18)
    # Simulated true irrigation events: these are natural step changes, not injected faults.
    if i >= 288:
        value += 1.0
    if i >= 720:
        value += 0.8
    base_values.append(value)

# Injected faults, with labels held separately.
values = list(base_values)
# Isolated spike
values[250] = 91.0
truth.append({"timestamp": (start + timedelta(minutes=10*250)).isoformat(), "sector_id": "DEMO-01", "channel": "soil_moisture", "fault_type": "spike", "injection_id": "SPIKE-001", "is_injected": True})
# Flatline segment
flat_value = values[430]
for i in range(430, 452):
    values[i] = flat_value
    truth.append({"timestamp": (start + timedelta(minutes=10*i)).isoformat(), "sector_id": "DEMO-01", "channel": "soil_moisture", "fault_type": "flatline", "injection_id": "FLAT-001", "is_injected": True})
# Gradual drift segment
for i in range(700, 760):
    values[i] += (i - 699) * 0.07
    truth.append({"timestamp": (start + timedelta(minutes=10*i)).isoformat(), "sector_id": "DEMO-01", "channel": "soil_moisture", "fault_type": "drift", "injection_id": "DRIFT-001", "is_injected": True})

# Remove a small set of timestamps to create missing intervals.
missing = {890, 891, 892}
for i in sorted(missing):
    truth.append({"timestamp": (start + timedelta(minutes=10*i)).isoformat(), "sector_id": "DEMO-01", "channel": "soil_moisture", "fault_type": "missing_interval", "injection_id": "GAP-001", "is_injected": True})
for i, value in enumerate(values):
    if i in missing:
        continue
    ts = start + timedelta(minutes=10*i)
    ec = 780 + 18 * math.sin(i / 70) + rng.gauss(0, 5)
    ph = 6.7 + 0.08 * math.sin(i / 120) + rng.gauss(0, 0.015)
    irrigation = "ON" if i in range(287, 294) or i in range(719, 726) else "OFF"
    rows.append({
        "timestamp": ts.isoformat(),
        "sector_id": "DEMO-01",
        "soil_moisture_pct": f"{value:.3f}",
        "soil_ec_us_cm": f"{ec:.2f}",
        "soil_ph": f"{ph:.3f}",
        "irrigation_state": irrigation,
    })

with (FIXTURES / "demo_soil_telemetry.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
with (FIXTURES / "demo_ground_truth.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(truth[0]))
    writer.writeheader(); writer.writerows(truth)
context_events = [
    {"start_timestamp": (start + timedelta(minutes=10*287)).isoformat(), "end_timestamp": (start + timedelta(minutes=10*294)).isoformat(), "sector_id": "DEMO-01", "event_type": "irrigation", "notes": "Synthetic natural moisture step; not an injected fault."},
    {"start_timestamp": (start + timedelta(minutes=10*719)).isoformat(), "end_timestamp": (start + timedelta(minutes=10*726)).isoformat(), "sector_id": "DEMO-01", "event_type": "irrigation", "notes": "Synthetic natural moisture step; not an injected fault."},
]
with (FIXTURES / "demo_context_events.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(context_events[0]))
    writer.writeheader(); writer.writerows(context_events)

metadata = {
    "dataset_name": "SoilSignal deterministic synthetic soil telemetry demo",
    "is_synthetic": True,
    "seed": 20261203,
    "interval_minutes_nominal": 10,
    "expected_observations_without_gaps": 1008,
    "actual_observations": len(rows),
    "missing_sample_indices": sorted(missing),
    "injected_fault_types": ["spike", "flatline", "drift", "missing_interval"],
    "natural_context_events": ["two simulated irrigation-related moisture steps"],
    "warning": "Training/demo fixture only. Not a real sensor dataset and not evidence of field performance.",
}
(FIXTURES / "demo_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Wrote {len(rows)} demo observations and {len(truth)} separate truth labels.")
