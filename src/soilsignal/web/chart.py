"""Build bounded, time-scaled chart geometry for the local web interface."""

from collections import defaultdict
from datetime import timedelta, timezone
from html import escape
from math import ceil, floor, log10

import numpy as np
import pandas as pd

from .evidence import category, normalize_codes, reasons_map

BAGHDAD = timezone(timedelta(hours=3))
BAGHDAD_LABEL = "Baghdad (UTC+3)"

WIDTH = 960
HEIGHT = 269
LEFT = 47
RIGHT = 25
TOP = 20
BOTTOM = 36
MAX_LINE_POINTS = 1000
MAX_MARKERS = 160
MAX_SAMPLE_DOTS = 160
STATUS_COLORS = {"SUSPECT": "suspect", "NEEDS_REVIEW": "review", "INVALID": "invalid"}
_TIME_DIVISORS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def _sample_frame(frame, limit, selected_id=None):
    if len(frame) <= limit:
        return frame

    selected = {0, len(frame) - 1}
    if selected_id:
        selected.update(frame.index[frame["observation_id"].eq(selected_id)])
    bucket_size = max(1, ceil(len(frame) / (limit // 4)))
    for start in range(0, len(frame), bucket_size):
        bucket = frame.iloc[start : start + bucket_size]["value"]
        selected.update(
            (start, start + len(bucket) - 1, bucket.idxmin(), bucket.idxmax())
        )
    return frame.iloc[sorted(selected)]


def _sample_indices(indices, limit, vals, obs_ids, selected_id=None):
    n = len(indices)
    if n <= limit:
        return indices
    chosen = {0, n - 1}
    if selected_id:
        matches = np.flatnonzero(obs_ids[indices] == selected_id)
        if len(matches):
            chosen.update(matches.tolist())
    bucket_size = max(1, ceil(n / (limit // 4)))
    sub_vals = vals[indices]
    for start in range(0, n, bucket_size):
        end = min(n, start + bucket_size)
        bucket = sub_vals[start:end]
        chosen.add(start)
        chosen.add(end - 1)
        chosen.add(start + int(np.argmin(bucket)))
        chosen.add(start + int(np.argmax(bucket)))
    return indices[sorted(chosen)]


def _nice_axis(values):
    lower = float(np.min(values))
    upper = float(np.max(values))
    spread = upper - lower or max(abs(lower) * 0.1, 1)
    rough_step = spread / 4
    power = 10 ** floor(log10(rough_step))
    step = next(
        multiple * power
        for multiple in (1, 2, 2.5, 5, 10)
        if multiple * power >= rough_step
    )
    lower = floor((lower - 0.04 * spread) / step) * step
    upper = ceil((upper + 0.04 * spread) / step) * step
    return lower, upper, np.arange(lower, upper + step / 2, step)


def _clock_label(value, span):
    if span < 2 * 24 * 3600:
        return value.strftime("%H:%M")
    return f"{value.strftime('%b')} {value.day}"


def build_chart(frame, *, scale_frame=None, filtered=None, selected_id=None,
                interval=None, valve_interval=None, time_bounds=None,
                gap_intervals=(), mark_excluded=False, calm_field=False,
                already_sorted=False, scale_values=None, precomputed_times=None,
                precomputed_gap_records=None, flags=None, reasons_by_observation=None,
                compact_only=False):
    """Return display-only geometry, retaining segment boundaries and extrema."""
    ts_col = frame["timestamp_utc"]
    val_raw = frame["value"].to_numpy(dtype=np.float64, na_value=np.nan)
    finite_mask = ts_col.notna().to_numpy() & np.isfinite(val_raw)
    if not finite_mask.any() and time_bounds is None:
        return None

    if finite_mask.all():
        chart_rows = frame if already_sorted else frame.sort_values("timestamp_utc", kind="stable")
        if filtered is not None:
            chart_rows = chart_rows.assign(_filtered=filtered.reindex(chart_rows.index))
        if not already_sorted:
            chart_rows = chart_rows.reset_index(drop=True)
        row_positions = None
    else:
        chart_rows = frame.loc[finite_mask]
        if not already_sorted:
            chart_rows = chart_rows.sort_values("timestamp_utc", kind="stable")
        if filtered is not None:
            chart_rows = chart_rows.assign(_filtered=filtered.reindex(chart_rows.index))
        row_positions = np.flatnonzero(finite_mask) if already_sorted else None
        if not already_sorted:
            chart_rows = chart_rows.reset_index(drop=True)

    n_rows = len(chart_rows)
    if n_rows:
        ts_series = chart_rows["timestamp_utc"]
        time_unit = ts_series.dt.unit
        time_seconds = ts_series.astype("int64").to_numpy(dtype=np.float64) / _TIME_DIVISORS[time_unit]
    else:
        time_seconds = np.empty(0, dtype=np.float64)

    start, end = time_bounds or (float(time_seconds[0]), float(time_seconds[-1]))
    span = end - start

    vals = chart_rows["value"].to_numpy(dtype=np.float64) if n_rows else np.array([0.0, 1.0])
    has_eligibility = "qc_eligible" in chart_rows
    sample_ineligible = chart_rows["qc_eligible"].astype(str).to_numpy() != "True" if has_eligibility else None
    excluded = np.zeros(n_rows, dtype=bool)
    if mark_excluded and n_rows:
        if sample_ineligible is None:
            raise ValueError("Missing field eligibility")
        excluded = sample_ineligible | chart_rows["status"].eq("INVALID").to_numpy()

    if scale_values is not None and len(scale_values):
        axis_vals = scale_values
    elif scale_frame is not None:
        sf_vals = scale_frame["value"].to_numpy(dtype=np.float64, na_value=np.nan)
        sf_mask = scale_frame["timestamp_utc"].notna().to_numpy() & np.isfinite(sf_vals)
        axis_vals = sf_vals[sf_mask] if sf_mask.any() else vals
    elif filtered is not None:
        filt_vals = chart_rows["_filtered"].dropna().to_numpy(dtype=np.float64)
        axis_vals = np.concatenate((vals, filt_vals)) if len(filt_vals) else vals
    elif calm_field and n_rows and (~excluded).any():
        axis_vals = vals[~excluded]
    else:
        axis_vals = vals

    low, high, ticks = _nice_axis(axis_vals)
    plot_bottom = HEIGHT - BOTTOM
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = plot_bottom - TOP

    def x_for(seconds):
        fraction = (seconds - start) / span if span > 0 else 0.5
        return round(LEFT + fraction * plot_width, 2)

    def y_for(value):
        return round(TOP + (high - value) * plot_height / (high - low), 2)

    x_count = 7 if span else 1
    x_positions = np.linspace(start, end, x_count)
    marker_groups = defaultdict(list)

    if n_rows:
        fractions = (time_seconds - start) / span if span > 0 else np.full(n_rows, 0.5)
        xs = np.round(LEFT + fractions * plot_width, 2)
        ys = np.round(TOP + (high - vals) * plot_height / (high - low), 2)
        if calm_field:
            ys[excluded] = np.clip(ys[excluded], TOP + 5, plot_bottom - 5)

        seg_raw = chart_rows["segment_id"].to_numpy()
        seg_is_na = pd.isna(seg_raw)
        seg_str = np.where(seg_is_na, "", seg_raw.astype(str))
        seg_break = np.zeros(n_rows, dtype=bool)
        seg_break[0] = True
        if n_rows > 1:
            seg_break[1:] = seg_is_na[1:] | seg_is_na[:-1] | (seg_str[1:] != seg_str[:-1])
        seg_num = np.cumsum(seg_break)

        elig_indices = np.flatnonzero(~excluded)
        if len(elig_indices):
            elig_seg_nums = seg_num[elig_indices]
            splits = np.flatnonzero(elig_seg_nums[1:] != elig_seg_nums[:-1]) + 1
            line_segments = np.split(elig_indices, splits)
        else:
            line_segments = []

        obs_ids = chart_rows["observation_id"].astype(str).to_numpy()
        statuses = chart_rows["status"].astype(str).to_numpy()
    else:
        xs = np.empty(0, dtype=np.float64)
        ys = np.empty(0, dtype=np.float64)
        obs_ids = np.empty(0, dtype=object)
        statuses = np.empty(0, dtype=object)
        elig_indices = np.empty(0, dtype=int)
        line_segments = []

    xs_list = xs.tolist()
    ys_list = ys.tolist()
    vals_list = vals.tolist()
    near_zoom = 0 < n_rows <= MAX_SAMPLE_DOTS
    sample_points = (
        [(xs_list[i], ys_list[i]) for i in elig_indices.tolist()]
        if near_zoom
        else []
    )

    event_spans = []
    if interval and line_segments:
        begin, finish = (timestamp.timestamp() for timestamp in interval)
        for seg_idx in line_segments:
            left_edge = max(begin, float(time_seconds[seg_idx[0]]))
            right_edge = min(finish, float(time_seconds[seg_idx[-1]]))
            if left_edge <= right_edge:
                event_spans.append((x_for(left_edge), x_for(right_edge)))

    valve_edges = []
    if valve_interval:
        for edge, stamp in zip(("opened", "closed"), valve_interval):
            seconds = stamp.timestamp()
            if start <= seconds <= end:
                valve_edges.append((edge, x_for(seconds), stamp))

    # Protect selection and global extrema even on a singleton island.
    protected = set()
    if len(elig_indices):
        protected.update((int(elig_indices[np.argmin(vals[elig_indices])]),
                          int(elig_indices[np.argmax(vals[elig_indices])])))
    if selected_id:
        protected.update(np.flatnonzero(obs_ids == selected_id).tolist())
    if len(line_segments) > MAX_LINE_POINTS // 4:
        ranked = sorted(line_segments, key=lambda seg: (
            any(seg[0] <= i <= seg[-1] for i in protected), len(seg)
        ), reverse=True)
        line_segments = sorted(ranked[:MAX_LINE_POINTS // 4], key=lambda seg: seg[0])

    paths = []
    filter_paths = []
    drawn = set()
    singleton_buckets = set()
    filtered_arr = (
        chart_rows["_filtered"].to_numpy(dtype=np.float64, na_value=np.nan)
        if filtered is not None and n_rows
        else None
    )

    for seg_idx in line_segments:
        seg_len = len(seg_idx)
        if calm_field and n_rows > MAX_LINE_POINTS and seg_len == 1:
            bucket = int(xs_list[seg_idx[0]]) // 18
            if bucket in singleton_buckets and seg_idx[0] not in protected:
                continue
            singleton_buckets.add(bucket)
        point_budget = max(4, int(MAX_LINE_POINTS * seg_len / n_rows))
        sampled_idx = _sample_indices(seg_idx, point_budget, vals, obs_ids, selected_id)
        if calm_field:
            drawn.update(obs_ids[sampled_idx].tolist())
        coords = [(xs_list[i], ys_list[i]) for i in sampled_idx]
        if coords:
            line = " ".join(
                f"{'M' if idx == 0 else 'L'}{x},{y}"
                for idx, (x, y) in enumerate(coords)
            )
            first_x = coords[0][0]
            last_x = coords[-1][0]
            area = f"{line} L{last_x},{plot_bottom} L{first_x},{plot_bottom} Z"
            paths.append(
                {
                    "line": line,
                    "area": area,
                    "single": coords[0] if len(coords) == 1 else None,
                }
            )
        if filtered_arr is not None:
            seg_filt = filtered_arr[seg_idx]
            valid_f = np.flatnonzero(~np.isnan(seg_filt))
            if len(valid_f):
                f_splits = np.flatnonzero(np.diff(valid_f) > 1) + 1
                for part in np.split(valid_f, f_splits):
                    p_idx = seg_idx[part]
                    p_vals = filtered_arr[p_idx]
                    p_sampled = _sample_indices(np.arange(len(p_idx)), point_budget, p_vals, obs_ids[p_idx], None)
                    p_xs = [xs_list[p_idx[k]] for k in p_sampled]
                    p_ys = [y_for(float(p_vals[k])) for k in p_sampled]
                    pts = list(zip(p_xs, p_ys))
                    filter_paths.append({
                        "line": " ".join(
                            f"{'L' if idx else 'M'}{x},{y}"
                            for idx, (x, y) in enumerate(pts)
                        ),
                        "single": pts[0] if len(pts) == 1 else None,
                    })
        if not calm_field:
            drawn.update(range(len(drawn), len(drawn) + len(sampled_idx)))

    lookup = reasons_by_observation if reasons_by_observation is not None else (
        reasons_map(flags) if flags is not None else None
    )
    if lookup is not None:
        codes = [lookup.get(oid, ()) for oid in obs_ids]
    elif "reason_codes" in chart_rows:
        codes = [normalize_codes(raw) for raw in chart_rows["reason_codes"]]
    else:
        codes = [()] * n_rows

    def add_marker(i, css):
        marker_groups[css].append(
            {"x": xs_list[i], "y": ys_list[i], "id": obs_ids[i], "status": statuses[i],
             "point_index": i, "codes": codes[i]}
        )

    if calm_field:
        kinds = (chart_rows["_evidence"].tolist() if "_evidence" in chart_rows else [
            category(status, not blocked, reasons)
            for status, blocked, reasons in zip(statuses, excluded, codes)
        ])
        # A contextual sample carries no detector warning.
        detectors = [i for i, kind in enumerate(kinds) if kind == "detector"]
        if len(detectors) > 24:
            priority = [i for i in detectors if i in protected]
            others = [i for i in detectors if i not in protected]
            detectors = sorted(priority + [others[i] for i in np.linspace(
                0, len(others) - 1, 24 - len(priority), dtype=int)])
        for i in detectors:
            add_marker(i, "suspect")
        if near_zoom:
            for i, kind in enumerate(kinds):
                if kind == "context":
                    add_marker(i, "context")
    else:
        for status, css in STATUS_COLORS.items():
            subset_idx = np.flatnonzero((~excluded) & (statuses == status))
            limit = MAX_MARKERS // len(STATUS_COLORS)
            if len(subset_idx) > limit:
                subset_idx = subset_idx[np.linspace(0, len(subset_idx) - 1, limit, dtype=int)]
            for i in subset_idx.tolist():
                add_marker(i, css)

    outlier_idx = np.flatnonzero(excluded)
    if calm_field and not near_zoom and len(outlier_idx) > 16:
        buckets = (xs[outlier_idx] // 20).astype(int)
        seen_buckets = set()
        keep = []
        extremes = {outlier_idx[np.argmin(vals[outlier_idx])], outlier_idx[np.argmax(vals[outlier_idx])]}
        for pos, b in zip(outlier_idx.tolist(), buckets.tolist()):
            if b not in seen_buckets or pos in extremes or obs_ids[pos] == selected_id:
                seen_buckets.add(b)
                keep.append(pos)
        outlier_idx = np.array(keep, dtype=int)
    elif len(outlier_idx) > MAX_MARKERS:
        outlier_idx = _sample_indices(outlier_idx, MAX_MARKERS, vals, obs_ids, selected_id)

    def quality_key(status, ineligible):
        if status == "INVALID":
            return "invalid"
        return "excluded" if ineligible else STATUS_COLORS.get(status, "")

    def eligibility_key(status, ineligible):
        if status == "INVALID":
            return "invalid"
        return "excluded" if ineligible else "eligible"

    for i in outlier_idx.tolist():
        st = statuses[i]
        add_marker(i, quality_key(st, True))

    selection = None
    if selected_id and n_rows:
        sel_matches = np.flatnonzero(obs_ids == selected_id)
        if len(sel_matches):
            si = int(sel_matches[0])
            selection = {"id": obs_ids[si], "x": xs_list[si], "y": ys_list[si], "value": chart_rows["value"].iloc[si]}

    if calm_field:
        drawn.update(point["id"] for group in marker_groups.values() for point in group)
        if selection:
            drawn.add(selection["id"])

    reason_sets: list[list[str]] = [[]]
    if n_rows:
        if precomputed_times is not None:
            pre_short, pre_full = precomputed_times
            if row_positions is None:
                short_times = pre_short
                full_times = pre_full
            else:
                short_times = [pre_short[i] for i in row_positions]
                full_times = [pre_full[i] for i in row_positions]
        else:
            short_times = chart_rows["timestamp_utc"].dt.tz_convert(BAGHDAD).dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
            full_times = [f"{s} {BAGHDAD_LABEL}" for s in short_times]
        val_strs = [f"{v:,.2f}" for v in vals_list]
        if sample_ineligible is None:
            elig_keys = ["invalid" if st == "INVALID" else "unknown" for st in statuses]
        else:
            elig_keys = [
                eligibility_key(st, inelig)
                for st, inelig in zip(statuses.tolist(), sample_ineligible.tolist())
            ]
        tuple_to_idx = {(): 0}
        reason_indices = []
        for entry in codes:
            if entry not in tuple_to_idx:
                tuple_to_idx[entry] = len(reason_sets)
                reason_sets.append(list(entry))
            reason_indices.append(tuple_to_idx[entry])

        tooltip_points = [] if compact_only else [
            [x, y, v, t, e_key, list(reason_sets[r_idx])]
            for x, y, v, t, e_key, r_idx in zip(
                xs_list, ys_list, val_strs, full_times, elig_keys, reason_indices
            )
        ]
        tooltip_points_compact = [
            [x, y, v, t]
            if (e_key == "eligible" and r_idx == 0)
            else ([x, y, v, t, e_key] if r_idx == 0 else [x, y, v, t, e_key, r_idx])
            for x, y, v, t, e_key, r_idx in zip(
                xs_list, ys_list, val_strs, short_times, elig_keys, reason_indices
            )
        ]
    else:
        tooltip_points = []
        tooltip_points_compact = []

    records = precomputed_gap_records
    if records is None:
        def local_time(time):
            return time.tz_convert(BAGHDAD).strftime("%Y-%m-%d %H:%M:%S") + " " + BAGHDAD_LABEL

        records = [(b.timestamp(), e.timestamp(), local_time(b), local_time(e)) for b, e in gap_intervals]
    visible_gaps = [(b, e, bl, el) for b, e, bl, el in records if b < end and e > start]
    hover_gaps = [] if compact_only else [
        [x_for(max(start, b)), x_for(min(end, e)), bl, el] for b, e, bl, el in visible_gaps
    ]

    return {
        "width": WIDTH,
        "gap_times": [[b, e] for b, e, _, _ in visible_gaps],
        "point_ids": obs_ids.tolist(),
        "start_seconds": start,
        "end_seconds": end,
        "height": HEIGHT,
        "left": LEFT,
        "right": WIDTH - RIGHT,
        "top": TOP,
        "bottom": plot_bottom,
        "grid_y": [{"y": y_for(value), "label": f"{value:g}"} for value in ticks],
        "grid_x": [
            {
                "x": x_for(pos),
                "label": _clock_label(pd.Timestamp(pos, unit="s", tz="UTC").tz_convert(BAGHDAD), span),
            }
            for pos in x_positions
        ],
        "paths": paths,
        "sample_points": sample_points,
        "near_zoom": near_zoom,
        "reason_sets": reason_sets,
        "reason_kinds": [category("GOOD", True, codes) for codes in reason_sets],
        "event_spans": event_spans,
        "valve_edges": valve_edges,
        "selection": selection,
        "filter_paths": filter_paths,
        "marker_groups": marker_groups,
        "tooltip_points": tooltip_points,
        "tooltip_points_compact": tooltip_points_compact,
        "hover_gaps": hover_gaps,
        "display_count": len(drawn),
        "plottable_count": n_rows,
    }


def build_signal_svg(frame, *, width=920, height=270):
    """Retain the original scaffold chart helper for existing callers."""
    if frame.empty:
        return (
            '<svg viewBox="0 0 920 270" role="img" aria-label="No observations"></svg>'
        )
    original = frame.rename(
        columns={"soil_moisture_pct": "value", "timestamp": "timestamp_utc"}
    ).copy()
    if "timestamp_utc" not in original:
        original["timestamp_utc"] = pd.date_range(
            "1970-01-01", periods=len(original), freq="min", tz="UTC"
        )
    original["status"] = original.get("quality_status", "GOOD")
    original["segment_id"] = "demo"
    original["observation_id"] = original.index.astype(str)
    geometry = build_chart(original)
    if geometry is None:
        return (
            '<svg viewBox="0 0 920 270" role="img" aria-label="No finite values"></svg>'
        )
    paths = "".join(
        f'<path d="{escape(path["line"])}" fill="none" stroke="#146a58"/>'
        for path in geometry["paths"]
    )
    return (
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" width="{int(width)}" height="{int(height)}"'
        f' role="img" aria-label="Soil moisture time series">{paths}</svg>'
    )
