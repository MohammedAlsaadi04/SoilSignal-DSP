"""SoilSignal's local, read-only browser interface."""

import gzip
import json
import threading
import time
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import numpy as np
from flask import (
    Flask,
    abort,
    make_response,
    render_template,
    request,
    send_file,
    url_for,
)
from pandas import Timedelta, Timestamp, isna

from soilsignal.irrigation_replay import CONSECUTIVE_OPTIONS, DEFAULT_CONSECUTIVE
from soilsignal.testing_closeout import PRIMARY
from soilsignal.testing_closeout import evaluate as evaluate_closeout
from soilsignal.testing_irrigation import LABEL, SCENARIO, irrigation_case
from soilsignal.testing_lab import SCENARIOS, Lab, run_case

from .chart import BAGHDAD, BAGHDAD_LABEL, build_chart
from .dsp_filter import FILTERS, demo_outcomes, filter_series, is_course_demo
from .events import (
    context_window,
    event_interval,
    evidence_fields,
    recent_events,
    recurrence,
)
from .evidence import FILTERS as EVIDENCE_FILTERS
from .evidence import LABELS, normalize_codes
from .field import (
    FIELD_RANGES,
    PREPARE_COMMAND,
    field_evidence,
    irrigation_reference,
    valve_example,
    verified_field_runs,
)
from .field_review import (
    VALVE_COVERAGE_END,
    review_cases,
    window_bounds,
    window_evidence,
)
from .language import configure_language
from .language import language as current_language
from .runs import export_path, list_runs, load_run_cached_info, series_bundle
from .testing import timeline

ROOT = Path(__file__).resolve().parents[3]
RANGES = {"24h": ("24h", 1), "3d": ("3 days", 3), "all": ("All", None)}
STATUSES = ("GOOD", "SUSPECT", "NEEDS_REVIEW", "INVALID")
NAVIGATION_ARGS = ("run", "series", "range", "scale", "overlay", "begin", "end",
                   "observation", "event", "full", "status", "evidence")
EXPORT_NAMES = {
    "observations": "observations.csv",
    "flags": "flags.csv",
    "metadata": "run.json",
    "report": "report.json",
}
RESPONSE_CACHE_MAX = 48


class _BoundedResponseCache:
    """Thread-safe bounded LRU byte cache with short critical sections."""

    def __init__(self, maxsize: int = RESPONSE_CACHE_MAX) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self._maxsize = maxsize
        self._entries: OrderedDict[tuple, tuple[bytes, bytes | None]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> tuple[bytes, bytes | None] | None:
        with self._lock:
            payload = self._entries.get(key)
            if payload is not None:
                self._entries.move_to_end(key)
            return payload

    def put(self, key: tuple, payload: tuple[bytes, bytes | None]) -> None:
        with self._lock:
            self._entries[key] = payload
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _accepts_gzip() -> bool:
    return (
        request.accept_encodings.best_match(["gzip", "identity"], default="identity")
        == "gzip"
    )


def _compact_json(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return (text.replace("<", r"\u003c").replace(">", r"\u003e")
            .replace("&", r"\u0026").replace("'", r"\u0027"))


def _status_text(status):
    return {
        "GOOD": "Good",
        "SUSPECT": "Suspect",
        "NEEDS_REVIEW": "Needs review",
        "INVALID": "Invalid",
    }.get(status, str(status or "Unclassified"))


def _reason_text(reason):
    if reason == "SPIKE_HAMPEL":
        return "Hampel deviation"
    proxy = str(reason or "").replace("_", " ").strip()
    return proxy[:1].upper() + proxy[1:].lower()


def _time_label(timestamp, fmt="%d %b %Y, %H:%M:%S"):
    return "Unresolved" if isna(timestamp) else timestamp.tz_convert(BAGHDAD).strftime(fmt)


def _lab_value(value):
    if value is None:
        return "No alert"
    if isinstance(value, str) and len(value) > 19 and value[10] == "T":
        return _time_label(Timestamp(value), "%d %b %Y, %H:%M:%S")
    return value


GUIDANCE = {
    "SPIKE_HAMPEL": (
        "Hampel compares this reading with preceding readings. A deviation does not identify the cause or establish a return to baseline.",
        "Check the neighboring samples and sensor log before interpreting the change.",
    ),
    "STEP_RATE": (
        "The change exceeded the configured magnitude and rate limits, then persisted for the required samples. A rising or falling step can reflect a real change.",
        "Compare with neighboring probes and recorded weather or irrigation at this site before assigning a cause.",
    ),
    "FLATLINE": (
        "Readings stayed within a narrow range for the configured period; this can reflect stable soil or a stuck probe.",
        "Compare another probe and check the logger or calibration before rejecting the readings.",
    ),
    "GAP": (
        "Elapsed time between observations exceeded this series' gap threshold. A logger interruption or irregular sampling can produce this interval.",
        "Check the logger and communications around this interval. Do not assume the missing values.",
    ),
    "DUPLICATE_TIMESTAMP": (
        "Multiple records share a timestamp in this series.",
        "Check the source rows and time settings before deciding which observation to use.",
    ),
    "RANGE_HARD": (
        "The value is outside the configured valid range for the selected measurement.",
        "Verify the unit, scale, calibration and raw source before using the value.",
    ),
    "RANGE_DOCUMENTED": (
        "The value is outside the documented review range; this is not in itself an invalid reading.",
        "Check the channel units and compare the reading with the available field context.",
    ),
    "INSUFFICIENT_SIGNAL_COVERAGE": (
        "A check did not have enough eligible observations in this interval.",
        "Check sample cadence and available history. An untested reading is not necessarily good or bad.",
    ),
}


def _check_guidance(reason):
    return GUIDANCE.get(reason)


def _format_reasons(value):
    return ", ".join(normalize_codes(value)) or "—"


def _chosen_series(series_list, frame, requested, selected_observation):
    selection = requested if requested in series_list else (series_list[0] if series_list else "")
    if selected_observation:
        matched = frame.loc[
            frame["observation_id"].eq(selected_observation), "series_id"
        ]
        if not matched.empty:
            selection = str(matched.iloc[0])
    return series_list, selection


def _range(frame, days):
    last = frame["timestamp_utc"].max()
    if days is None or isna(last):
        return frame
    return frame.loc[frame["timestamp_utc"].ge(last - Timedelta(days=days))]


def create_app(run_dir: Path | None = None, *, educational: bool = False) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    root = Path(run_dir) if run_dir is not None else ROOT / "data" / "runs"
    configure_language(app)
    app.jinja_env.globals["display_zone"] = BAGHDAD_LABEL
    app.jinja_env.globals.update(evidence_labels=LABELS, evidence_filters=EVIDENCE_FILTERS)
    app.jinja_env.filters.update(
        status_text=_status_text,
        check_guidance=_check_guidance,
        reason_text=_reason_text,
        time_label=_time_label,
        lab_value=_lab_value,
        format_reasons=_format_reasons,
        evidence_fields=evidence_fields,
        compact_json=_compact_json,
    )
    response_cache = _BoundedResponseCache(RESPONSE_CACHE_MAX)
    app.extensions["response_cache"] = response_cache

    def get_run(page):
        runs = list_runs(root) if educational else verified_field_runs(root)
        requested = request.args.get("run")
        if requested:
            active = next((run for run in runs if run.run_id == requested), None)
            if active is None:
                abort(404)
        else:
            active = next(
                (
                    run
                    for run in runs
                    if page == "evaluation" and run.source_kind == "synthetic_benchmark"
                ),
                next(iter(runs), None),
            )
        return runs, active

    def load(page):
        runs, run = get_run(page)
        if run is None:
            return runs, None, None, None, None, None, None
        try:
            cache_key, frame, flags, report, series_list, _sf, _sfl = load_run_cached_info(run)
        except (ValueError, KeyError, OSError):
            app.logger.exception("Could not read run %s", run.run_id)
            abort(422, description="The run is incomplete or could not be opened.")
        return runs, run, cache_key, frame, flags, report, series_list

    def empty_field(page):
        return render_template(
            "field_empty.html", page=page, prepare_command=PREPARE_COMMAND,
            workspace_url=url_for,
        )

    def signal_context(frame, flags, series_list, run, page, run_key):
        t_data_start = time.perf_counter()
        observation_id = request.args.get("observation", "")
        series, selected_series = _chosen_series(
            series_list, frame, request.args.get("series"), observation_id
        )
        selected = frame.loc[frame["observation_id"].eq(observation_id)] if observation_id else frame.iloc[:0]
        if observation_id and selected.empty:
            abort(404, description="This observation is unavailable in the selected run.")
        observation = selected.iloc[0].to_dict() if observation_id else None

        is_field = not educational
        try:
            bundle = series_bundle(run, selected_series, is_field=is_field, expected_key=run_key)
        except (ValueError, KeyError, OSError):
            app.logger.exception("Could not load series %s", selected_series)
            abort(422, description="The selected run is incomplete or has changed.")
        series_frame = bundle["series_frame"]
        valid_sorted = bundle["valid_sorted"]
        valid_seconds = bundle["valid_seconds"]
        events, by_observation = bundle["events"], bundle["by_observation"]

        matching = by_observation.get(observation_id, [])
        requested_event = request.args.get("event")
        active = next(
            (event for event in matching if event["event_id"] == requested_event),
            matching[0] if matching and not requested_event else None,
        )
        if requested_event and active is None:
            abort(404, description="This event does not identify the selected observation.")

        ranges = FIELD_RANGES if not educational else RANGES
        field = field_evidence() if not educational else None
        zones = field["zones"] if field else {}
        example = valve_example(selected_series) if field else None
        course_demo = page == "signal" and is_course_demo(run)
        overlay = request.args.get("overlay") if is_course_demo(run) else None
        if overlay is not None and overlay not in FILTERS:
            abort(400, description="Choose a supported filter overlay.")
        filtered = filter_series(series_frame, overlay) if course_demo and overlay else None
        range_key = request.args.get("range", "all")
        if range_key not in ranges:
            abort(400, description="Choose a supported time range.")
        scale = request.args.get("scale", "auto")
        if scale not in ("auto", "fixed"):
            abort(400, description="Choose a supported Y-axis scale.")
        bounds = (request.args.get("begin"), request.args.get("end"))
        full = request.args.get("full") == "1"
        zoom = None
        if any(value is not None for value in bounds):
            try:
                if not all(value is not None and len(value) <= 12 for value in bounds):
                    raise ValueError
                begin, end = map(int, bounds)
                if not (-2208988800 <= begin < end <= 7258118400):
                    raise ValueError
            except (ValueError, TypeError):
                abort(400, description="Choose a valid zoom window.")
            zoom = (begin, end)
        elif observation and not full:
            range_key = "all"
            zoom = context_window(series_frame, observation, active)
        elif example and "range" not in request.args and not full:
            zoom = example["window"]

        days = ranges[range_key][1]
        if days is not None and len(valid_seconds):
            cutoff_ts = valid_sorted["timestamp_utc"].iat[-1] - Timedelta(days=days)
            broad_lo = int(np.searchsorted(valid_seconds, cutoff_ts.timestamp(), side="left"))
            while broad_lo > 0 and valid_sorted["timestamp_utc"].iat[broad_lo - 1] >= cutoff_ts:
                broad_lo -= 1
            while broad_lo < len(valid_seconds) and valid_sorted["timestamp_utc"].iat[broad_lo] < cutoff_ts:
                broad_lo += 1
        else:
            broad_lo = 0
        broad_hi = len(valid_seconds)

        if zoom:
            begin, end = zoom
            lo = max(broad_lo, int(np.searchsorted(valid_seconds, float(begin), side="left")))
            hi = min(broad_hi, int(np.searchsorted(valid_seconds, float(end), side="right")))
        else:
            lo, hi = broad_lo, broad_hi

        if bundle["has_nat"] and days is None and not zoom:
            visible = series_frame
            slice_bounds = None
        else:
            visible = valid_sorted.iloc[lo:hi]
            slice_bounds = (lo, hi)

        if slice_bounds is not None:
            start = visible["timestamp_utc"].iat[0] if len(visible) else Timestamp("NaT")
            end = visible["timestamp_utc"].iat[-1] if len(visible) else Timestamp("NaT")
        else:
            start, end = visible["timestamp_utc"].min(), visible["timestamp_utc"].max()

        def workspace_url(endpoint, **params):
            query = {"run": run.run_id, "series": selected_series, "range": range_key}
            if request.args.get("status") in STATUSES:
                query["status"] = request.args["status"]
            if is_field and request.args.get("evidence") in EVIDENCE_FILTERS:
                query["evidence"] = request.args["evidence"]
            if scale == "fixed":
                query["scale"] = scale
            if overlay:
                query["overlay"] = overlay
            if observation:
                query.update(observation=observation_id, event=active["event_id"] if active else None)
            if full:
                query["full"] = "1"
            if zoom and "range" not in params:
                query.update(begin=zoom[0], end=zoom[1])
            query.update(params)
            return url_for(endpoint, **query)

        def page_url(**params):
            return workspace_url(page, **params)

        def inspect_url(identifier, event_id=None):
            return workspace_url(
                "signal", observation=identifier, event=event_id, range="all",
                begin=None, end=None, full=None, _anchor="observation-details",
            )

        view_start, view_end = (
            tuple(Timestamp(value, unit="s", tz="UTC") for value in zoom) if field and zoom else (start, end)
        )
        diagnostic_bounds = (view_start, view_end)
        if not zoom and days is not None and not isna(end):
            diagnostic_bounds = (end - Timedelta(days=days), end)
        summary, gaps = window_evidence(
            run, selected_series, series_frame, visible,
            bounds=diagnostic_bounds, bundle=bundle, slice_bounds=slice_bounds,
        ) if field else (None, bundle["gaps"])
        cases = []
        if field:
            for label, sensor, bounds_pair, identifier in review_cases(selected_series):
                left, right = window_bounds(bounds_pair)
                cases.append((label, page_url(
                    series=sensor, range="all", begin=left, end=right, observation=identifier,
                    event=None, full=None, _anchor="signal-chart-panel",
                )))
        show_valve = bool(example and zoom and example["window"][0] <= zoom[0] < zoom[1] <= example["window"][1])
        historical = irrigation_reference() if field else {}
        reference = (
            historical.get("zones") if historical
            and historical["observations_sha256"] == run.metadata["outputs"]["observations.csv"] else None
        )
        interval = event_interval(active)
        t_chart_start = time.perf_counter()
        chart = build_chart(
            visible,
            scale_frame=None if slice_bounds is not None else (series_frame if scale == "fixed" else None),
            scale_values=bundle["fixed_scale_values"] if (scale == "fixed" and slice_bounds is not None) else None,
            filtered=filtered,
            selected_id=observation_id,
            interval=interval,
            valve_interval=example["interval"] if show_valve else None,
            time_bounds=zoom if field else None,
            gap_intervals=gaps,
            mark_excluded=bool(field),
            calm_field=bool(field),
            already_sorted=(slice_bounds is not None),
            precomputed_times=(bundle["short_strs"][lo:hi], bundle["full_strs"][lo:hi]) if slice_bounds is not None else None,
            precomputed_gap_records=bundle["gap_records"] if field else None,
            reasons_by_observation=bundle["reasons_by_observation"],
            compact_only=True,
        )
        t_chart_end = time.perf_counter()

        zoom_in = zoom_out = None
        if chart and broad_hi > broad_lo:
            lower = int(valid_seconds[broad_lo])
            upper = int(valid_seconds[broad_hi - 1])
            left, right = zoom or (lower, upper)
            left, right = max(left, lower), min(right, upper)
            span = right - left
            if chart["plottable_count"] > 2 and span > 4:
                center = (left + right) // 2
                new_left = center - span // 4
                new_right = center + span // 4
                if slice_bounds is not None:
                    sub_lo = max(lo, int(np.searchsorted(valid_seconds, float(new_left), side="left")))
                    sub_hi = min(hi, int(np.searchsorted(valid_seconds, float(new_right), side="right")))
                    sub_count = max(0, sub_hi - sub_lo)
                else:
                    subset = visible["timestamp_utc"].between(
                        Timestamp(new_left, unit="s", tz="UTC"),
                        Timestamp(new_right, unit="s", tz="UTC"),
                    )
                    sub_count = int(subset.sum())
                if sub_count >= 2:
                    zoom_in = page_url(begin=new_left, end=new_right, full=None)
            if zoom:
                width = max(span, 1)
                zoom_out = page_url(begin=max(lower, left - width // 2),
                                    end=min(upper, right + width // 2)) if span > 1 else None
                if not zoom_out or span >= upper - lower:
                    zoom_out = page_url(begin=None, end=None, full="1")
        details = [
            {**event["members"][observation_id], "event": event}
            for event in sorted(matching, key=lambda item: item is not active)
        ]
        history = recurrence(active, events, series_frame) if active else None
        if active and not isna(active["alert"]):
            if slice_bounds is not None:
                alert_pos = int(np.searchsorted(valid_seconds[lo:hi], active["alert"].timestamp(), side="right"))
                later_samples = max(0, (hi - lo) - alert_pos)
            else:
                later_samples = int(visible["timestamp_utc"].gt(active["alert"]).sum())
        else:
            later_samples = 0

        timings = {
            "data_ms": (t_chart_start - t_data_start) * 1000.0,
            "chart_ms": (t_chart_end - t_chart_start) * 1000.0,
        }
        recent = recent_events(events, visible["observation_id"]) if page == "overview" else []
        needed = {item["observation_id"] for item in recent}
        if observation_id:
            needed.add(observation_id)
        evidence = {}
        if field and needed:
            selected_rows = series_frame.loc[series_frame.observation_id.isin(needed)]
            evidence = dict(zip(selected_rows.observation_id, selected_rows["_evidence"]))
        return {
            "evidence_by_id": evidence,
            "linked_reasons": bundle["reasons_by_observation"],
            "chart": chart,
            "field_summary": summary,
            "field_cases": cases,
            "irrigation_reference": reference,
            "show_valve": show_valve,
            "valve_unavailable": selected_series in zones.values() and view_start > VALVE_COVERAGE_END,
            "course_demo": course_demo,
            "filter_choices": FILTERS,
            "overlay": overlay,
            "dsp_outcomes": demo_outcomes(frame, overlay) if course_demo and overlay else None,
            "zoom": zoom,
            "zoom_in": zoom_in,
            "zoom_out": zoom_out,
            "scale": scale,
            "series_list": series,
            "series": selected_series,
            "ranges": ranges,
            "field": field,
            "zones": zones,
            "zone": next((name for name, sensor in zones.items() if sensor == selected_series), None),
            "valve_example": example,
            "valve_url": page_url(range="all", begin=example["window"][0], end=example["window"][1],
                                  observation=None, event=None, full=None, _anchor="signal-chart-panel") if example else None,
            "range_key": range_key,
            "window_start": view_start,
            "window_end": view_end,
            "date_range": f"{_time_label(start, '%d %b %Y')} – {_time_label(end, '%d %b %Y')}"
            if not isna(start)
            else "Time unresolved",
            "rows": visible,
            "recent": recent,
            "observation": observation,
            "observation_flags": details,
            "active_event": active,
            "active_interval": interval,
            "event_history": history,
            "later_samples": later_samples,
            "inspect_url": inspect_url,
            "page_url": page_url,
            "workspace_url": workspace_url,
            "full": full,
            "_timings": timings,
            "_selected_event_id": active["event_id"] if active else None,
        }

    def _render_cached(cache_key_parts: tuple, build_fn):
        cached = response_cache.get(cache_key_parts)
        if cached is not None:
            payload, compressed = cached
            server_timing = "data;dur=0.0, chart;dur=0.0, render;dur=0.0, cache;desc=hit"
        else:
            html_text, timings = build_fn()
            payload = html_text.encode("utf-8")
            # Keep both encodings under the same bounded LRU entry. Export
            # responses do not use this path. Compress outside the LRU lock.
            compressed = gzip.compress(payload, compresslevel=4) if len(payload) >= 1024 else None
            response_cache.put(cache_key_parts, (payload, compressed))
            server_timing = (
                f"data;dur={timings['data_ms']:.1f}, "
                f"chart;dur={timings['chart_ms']:.1f}, "
                f"render;dur={timings['render_ms']:.1f}, cache;desc=miss"
            )
        use_gzip = compressed is not None and _accepts_gzip()
        resp = make_response(compressed if use_gzip else payload)
        if use_gzip:
            resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Type"] = "text/html; charset=utf-8"
        resp.headers["Server-Timing"] = server_timing
        return resp

    def validate_evidence():
        value = request.args.get("evidence", "all")
        if value != "all" and (educational or value not in EVIDENCE_FILTERS
                               or request.args.get("status", "all") != "all"):
            abort(400, description="Choose either one evidence category or a raw status.")
        return value

    def _overview_response(*, fragment: bool):
        runs, run, run_key, frame, flags, _report, series_list = load("overview")
        if run is None:
            return empty_field("overview")
        lang = current_language()
        cache_key = (
            run_key,
            educational,
            "fragment" if fragment else "full",
            "overview",
            request.args.get("series", ""),
            request.args.get("range", ""),
            request.args.get("begin", ""),
            request.args.get("end", ""),
            request.args.get("full", ""),
            request.args.get("scale", ""),
            request.args.get("overlay", ""),
            request.args.get("observation", ""),
            request.args.get("event", ""),
            request.args.get("status", ""),
            "",
            lang,
            validate_evidence(),
            tuple((r.run_id, r.title) for r in runs),
        )

        def _build():
            context = signal_context(frame, flags, series_list, run, "overview", run_key)
            timings = context.pop("_timings")
            context.pop("_selected_event_id", None)
            t_render = time.perf_counter()
            tpl = "fragment.html" if fragment else "overview.html"
            html_out = render_template(
                tpl,
                page="overview",
                runs=runs,
                run=run,
                total=len(frame),
                **context,
            )
            timings["render_ms"] = (time.perf_counter() - t_render) * 1000.0
            return html_out, timings

        return _render_cached(cache_key, _build)

    def _signal_response(*, fragment: bool):
        runs, run, run_key, frame, flags, _report, series_list = load("signal")
        if run is None:
            return empty_field("signal")
        evidence = validate_evidence()
        status = request.args.get("status", "all")
        if status != "all" and status not in STATUSES:
            abort(400, description="Choose a supported quality status.")
        page_number = request.args.get("page", 1, type=int)
        if page_number is None or page_number < 1:
            abort(400, description="Choose a valid page number.")
        lang = current_language()
        cache_key = (
            run_key,
            educational,
            "fragment" if fragment else "full",
            "signal",
            request.args.get("series", ""),
            request.args.get("range", ""),
            request.args.get("begin", ""),
            request.args.get("end", ""),
            request.args.get("full", ""),
            request.args.get("scale", ""),
            request.args.get("overlay", ""),
            request.args.get("observation", ""),
            request.args.get("event", ""),
            status,
            page_number,
            lang,
            evidence,
            tuple((r.run_id, r.title) for r in runs),
        )

        def _build():
            context = signal_context(frame, flags, series_list, run, "signal", run_key)
            timings = context.pop("_timings")
            context.pop("_selected_event_id", None)
            records = context["rows"]
            if status != "all":
                records = records.loc[records["status"].eq(status)]
            elif evidence != "all":
                records = records.loc[records["_evidence"].eq(evidence)]
            total = len(records)
            page_count = max(1, (total + 19) // 20)
            clamped_page = min(page_number, page_count)
            first = (clamped_page - 1) * 20
            table = (
                records.sort_values("timestamp_utc", ascending=False, kind="stable")
                .iloc[first : first + 20]
                .to_dict("records")
            )
            t_render = time.perf_counter()
            tpl = "fragment.html" if fragment else "signal.html"
            html_out = render_template(
                tpl,
                page="signal",
                runs=runs,
                run=run,
                table=table,
                status=status,
                evidence=evidence,
                statuses=STATUSES,
                page_number=clamped_page,
                page_count=page_count,
                first=first,
                total=total,
                **context,
            )
            timings["render_ms"] = (time.perf_counter() - t_render) * 1000.0
            return html_out, timings

        return _render_cached(cache_key, _build)

    @app.after_request
    def compress_response(response):
        response.vary.add("Accept-Encoding")
        response.vary.add("Cookie")
        if (
            response.status_code == 200
            and not request.path.startswith("/export/")
            and not response.direct_passthrough
            and "Content-Encoding" not in response.headers
            and _accepts_gzip()
            and response.mimetype in ("text/html", "application/json")
        ):
            raw = response.get_data()
            if len(raw) >= 1024:
                compressed = gzip.compress(raw, compresslevel=4)
                response.set_data(compressed)
                response.headers["Content-Encoding"] = "gzip"
                response.headers["Content-Length"] = str(len(compressed))
        return response

    @app.get("/health")
    def health():
        return {"service": "soilsignal"}

    @app.get("/")
    def overview():
        return _overview_response(fragment=False)

    @app.get("/_fragment/overview")
    def overview_fragment():
        return _overview_response(fragment=True)

    @app.get("/signal")
    def signal():
        return _signal_response(fragment=False)

    @app.get("/_fragment/signal")
    def signal_fragment():
        return _signal_response(fragment=True)

    @app.get("/evaluation")
    def evaluation():
        runs, run, _key, frame, flags, report, _series_list = load("evaluation")
        if run is None:
            return empty_field("evaluation")
        query = {key: request.args.get(key) for key in NAVIGATION_ARGS}
        query["run"] = run.run_id

        def workspace_url(endpoint, **params):
            return url_for(endpoint, **(query | params))

        benchmark = next(
            (item for item in runs if item.source_kind == "synthetic_benchmark"), None
        )
        reason_counts = (
            flags.groupby(["reason_code", "status"]).size().sort_values(ascending=False)
        )
        return render_template(
            "evaluation.html",
            page="evaluation",
            runs=runs,
            run=run,
            report=report,
            rates=report.get("metrics", report) if report else {},
            counts=frame["status"].value_counts().to_dict(),
            reason_counts=list(reason_counts.items()),
            benchmark=benchmark,
            total=len(frame),
            workspace_url=workspace_url,
        )

    @app.route("/testing", methods=("GET", "POST"))
    def testing():
        choice = request.form.get("scenario") or request.args.get("scenario", "telemetry")
        options = {
            "telemetry": {"2": "2 hours", "3": "3 hours"},
            "command": {"covered": "Complete log, no command", "unknown": "Log coverage unavailable", "timely": "Timely command"},
            "response": {"low": "Low readings, no meter evidence", "zero": "Low readings, meter recorded zero",
                         "normal": "Normal response", "missing": "No eligible readings"},
        }
        query = {key: request.args.get(key) for key in NAVIGATION_ARGS}

        def workspace_url(endpoint, **params):
            return url_for(endpoint, **(query | params))

        if choice in PRIMARY:
            choices = options[choice]
            option = request.form.get("option", next(iter(choices)))
            duration = request.form.get("duration", "60") if choice == "response" else None
            if option not in choices or (duration is not None and duration not in ("30", "60")):
                abort(400, description="Choose a supported replay setting.")
            result = evaluate_closeout(choice, option, duration) if request.method == "POST" else None
            return render_template(
                "testing_primary.html", page="testing", choice=choice, primary=PRIMARY,
                options=choices, option=option, duration=duration, result=result,
                advanced_available=(ROOT / "data/fixtures/testing_native_windows.csv").is_file(),
                workspace_url=workspace_url,
            )
        if not (ROOT / "data/fixtures/testing_native_windows.csv").is_file():
            abort(404, description="The native replay fixture is outside this showcase.")
        scenarios = SCENARIOS | {SCENARIO: LABEL}
        if choice not in scenarios:
            abort(400, description="Choose a supported acceptance scenario.")
        consecutive = request.form.get("consecutive", str(DEFAULT_CONSECUTIVE))
        if consecutive not in tuple(map(str, CONSECUTIVE_OPTIONS)):
            abort(400, description="Choose one to three consecutive readings.")
        consecutive = int(consecutive)
        result, chart, source, error = None, None, None, None
        if request.method == "POST":
            try:
                lab = Lab.load()
                source = lab.source
                if choice == SCENARIO:
                    result = irrigation_case(lab, consecutive, field_evidence()["native_irrigation_replay"])
                else:
                    result = run_case(lab, choice)
                chart = timeline(result)
            except (OSError, ValueError) as exc:
                error = str(exc)
        return render_template(
            "testing.html", page="testing", scenarios=scenarios, choice=choice,
            consecutive=consecutive, consecutive_options=CONSECUTIVE_OPTIONS,
            result=result, chart=chart, source=source, error=error,
            workspace_url=workspace_url,
        ), 503 if error else 200

    @app.get("/export/<artifact>")
    def export(artifact):
        if artifact not in EXPORT_NAMES:
            abort(404)
        _runs, run = get_run("overview")
        if run is None:
            abort(404)
        target = export_path(run, artifact)
        download_name = f"{run.run_id}-{EXPORT_NAMES[artifact]}"
        if target is not None:
            return send_file(target, as_attachment=True, download_name=download_name)
        if run.path is not None or artifact == "report":
            abort(404)
        _key, frame, flags, _report, _sl, _sf, _sfl = load_run_cached_info(run)
        if artifact == "metadata":
            text = json.dumps(run.metadata, indent=2)
            mimetype = "application/json"
        else:
            text = (frame if artifact == "observations" else flags).to_csv(index=False)
            mimetype = "text/csv"
        return send_file(
            BytesIO(text.encode("utf-8")),
            as_attachment=True,
            download_name=download_name,
            mimetype=mimetype,
        )

    return app


if __name__ == "__main__":
    from waitress import serve

    serve(create_app(), host="127.0.0.1", port=5000)
