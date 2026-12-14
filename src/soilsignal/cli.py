"""Local SoilSignal command-line application."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from soilsignal.runs import (
    PROJECT_ROOT,
    demo_observations,
    field_report,
    read_profile,
    sha256_file,
    write_run,
)

DEFAULT_RUNS = PROJECT_ROOT / "data" / "runs"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "downloads" / "mendeley-v2"
DEMO_FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "demo_soil_telemetry.csv"
DEMO_PROFILE = PROJECT_ROOT / "config" / "qc_demo.json"
FIELD_PROFILE = PROJECT_ROOT / "config" / "qc_mendeley_v2.json"


def _demo(args: argparse.Namespace) -> Path:
    from soilsignal.qc.engine import analyze

    profile = read_profile(args.profile)
    started_at = datetime.now(UTC)
    observations, flags = analyze(demo_observations(DEMO_FIXTURE), profile)
    return write_run(
        args.run_dir,
        kind="synthetic_demo",
        title="Synthetic Teaching Demo",
        source_label="SoilSignal teaching fixture",
        source_hash=sha256_file(DEMO_FIXTURE),
        observations=observations,
        flags=flags,
        profile=profile,
        seed=20261203,
        provenance={"fixture": DEMO_FIXTURE.name, "license": "Project fixture"},
        started_at=started_at,
    )


def _audit(args: argparse.Namespace) -> None:
    from soilsignal.data.source import acquire_and_audit

    result = acquire_and_audit(args.source_dir, archive=args.archive)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _field(args: argparse.Namespace) -> Path:
    from soilsignal.data.mendeley import load_mendeley
    from soilsignal.data.source import acquire_and_audit
    from soilsignal.qc.engine import analyze

    manifest = acquire_and_audit(args.source_dir, archive=args.archive)
    canonical = load_mendeley(Path(manifest["extracted_root"]))
    profile = read_profile(args.profile)
    started_at = datetime.now(UTC)
    start_clock = perf_counter()
    observations, flags = analyze(canonical, profile)
    runtime = perf_counter() - start_clock
    report = field_report(observations, flags)
    report["runtime_seconds"] = runtime
    return write_run(
        args.run_dir,
        kind="field",
        title="Mendeley V2 Field Review",
        source_label=f"Mendeley Data V2 · {manifest['source_doi']}",
        source_hash=manifest["archive_sha256"],
        observations=observations,
        flags=flags,
        profile=profile,
        report=report,
        started_at=started_at,
        provenance={
            "title": manifest["source_title"],
            "authors": manifest["source_authors"],
            "doi": manifest["source_doi"],
            "license": manifest["licence"],
            "license_url": manifest["licence_url"],
            "file": manifest["selected_file"],
            "version": manifest["source_version"],
        },
    )


def _benchmark(args: argparse.Namespace) -> Path:
    from soilsignal.benchmark import evaluate, generate_benchmark
    from soilsignal.qc.engine import analyze

    profile = read_profile(args.profile)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    benchmark_dir = (
        args.benchmark_dir / f"seed-{args.seed}-{timestamp}-{uuid4().hex[:8]}"
    )
    canonical, truth = generate_benchmark(benchmark_dir, args.seed)
    started_at = datetime.now(UTC)
    started = perf_counter()
    observations, flags = analyze(canonical, profile)
    report = evaluate(observations, flags, truth, perf_counter() - started)
    report["comparisons"] = {}
    for label, drop in {
        "structural": {"hampel", "flatline", "step"},
        "structural_and_hampel": {"flatline", "step"},
    }.items():
        baseline_profile = {
            name: value for name, value in profile.items() if name not in drop
        }
        started = perf_counter()
        baseline_observations, baseline_flags = analyze(canonical, baseline_profile)
        score = evaluate(
            baseline_observations, baseline_flags, truth, perf_counter() - started
        )
        report["comparisons"][label] = {
            key: score[key]
            for key in (
                "faults",
                "runtime_seconds",
                "false_alarms_per_1000_valid_observations",
            )
        }
    test_data = benchmark_dir / "synthetic_observations.csv"
    source_files = {
        file.name: sha256_file(file) for file in sorted(benchmark_dir.iterdir())
    }
    return write_run(
        args.run_dir,
        kind="synthetic_benchmark",
        title="Held-Out Synthetic Benchmark",
        source_label="Seeded synthetic test split",
        source_hash=sha256_file(test_data),
        observations=observations,
        flags=flags,
        profile=profile,
        report=report,
        seed=args.seed,
        started_at=started_at,
        provenance={"dataset": test_data.name, "split": "test", "files": source_files},
    )


def _serve(args: argparse.Namespace) -> None:
    import socket
    from errno import EADDRINUSE
    from webbrowser import open as open_browser

    from waitress import create_server

    from soilsignal.web.app import create_app

    url = f"http://127.0.0.1:{args.port}/"
    address = ("127.0.0.1", args.port)
    with socket.socket() as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind(address)
        except OSError as error:
            code = getattr(error, "winerror", None) or error.errno
            occupied = code in (EADDRINUSE, 10048)
            if code == 10013:
                # An existing Windows listener can reject an exclusive bind as access denied.
                try:
                    with socket.create_connection(address, timeout=0.25):
                        occupied = True
                except OSError:
                    pass
            if not occupied:
                raise
            raise RuntimeError(
                f"{url} is already in use. No new SoilSignal server was started. "
                "Set SOILSIGNAL_PORT to a free port for the launcher."
            ) from error
        server = create_server(create_app(args.run_dir, educational=args.showcase), sockets=[listener])
        print(f"New SoilSignal server: {url}", flush=True)
        if args.open_browser:
            try:
                if not open_browser(url):
                    print(f"Open this URL in your browser: {url}", flush=True)
            except OSError:
                print(f"Open this URL in your browser: {url}", flush=True)
        server.run()


def _source_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    command.add_argument(
        "--archive", type=Path, help="Use a locally downloaded Mendeley V2 ZIP."
    )


def _run_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--run-dir", type=Path, default=DEFAULT_RUNS)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="soilsignal", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser(
        "audit", help="Acquire and audit the Mendeley V2 archive."
    )
    _source_arguments(audit)
    audit.set_defaults(handler=_audit)
    field = commands.add_parser(
        "field", help="Run QC and descriptive reporting on Mendeley V2."
    )
    _source_arguments(field)
    _run_arguments(field)
    field.add_argument("--profile", type=Path, default=FIELD_PROFILE)
    field.set_defaults(handler=_field)
    demo = commands.add_parser(
        "demo", help="Analyze the bundled synthetic teaching fixture."
    )
    _run_arguments(demo)
    demo.add_argument("--profile", type=Path, default=DEMO_PROFILE)
    demo.set_defaults(handler=_demo)
    benchmark = commands.add_parser(
        "benchmark", help="Generate and score a held-out synthetic set."
    )
    _run_arguments(benchmark)
    benchmark.add_argument("--profile", type=Path, default=DEMO_PROFILE)
    benchmark.add_argument("--seed", type=int, default=20261209)
    benchmark.add_argument(
        "--benchmark-dir", type=Path, default=PROJECT_ROOT / "data" / "synthetic"
    )
    benchmark.set_defaults(handler=_benchmark)
    server = commands.add_parser(
        "serve", help="Open the local browser interface over loopback."
    )
    _run_arguments(server)
    server.add_argument("--port", type=int, default=5000)
    server.add_argument("--open-browser", action="store_true")
    server.add_argument("--showcase", action="store_true", help="Show bundled synthetic teaching data.")
    server.set_defaults(handler=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "serve" and not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.command == "benchmark" and args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        result = args.handler(args)
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"SoilSignal: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    if result is not None:
        print(result.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
