# SoilSignal · DSP telemetry review

**English** · [العربية](README.ar.md) · <a href="docs/INSTALL.md"><kbd>Windows setup</kbd></a> · [Download the Windows ZIP](https://github.com/MohammedAlsaadi04/SoilSignal-DSP/releases/latest)

A local teaching application for deciding what a soil-moisture signal can support. Inspect a reading and its quality flags, explore gaps without filling them, and compare what a detector reports with what the evidence can actually justify.

| Evidence | What it supports |
| --- | --- |
| **Measured field study** | The academic evaluation reconciled 21,237 readings across two sensors in a published archive. Those records help demonstrate real gaps and ambiguous anomalies. The archive and derived field material are outside this download. |
| **Controlled classroom demo** | The bundled synthetic telemetry and simulated Testing scenarios let you explore detector behavior and compare expected outcomes. They do not establish detector accuracy on a farm. |

```mermaid
flowchart LR
  A["Recorded or synthetic samples"] --> B["Quality checks and gap detection"]
  B --> C["Inspect readings and reason codes"]
  B --> D["Compare controlled replay outcomes"]
```

![Synthetic soil-moisture telemetry in the SoilSignal Overview](docs/demo.jpg)

## Start on Windows

Download **SoilSignal-DSP-Windows-Showcase.zip**, choose **Extract All**, install **uv**, and double-click **Start SoilSignal.bat**. Keep the console open and use the local address it prints. Windows x64 and Python 3.12.14 were tested. The launcher installs the locked environment with uv, so the first launch usually needs internet. No Git or field archive is required. [Full Windows guide](docs/INSTALL.md) · [دليل ويندوز بالعربية](README.ar.md)

## Three-minute demo

1. **Overview.** Open the synthetic chart, inspect one reading, and compare it with a gap. Drag a small interval and undo the zoom.
2. **Signal Review.** Open a marked reading and compare the original value, time, and quality reason. The interface uses Baghdad time. Compute and export timestamps use UTC.
3. **Testing.** Run a missing-telemetry replay, then compare command or response cases with complete and unavailable evidence. Use the language switch to repeat a step in Arabic.

This is an academic showcase. It runs on loopback and does not control hardware. A flagged sample does not identify a physical cause, and a missing sample does not mean zero moisture. The audited field candidate cleared 96 of 108 comparable timing groups (88.89%) and one interaction exceeded two seconds. Those measurements describe the field candidate and were not rerun for this synthetic ZIP.

## Structure and development

- `src/soilsignal/qc/` contains signal checks. `src/soilsignal/web/` contains the interface and request handling.
- `config/` contains teaching and QC profiles. `data/fixtures/demo_*` contains the generated synthetic inputs.
- `tests/` contains the selected tests that can run without the field archive.

Use a separate branch in your own checkout. Run `uv sync --locked` and `uv run --locked pytest`. Describe what changed, give a reproducible synthetic example, and keep original readings and check semantics intact. Do not attach field files, local paths, or execution logs containing personal details to a public issue.

[Data attribution and scope](docs/DATA.md) · [Public showcase terms](NOTICE.md) · [Download and setup](docs/INSTALL.md)

