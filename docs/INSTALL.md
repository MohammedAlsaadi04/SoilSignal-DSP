# Windows installation

[Project overview](../README.md) · [العربية](../README.ar.md) · [Showcase releases](https://github.com/MohammedAlsaadi04/SoilSignal-DSP/releases/latest)

1. Download **SoilSignal-DSP-Windows-Showcase.zip** from the showcase release assets. Choose the named ZIP. It includes the project, launcher, and instructions.
2. Right-click the ZIP, choose **Extract All**, and open the new **SoilSignal-DSP** folder. You should see **Start SoilSignal.bat**. Run it from the extracted folder.
3. Install [uv using the official Windows instructions](https://docs.astral.sh/uv/getting-started/installation/). Open a new PowerShell window and run `uv --version` to confirm it is available. The project pins Python 3.12.14. uv installs it if needed.
4. Double-click **Start SoilSignal.bat**. The first launch downloads uncached dependencies and creates a local environment. The ZIP is a bootstrap package and needs internet for these first-time downloads.
5. Keep the console open. Open the printed **New SoilSignal server** address if the browser does not open. By default it is `http://127.0.0.1:5000/`, reachable from your own machine. Try Overview and Testing.
6. To stop, press **Ctrl+C** in the console. After setup the synthetic demo can be started offline.

## Terminal commands

In the extracted folder, choose **Open in Terminal** or type `powershell` into File Explorer’s address bar.

```powershell
uv sync --locked --no-dev
uv run --locked --no-sync soilsignal serve --showcase --port 5055 --open-browser
```

After the environment is ready, add `--offline` before `soilsignal` in the second command for an offline launch. If the default port is busy, use port 5055 as above, or run `$env:SOILSIGNAL_PORT = '5055'` and then `& '.\Start SoilSignal.bat'` in that same PowerShell window. Leave other programs alone.

If Windows still cannot find uv, open a fresh terminal or reopen File Explorer. If the browser refuses the connection, check that the console is still open and copy the newly printed URL. For the first launch, allow time for the environment setup and check the terminal for download errors.

Windows was tested. macOS/Linux users can try the same two uv commands from the project directory, with the platform’s supported uv installation. This showcase includes synthetic data and primary replay scenarios. [Dataset scope](DATA.md)


For the optional synthetic filter comparison, run the following command using the installed environment, then refresh in showcase mode and select the generated run.

    uv run --locked --no-sync python scripts/dsp_course_demo.py

