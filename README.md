# ApexTrace

ApexTrace is a Formula 1 qualifying telemetry workbench. Reconstruct circuits from FastF1 position samples, compare drivers over distance, and study how speed, pedals and gears change through a lap.

![ApexTrace lap analysis dashboard with a speed-coloured circuit map and telemetry inspector](assets/apextrace-dashboard.webp)

## Run locally

Requires Python 3.11–3.14. From the repository root, create and activate a virtual environment, install the project, and run Streamlit.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,notebooks]"
python -m streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`. Open the URL printed by Streamlit. The **Offline demo** opens instantly with synthetic data from Meridian Circuit and works without network access.

### Load real telemetry

Choose **FastF1 qualifying**, then select a season, Grand Prix, available qualifying session, phase, and driver. **2022 → British Grand Prix → Qualifying → Q3** is the verified example. Select **HAM** and **VER** to replay the driver comparison. The first download can take a minute. Subsequent requests can reuse the cache.

Formula 1 requires authentication for much of its timing archive. When FastF1 cannot retrieve a session, authenticate locally using an F1 TV Access subscription or higher and then retry the session. FastF1 owns the sign-in flow and token storage. [FastF1 archive access announcement](https://github.com/theOehrly/Fast-F1/issues/978)

```text
python -m fastf1 auth f1tv --authenticate
python -m fastf1 auth f1tv --status
```

FastF1's on-disk cache defaults to `.cache/fastf1`. Set `APEXTRACE_CACHE` to use a different writable directory. Streamlit caches session objects, reconstructed laps, and analysis results. Keep credentials, tokens, and downloaded cache content out of source control.

## Explore a lap

| View | What you can do |
| --- | --- |
| Lap analysis | Switch circuit layers between speed, acceleration, brake status, throttle and gear. Inspect a location, highlight a distance range, compare traces or elapsed-time delta, and export CSV or a Matplotlib circuit PNG. |
| Track sections | Run K-Means or DBSCAN on fixed-length windows. Review the cluster map, mean profiles, sample counts, and silhouette score. |
| Speed model | Fit a Random Forest and compare it with a training-median baseline. Inspect measured and estimated speed on held-out laps and see exactly which laps entered each split. |

The distance axis is based on integrated speed. Driver overlays use equal fractional lap distance. Public positional telemetry is asynchronous and approximate. Read the [methodology and limitations](docs/methodology.md) before interpreting racing-line differences or downstream model metrics.

## Reproducible example

2022 British Grand Prix Q3, FastF1 3.10.0. The grouped split used 18 training laps and 6 test laps. K-Means produced a silhouette of **0.487** for Hamilton's fastest valid Q3 lap using four clusters and 60 m windows.

| Model | MAE (km/h) | RMSE (km/h) |
| --- | ---: | ---: |
| Random Forest | 5.77 | 9.28 |
| Training median | 61.16 | 69.73 |

This example estimates speed within the same session using observed controls and positional geometry. Results for other sessions depend on track, conditions, drivers, and available data.

## Notebooks and quality checks

- [Circuit reconstruction and driver delta](notebooks/01_circuit_reconstruction.ipynb)
- [Section clustering and speed estimation](notebooks/02_section_and_speed_models.ipynb)
- [Data preparation, feature design, and evaluation details](docs/methodology.md)

The notebooks run offline by default and each provides a FastF1 option. Open them with `python -m jupyterlab` from the activated project environment. Continuous integration runs lint, format checks, and offline tests on Python 3.11 and 3.13.

```text
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m pytest -q -m live
```

The live test uses the 2022 British Grand Prix example and requires an accessible FastF1 source or a populated cache. Formula 1 timing and telemetry are supplied by the upstream service through FastF1. ApexTrace is an independent analytics project.
