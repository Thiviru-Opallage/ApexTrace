"""Streamlit entry point for ApexTrace."""

import logging
from datetime import UTC, datetime
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from apextrace import source
from apextrace.charts import (
    LAYERS,
    circuit_map,
    prediction_chart,
    speed_distribution,
    static_circuit,
    telemetry_chart,
)
from apextrace.demo import DEMO_DRIVERS, DEMO_NAME, demo_laps
from apextrace.learning import classify_sections, evaluate_speed
from apextrace.telemetry import LapTrace, TelemetryError

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
LIVE = "FastF1 qualifying"
DEMO = "Offline demo"
SESSION_LABELS = {"Q": "Qualifying", "SQ": "Sprint qualifying", "SS": "Sprint shootout"}
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


@st.cache_data(ttl=3600, max_entries=12, show_spinner=False)
def schedule(year):
    return source.event_schedule(year)


@st.cache_resource(ttl=3600, max_entries=3, show_spinner=False)
def session(year, round_number, session_type):
    return source.load_session(year, round_number, session_type)


@st.cache_data(max_entries=1, show_spinner=False)
def sample_laps():
    return demo_laps()


@st.cache_data(ttl=3600, max_entries=60, show_spinner=False)
def real_trace(year, round_number, session_type, phase, driver):
    laps = source.valid_laps(session(year, round_number, session_type), phase)
    return source.fastest_lap(laps, driver)


@st.cache_data(ttl=3600, max_entries=8, show_spinner=False)
def speed_report(context):
    if context is None:
        return evaluate_speed(sample_laps())
    year, round_number, session_type, phase = context
    laps = source.valid_laps(session(year, round_number, session_type), phase)
    return evaluate_speed(source.training_laps(laps))


@st.cache_data(max_entries=24, show_spinner=False)
def section_report(trace, algorithm, clusters):
    return classify_sections(trace, algorithm, clusters)


def format_time(seconds):
    milliseconds = round(seconds * 1000)
    minutes, remainder = divmod(milliseconds, 60_000)
    return f"{minutes}:{remainder / 1000:06.3f}"


def source_error(message, exc):
    LOGGER.warning("%s", message, exc_info=exc)
    st.error(message)


def data_controls(mode):
    context = None
    event = DEMO_NAME
    if mode == LIVE:
        season_col, event_col, type_col, phase_col = st.columns([1, 2, 1.35, 1.35])
        seasons = list(range(datetime.now(UTC).year, 2017, -1))
        year = season_col.selectbox("Season", seasons, index=seasons.index(2022))
        try:
            with st.spinner("Loading event calendar…"):
                events = schedule(year)
        except Exception as exc:
            source_error("The FastF1 calendar is unavailable. Try again or open Offline demo.", exc)
            return None
        if events.empty:
            st.info("No completed supported events are listed for this season.")
            return None
        event_names = dict(zip(events["RoundNumber"], events["EventName"], strict=True))
        initial = next((i for i, name in enumerate(event_names.values()) if "British" in name), 0)
        round_number = event_col.selectbox(
            "Grand Prix",
            list(event_names),
            index=initial,
            format_func=event_names.get,
            key=f"event-{year}",
        )
        event = event_names[round_number]
        row = events.loc[events["RoundNumber"].eq(round_number)].iloc[0]
        available = {row.get(f"Session{i}") for i in range(1, 6)}
        types = ["Q"]
        if "Sprint Qualifying" in available:
            types.append("SQ")
        if "Sprint Shootout" in available:
            types.append("SS")
        session_type = type_col.selectbox(
            "Session",
            types,
            format_func=SESSION_LABELS.get,
        )
        phase = phase_col.selectbox("Qualifying phase", list(source.PHASES))
        st.caption("Uncached sessions may require F1 TV Access. See README for FastF1 sign-in.")
        context = year, int(round_number), session_type, phase
        try:
            with st.spinner("Loading timing and telemetry from FastF1…"):
                laps = source.valid_laps(session(year, int(round_number), session_type), phase)
            drivers = sorted(laps["Driver"].dropna().unique())
        except Exception as exc:
            source_error(
                "FastF1 could not load this session. Check F1 TV sign-in or try the 2022 British Grand Prix.",
                exc,
            )
            return None
    else:
        drivers = list(DEMO_DRIVERS)
    if not drivers:
        st.info("This phase has no valid recorded laps. Choose full qualifying or another phase.")
        return None

    with st.container(key="driver-controls"):
        driver_col, comparison_col = st.columns(2)
        driver = driver_col.selectbox("Reference driver", drivers)
        choices = [None, *(item for item in drivers if item != driver)]
        comparison = comparison_col.selectbox(
            "Compare with",
            choices,
            index=1 if len(choices) > 1 else 0,
            format_func=lambda item: "No comparison" if item is None else item,
            key=f"comparison-{mode}-{driver}",
        )
    return event, context, driver, comparison


def load_trace(context, driver):
    if context is None:
        return min(
            (lap for lap in sample_laps() if lap.driver == driver),
            key=lambda lap: lap.lap_seconds,
        )
    return real_trace(*context, driver)


def metrics(items):
    cards = "".join(
        f'<div class="kpi"><div class="kpi-label">{escape(label)}</div>'
        f'<strong class="kpi-value">{escape(value)}'
        f'<span class="kpi-unit">{escape(unit)}</span></strong></div>'
        for label, value, unit in items
    )
    st.html(f'<div class="metric-grid">{cards}</div>')


def plot(fig, alt, key):
    st.plotly_chart(
        fig,
        theme=None,
        config=PLOT_CONFIG,
        alt=alt,
        key=key,
        width="stretch",
        height=fig.layout.height,
    )


def lap_inspector(reference: LapTrace, comparison: LapTrace | None, identity: str):
    frame = reference.samples
    length = int(frame["distance"].iloc[-1])
    metrics(
        [
            ("Lap time", format_time(reference.lap_seconds), ""),
            ("Peak speed", f"{frame['speed'].max():.0f}", "km/h"),
            ("Lap distance", f"{frame['distance'].iloc[-1] / 1000:.2f}", "km"),
            (
                "Comparison Δ" if comparison else "Brake-on distance",
                f"{comparison.lap_seconds - reference.lap_seconds:+.3f}"
                if comparison
                else f"{frame['brake'].mean() * 100:.0f}",
                "s" if comparison else "%",
            ),
        ]
    )
    map_col, info_col = st.columns([2.35, 1], gap="medium")
    cursor_key = f"cursor-{identity}"
    region_key = f"region-{identity}"
    distance = st.session_state.get(cursor_key, 0)
    region = st.session_state.get(region_key, (0, length))
    cursor = int((frame["distance"] - distance).abs().idxmin())
    point = frame.iloc[cursor]
    with map_col, st.container(border=True, key="map_panel"):
        st.html('<h2 class="panel-heading">Circuit map</h2>')
        layer = (
            st.segmented_control(
                "Map layer",
                list(LAYERS),
                default="Speed",
                format_func=lambda item: "Accel." if item == "Acceleration" else item,
                label_visibility="collapsed",
                key="map-layer",
            )
            or "Speed"
        )
        plot(
            circuit_map(
                frame,
                layer,
                cursor,
                None if region == (0, length) else region,
            ),
            f"Equal-aspect circuit map coloured by {layer.lower()} for {reference.driver}.",
            "track-map",
        )
        st.caption("Public position samples · Local planar view · Approximate track geometry")
    with info_col, st.container(border=True, key="inspection"):
        st.html('<h2 class="panel-heading">Lap inspector</h2>')
        st.caption("Move the cursor to inspect a point on the circuit.")
        st.slider("Distance from start (m)", 0, length, 0, step=1, key=cursor_key)
        rows = (
            ("Elapsed", f"{point.time:.3f} s"),
            ("Speed", f"{point.speed:.0f} km/h"),
            ("Throttle", f"{point.throttle:.0f}%"),
            ("Brake", "Applied" if point.brake else "Released"),
            ("Gear", f"{point.gear}"),
            ("Acceleration", f"{point.acceleration:+.1f} m/s²"),
        )
        st.html(
            '<div class="inspector-grid">'
            + "".join(
                f'<div class="inspect-row"><span>{label}</span><b>{value}</b></div>'
                for label, value in rows
            )
            + "</div>"
        )
        st.slider("Section range (m)", 0, length, (0, length), step=1, key=region_key)
        st.caption("The selected range is highlighted on the map and zoomed in the trace.")
        st.download_button(
            "Download lap CSV",
            frame.to_csv(index=False).encode(),
            file_name=f"apextrace-{reference.driver.lower()}-lap-{reference.number}.csv",
            mime="text/csv",
            width="stretch",
        )
    st.subheader("Telemetry by distance")
    channels = [*LAYERS, "Time delta"] if comparison else list(LAYERS)
    channel = (
        st.segmented_control(
            "Telemetry channel",
            channels,
            default="Speed",
            label_visibility="collapsed",
            key=f"trace-layer-{bool(comparison)}",
        )
        or "Speed"
    )
    chart_range = (
        region if region[0] < region[1] else (max(0, region[0] - 10), min(length, region[1] + 10))
    )
    plot(
        telemetry_chart(reference, comparison, channel, chart_range, cursor_m=point.distance),
        f"{channel} across the selected distance window.",
        "distance-trace",
    )
    if comparison:
        st.caption(
            "Comparison uses equal fractional lap distance. Positive delta means the comparison driver is behind."
        )
    with st.expander("Speed distribution"):
        plot(speed_distribution(reference, comparison), "Distribution of lap speeds.", "speed-hist")
    with st.expander("Static circuit export"):
        if st.button("Prepare PNG"):
            figure = static_circuit(reference, layer)
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=160)
            plt.close(figure)
            st.download_button(
                "Download map PNG",
                buffer.getvalue(),
                file_name="apextrace-circuit.png",
                mime="image/png",
                on_click="ignore",
            )


def section_view(reference):
    st.subheader("Track sections")
    st.caption("Cluster 60 m windows by speed, acceleration, brake-on share and throttle.")
    settings, number = st.columns(2)
    algorithm = (
        settings.segmented_control(
            "Clustering method",
            ["K-Means", "DBSCAN"],
            default="K-Means",
        )
        or "K-Means"
    )
    clusters = (
        number.select_slider("Clusters", [2, 3, 4, 5, 6], value=4) if algorithm == "K-Means" else 4
    )
    try:
        report = section_report(reference, algorithm, clusters)
    except ValueError as exc:
        st.warning(str(exc))
        return
    left, right = st.columns([2, 1], gap="medium")
    with left:
        plot(
            circuit_map(report.frame, "Sections", height=440),
            "Circuit map coloured by section cluster.",
            "cluster-map",
        )
    with right:
        st.metric(
            "Silhouette score",
            f"{report.silhouette:.3f}" if report.silhouette is not None else "Unavailable",
        )
        st.caption("Higher scores indicate better-separated groups. DBSCAN noise is excluded.")
        st.dataframe(
            report.profiles.rename(
                columns={
                    "profile": "Profile",
                    "windows": "Windows",
                    "speed": "Speed (km/h)",
                    "acceleration": "Accel. (m/s²)",
                    "braking_share": "Brake share",
                    "throttle": "Throttle (%)",
                }
            ).round(2),
            hide_index=True,
        )
    st.caption(
        "Profile names describe cluster averages. Inspect the map for spatial continuity and ambiguous sections."
    )


def model_view(context):
    st.subheader("Local speed model")
    st.caption(
        "Estimate speed with a Random Forest using position-derived progress, curvature, throttle and brake state."
    )
    if context is None:
        st.info(
            "These results use synthetic laps. Select FastF1 qualifying to evaluate real telemetry."
        )
    model_key = f"model-{context}"
    if st.button("Run grouped evaluation", type="primary"):
        st.session_state[model_key] = True
    if not st.session_state.get(model_key):
        return
    try:
        with st.spinner("Fitting Random Forest and baseline…"):
            report = speed_report(context)
    except ValueError as exc:
        st.warning(str(exc))
        return
    metrics(
        [
            ("Random Forest MAE", f"{report.mae:.1f}", "km/h"),
            ("Random Forest RMSE", f"{report.rmse:.1f}", "km/h"),
            ("Baseline MAE", f"{report.baseline_mae:.1f}", "km/h"),
            ("Baseline RMSE", f"{report.baseline_rmse:.1f}", "km/h"),
        ]
    )
    lap_id = st.selectbox("Held-out lap", report.test_laps)
    plot(
        prediction_chart(report.predictions, lap_id),
        f"Measured and estimated speed on {lap_id}.",
        "model-speed",
    )
    with st.expander("Evaluation details"):
        st.write(f"Training laps ({len(report.train_laps)}) · {', '.join(report.train_laps)}")
        st.write(f"Test laps ({len(report.test_laps)}) · {', '.join(report.test_laps)}")
        st.caption(
            "The baseline predicts the training median. This split estimates same-session performance using observed controls and geometry. Drivers can appear in both splits."
        )


def main():
    st.set_page_config(page_title="ApexTrace | Circuit Intelligence", layout="wide")
    st.html(ROOT / "assets" / "dashboard.css")
    st.html(
        '<div class="brand-bar"><div class="brand"><span class="brand-mark" aria-hidden="true">'
        '</span>ApexTrace</div><span class="source-tag">Circuit intelligence</span></div>'
    )
    mode = (
        st.segmented_control(
            "Data source",
            [DEMO, LIVE],
            default=DEMO,
            label_visibility="collapsed",
            key="source",
        )
        or DEMO
    )
    with st.container(border=True, key="session_controls"):
        selection = data_controls(mode)
    if selection is None:
        return
    event, context, driver, comparison_driver = selection
    try:
        reference = load_trace(context, driver)
    except (TelemetryError, KeyError, IndexError) as exc:
        source_error(
            "The fastest valid lap has missing or incomplete telemetry. Try another driver or phase.",
            exc,
        )
        return
    comparison = None
    if comparison_driver:
        try:
            comparison = load_trace(context, comparison_driver)
        except (TelemetryError, KeyError, IndexError) as exc:
            source_error("The comparison lap has missing or incomplete telemetry.", exc)

    metadata = (
        "Synthetic telemetry"
        if context is None
        else (
            f"{context[0]} · {SESSION_LABELS[context[2]]}"
            + (f" · {context[3]}" if context[3] != "Full qualifying" else "")
        )
    )
    subtitle = f"{driver} · Lap {reference.number}"
    if comparison:
        subtitle += f"  /  {comparison.driver} · Lap {comparison.number}"
    st.html(
        f'<div class="hero"><div class="hero-meta">{escape(metadata)}</div>'
        f"<h1>{escape(event)}</h1><p>{escape(subtitle)}</p></div>"
    )
    view = (
        st.segmented_control(
            "Workspace",
            ["Lap analysis", "Track sections", "Speed model"],
            default="Lap analysis",
            label_visibility="collapsed",
            key="workspace",
        )
        or "Lap analysis"
    )
    if view == "Lap analysis":
        lap_inspector(reference, comparison, f"{context}-{driver}")
    elif view == "Track sections":
        section_view(reference)
    else:
        model_view(context)
    st.caption(
        "ApexTrace · Timing and telemetry via FastF1 · Reconstructed positions are approximate."
    )


if __name__ == "__main__":
    main()
