"""Plotly workshop figures and static Matplotlib circuit maps."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from plotly.colors import sample_colorscale

from apextrace.telemetry import LapTrace, time_delta

INK = "#eaf1f7"
MUTED = "#9eafc0"
GRID = "#253444"
ACCENT = "#c9f970"
RIVAL = "#a795ff"
SPEED_SCALE = ["#5f77ec", "#40c4e8", "#73dfaa", "#f2ce63", "#fa795b"]
CLUSTER_COLORS = ["#7996ff", "#5ce3be", "#f7c66a", "#fa806e", "#c59cff", "#75d8ff"]


@dataclass(frozen=True)
class Layer:
    column: str
    unit: str
    scale: list[str]
    bounds: tuple[float, float] | None = None


LAYERS = {
    "Speed": Layer("speed", "km/h", SPEED_SCALE),
    "Acceleration": Layer("acceleration", "m/s²", ["#f58270", "#c9d4dd", "#72e4a3"], (-25, 14)),
    "Brake": Layer("brake", "", ["#49628a", "#ff876e"], (0, 1)),
    "Throttle": Layer("throttle", "%", ["#6376df", "#57cad1", ACCENT], (0, 100)),
    "Gear": Layer("gear", "", ["#7996ff", "#c59cff", "#f5cc73"], (0, 8)),
}


def _bounds(layer: Layer, values: pd.Series) -> tuple[float, float]:
    if layer.bounds:
        return layer.bounds
    low, high = float(values.min()), float(values.max())
    return low, max(high, low + 1)


def _style(figure: go.Figure, height: int, margin: dict | None = None) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=margin or dict(l=8, r=12, t=15, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, family="Arial, sans-serif", size=12),
        hoverlabel=dict(bgcolor="#142334", font_color=INK),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return figure


def _segments(
    figure: go.Figure,
    frame: pd.DataFrame,
    codes: np.ndarray,
    colors: list[str],
    width: int = 6,
) -> None:
    x, y = frame["x"].to_numpy(), frame["y"].to_numpy()
    for index, color in enumerate(colors):
        selected = np.flatnonzero(codes == index)
        if not len(selected):
            continue
        xs = np.column_stack([x[selected], x[selected + 1], np.full(len(selected), np.nan)])
        ys = np.column_stack([y[selected], y[selected + 1], np.full(len(selected), np.nan)])
        figure.add_scatter(
            x=xs.ravel(),
            y=ys.ravel(),
            mode="lines",
            line=dict(color=color, width=width),
            hoverinfo="skip",
            showlegend=False,
        )


def circuit_map(
    frame: pd.DataFrame,
    layer_name: str = "Speed",
    cursor: int = 0,
    region: tuple[float, float] | None = None,
    height: int = 470,
) -> go.Figure:
    figure = go.Figure()
    figure.add_scatter(
        x=frame["x"],
        y=frame["y"],
        mode="lines",
        line=dict(color="#26374a", width=13),
        hoverinfo="skip",
        showlegend=False,
    )
    if layer_name == "Sections":
        labels = sorted(frame["cluster"].unique())
        palette = ["#728193" if label == -1 else CLUSTER_COLORS[label % 6] for label in labels]
        codes = np.searchsorted(labels, frame["cluster"].to_numpy()[:-1])
        _segments(figure, frame, codes, palette)
        for label, color in zip(labels, palette, strict=True):
            profile = frame.loc[frame["cluster"].eq(label), "profile"].iloc[0]
            figure.add_scatter(
                x=[None], y=[None], name=profile, mode="lines", line=dict(color=color, width=6)
            )
    else:
        layer = LAYERS[layer_name]
        low, high = _bounds(layer, frame[layer.column])
        if layer_name == "Brake":
            codes = frame["brake"].to_numpy()[:-1].astype(int)
            _segments(figure, frame, codes, layer.scale)
            for name, color in zip(["Released", "Applied"], layer.scale, strict=True):
                figure.add_scatter(
                    x=[None], y=[None], name=name, mode="lines", line=dict(color=color, width=6)
                )
        else:
            colors = sample_colorscale(layer.scale, np.linspace(0, 1, 32))
            values = frame[layer.column].to_numpy()
            midpoints = (values[:-1] + values[1:]) / 2
            codes = np.clip(np.round((midpoints - low) / (high - low) * 31), 0, 31).astype(int)
            _segments(figure, frame, codes, colors)
            colorbar = dict(
                orientation="h",
                title=dict(text=f"{layer_name} {layer.unit}".strip(), side="top"),
                len=0.64,
                thickness=8,
                y=-0.045,
                x=0.5,
                xanchor="center",
                outlinewidth=0,
                tickfont=dict(color=MUTED),
            )
            if layer_name == "Gear":
                colorbar["dtick"] = 1
            figure.add_scatter(
                x=[frame["x"].iloc[0]],
                y=[frame["y"].iloc[0]],
                mode="markers",
                marker=dict(
                    size=0,
                    color=[low],
                    colorscale=layer.scale,
                    cmin=low,
                    cmax=high,
                    showscale=True,
                    colorbar=colorbar,
                ),
                hoverinfo="skip",
                showlegend=False,
            )

    if region:
        subset = frame.loc[frame["distance"].between(*region)]
        figure.add_scatter(
            x=subset["x"],
            y=subset["y"],
            mode="lines",
            line=dict(color=INK, width=2, dash="dot"),
            hoverinfo="skip",
            showlegend=False,
        )
    values = frame[["distance", "speed", "throttle", "brake", "gear", "acceleration"]].copy()
    values["brake"] = values["brake"].map({True: "Applied", False: "Released"})
    if layer_name == "Sections":
        values["profile"] = frame["profile"]
    tooltip = (
        "%{customdata[0]:.0f} m · %{customdata[1]:.0f} km/h"
        "<br>Throttle %{customdata[2]:.0f}% · Gear %{customdata[4]}"
        "<br>Brake %{customdata[3]} · %{customdata[5]:+.1f} m/s²"
    )
    if layer_name == "Sections":
        tooltip += "<br>%{customdata[6]}"
    figure.add_scatter(
        x=frame["x"],
        y=frame["y"],
        mode="markers",
        marker=dict(size=12, opacity=0),
        customdata=values.to_numpy(),
        hovertemplate=tooltip + "<extra></extra>",
        showlegend=False,
    )
    start, point = frame.iloc[0], frame.iloc[cursor]
    figure.add_scatter(
        x=[start.x],
        y=[start.y],
        mode="markers+text",
        text=["Start / finish"],
        textposition="top center",
        textfont=dict(color=INK, size=12),
        marker=dict(size=9, color=INK, symbol="square", line=dict(color="#161e2a", width=2)),
        hoverinfo="skip",
        showlegend=False,
    )
    if cursor:
        figure.add_scatter(
            x=[point.x],
            y=[point.y],
            mode="markers",
            marker=dict(size=13, color=INK, line=dict(color="#151d29", width=3)),
            hoverinfo="skip",
            showlegend=False,
        )

    figure.update_xaxes(showticklabels=False, ticks="", nticks=10, fixedrange=True)
    figure.update_yaxes(
        showticklabels=False,
        ticks="",
        nticks=8,
        scaleanchor="x",
        scaleratio=1,
        fixedrange=True,
    )
    return _style(figure, height, dict(l=12, r=12, t=12, b=60))


def telemetry_chart(
    reference: LapTrace,
    comparison: LapTrace | None,
    channel: str,
    region: tuple[float, float],
    cursor_m: float | None = None,
) -> go.Figure:
    figure = go.Figure()
    base = reference.samples
    max_distance = base["distance"].iloc[-1]
    if channel == "Time delta" and comparison:
        figure.add_scatter(
            x=base["distance"],
            y=time_delta(reference, comparison),
            mode="lines",
            name=f"{comparison.driver} − {reference.driver}",
            line=dict(color=RIVAL, width=2),
            hovertemplate="%{x:.0f} m · %{y:+.3f} s<extra>%{fullData.name}</extra>",
        )
        ylabel = "Delta (s)"
    else:
        layer = LAYERS[channel]
        ylabel = f"{channel} ({layer.unit})" if layer.unit else channel
        for trace, color in ((reference, ACCENT), (comparison, RIVAL)):
            if trace is None:
                continue
            frame = trace.samples
            figure.add_scatter(
                x=frame["lap_fraction"] * max_distance,
                y=frame[layer.column].astype(float),
                name=trace.driver,
                mode="lines",
                line=dict(
                    color=color, width=2, shape="hv" if channel in {"Brake", "Gear"} else "linear"
                ),
                hovertemplate="%{x:.0f} m · %{y:.1f}<extra>%{fullData.name}</extra>",
            )
        if channel == "Brake":
            figure.update_yaxes(tickvals=[0, 1], ticktext=["Released", "Applied"])
    figure.update_xaxes(title="Distance along reference lap (m)", range=region)
    figure.update_yaxes(title=ylabel)
    if cursor_m is not None and region[0] <= cursor_m <= region[1]:
        figure.add_vline(x=cursor_m, line_color=MUTED, line_dash="dot", line_width=1)
    figure.update_layout(hovermode="x unified")
    return _style(figure, 310, dict(l=12, r=12, t=42, b=22))


def speed_distribution(reference: LapTrace, comparison: LapTrace | None = None) -> go.Figure:
    figure = go.Figure()
    for trace, color in ((reference, ACCENT), (comparison, RIVAL)):
        if trace is not None:
            figure.add_histogram(
                x=trace.samples["speed"],
                xbins=dict(start=0, end=420, size=15),
                histnorm="percent",
                name=trace.driver,
                marker_color=color,
                opacity=0.72,
                hovertemplate="%{x} km/h<br>%{y:.1f}% of samples<extra>%{fullData.name}</extra>",
            )
    figure.update_layout(barmode="overlay", bargap=0.12)
    figure.update_xaxes(title="Speed (km/h)")
    figure.update_yaxes(title="Samples (%)")
    return _style(figure, 310, dict(l=12, r=12, t=42, b=22))


def prediction_chart(predictions: pd.DataFrame, lap_id: str) -> go.Figure:
    frame = predictions.loc[predictions["lap_id"].eq(lap_id)]
    figure = go.Figure()
    for column, color in (("actual", ACCENT), ("predicted", RIVAL)):
        figure.add_scatter(
            x=frame["progress"] * 100,
            y=frame[column],
            mode="lines",
            name=column.capitalize(),
            line=dict(color=color, width=2),
            hovertemplate="%{x:.1f}% · %{y:.0f} km/h<extra>%{fullData.name}</extra>",
        )
    figure.update_xaxes(title="Position-derived lap progress (%)")
    figure.update_yaxes(title="Speed (km/h)")
    return _style(figure, 330, dict(l=12, r=12, t=42, b=22))


def static_circuit(trace: LapTrace, layer_name: str = "Speed") -> plt.Figure:
    frame = trace.samples
    layer = LAYERS[layer_name]
    values = frame[layer.column].astype(float)
    low, high = _bounds(layer, values)
    points = frame[["x", "y"]].to_numpy()
    segments = np.stack([points[:-1], points[1:]], axis=1)
    path = LineCollection(
        segments,
        cmap=LinearSegmentedColormap.from_list("telemetry", layer.scale),
        norm=Normalize(low, high),
        linewidth=3.8,
    )
    path.set_array((values.to_numpy()[:-1] + values.to_numpy()[1:]) / 2)
    figure, axes = plt.subplots(figsize=(8, 5), layout="constrained")
    axes.add_collection(path)
    axes.autoscale()
    axes.set_aspect("equal")
    axes.set_axis_off()
    axes.set_title(f"{trace.driver} · Lap {trace.number}")
    bar = figure.colorbar(path, ax=axes, orientation="horizontal", fraction=0.06, pad=0.04)
    bar.set_label(f"{layer_name} {layer.unit}".strip())
    if layer_name == "Brake":
        bar.set_ticks([0, 1], labels=["Released", "Applied"])
    return figure
