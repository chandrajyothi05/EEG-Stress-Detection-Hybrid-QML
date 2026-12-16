"""Plotly charts and pure data validators for backend-provided result fields."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from demo.ui.safety import validate_waveform

MAX_TOPOMAP_DIMENSION = 256


def probability_values(value: Any) -> list[float] | None:
    values = _finite_series(value)
    if values is None or not values or any(not 0 <= item <= 1 for item in values):
        return None
    return values


def vote_values(votes_rest: Any, votes_task: Any) -> tuple[int, int] | None:
    if (
        isinstance(votes_rest, bool)
        or not isinstance(votes_rest, int)
        or votes_rest < 0
        or isinstance(votes_task, bool)
        or not isinstance(votes_task, int)
        or votes_task < 0
    ):
        return None
    return votes_rest, votes_task


def quantum_values(z0: Any, z1: Any) -> tuple[list[float], list[float]] | None:
    values_z0 = _finite_series(z0)
    values_z1 = _finite_series(z1)
    if (
        values_z0 is None
        or values_z1 is None
        or not values_z0
        or len(values_z0) != len(values_z1)
    ):
        return None
    return values_z0, values_z1


def class_probability_values(mean_prob_task: Any) -> tuple[float, float] | None:
    if isinstance(mean_prob_task, bool) or not isinstance(mean_prob_task, (int, float)):
        return None
    try:
        task_probability = float(mean_prob_task)
    except OverflowError:
        return None
    if not math.isfinite(task_probability) or not 0 <= task_probability <= 1:
        return None
    return 1.0 - task_probability, task_probability


def band_power_values(
    value: Any,
) -> tuple[list[str], list[str], dict[str, list[float | None]]] | None:
    if not isinstance(value, Mapping) or not value:
        return None
    channels: dict[str, dict[str, float]] = {}
    for channel, raw_bands in value.items():
        if not isinstance(channel, str) or not isinstance(raw_bands, Mapping):
            return None
        channel_values: dict[str, float] = {}
        for band, raw_value in raw_bands.items():
            if not isinstance(band, str) or isinstance(raw_value, bool) or not isinstance(
                raw_value, (int, float)
            ):
                return None
            try:
                numeric = float(raw_value)
            except OverflowError:
                return None
            if not math.isfinite(numeric):
                return None
            channel_values[band] = numeric
        channels[channel] = channel_values
    if not channels or not any(channels.values()):
        return None

    channel_names = sorted(channels)
    band_names = sorted({band for values in channels.values() for band in values})
    series = {
        band: [channels[channel].get(band) for channel in channel_names]
        for band in band_names
    }
    return channel_names, band_names, series


def topomap_values(value: Any) -> dict[str, list[list[float]]]:
    if not isinstance(value, Mapping):
        return {}
    grids: dict[str, list[list[float]]] = {}
    for band in ("theta", "alpha", "beta"):
        matrix = _finite_matrix(value.get(band))
        if matrix is not None:
            grids[band] = matrix
    return grids


def probability_figure(values: Any) -> Any | None:
    probabilities = probability_values(values)
    if probabilities is None:
        return None
    go = _plotly()
    figure = go.Figure(
        go.Scatter(
            x=list(range(1, len(probabilities) + 1)),
            y=probabilities,
            mode="lines+markers",
            line={"color": "#8B7CF6", "width": 2},
            marker={"color": "#6D5BEA", "size": 8},
            hovertemplate="Window %{x}<br>Task-load probability %{y:.3f}<extra></extra>",
        )
    )
    figure.add_hline(y=0.5, line_dash="dash", line_color="#7C8AA5")
    figure.update_layout(
        **_dark_layout(),
        height=300,
        xaxis_title="Window",
        yaxis_title="Model probability (task load)",
        yaxis={"range": [0, 1]},
        showlegend=False,
    )
    return figure


def class_probability_figure(mean_prob_task: Any) -> Any | None:
    probabilities = class_probability_values(mean_prob_task)
    if probabilities is None:
        return None
    rest_probability, task_probability = probabilities
    go = _plotly()
    figure = go.Figure(
        go.Bar(
            x=[rest_probability, task_probability],
            y=["Rest", "Task load (workload proxy)"],
            orientation="h",
            marker_color=["#7C8AA5", "#8B7CF6"],
            text=[f"{rest_probability:.1%}", f"{task_probability:.1%}"],
            textposition="auto",
        )
    )
    figure.update_layout(
        **_dark_layout(),
        height=165,
        margin={"l": 10, "r": 10, "t": 5, "b": 5},
        xaxis={"range": [0, 1], "visible": False},
    )
    return figure


def vote_figure(votes_rest: Any, votes_task: Any) -> Any | None:
    counts = vote_values(votes_rest, votes_task)
    if counts is None:
        return None
    rest, task = counts
    go = _plotly()
    figure = go.Figure(
        go.Bar(
            x=[rest, task],
            y=["Rest", "Task load (workload proxy)"],
            orientation="h",
            marker_color=["#7C8AA5", "#8B7CF6"],
            text=[str(rest), str(task)],
            textposition="auto",
        )
    )
    figure.update_layout(
        **_dark_layout(),
        height=170,
        margin={"l": 10, "r": 10, "t": 5, "b": 5},
        xaxis_title="Window votes",
    )
    return figure


def quantum_figure(z0: Any, z1: Any) -> Any | None:
    paired = quantum_values(z0, z1)
    if paired is None:
        return None
    values_z0, values_z1 = paired
    go = _plotly()
    figure = go.Figure(
        go.Scatter(
            x=values_z0,
            y=values_z1,
            mode="markers",
            marker={
                "color": list(range(1, len(values_z0) + 1)),
                "colorscale": [[0, "#6D5BEA"], [1, "#B8AEFF"]],
                "size": 10,
                "showscale": True,
                "colorbar": {"title": "Window"},
            },
            hovertemplate="Window %{marker.color}<br><Z0> %{x:.3f}"
            "<br><Z1> %{y:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        **_dark_layout(),
        height=300,
        xaxis_title="<Z0>",
        yaxis_title="<Z1>",
    )
    return figure


def waveform_figure(value: Any) -> Any:
    time_s, channels = validate_waveform(value)
    go = _plotly()
    figure = go.Figure()
    for channel, samples in channels.items():
        figure.add_trace(
            go.Scattergl(
                x=time_s,
                y=samples,
                mode="lines",
                name=channel,
                line={"width": 1},
            )
        )
    figure.update_layout(
        **_dark_layout(),
        height=360,
        xaxis_title="Time (s)",
        yaxis_title="Signal amplitude (API units)",
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def band_power_figure(value: Any) -> Any | None:
    data = band_power_values(value)
    if data is None:
        return None
    channels, bands, series = data
    go = _plotly()
    figure = go.Figure()
    for band in bands:
        figure.add_trace(go.Bar(name=band, x=channels, y=series[band]))
    figure.update_layout(
        **_dark_layout(),
        barmode="group",
        height=340,
        xaxis_title="Channel",
        yaxis_title="Band power (API units)",
    )
    return figure


def topomap_figures(value: Any) -> dict[str, Any]:
    grids = topomap_values(value)
    go = _plotly()
    figures = {}
    for band, grid in grids.items():
        figure = go.Figure(go.Heatmap(z=grid, colorscale="Viridis"))
        figure.update_layout(
            **_dark_layout(),
            height=300,
            title=band.capitalize(),
            xaxis={"visible": False},
            yaxis={"visible": False, "scaleanchor": "x"},
        )
        figures[band] = figure
    return figures


def _finite_series(value: Any) -> list[float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    values = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        try:
            numeric = float(item)
        except OverflowError:
            return None
        if not math.isfinite(numeric):
            return None
        values.append(numeric)
    return values


def _finite_matrix(value: Any) -> list[list[float]] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    if not value or len(value) > MAX_TOPOMAP_DIMENSION:
        return None
    matrix = []
    expected_width: int | None = None
    for row in value:
        values = _finite_series(row)
        if (
            values is None
            or not values
            or len(values) > MAX_TOPOMAP_DIMENSION
            or (expected_width is not None and len(values) != expected_width)
        ):
            return None
        expected_width = len(values)
        matrix.append(values)
    return matrix


def _plotly():
    import plotly.graph_objects as go

    return go


def _dark_layout() -> dict[str, Any]:
    return {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(13,20,38,.85)",
        "margin": {"l": 30, "r": 20, "t": 25, "b": 35},
    }
