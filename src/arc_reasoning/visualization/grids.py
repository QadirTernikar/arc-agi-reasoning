"""Discrete grid rendering for explorers and notebooks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

PALETTE2 = (
    "#000000",
    "#0074d9",
    "#ff4136",
    "#2ecc40",
    "#ffdc00",
    "#aaaaaa",
    "#f012be",
    "#ff851b",
    "#7fdbff",
    "#870c25",
)
# Official 4-bit ARC-AGI-3 frame palette.
PALETTE3 = (
    "#ffffff",
    "#cccccc",
    "#999999",
    "#666666",
    "#333333",
    "#000000",
    "#e53aa3",
    "#ff7bcc",
    "#f93c31",
    "#1e93ff",
    "#88d8f1",
    "#ffdc00",
    "#ff851b",
    "#921231",
    "#4fcc30",
    "#a356d6",
)


def figure(
    value: Sequence[Sequence[int]],
    title: str = "",
    interactive_game: bool = False,
    outlines: Sequence[Any] = (),
) -> go.Figure:
    palette = PALETTE3 if interactive_game else PALETTE2
    scale = [(edge / len(palette), color) for i, color in enumerate(palette) for edge in (i, i + 1)]
    fig = go.Figure(
        go.Heatmap(
            z=value,
            zmin=-0.5,
            zmax=len(palette) - 0.5,
            colorscale=scale,
            showscale=False,
            xgap=1,
            ygap=1,
            hovertemplate="row %{y}, column %{x}, color %{z}<extra></extra>",
        )
    )
    for item in outlines:
        r, c, bottom, right = item.box
        fig.add_shape(
            type="rect",
            x0=c - 0.5,
            x1=right - 0.5,
            y0=r - 0.5,
            y1=bottom - 0.5,
            line={"color": "#ffffff", "width": 2, "dash": "dot"},
        )
    fig.update_yaxes(autorange="reversed", scaleanchor="x", visible=False)
    fig.update_xaxes(visible=False)
    fig.update_layout(
        title=title,
        height=240,
        margin={"l": 4, "r": 4, "t": 42, "b": 4},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
