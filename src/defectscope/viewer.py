"""Interactive 3D structure view for the Streamlit front-end."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import plotly.graph_objects as go

from .candidates import load_structure

_PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
]


def _box_edges(cell: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a, b, c = cell[0], cell[1], cell[2]
    corners = np.array([
        [0, 0, 0], a, b, c, a + b, a + c, b + c, a + b + c,
    ], dtype=float)
    pairs = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    return corners, np.asarray(pairs, dtype=int)


def structure_figure(cif_path: str | Path, *, height: int = 520) -> go.Figure:
    structure = load_structure(cif_path)
    if len(structure) <= 20:
        structure = structure.copy()
        structure.make_supercell([2, 2, 2])
    coords = np.asarray(structure.cart_coords, dtype=float)
    species = [str(site.specie.symbol) for site in structure]
    unique = sorted(set(species))
    colors = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(unique)}

    fig = go.Figure()
    marker_size = 8 if len(structure) < 80 else 5
    for name in unique:
        idx = [i for i, value in enumerate(species) if value == name]
        xyz = coords[idx]
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="markers",
            name=name,
            marker=dict(
                size=marker_size,
                color=colors[name],
                opacity=0.95,
                line=dict(width=0.6, color="#202020"),
            ),
            text=[name] * len(idx),
            hovertemplate=(
                "%{text}<br>x=%{x:.2f} Å<br>y=%{y:.2f} Å<br>z=%{z:.2f} Å"
                "<extra></extra>"
            ),
        ))

    corners, pairs = _box_edges(np.asarray(structure.lattice.matrix, dtype=float))
    xs, ys, zs = [], [], []
    for i, j in pairs:
        xs.extend([corners[i, 0], corners[j, 0], None])
        ys.extend([corners[i, 1], corners[j, 1], None])
        zs.extend([corners[i, 2], corners[j, 2], None])
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode="lines",
        showlegend=False,
        hoverinfo="skip",
        line=dict(color="#888888", width=2),
    ))

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=0.0, xanchor="left", x=0.0),
        scene=dict(
            aspectmode="data",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
        ),
    )
    return fig


def _matterviz_structure(cif_path: str | Path) -> Dict[str, Any]:
    structure = load_structure(cif_path)
    if len(structure) <= 20:
        structure = structure.copy()
        structure.make_supercell([2, 2, 2])
    lat = structure.lattice
    sites = []
    for site in structure:
        species = [
            {"element": str(element), "occu": float(occupancy)}
            for element, occupancy in site.species.items()
            if float(occupancy) > 0
        ]
        sites.append({
            "species": species,
            "abc": [float(x) for x in site.frac_coords],
            "xyz": [float(x) for x in site.coords],
            "label": str(site.label),
            "properties": {},
        })
    return {
        "lattice": {
            "matrix": np.asarray(lat.matrix, dtype=float).tolist(),
            "pbc": [bool(x) for x in getattr(structure, "pbc", lat.pbc)],
            "a": float(lat.a),
            "b": float(lat.b),
            "c": float(lat.c),
            "alpha": float(lat.alpha),
            "beta": float(lat.beta),
            "gamma": float(lat.gamma),
            "volume": float(lat.volume),
        },
        "sites": sites,
        "properties": {},
    }


def matterviz_html(cif_path: str | Path, *, height: int = 560) -> str:
    """Return an HTML fragment that embeds MatterViz's mv-structure element."""
    import json

    payload = json.dumps(_matterviz_structure(cif_path), ensure_ascii=False)
    return f"""
<div style="height:{height}px;width:100%;">
  <mv-structure id="defectscope-matterviz"
    style="display:block;width:100%;height:{height}px;"></mv-structure>
</div>
<script type="module">
  import 'https://cdn.jsdelivr.net/npm/matterviz@0.12.0/dist/elements/matterviz-elements.js';
  const data = {payload};
  await customElements.whenDefined('mv-structure');
  const viewer = document.getElementById('defectscope-matterviz');
  if (viewer) viewer.structure = data;
</script>
"""
