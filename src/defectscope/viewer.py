"""Interactive 3D structure view for the Streamlit front-end."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def load_siren_ghosts(
        siren_output: Optional[str | Path],
        structure: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Parse Va vacancy ghost rows from a SIREN extxyz output.

    SIREN adds extra rows with species ``Va`` at empty ideal sites.  Their
    fractional coordinates are preserved when re-expressed in the viewer
    structure's lattice, so they mark the same vacancy sites in the 3D view.
    """
    if not siren_output:
        return []
    path = Path(siren_output)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) < 2:
            return []
        try:
            count = int(lines[0].split()[0])
        except Exception:
            return []
        comment = lines[1]
        match = re.search(r'Lattice="([^"]+)"', comment)
        cell = None
        if match:
            values = [float(value) for value in match.group(1).split()]
            if len(values) == 9:
                cell = np.asarray(values, dtype=float).reshape(3, 3)
        origin = np.zeros(3)
        origin_match = re.search(r'Origin="([^"]+)"', comment)
        if origin_match:
            values = [float(value) for value in origin_match.group(1).split()]
            if len(values) == 3:
                origin = np.asarray(values, dtype=float)
        inv_cell = np.linalg.inv(cell) if cell is not None else None
        ghosts: List[Dict[str, Any]] = []
        for line in lines[2:2 + count]:
            parts = line.split()
            if len(parts) < 4:
                continue
            if parts[0] not in {"Va", "VAC", "vac"}:
                continue
            position = np.asarray(
                [float(parts[1]), float(parts[2]), float(parts[3])],
                dtype=float)
            if inv_cell is not None:
                fractional = (position - origin) @ inv_cell
                fractional = np.mod(fractional, 1.0)
            elif structure is not None:
                fractional = np.asarray(
                    structure.lattice.get_fractional_coords(position),
                    dtype=float)
            else:
                fractional = np.zeros(3)
            if structure is not None:
                cartesian = structure.lattice.get_cartesian_coords(fractional)
            else:
                cartesian = position
            ghosts.append({
                "label": "Va",
                "abc": [float(x) for x in fractional],
                "xyz": [float(x) for x in cartesian],
                "defect_type": parts[4] if len(parts) > 4 else "vacancy",
                "defect_id": parts[5] if len(parts) > 5 else None,
            })
        return ghosts
    except Exception:
        return []


def structure_figure(
        cif_path: str | Path,
        *,
        height: int = 520,
        siren_output: Optional[str | Path] = None,
) -> go.Figure:
    structure = load_structure(cif_path)
    ghosts = load_siren_ghosts(siren_output, structure)
    if len(structure) <= 20 and not ghosts:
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

    if ghosts:
        ghost_xyz = np.asarray([ghost["xyz"] for ghost in ghosts], dtype=float)
        fig.add_trace(go.Scatter3d(
            x=ghost_xyz[:, 0], y=ghost_xyz[:, 1], z=ghost_xyz[:, 2],
            mode="markers",
            name="Va 空位",
            marker=dict(
                symbol="circle-open",
                size=11,
                color="#ffffff",
                opacity=1.0,
                line=dict(width=2.5, color="#333333"),
            ),
            text=["Va 空位"] * len(ghosts),
            hovertemplate=(
                "Va 空位<br>x=%{x:.2f} Å<br>y=%{y:.2f} Å<br>z=%{z:.2f} Å"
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


def _matterviz_structure(
        cif_path: str | Path,
        *,
        siren_output: Optional[str | Path] = None,
) -> Dict[str, Any]:
    structure = load_structure(cif_path)
    ghosts = load_siren_ghosts(siren_output, structure)
    if len(structure) <= 20 and not ghosts:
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
    if ghosts:
        for ghost in ghosts:
            sites.append({
                "species": [{"element": "Va", "occu": 1.0}],
                "abc": [float(x) for x in ghost["abc"]],
                "xyz": [float(x) for x in ghost["xyz"]],
                "label": "Va",
                "properties": {
                    "vacancy": True,
                    "ghost": True,
                    "defect_type": ghost.get("defect_type", "vacancy"),
                },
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


def matterviz_html(
        cif_path: str | Path,
        *,
        height: int = 560,
        siren_output: Optional[str | Path] = None,
) -> str:
    """Return an HTML fragment that embeds MatterViz's mv-structure element."""
    structure_payload = _matterviz_structure(
        cif_path, siren_output=siren_output)
    payload = json.dumps(structure_payload, ensure_ascii=False)
    lattice = structure_payload.get("lattice") or {}
    max_extent = max(
        float(lattice.get(key, 0.0) or 0.0) for key in ("a", "b", "c"))
    # Keep the apparent sphere size consistent across cells: a structure
    # stored in pixel-relative units or a large supercell otherwise makes a
    # fixed atom radius look tiny when the camera fits the whole cell.
    atom_radius = min(
        15.0, max(0.7, 0.7 * max_extent / 50.0)) if max_extent > 0 else 0.7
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
  if (viewer) {{
    viewer.scene_props = {{atom_radius: {atom_radius:.3f}}};
    viewer.structure = data;
  }}
</script>
"""
