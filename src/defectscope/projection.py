"""Project bulk 3D structures along low-index zone axes."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_ZONE_AXES: Tuple[str, ...] = ("001", "010", "100", "110", "101", "011", "111")


def parse_zone_axis(value: str | Sequence[int]) -> Tuple[int, int, int]:
    if isinstance(value, str):
        text = value.strip().strip("[]()")
        if "," in text:
            parts = [p for p in text.split(",") if p.strip()]
        elif text.startswith("-") or text.isdigit():
            parts = list(text)
        else:
            parts = [p for p in text.split() if p]
        if len(parts) != 3:
            raise ValueError(f"zone axis must have three indices, got {value!r}")
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    if len(value) != 3:
        raise ValueError(f"zone axis must have three indices, got {value!r}")
    return tuple(int(p) for p in value)  # type: ignore[return-value]


def _supercell_repeats(structure: Any, field_angstrom: float,
                       max_repeats: int = 12) -> int:
    lengths = [float(x) for x in structure.lattice.abc]
    if not lengths:
        return 1
    repeats = int(math.ceil(field_angstrom / max(min(lengths), 1e-6))) + 2
    return max(1, min(max_repeats, repeats))


def _zone_frame(lattice_matrix: np.ndarray, zone: Tuple[int, int, int]
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    direction = np.asarray(zone, dtype=float) @ lattice_matrix
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        raise ValueError("zone axis has zero Cartesian length")
    d = direction / norm
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(d, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, ref)
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(d, np.array([1.0, 0.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    e2 = e2 / np.linalg.norm(e2)
    return d, e1, e2


def _column_weights(structure: Any, mode: str) -> List[float]:
    mode = (mode or "HAADF").upper()
    if mode in {"HAADF", "ADF", "Z"}:
        return [float(site.specie.Z) ** 1.7 for site in structure]
    return [1.0 for _ in structure]


def project_structure(
        structure: Any,
        zone_axis: str | Sequence[int] = "001",
        pixel_size_angstrom: float = 0.1,
        shape: Tuple[int, int] = (256, 256),
        *,
        imaging_mode: str = "HAADF",
        psf_sigma_angstrom: float = 0.65,
        max_repeats: int = 12,
) -> Dict[str, Any]:
    """Render a simple atomic-column projection for one zone axis.

    This is a geometric/column-intensity baseline, not a full multislice
    simulation.  It is deliberately replaceable by an abTEM backend later.
    """
    if pixel_size_angstrom <= 0:
        raise ValueError("pixel_size_angstrom must be positive")
    zone = parse_zone_axis(zone_axis)
    h, w = int(shape[0]), int(shape[1])
    field = max(h, w) * float(pixel_size_angstrom)
    repeats = _supercell_repeats(structure, field, max_repeats=max_repeats)
    cell = structure.copy()
    if repeats > 1:
        cell.make_supercell([repeats, repeats, repeats])
    d, e1, e2 = _zone_frame(np.asarray(structure.lattice.matrix, dtype=float), zone)
    cart = np.asarray(cell.cart_coords, dtype=float)
    xy = np.column_stack([cart @ e1, cart @ e2])
    xy = xy - xy.mean(axis=0)
    weights = np.asarray(_column_weights(cell, imaging_mode), dtype=float)

    half_w = 0.5 * w * pixel_size_angstrom
    half_h = 0.5 * h * pixel_size_angstrom
    mask = ((np.abs(xy[:, 0]) <= half_w + 2 * pixel_size_angstrom)
            & (np.abs(xy[:, 1]) <= half_h + 2 * pixel_size_angstrom))
    xy = xy[mask]
    weights = weights[mask]
    if len(xy) == 0:
        return {
            "image": np.zeros((h, w), dtype=np.float32),
            "zone_axis": list(zone),
            "repeats": repeats,
            "n_columns": 0,
            "columns": [],
        }

    # Merge atoms lying on top of each other into one projected column.
    keys: Dict[Tuple[int, int], float] = {}
    coords: Dict[Tuple[int, int], List[float]] = {}
    for (x, y), weight in zip(xy, weights):
        key = (int(round(x * 1000.0)), int(round(y * 1000.0)))
        keys[key] = keys.get(key, 0.0) + float(weight)
        coords.setdefault(key, [float(x), float(y)])
    columns = [
        {"xy": coords[key], "weight": float(keys[key])}
        for key in keys
    ]

    image = np.zeros((h, w), dtype=float)
    for col in columns:
        x, y = col["xy"]
        px = (x + half_w) / pixel_size_angstrom
        py = (y + half_h) / pixel_size_angstrom
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            image[iy, ix] += col["weight"]
    sigma_px = max(0.25, psf_sigma_angstrom / pixel_size_angstrom)
    image = gaussian_filter(image, sigma=sigma_px, mode="constant")
    if image.max() > 0:
        image = image / image.max()
    return {
        "image": image.astype(np.float32),
        "zone_axis": list(zone),
        "repeats": repeats,
        "n_columns": len(columns),
        "columns": columns,
    }
