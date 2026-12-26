"""Build a full-field observed crystal structure from a 2D STEM image.

The image's 2D lattice (from FFT reciprocal peaks) defines the periodic ideal
sites.  The largest lattice-commensurate supercell that fits inside the field
of view becomes one large simulation cell.  Each ideal site is matched to a
detected atomic column: matched sites contribute an atom at the measured
column position, while unmatched sites are left empty (observed missing
columns).  When a matched reference projection is supplied, its projected
lattice and multi-element basis define the ideal sites and species; the
observed atom positions and occupancies still come from the image.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max

_SPECIES_PALETTE = [
    (78, 121, 167), (242, 142, 43), (225, 87, 89), (118, 183, 178),
    (89, 161, 79), (237, 201, 72), (176, 122, 161), (255, 157, 167),
    (156, 117, 95), (186, 176, 172),
]


def _atomic_number(symbol: str) -> int:
    try:
        from ase.data import atomic_numbers
        return int(atomic_numbers[symbol])
    except Exception:
        return 0


def _species_weight(symbol: str) -> float:
    number = _atomic_number(symbol)
    return float(number) ** 1.7 if number > 0 else 1.0


def _largest_valid_rectangle(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Largest all-True axis-aligned rectangle of a small boolean grid."""
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    best = 0
    best_box: Optional[Tuple[int, int, int, int]] = None
    for r in range(rows):
        heights = np.where(mask[r], heights + 1, 0)
        stack: List[Tuple[int, int]] = []
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0
            start = c
            while stack and stack[-1][1] > h:
                s, h0 = stack.pop()
                points = h0 * (c - s)
                if points > best:
                    best = points
                    best_box = (r - h0 + 1, r + 1, s, c)
                start = s
            stack.append((start, h))
    return best_box


def _subpixel_peaks(
        prepared: np.ndarray,
        min_distance: int,
        threshold_rel: float,
) -> Tuple[np.ndarray, np.ndarray]:
    coords = peak_local_max(
        prepared,
        min_distance=max(2, int(min_distance)),
        threshold_rel=float(threshold_rel),
        exclude_border=False,
        num_peaks=6000,
    )
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=float), np.zeros(0, dtype=float)
    xy = np.column_stack([coords[:, 1], coords[:, 0]]).astype(float)
    intensity = np.asarray(
        prepared[coords[:, 0], coords[:, 1]], dtype=float)
    radius = max(1.0, 0.22 * float(min_distance) / 0.45)
    height, width = prepared.shape
    out = xy.copy()
    for index, (x, y) in enumerate(xy):
        x0 = max(0, int(math.floor(x - radius)))
        x1 = min(width, int(math.ceil(x + radius)) + 1)
        y0 = max(0, int(math.floor(y - radius)))
        y1 = min(height, int(math.ceil(y + radius)) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        if not inside.any():
            continue
        sub = prepared[y0:y1, x0:x1].astype(float)
        floor = float(np.percentile(sub[inside], 20.0))
        weight = np.where(inside, np.maximum(sub - floor, 0.0), 0.0)
        total = float(weight.sum())
        if total > 0:
            out[index, 0] = float((xx * weight).sum() / total)
            out[index, 1] = float((yy * weight).sum() / total)
    return out, intensity


def _refine_lattice(
        peaks: np.ndarray,
        intensities: np.ndarray,
        vectors: np.ndarray,
        spacing: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Iteratively fit lattice vectors and origin to detected columns."""
    if len(peaks) < 3:
        return None
    V = np.asarray(vectors, dtype=float).copy()
    if abs(float(np.linalg.det(V))) < 1e-12:
        return None
    if np.linalg.det(V) < 0:
        V[:, 1] *= -1.0
    weights = intensities / max(float(intensities.max()), 1e-12)
    frac = np.linalg.solve(V, peaks.T).T
    phase = np.angle(
        (np.exp(2j * np.pi * frac) * weights[:, None]).sum(axis=0)
        / max(float(weights.sum()), 1e-12)
    ) / (2.0 * np.pi)
    origin = V @ phase
    for _ in range(12):
        frac = np.linalg.solve(V, (peaks - origin).T).T
        lattice_index = np.rint(frac)
        residual = peaks - origin - lattice_index @ V.T
        distance = np.linalg.norm(residual, axis=1)
        inliers = distance < 0.24 * spacing
        if int(inliers.sum()) < 3:
            return None
        rows: List[List[float]] = []
        rhs: List[float] = []
        for (x, y), (n1, n2) in zip(peaks[inliers], lattice_index[inliers]):
            rows.append([1.0, 0.0, n1, 0.0, n2, 0.0])
            rhs.append(float(x))
            rows.append([0.0, 1.0, 0.0, n1, 0.0, n2])
            rhs.append(float(y))
        solution = np.linalg.lstsq(
            np.asarray(rows), np.asarray(rhs), rcond=None)[0]
        new_origin = np.array([solution[0], solution[1]])
        new_V = np.column_stack(
            [[solution[2], solution[3]], [solution[4], solution[5]]])
        if abs(float(np.linalg.det(new_V))) < 1e-12:
            break
        change = max(
            float(np.abs(new_V - V).max()),
            float(np.abs(new_origin - origin).max()),
        )
        V, origin = new_V, new_origin
        if change < 1e-9:
            break
    if np.linalg.det(V) < 0:
        V[:, 1] *= -1.0
    final_frac = np.linalg.solve(V, (peaks - origin).T).T
    final_index = np.rint(final_frac)
    final_resid = np.linalg.norm(
        peaks - origin - final_index @ V.T, axis=1)
    inlier_mask = final_resid < 0.24 * spacing
    if int(inlier_mask.sum()) < 3:
        return None
    return V, origin, float(np.median(final_resid[inlier_mask]))


def analyze_columns(
        prepared: np.ndarray,
        image_lattice: Optional[Dict[str, Any]],
        pixel_size_angstrom: Optional[float],
        *,
        threshold_rel: float = 0.15,
) -> Dict[str, Any]:
    """Detect columns and refine the image 2D lattice in pixel coordinates."""
    if image_lattice is None:
        return {"ok": False, "reason": "no 2D image lattice was detected"}
    if prepared.ndim != 2 or min(prepared.shape) < 8:
        return {"ok": False, "reason": "image is too small for column analysis"}
    height, width = prepared.shape
    pixel_size = (
        float(pixel_size_angstrom)
        if pixel_size_angstrom is not None and pixel_size_angstrom > 0
        else None
    )
    scale = pixel_size if pixel_size is not None else 1.0
    unit = "angstrom" if pixel_size is not None else "pixel"
    try:
        vectors = np.asarray(image_lattice["vectors"], dtype=float)
    except Exception:
        return {"ok": False, "reason": "image lattice has no usable vectors"}
    if vectors.shape != (2, 2):
        return {"ok": False, "reason": "image lattice vectors must be 2x2"}
    lattice_unit = str(image_lattice.get("unit", "pixel"))
    V_px = vectors / scale if lattice_unit == "angstrom" else vectors.copy()
    spacing = float(np.min(np.linalg.norm(V_px, axis=0)))
    if not np.isfinite(spacing) or spacing < 3.0:
        return {
            "ok": False,
            "reason": (
                "2D lattice period is too small in pixels for column "
                "detection; check the image scale"),
        }
    if abs(float(np.linalg.det(V_px))) < 1e-9:
        return {"ok": False, "reason": "image lattice is singular"}
    peaks, intensities = _subpixel_peaks(
        prepared,
        min_distance=int(round(0.45 * spacing)),
        threshold_rel=threshold_rel,
    )
    if len(peaks) < 3:
        return {"ok": False, "reason": "no atomic columns were detected"}
    refined = _refine_lattice(peaks, intensities, V_px, spacing)
    if refined is None:
        return {"ok": False, "reason": "could not fit a consistent 2D lattice"}
    V, origin, lattice_residual = refined
    spacing = float(np.min(np.linalg.norm(V, axis=0)))
    if spacing < 3.0:
        return {"ok": False, "reason": "refined 2D lattice period is too small"}
    return {
        "ok": True,
        "prepared": prepared,
        "height": int(height),
        "width": int(width),
        "unit": unit,
        "pixel_size_angstrom": pixel_size,
        "scale": scale,
        "V_px": V,
        "origin_px": origin,
        "spacing_px": spacing,
        "peaks_px": peaks,
        "peak_intensities": intensities,
        "lattice_residual_px": float(lattice_residual),
    }


def _find_large_cell(
        V: np.ndarray,
        origin: np.ndarray,
        shape: Tuple[int, int],
        margin: float,
        max_sites: int,
) -> Optional[Dict[str, Any]]:
    """Pick the lattice-aligned supercell covering the most image sites."""
    height, width = shape
    corners = np.array([
        [margin, margin],
        [width - margin, margin],
        [margin, height - margin],
        [width - margin, height - margin],
    ], dtype=float)
    best: Optional[Tuple[Tuple[int, int], Dict[str, Any]]] = None
    for m11, m12, m21, m22 in itertools.product(range(-3, 4), repeat=4):
        det = int(round(m11 * m22 - m12 * m21))
        if det <= 0 or det > 8:
            continue
        if math.gcd(abs(m11), abs(m21)) != 1:
            continue
        if math.gcd(abs(m12), abs(m22)) != 1:
            continue
        M = np.array([[m11, m12], [m21, m22]], dtype=int)
        U = V @ M[:, 0]
        W = V @ M[:, 1]
        Vc = np.column_stack([U, W])
        if abs(float(np.linalg.det(Vc))) < 1e-12:
            continue
        f = np.linalg.solve(Vc, (corners - origin).T).T
        p_lo, p_hi = int(np.floor(f[:, 0].min())) - 1, int(np.ceil(f[:, 0].max())) + 1
        q_lo, q_hi = int(np.floor(f[:, 1].min())) - 1, int(np.ceil(f[:, 1].max())) + 1
        if (p_hi - p_lo + 1) > 400 or (q_hi - q_lo + 1) > 400:
            continue
        s1, s2 = np.meshgrid(
            np.arange(p_lo, p_hi + 1), np.arange(q_lo, q_hi + 1),
            indexing="ij")
        xy = origin + np.stack([s1.ravel(), s2.ravel()], axis=1) @ Vc.T
        mask = (
            (xy[:, 0] > margin) & (xy[:, 0] < width - margin)
            & (xy[:, 1] > margin) & (xy[:, 1] < height - margin)
        ).reshape(s1.shape)
        box = _largest_valid_rectangle(mask)
        if box is None:
            continue
        r0, r1, c0, c1 = box
        np_cells = r1 - r0 - 1
        nq_cells = c1 - c0 - 1
        if np_cells < 1 or nq_cells < 1:
            continue
        n_sites = int(np_cells * nq_cells * det)
        key = (n_sites, -det)
        if best is None or key > best[0]:
            best = (key, {
                "M": M,
                "det": det,
                "U": U,
                "W": W,
                "p0": int(p_lo + r0),
                "q0": int(q_lo + c0),
                "np": int(np_cells),
                "nq": int(nq_cells),
                "n_sites": n_sites,
            })
    if best is None:
        return None
    cell = best[1]
    if cell["n_sites"] > int(max_sites):
        det = int(cell["det"])
        factor = math.sqrt(float(max_sites) / float(cell["n_sites"]))
        cell["np"] = max(1, int(cell["np"] * factor))
        cell["nq"] = max(1, int(cell["nq"] * factor))
        while cell["np"] * cell["nq"] * det > int(max_sites):
            if cell["np"] >= cell["nq"] and cell["np"] > 1:
                cell["np"] -= 1
            elif cell["nq"] > 1:
                cell["nq"] -= 1
            else:
                break
        cell["n_sites"] = int(cell["np"] * cell["nq"] * det)
    return cell


def _resolve_species(
        elements: Sequence[str],
        composition: Optional[str],
) -> Tuple[str, bool]:
    symbols: List[str] = []
    if composition:
        try:
            from pymatgen.core import Composition, Element
            parsed = Composition(composition)
            for element in parsed.elements:
                symbol = str(Element(str(element)).symbol)
                if symbol and symbol not in symbols:
                    symbols.append(symbol)
        except Exception:
            symbols = []
    if not symbols:
        try:
            from pymatgen.core import Element
            for value in elements:
                text = str(value).strip()
                if not text:
                    continue
                symbol = str(Element(text).symbol)
                if symbol and symbol not in symbols:
                    symbols.append(symbol)
        except Exception:
            symbols = [str(x).strip() for x in elements if str(x).strip()]
    if not symbols:
        return "C", True
    return symbols[0], False


def _draw_overlay(
        image: np.ndarray,
        sites_px: np.ndarray,
        occupied: np.ndarray,
        offsets: np.ndarray,
        corner: np.ndarray,
        cell_a: np.ndarray,
        cell_b: np.ndarray,
        spacing: float,
        path: Path,
        *,
        colors: Optional[Sequence[Tuple[int, int, int]]] = None,
) -> None:
    base = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
    canvas = Image.fromarray(np.uint8(base * 255.0)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    c0 = corner
    c1 = corner + cell_a
    c2 = corner + cell_b
    c3 = corner + cell_a + cell_b
    draw.line([tuple(c0), tuple(c1), tuple(c3), tuple(c2), tuple(c0)],
              fill=(80, 230, 120), width=1)
    for index, (x, y) in enumerate(sites_px):
        if not occupied[index]:
            color = (255, 70, 70)
            radius = 4
        elif offsets[index] > 0.25 * spacing:
            color = (255, 170, 40)
            radius = 3
        else:
            color = (
                colors[index] if colors is not None and index < len(colors)
                else (80, 160, 255))
            radius = 2
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            outline=color, width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _enumerate_cell_origins(
        V: np.ndarray,
        origin: np.ndarray,
        corner: np.ndarray,
        cell_xy: np.ndarray,
        cell_inv: np.ndarray,
        expected_cells: int,
) -> Tuple[np.ndarray, np.ndarray]:
    corners = np.array([
        corner,
        corner + cell_xy[:, 0],
        corner + cell_xy[:, 1],
        corner + cell_xy[:, 0] + cell_xy[:, 1],
    ])
    lattice_corners = np.linalg.solve(
        V, (corners - origin).T).T
    lo = np.floor(lattice_corners.min(axis=0)).astype(int) - 2
    hi = np.ceil(lattice_corners.max(axis=0)).astype(int) + 2
    n1, n2 = np.meshgrid(
        np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1),
        indexing="ij")
    lattice_index = np.stack([n1.ravel(), n2.ravel()], axis=1)
    lattice_pos = origin + lattice_index @ V.T
    frac_raw = (lattice_pos - corner) @ cell_inv
    tol = 1e-7
    inside = (
        (frac_raw[:, 0] >= -tol) & (frac_raw[:, 0] < 1.0 - tol)
        & (frac_raw[:, 1] >= -tol) & (frac_raw[:, 1] < 1.0 - tol)
    )
    origins = lattice_pos[inside]
    origin_frac = np.clip(
        frac_raw[inside], 0.0, np.nextafter(1.0, 0.0))
    indices = lattice_index[inside]
    if len(origins) != expected_cells:
        raise ValueError(
            f"cell-origin count mismatch ({len(origins)} vs {expected_cells})")
    return origins, origin_frac, indices


def _default_template(species: str) -> Dict[str, Any]:
    return {
        "columns": [
            {
                "xy_frac": [0.0, 0.0],
                "dominant_species": species,
                "species_counts": {species: 1.0},
                "species_weights": {species: _species_weight(species)},
                "weight": _species_weight(species),
                "detect": True,
                "modes": [{"species": species, "z_frac": 0.0}],
            }
        ],
        "n_modes": 1,
    }


def build_observed_structure(
        prepared: np.ndarray,
        image_lattice: Optional[Dict[str, Any]],
        pixel_size_angstrom: Optional[float],
        *,
        elements: Sequence[str] = (),
        composition: Optional[str] = None,
        output_dir: Optional[str | Path] = None,
        stem: str = "observed_structure",
        max_sites: int = 2400,
        threshold_rel: float = 0.15,
        template: Optional[Dict[str, Any]] = None,
        analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return an image-derived large-cell structure and its metadata."""
    if analysis is None:
        analysis = analyze_columns(
            prepared, image_lattice, pixel_size_angstrom,
            threshold_rel=threshold_rel)
    if not analysis.get("ok"):
        return {
            "ok": False,
            "reason": analysis.get("reason", "column analysis failed"),
        }
    height = int(analysis["height"])
    width = int(analysis["width"])
    unit = str(analysis["unit"])
    pixel_size = analysis["pixel_size_angstrom"]
    scale = float(analysis["scale"])
    V_img = np.asarray(analysis["V_px"], dtype=float)
    origin_img = np.asarray(analysis["origin_px"], dtype=float)
    spacing = float(analysis["spacing_px"])
    peaks = np.asarray(analysis["peaks_px"], dtype=float)
    intensities = np.asarray(analysis["peak_intensities"], dtype=float)
    lattice_residual = float(analysis["lattice_residual_px"])
    peak_tree = cKDTree(peaks) if len(peaks) else None
    occupancy_radius = 0.42 * spacing

    placeholder = False
    species_note: Optional[str] = None
    if template is None:
        species, placeholder = _resolve_species(elements, composition)
        template = _default_template(species)
        L_px = V_img
        lattice_origin_px = origin_img
    else:
        L_px = np.asarray(template["lattice_px"], dtype=float)
        lattice_origin_px = np.asarray(
            template["lattice_origin_px"], dtype=float)
        species = str(template.get("dominant_species", "C"))
        placeholder = bool(template.get("species_placeholder", False))
        species_note = template.get("species_note")

    columns = list(template["columns"])
    n_modes = int(sum(len(column["modes"]) for column in columns))
    if n_modes < 1:
        return {"ok": False, "reason": "template has no basis modes"}
    max_cells = max(1, int(max_sites) // max(n_modes, 1))
    margin = max(2.0, 0.35 * spacing, 0.045 * min(height, width))
    cell = _find_large_cell(
        L_px, lattice_origin_px, (height, width), margin, max_cells)
    if cell is None:
        return {"ok": False, "reason": "no lattice-aligned cell fits the image"}
    M = cell["M"]
    U = cell["U"]
    W = cell["W"]
    np_cells = int(cell["np"])
    nq_cells = int(cell["nq"])
    cell_a_px = float(np_cells) * U
    cell_b_px = float(nq_cells) * W
    corner_px = (
        lattice_origin_px + float(cell["p0"]) * U + float(cell["q0"]) * W)
    cell_xy = np.column_stack([cell_a_px, cell_b_px])
    cell_inv = np.linalg.inv(cell_xy.T)
    expected_cells = int(np_cells * nq_cells * int(cell["det"]))
    try:
        cell_origins, cell_frac, cell_indices = _enumerate_cell_origins(
            L_px, lattice_origin_px, corner_px, cell_xy, cell_inv,
            expected_cells)
    except ValueError as exc:
        return {"ok": False, "reason": str(exc)}

    c_repeat_px = 4.0 * float(np.mean(np.linalg.norm(L_px, axis=0)))

    sites_px_list: List[np.ndarray] = []
    occupied_list: List[bool] = []
    offset_list: List[float] = []
    intensity_list: List[float] = []
    site_species: List[str] = []
    site_column_ids: List[int] = []
    site_cell_index: List[np.ndarray] = []
    site_ideal_frac: List[np.ndarray] = []
    atom_symbols: List[str] = []
    atom_xy_px: List[np.ndarray] = []
    atom_z_frac: List[float] = []
    atom_frac_xy: List[np.ndarray] = []
    species_counts: Dict[str, int] = {}
    mode_entries: List[Dict[str, Any]] = []

    for column_id, column in enumerate(columns):
        xy_frac = np.asarray(column["xy_frac"], dtype=float)
        offset_px = xy_frac @ L_px.T
        ideal_raw = cell_origins + offset_px[None, :]
        # Basis offsets can extend past the big-cell corner; wrap every site
        # back into the chosen periodic cell so all sites lie in the field.
        site_frac = (ideal_raw - corner_px) @ cell_inv % 1.0
        ideal_sites = corner_px + site_frac @ cell_xy.T
        detect = bool(column.get("detect", True))
        if detect and peak_tree is not None:
            distances, nearest = peak_tree.query(ideal_sites, k=1)
            radius = float(column.get("match_radius", occupancy_radius))
            occupied = distances <= radius
            # Sub-pixel centroid noise well below 1% of the lattice spacing
            # is measurement noise rather than a real displacement.
            snap_floor = 0.01 * spacing
            displaced = occupied & (distances > snap_floor)
            observed_xy = ideal_sites.copy()
            observed_xy[displaced] = peaks[nearest[displaced]]
            peak_int = np.where(
                occupied, intensities[nearest], np.nan)
            offsets = np.where(
                displaced, distances,
                np.where(occupied, 0.0, np.nan))
        else:
            occupied = np.ones(len(ideal_sites), dtype=bool)
            observed_xy = ideal_sites.copy()
            peak_int = np.zeros(len(ideal_sites), dtype=float)
            offsets = np.zeros(len(ideal_sites), dtype=float)
        dominant = str(column["dominant_species"])
        for local_index in range(len(ideal_sites)):
            is_occupied = bool(occupied[local_index])
            ideal_frac = site_frac[local_index]
            sites_px_list.append(ideal_sites[local_index])
            occupied_list.append(is_occupied)
            offset_list.append(float(offsets[local_index]))
            intensity_list.append(float(peak_int[local_index]))
            site_species.append(dominant)
            site_column_ids.append(column_id)
            site_cell_index.append(cell_indices[local_index])
            site_ideal_frac.append(ideal_frac)
            if not is_occupied:
                continue
            frac_xy = (
                (observed_xy[local_index] - corner_px) @ cell_inv) % 1.0
            for mode in column["modes"]:
                symbol = str(mode["species"])
                z_frac = float(mode.get("z_frac", 0.0)) % 1.0
                atom_symbols.append(symbol)
                atom_xy_px.append(observed_xy[local_index])
                atom_z_frac.append(z_frac)
                atom_frac_xy.append(frac_xy)
                species_counts[symbol] = species_counts.get(symbol, 0) + 1

    # Global mode order must match lattice_spec modes/mtypes.
    for column in columns:
        for mode in column["modes"]:
            mode_entries.append({
                "species": str(mode["species"]),
                "xy_frac": [float(column["xy_frac"][0]),
                            float(column["xy_frac"][1])],
                "z_frac": float(mode.get("z_frac", 0.0)) % 1.0,
            })

    ideal_frac = np.asarray(
        [(site - corner_px) @ cell_inv % 1.0 for site in sites_px_list],
        dtype=float)
    sites_px_arr = np.asarray(sites_px_list, dtype=float)
    occupied_arr = np.asarray(occupied_list, dtype=bool)
    offsets_arr = np.asarray(offset_list, dtype=float)
    n_column_sites = len(sites_px_arr)
    n_columns = int(occupied_arr.sum())
    n_vacancies = int(n_column_sites - n_columns)
    n_atoms = len(atom_symbols)

    V_unit = L_px * scale
    cell_a = cell_a_px * scale
    cell_b = cell_b_px * scale
    c_repeat = c_repeat_px * scale
    tower_origin = lattice_origin_px * scale
    box_rows = np.array([
        [cell_a[0], cell_a[1], 0.0],
        [cell_b[0], cell_b[1], 0.0],
        [0.0, 0.0, c_repeat],
    ], dtype=float)
    a3 = np.array([V_unit[0, 0], V_unit[1, 0], 0.0])
    b3 = np.array([V_unit[0, 1], V_unit[1, 1], 0.0])
    c3 = np.array([0.0, 0.0, c_repeat])
    primitive_columns = np.column_stack([a3, b3, c3])
    supercell_matrix = box_rows @ np.linalg.inv(primitive_columns).T
    rounded_supercell = np.rint(supercell_matrix)
    if float(np.max(np.abs(supercell_matrix - rounded_supercell))) > 1e-6:
        return {
            "ok": False,
            "reason": "observed cell is not commensurate with the 2D lattice",
        }
    ncell = int(round(abs(float(np.linalg.det(rounded_supercell)))))
    if ncell != expected_cells:
        return {
            "ok": False,
            "reason": (
                f"observed box does not match the ideal-cell count "
                f"({ncell} vs {expected_cells})"),
        }
    origin_frac3 = np.linalg.solve(
        primitive_columns,
        np.array([tower_origin[0], tower_origin[1], 0.0], dtype=float))
    siren_modes = np.asarray([
        np.mod(origin_frac3 + np.array([
            entry["xy_frac"][0], entry["xy_frac"][1], entry["z_frac"]]),
            1.0)
        for entry in mode_entries
    ], dtype=float)
    mtypes = np.asarray(
        [_atomic_number(entry["species"]) for entry in mode_entries],
        dtype=np.int64)
    lattice_spec = {
        "cell_matrix": primitive_columns,
        "modes": siren_modes,
        "mtypes": mtypes,
        "n_modes": n_modes,
        "ncell": ncell,
        "fit": 1.0,
    }

    symbols_per_atom = list(atom_symbols)
    atom_fracs = np.zeros((n_atoms, 3), dtype=float)
    if n_atoms:
        atom_fracs[:, :2] = np.asarray(atom_frac_xy, dtype=float)
        atom_fracs[:, 2] = np.asarray(atom_z_frac, dtype=float)
    try:
        from pymatgen.core import Lattice, Structure
        structure = Structure(
            Lattice(box_rows), symbols_per_atom, atom_fracs,
            coords_are_cartesian=False, to_unit_cell=True)
    except Exception as exc:
        return {"ok": False, "reason": f"could not build structure: {exc}"}

    site_records: List[Dict[str, Any]] = []
    for index in range(n_column_sites):
        record: Dict[str, Any] = {
            "index": index,
            "column_id": int(site_column_ids[index]),
            "ideal_fractional": [
                float(ideal_frac[index, 0]), float(ideal_frac[index, 1])],
            "ideal_pixel": [
                float(sites_px_arr[index, 0]),
                float(sites_px_arr[index, 1])],
            "lattice_index": [
                int(site_cell_index[index][0]),
                int(site_cell_index[index][1])],
            "occupied": bool(occupied_arr[index]),
            "offset_px": (
                None if not occupied_arr[index]
                else float(offsets_arr[index])),
            "intensity": (
                None if not occupied_arr[index]
                else float(intensity_list[index])),
            "species": (
                site_species[index] if occupied_arr[index] else None),
        }
        site_records.append(record)

    summary: Dict[str, Any] = {
        "ok": True,
        "unit": unit,
        "pixel_size_angstrom": pixel_size,
        "image_shape": [height, width],
        "image_lattice_lengths": [
            float(np.linalg.norm(V_img[:, 0]) * scale),
            float(np.linalg.norm(V_img[:, 1]) * scale),
        ],
        "image_lattice_angle_deg": float(np.degrees(np.arccos(
            np.clip(
                float(np.dot(V_img[:, 0], V_img[:, 1])
                      / max(float(np.linalg.norm(V_img[:, 0])
                                  * np.linalg.norm(V_img[:, 1])), 1e-12)),
                -1.0, 1.0)))),
        "lattice_fit_residual_px": float(lattice_residual),
        "n_sites": int(expected_cells * n_modes),
        "n_column_sites": int(n_column_sites),
        "n_columns": n_columns,
        "n_vacancies": n_vacancies,
        "n_atoms": int(n_atoms),
        "n_modes": int(n_modes),
        "n_column_types": int(len(columns)),
        "vacancy_fraction": (
            float(n_vacancies) / float(n_column_sites)
            if n_column_sites else 0.0),
        "column_offset_px_median": (
            float(np.nanmedian(offsets_arr[occupied_arr]))
            if n_columns else None),
        "column_offset_px_p95": (
            float(np.nanpercentile(offsets_arr[occupied_arr], 95))
            if n_columns else None),
        "supercell_matrix": M.astype(int).tolist(),
        "cell_repeats": [np_cells, nq_cells],
        "n_primitive_cells": ncell,
        "c_repeat": float(c_repeat),
        "c_repeat_nominal": True,
        "cell_matrix_rows": box_rows.tolist(),
        "primitive_lattice_vectors": V_unit.T.tolist(),
        "species": species,
        "species_list": sorted(species_counts.keys()),
        "species_counts": species_counts,
        "species_placeholder": bool(placeholder),
        "cell_lengths": [
            float(np.linalg.norm(cell_a)),
            float(np.linalg.norm(cell_b)),
            float(c_repeat),
        ],
        "cell_angles_deg": [
            float(np.degrees(np.arccos(np.clip(
                float(np.dot(cell_a, cell_b)
                      / max(float(np.linalg.norm(cell_a)
                                  * np.linalg.norm(cell_b)), 1e-12)),
                -1.0, 1.0)))),
            90.0,
            90.0,
        ],
        "warnings": [],
    }
    if placeholder:
        summary["warnings"].append(
            "no chemistry was supplied; observed columns are labelled C")
    if species_note:
        summary["warnings"].append(str(species_note))
    summary["warnings"].append(
        "the observed cell is one 2D layer in a periodic box with a "
        "nominal out-of-plane repeat")

    paths: Dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        xyz_path = out / f"{stem}.xyz"
        cif_path = out / f"{stem}.cif"
        columns_path = out / "columns.json"
        overlay_path = out / f"{stem}_overlay.png"

        from ase import Atoms
        from ase.io import write as ase_write
        positions = np.zeros((n_atoms, 3), dtype=float)
        if n_atoms:
            positions[:, 0] = np.asarray(atom_xy_px)[:, 0] * scale
            positions[:, 1] = np.asarray(atom_xy_px)[:, 1] * scale
            positions[:, 2] = np.asarray(atom_z_frac) * c_repeat
        atoms = Atoms(
            symbols=symbols_per_atom,
            positions=positions,
            cell=box_rows,
            pbc=True,
        )
        ase_write(str(xyz_path), atoms, format="extxyz")
        structure.to(filename=str(cif_path), fmt="cif")
        with open(columns_path, "w", encoding="utf-8") as handle:
            json.dump({
                "summary": summary,
                "sites": site_records,
                "primitive_lattice_columns": primitive_columns.tolist(),
                "cell_matrix_rows": box_rows.tolist(),
                "origin_pixel": [float(lattice_origin_px[0]),
                                 float(lattice_origin_px[1])],
                "corner_pixel": [float(corner_px[0]),
                                 float(corner_px[1])],
            }, handle, ensure_ascii=False, indent=2)
        species_palette = {
            name: _SPECIES_PALETTE[i % len(_SPECIES_PALETTE)]
            for i, name in enumerate(sorted(set(site_species)))
        }
        site_colors = [
            species_palette[name] for name in site_species]
        _draw_overlay(
            prepared, sites_px_arr, occupied_arr, offsets_arr,
            corner_px, cell_a_px, cell_b_px, spacing, overlay_path,
            colors=site_colors)
        paths = {
            "observed_xyz": str(xyz_path),
            "observed_cif": str(cif_path),
            "observed_columns": str(columns_path),
            "observed_overlay": str(overlay_path),
        }
    summary["paths"] = paths
    summary["sites"] = site_records
    summary["_lattice_spec"] = lattice_spec
    return summary
