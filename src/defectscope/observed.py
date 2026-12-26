"""Build a full-field observed crystal structure from a 2D STEM image.

The image's 2D lattice (from FFT reciprocal peaks) defines the ideal periodic
sites.  The largest lattice-commensurate supercell that fits inside the field
of view becomes one large simulation cell.  Each ideal site is matched to a
detected atomic column: matched sites contribute an atom at the measured
column position, while unmatched sites are left empty (observed missing
columns).  The resulting structure therefore encodes what the image actually
shows rather than an idealised candidate crystal.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max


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
    inliers = np.zeros(len(peaks), dtype=bool)
    residuals = np.full(len(peaks), np.inf)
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
        residuals = distance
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
        f = np.linalg.solve(Vc.T, (corners - origin).T).T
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
            color = (80, 160, 255)
            radius = 2
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            outline=color, width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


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
) -> Dict[str, Any]:
    """Return an image-derived large-cell structure and its metadata."""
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
    if lattice_unit == "angstrom":
        V_px = vectors / scale
    else:
        V_px = vectors.copy()
    spacing = float(np.min(np.linalg.norm(V_px, axis=0)))
    if not np.isfinite(spacing) or spacing < 3.0:
        return {
            "ok": False,
            "reason": (
                "2D lattice period is too small in pixels for column "
                "detection; check the image scale"),
        }
    if vector_det := float(np.linalg.det(V_px)):
        if abs(vector_det) < 1e-9:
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

    margin = max(2.0, 0.35 * spacing, 0.045 * min(height, width))
    cell = _find_large_cell(V, origin, (height, width), margin, max_sites)
    if cell is None:
        return {"ok": False, "reason": "no lattice-aligned cell fits the image"}
    M = cell["M"]
    U = cell["U"]
    W = cell["W"]
    np_cells = int(cell["np"])
    nq_cells = int(cell["nq"])
    cell_a_px = float(np_cells) * U
    cell_b_px = float(nq_cells) * W
    corner_px = origin + float(cell["p0"]) * U + float(cell["q0"]) * W
    cell_xy = np.column_stack([cell_a_px, cell_b_px])
    # cell_xy has the cell vectors as columns, so a Cartesian row vector
    # p obeys p = corner + f @ cell_xy.T.
    cell_inv = np.linalg.inv(cell_xy.T)

    corners = np.array([
        origin + cell["p0"] * U + cell["q0"] * W,
        origin + (cell["p0"] + np_cells) * U + cell["q0"] * W,
        origin + cell["p0"] * U + (cell["q0"] + nq_cells) * W,
        origin + (cell["p0"] + np_cells) * U + (cell["q0"] + nq_cells) * W,
    ])
    lattice_corners = np.linalg.solve(V, (corners - origin).T).T
    lo = np.floor(lattice_corners.min(axis=0)).astype(int) - 2
    hi = np.ceil(lattice_corners.max(axis=0)).astype(int) + 2
    n1, n2 = np.meshgrid(
        np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1),
        indexing="ij")
    lattice_index = np.stack([n1.ravel(), n2.ravel()], axis=1)
    lattice_pos = origin + lattice_index @ V.T
    frac_raw = (lattice_pos - corner_px) @ cell_inv
    tol = 1e-7
    inside = (
        (frac_raw[:, 0] >= -tol) & (frac_raw[:, 0] < 1.0 - tol)
        & (frac_raw[:, 1] >= -tol) & (frac_raw[:, 1] < 1.0 - tol)
    )
    ideal_frac = np.clip(
        frac_raw[inside], 0.0, np.nextafter(1.0, 0.0))
    ideal_index = lattice_index[inside]
    ideal_px = lattice_pos[inside]
    expected_sites = int(np_cells * nq_cells * int(cell["det"]))
    if len(ideal_px) != expected_sites:
        return {
            "ok": False,
            "reason": (
                f"observed cell site count mismatch "
                f"({len(ideal_px)} vs {expected_sites})"),
        }

    tree = cKDTree(peaks)
    nearest_distance, nearest_index = tree.query(ideal_px, k=1)
    occupancy_radius = 0.42 * spacing
    occupied = nearest_distance <= occupancy_radius
    offsets_px = np.where(occupied, nearest_distance, np.nan)
    peak_intensity = np.where(
        occupied, intensities[nearest_index], np.nan)
    species, placeholder = _resolve_species(elements, composition)
    try:
        from ase.data import atomic_numbers
        atomic_number = int(atomic_numbers[species])
    except Exception:
        species, placeholder = "C", True
        atomic_number = 6

    c_repeat_px = 4.0 * float(np.mean(np.linalg.norm(V, axis=0)))
    observed_px = np.where(
        occupied[:, None], peaks[nearest_index], ideal_px)
    observed_frac_raw = (observed_px - corner_px) @ cell_inv
    observed_frac_xy = np.mod(observed_frac_raw, 1.0)
    observed_frac_xy = np.minimum(
        observed_frac_xy, np.nextafter(1.0, 0.0))

    V_unit = V * scale
    cell_a = cell_a_px * scale
    cell_b = cell_b_px * scale
    c_repeat = c_repeat_px * scale
    corner = corner_px * scale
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
    if ncell != expected_sites:
        return {
            "ok": False,
            "reason": (
                f"observed box does not match the ideal-cell count "
                f"({ncell} vs {expected_sites})"),
        }
    # The observed atoms sit on the image lattice origin_px + n*a + m*b.
    # SIREN's fractional basis mode is that origin expressed in the primitive
    # cell, so the ideal sites coincide with the measured column grid.
    origin_3d = np.array(
        [origin[0] * scale, origin[1] * scale, 0.0], dtype=float)
    mode_fractional = np.mod(
        np.linalg.solve(primitive_columns, origin_3d), 1.0)
    lattice_spec = {
        "cell_matrix": primitive_columns,
        "modes": mode_fractional.reshape(1, 3),
        "mtypes": np.array([atomic_number], dtype=np.int64),
        "n_modes": 1,
        "ncell": ncell,
        "fit": 1.0,
    }

    n_sites = len(ideal_px)
    n_columns = int(occupied.sum())
    n_vacancies = int(n_sites - n_columns)
    fractional = np.zeros((n_columns, 3), dtype=float)
    fractional[:, :2] = observed_frac_xy[occupied]
    symbols = [species] * n_columns
    atom_frac = fractional
    try:
        from pymatgen.core import Lattice, Structure
        lattice = Lattice(box_rows)
        structure = Structure(
            lattice,
            symbols,
            atom_frac,
            coords_are_cartesian=False,
            to_unit_cell=True,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"could not build structure: {exc}"}

    site_records: List[Dict[str, Any]] = []
    for index in range(n_sites):
        record: Dict[str, Any] = {
            "index": index,
            "ideal_fractional": [
                float(ideal_frac[index, 0]), float(ideal_frac[index, 1])],
            "ideal_pixel": [
                float(ideal_px[index, 0]), float(ideal_px[index, 1])],
            "lattice_index": [
                int(ideal_index[index, 0]), int(ideal_index[index, 1])],
            "occupied": bool(occupied[index]),
            "offset_px": (
                None if not occupied[index] else float(offsets_px[index])),
            "intensity": (
                None if not occupied[index]
                else float(peak_intensity[index])),
            "species": species if occupied[index] else None,
        }
        site_records.append(record)

    summary: Dict[str, Any] = {
        "ok": True,
        "unit": unit,
        "pixel_size_angstrom": pixel_size,
        "image_shape": [int(height), int(width)],
        "image_lattice_lengths": [
            float(np.linalg.norm(V_unit[:, 0])),
            float(np.linalg.norm(V_unit[:, 1])),
        ],
        "image_lattice_angle_deg": float(np.degrees(np.arccos(
            np.clip(
                float(np.dot(V[:, 0], V[:, 1])
                      / max(float(np.linalg.norm(V[:, 0])
                                  * np.linalg.norm(V[:, 1])), 1e-12)),
                -1.0, 1.0)))),
        "lattice_fit_residual_px": float(lattice_residual),
        "n_sites": n_sites,
        "n_columns": n_columns,
        "n_vacancies": n_vacancies,
        "vacancy_fraction": (
            float(n_vacancies) / float(n_sites) if n_sites else 0.0),
        "column_offset_px_median": (
            float(np.nanmedian(offsets_px)) if n_columns else None),
        "column_offset_px_p95": (
            float(np.nanpercentile(offsets_px, 95)) if n_columns else None),
        "supercell_matrix": M.astype(int).tolist(),
        "cell_repeats": [np_cells, nq_cells],
        "n_primitive_cells": ncell,
        "c_repeat": float(c_repeat),
        "c_repeat_nominal": True,
        "cell_matrix_rows": box_rows.tolist(),
        "primitive_lattice_vectors": V_unit.T.tolist(),
        "species": species,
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
        positions = np.zeros((n_columns, 3), dtype=float)
        positions[:, 0] = observed_px[occupied, 0] * scale
        positions[:, 1] = observed_px[occupied, 1] * scale
        atoms = Atoms(
            symbols=symbols,
            positions=positions,
            cell=box_rows,
            pbc=True,
        )
        ase_write(str(xyz_path), atoms, format="extxyz")
        structure.to(filename=str(cif_path), fmt="cif")
        import json
        with open(columns_path, "w", encoding="utf-8") as handle:
            json.dump({
                "summary": summary,
                "sites": site_records,
                "primitive_lattice_columns": primitive_columns.tolist(),
                "cell_matrix_rows": box_rows.tolist(),
                "origin_pixel": [float(origin[0]), float(origin[1])],
                "corner_pixel": [float(corner_px[0]), float(corner_px[1])],
            }, handle, ensure_ascii=False, indent=2)
        _draw_overlay(
            prepared, ideal_px, occupied, offsets_px,
            corner_px, cell_a_px, cell_b_px, spacing, overlay_path)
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
