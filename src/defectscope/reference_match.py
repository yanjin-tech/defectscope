"""Match public reference crystal projections to the image 2D lattice.

A reference structure + zone axis is projected onto the image plane.  Its
projected 2D lattice is compared with the image lattice (allowing integer
supercell relations, rotation and reflection), then the fractional column
coordinates and species are aligned to the image peaks.  The returned template
is consumed by ``observed.build_observed_structure`` to print the correct
elements into the image-derived large cell without exposing the reference
structure in the browser result.
"""
from __future__ import annotations

import itertools
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Structure
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter, uniform_filter

from .observed import _atomic_number, _species_weight
from .projection import _zone_frame

DEFAULT_ZONE_AXES: Tuple[str, ...] = (
    "001", "010", "100", "110", "101", "011", "111",
)

_INTEGER_MATRICES: List[np.ndarray] = []


def _integer_matrices() -> List[np.ndarray]:
    if _INTEGER_MATRICES:
        return _INTEGER_MATRICES
    seen = set()
    out: List[np.ndarray] = []
    for m11, m12, m21, m22 in itertools.product(range(-2, 3), repeat=4):
        det = int(round(m11 * m22 - m12 * m21))
        if det == 0 or abs(det) > 4:
            continue
        key = (m11, m12, m21, m22)
        if key in seen:
            continue
        seen.add(key)
        out.append(np.array([[m11, m12], [m21, m22]], dtype=int))
    # Determinant-1 unimodular matrices first, then det 2..4.
    out.sort(key=lambda M: (abs(round(float(np.linalg.det(M)))),
                            int(np.sum(np.abs(M)))))
    _INTEGER_MATRICES.extend(out)
    return out


def parse_zone_axis(value: str | Sequence[int]) -> Tuple[int, int, int]:
    if isinstance(value, str):
        text = value.strip().strip("[]()").replace(",", "").replace(" ", "")
        tokens = re.findall(r"-?\d", text)
        if len(tokens) == 3:
            return tuple(int(x) for x in tokens)  # type: ignore[return-value]
        parts = [p for p in value.strip().strip("[]()").split() if p]
        if len(parts) == 3:
            return tuple(int(p) for p in parts)  # type: ignore[return-value]
        raise ValueError(f"zone axis must have three indices, got {value!r}")
    if len(value) != 3:
        raise ValueError(f"zone axis must have three indices, got {value!r}")
    return tuple(int(p) for p in value)  # type: ignore[return-value]


def _frac_rows(points: np.ndarray, L: np.ndarray, origin: Optional[np.ndarray] = None) -> np.ndarray:
    """Fractional coordinates in the basis whose vectors are columns of L."""
    pts = np.asarray(points, dtype=float)
    if origin is not None:
        pts = pts - np.asarray(origin, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    # position_row = frac_row @ L.T  ->  frac_col = solve(L, position_col)
    frac = np.linalg.solve(L, pts.T).T
    return frac[0] if single else frac


def _projected_lattice_basis(
        structure: Structure,
        zone: Tuple[int, int, int],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    V3 = np.asarray(structure.lattice.matrix, dtype=float)
    dvec, e1, e2 = _zone_frame(V3, zone)
    vecs: List[np.ndarray] = []
    for n in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        if n == (0, 0, 0):
            continue
        v = n[0] * V3[0] + n[1] * V3[1] + n[2] * V3[2]
        p = np.array([float(v @ e1), float(v @ e2)])
        if np.linalg.norm(p) > 1e-5:
            vecs.append(p)
    if len(vecs) < 2:
        return None
    vecs.sort(key=lambda p: float(np.linalg.norm(p)))
    # dedupe by rounded direction/length
    uniq: List[np.ndarray] = []
    seen = set()
    for p in vecs:
        key = (round(float(p[0]), 4), round(float(p[1]), 4))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    vecs = uniq

    def reduce_pair(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a = a.copy()
        b = b.copy()
        for _ in range(32):
            if np.dot(b, b) < np.dot(a, a):
                a, b = b, a
            denom = float(np.dot(a, a))
            if denom <= 1e-12:
                break
            mu = int(round(float(np.dot(a, b)) / denom))
            if mu == 0:
                break
            b = b - mu * a
        if np.dot(a, b) < 0:
            b = -b
        return a, b

    best: Optional[np.ndarray] = None
    for i in range(min(len(vecs), 24)):
        for j in range(i + 1, min(len(vecs), 32)):
            a0, b0 = vecs[i], vecs[j]
            cross = abs(float(np.linalg.det(np.column_stack([a0, b0]))))
            if cross < 1e-4 * max(1e-9, float(np.linalg.norm(a0) * np.linalg.norm(b0))):
                continue
            a, b = reduce_pair(a0, b0)
            if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
                continue
            V2 = np.column_stack([a, b])
            area = abs(float(np.linalg.det(V2)))
            if area <= 1e-9:
                continue
            ok = True
            for p in vecs:
                f = np.linalg.solve(V2, p)
                if float(np.max(np.abs(f - np.rint(f)))) > 1e-4:
                    ok = False
                    break
            if ok:
                if best is None or area < abs(float(np.linalg.det(best))):
                    best = V2
        if best is not None:
            # a pair at this length scale already works; shorter pairs were tried
            break
    if best is None:
        return None
    if float(np.linalg.det(best)) < 0:
        best[:, 1] *= -1.0
    return dvec, e1, e2, best


def project_reference_candidate(
        structure: Structure,
        zone: Tuple[int, int, int],
) -> Optional[Dict[str, Any]]:
    """Return projected 2D lattice and per-column species for one zone axis."""
    basis = _projected_lattice_basis(structure, zone)
    if basis is None:
        return None
    dvec, e1, e2, V_ref = basis
    cart = np.asarray(structure.cart_coords, dtype=float)
    xy = np.column_stack([cart @ e1, cart @ e2])
    symbols = [str(site.specie.symbol) for site in structure]
    frac = _frac_rows(xy, V_ref) % 1.0
    clusters: List[Dict[str, Any]] = []
    tol_xy = 0.15  # Å
    for f, symbol in zip(frac, symbols):
        placed = False
        for cluster in clusters:
            df = f - cluster["xy_frac"]
            df -= np.rint(df)
            if float(np.linalg.norm(df @ V_ref.T)) < tol_xy:
                cluster["species_counts"][symbol] = (
                    cluster["species_counts"].get(symbol, 0) + 1)
                placed = True
                break
        if not placed:
            clusters.append({
                "xy_frac": np.asarray(f, dtype=float).copy(),
                "species_counts": {symbol: 1},
            })
    if not clusters or len(clusters) > 32:
        return None
    columns: List[Dict[str, Any]] = []
    modes_total = 0
    for cluster in clusters:
        counts = dict(cluster["species_counts"])
        weights = {
            sym: float(count) * _species_weight(sym)
            for sym, count in counts.items()
        }
        weight = float(sum(weights.values()))
        dominant = max(weights, key=lambda sym: weights[sym])
        modes: List[Dict[str, Any]] = []
        ordered_species = sorted(
            counts.keys(), key=lambda sym: (_atomic_number(sym), sym))
        total_modes = sum(int(count) for count in counts.values())
        mode_pos = 0
        for sym in ordered_species:
            for _ in range(int(counts[sym])):
                z_frac = float(mode_pos + 1) / float(total_modes + 1)
                modes.append({"species": sym, "z_frac": z_frac})
                mode_pos += 1
        modes_total += len(modes)
        columns.append({
            "xy_frac": [float(cluster["xy_frac"][0]),
                        float(cluster["xy_frac"][1])],
            "species_counts": {k: float(v) for k, v in counts.items()},
            "species_weights": {k: float(v) for k, v in weights.items()},
            "weight": weight,
            "dominant_species": dominant,
            "modes": modes,
            "detect": True,
        })
    return {
        "V_ref": V_ref,
        "frame": (dvec, e1, e2),
        "columns": columns,
        "n_modes": int(modes_total),
        "zone_axis": "".join(str(x) for x in zone),
        "zone": list(zone),
        "structure": structure,
    }


def _fit_similarity(A: np.ndarray, B: np.ndarray) -> Tuple[float, str]:
    """Fit A (pixel vectors) ~ o * B (Angstrom vectors), rotation or mirror.

    Returns (relative residual, mapping mode).  The complex scale |o| is the
    pixel-per-Angstrom factor.
    """
    ac = A[0] + 1j * A[1]
    bc = B[0] + 1j * B[1]
    denom = float(np.real(np.sum(bc * np.conj(bc))))
    if denom <= 1e-18:
        return float("inf"), "rotation"
    o_rot = np.sum(ac * np.conj(bc)) / denom
    pred_rot = o_rot * bc
    err_rot = float(np.linalg.norm(pred_rot - ac) / max(np.linalg.norm(ac), 1e-12))
    o_ref = np.sum(ac * bc) / denom
    pred_ref = o_ref * np.conj(bc)
    err_ref = float(np.linalg.norm(pred_ref - ac) / max(np.linalg.norm(ac), 1e-12))
    if err_ref < err_rot:
        return err_ref, "reflection"
    return err_rot, "rotation"


def _lattice_shape_error(
        L_px: np.ndarray,
        V_ref: np.ndarray,
        pixel_size: Optional[float],
) -> Tuple[float, float, str]:
    """Return (combined error, fit residual, mode) comparing px and Å bases."""
    residual, mode = _fit_similarity(L_px, V_ref)
    if not np.isfinite(residual):
        return float("inf"), residual, mode
    k_fit = None
    try:
        ac = (L_px[0] + 1j * L_px[1])
        bc = (V_ref[0] + 1j * V_ref[1])
        denom = float(np.real(np.sum(bc * np.conj(bc))))
        if mode == "reflection":
            o = np.sum(ac * bc) / denom
        else:
            o = np.sum(ac * np.conj(bc)) / denom
        k_fit = float(abs(o))
    except Exception:
        k_fit = None
    scale_penalty = 0.0
    if pixel_size is not None and pixel_size > 0 and k_fit is not None and k_fit > 0:
        mismatch = abs(k_fit * float(pixel_size) - 1.0)
        if mismatch > 0.5:
            return float("inf"), residual, mode
        scale_penalty = 0.2 * mismatch
    return residual + scale_penalty, residual, mode


def _candidate_lattice_matches(
        V_img_px: np.ndarray,
        V_ref: np.ndarray,
        pixel_size: Optional[float],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    factors = _integer_matrices()
    for M in factors:
        det = int(round(float(np.linalg.det(M))))
        candidates: List[Tuple[str, np.ndarray, int]] = []
        # Direction A: reference lattice = integer combination of detected
        # image lattice vectors (reference cell may be coarser).
        candidates.append(("A", V_img_px @ M, det))
        # Direction B: detected image lattice is a supercell of reference.
        if abs(det) > 1:
            try:
                invM = np.linalg.inv(M)
                candidates.append(("B", V_img_px @ invM, det))
            except Exception:
                pass
        for direction, L_px, index in candidates:
            err, residual, mode = _lattice_shape_error(L_px, V_ref, pixel_size)
            if not np.isfinite(err):
                continue
            penalty = 0.02 * math.log(float(max(abs(index), 1)))
            rows.append({
                "L_px": L_px,
                "direction": direction,
                "det": int(index),
                "M": M.copy(),
                "shape_error": float(err),
                "residual": float(residual),
                "mode": mode,
                "complexity_penalty": float(penalty),
            })
    # dedupe close lattice bases in the same direction; keep best first
    rows.sort(key=lambda row: row["shape_error"] + row["complexity_penalty"])
    unique: List[Dict[str, Any]] = []
    for row in rows:
        duplicate = False
        for other in unique:
            if np.allclose(row["L_px"], other["L_px"], atol=1e-3, rtol=1e-3):
                duplicate = True
                break
        if not duplicate:
            unique.append(row)
        if len(unique) >= 16:
            break
    return unique


def _image_corner_grid(
        L_px: np.ndarray,
        origin_use: np.ndarray,
        width: int,
        height: int,
) -> Tuple[np.ndarray, int, int, int, int]:
    corners = np.array([
        [0.0, 0.0], [float(width), 0.0],
        [0.0, float(height)], [float(width), float(height)],
    ])
    f = _frac_rows(corners, L_px, origin_use)
    lo = np.floor(f.min(axis=0)).astype(int) - 1
    hi = np.ceil(f.max(axis=0)).astype(int) + 1
    n1, n2 = np.meshgrid(
        np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1),
        indexing="ij")
    idx = np.stack([n1.ravel(), n2.ravel()], axis=1)
    cell_origins = origin_use + idx @ L_px.T
    return cell_origins, int(lo[0]), int(hi[0] + 1), int(lo[1]), int(hi[1] + 1)


def _predicted_positions(
        cell_origins: np.ndarray,
        L_px: np.ndarray,
        columns: Sequence[Dict[str, Any]],
        phase: np.ndarray,
        width: int,
        height: int,
        margin: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return positions (N,2), column id, weights for sites inside image."""
    positions: List[np.ndarray] = []
    column_ids: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    for col_id, column in enumerate(columns):
        offset = (
            np.asarray(column["xy_frac"], dtype=float) + phase) @ L_px.T
        pts = cell_origins + offset[None, :]
        keep = (
            (pts[:, 0] > -0.01 * width) & (pts[:, 0] < width + 0.01 * width)
            & (pts[:, 1] > -0.01 * height) & (pts[:, 1] < height + 0.01 * height)
        )
        pts = pts[keep]
        positions.append(pts)
        column_ids.append(np.full(len(pts), col_id, dtype=np.int64))
        weights.append(np.full(len(pts), float(column.get("weight", 1.0))))
    if not positions:
        return (
            np.zeros((0, 2)),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=float),
        )
    return (
        np.vstack(positions),
        np.concatenate(column_ids),
        np.concatenate(weights),
    )


def _sample_image_values(
        prepared: np.ndarray,
        points: np.ndarray,
        radius: int,
) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0, dtype=float)
    local_max = maximum_filter(prepared, size=2 * radius + 1, mode="nearest")
    local_mean = uniform_filter(prepared, size=2 * radius + 1, mode="nearest")
    height, width = prepared.shape
    xs = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
    return (local_max[ys, xs] - local_mean[ys, xs]).astype(float)


def _column_neighbor_distances(
        columns: Sequence[Dict[str, Any]],
        L_px: np.ndarray,
) -> List[float]:
    """Nearest physical distance to another projected column type (px)."""
    fracs = [np.asarray(col["xy_frac"], dtype=float) for col in columns]
    out: List[float] = []
    for i in range(len(fracs)):
        best = float("inf")
        for j in range(len(fracs)):
            if i == j:
                continue
            delta = fracs[j] - fracs[i]
            delta -= np.rint(delta)
            dist = float(np.linalg.norm(delta @ L_px.T))
            if dist > 1e-6 and dist < best:
                best = dist
        out.append(best)
    return out


def _evaluate_alignment(
        analysis: Dict[str, Any],
        template: Dict[str, Any],
        L_px: np.ndarray,
        origin_use: np.ndarray,
) -> Optional[Dict[str, Any]]:
    prepared = np.asarray(analysis["prepared"], dtype=float)
    height = int(analysis["height"])
    width = int(analysis["width"])
    peaks = np.asarray(analysis["peaks_px"], dtype=float)
    intensities = np.asarray(analysis["peak_intensities"], dtype=float)
    spacing = float(analysis["spacing_px"])
    if len(peaks) == 0:
        return None
    tree = cKDTree(peaks)
    columns = template["columns"]
    neighbor_dist = _column_neighbor_distances(columns, L_px)
    col_radii: List[float] = []
    for dist in neighbor_dist:
        radius = 0.42 * spacing
        if np.isfinite(dist):
            radius = min(radius, max(0.18 * spacing, 0.4 * float(dist)))
        col_radii.append(float(radius))
    cell_origins, *_ = _image_corner_grid(L_px, origin_use, width, height)
    # columns whose reference weight is at least half the maximum are the
    # bright columns used to lock the lateral phase
    max_weight = max(float(col.get("weight", 1.0)) for col in columns)
    bright_ids = [
        idx for idx, col in enumerate(columns)
        if float(col.get("weight", 1.0)) >= 0.5 * max_weight
    ]
    if not bright_ids:
        bright_ids = list(range(len(columns)))
    anchor_id = max(bright_ids, key=lambda i: float(columns[i].get("weight", 1.0)))
    anchor_frac = np.asarray(columns[anchor_id]["xy_frac"], dtype=float)
    top_order = np.argsort(-intensities)[:min(24, len(peaks))]
    tol = 0.35 * spacing
    radius = max(1, int(round(0.33 * spacing)))
    local_max = maximum_filter(prepared, size=2 * radius + 1, mode="nearest")
    local_mean = uniform_filter(
        prepared, size=2 * radius + 1, mode="nearest")

    def sample_points(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros(0, dtype=float)
        xs = np.clip(np.rint(pts[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.rint(pts[:, 1]).astype(int), 0, height - 1)
        return (local_max[ys, xs] - local_mean[ys, xs]).astype(float)

    phase_candidates: List[np.ndarray] = []
    for peak_index in top_order:
        peak = peaks[int(peak_index)]
        f_peak = _frac_rows(peak, L_px, origin_use)
        phase = np.mod(f_peak - anchor_frac, 1.0)
        duplicate = False
        for existing in phase_candidates:
            delta = phase - existing
            delta -= np.rint(delta)
            if float(np.linalg.norm(delta)) < 0.01:
                duplicate = True
                break
        if not duplicate:
            phase_candidates.append(phase)
        if len(phase_candidates) >= 10:
            break
    geometry_rows: List[Tuple[float, np.ndarray]] = []
    for phase in phase_candidates:
        bright_positions: List[np.ndarray] = []
        bright_tols: List[np.ndarray] = []
        for col_id in bright_ids:
            offset = (
                np.asarray(columns[col_id]["xy_frac"], dtype=float) + phase
            ) @ L_px.T
            pts = cell_origins + offset[None, :]
            keep = (
                (pts[:, 0] > 0) & (pts[:, 0] < width)
                & (pts[:, 1] > 0) & (pts[:, 1] < height)
            )
            kept = pts[keep]
            bright_positions.append(kept)
            bright_tols.append(np.full(
                len(kept), col_radii[col_id], dtype=float))
        if not bright_positions:
            continue
        pts = np.vstack(bright_positions)
        tols = np.concatenate(bright_tols)
        if len(pts) == 0:
            continue
        dist, _ = tree.query(pts, k=1)
        matched = float(np.mean(dist <= tols))
        closeness = float(np.mean(
            np.exp(-(dist / np.maximum(tols, 1e-6)) ** 2)))
        geometry_rows.append((matched + 0.25 * closeness, phase))
    geometry_rows.sort(key=lambda item: item[0], reverse=True)
    best: Optional[Tuple[float, np.ndarray]] = None
    for geometry_score, phase in geometry_rows[:8]:
        all_pos, all_cids, _ = _predicted_positions(
            cell_origins, L_px, columns, phase, width, height, 0.0)
        keep = (
            (all_pos[:, 0] > 0) & (all_pos[:, 0] < width)
            & (all_pos[:, 1] > 0) & (all_pos[:, 1] < height)
        )
        all_pos = all_pos[keep]
        all_cids = all_cids[keep]
        contrast_corr = 0.0
        if len(all_pos) > 5:
            point_vals = sample_points(all_pos)
            point_weights = np.asarray([
                float(columns[int(cid)].get("weight", 1.0))
                for cid in all_cids
            ])
            if (float(np.std(point_vals)) > 1e-9
                    and float(np.std(point_weights)) > 1e-9):
                corr = float(np.corrcoef(
                    point_vals, np.log1p(point_weights))[0, 1])
                if np.isfinite(corr):
                    contrast_corr = max(0.0, corr)
        combined = geometry_score + 0.8 * contrast_corr
        if best is None or combined > best[0]:
            best = (combined, phase)
    if best is None:
        return None
    phase = best[1].copy()
    # Refine the phase from matched bright peaks (up to two passes).
    for _ in range(2):
        positions: List[np.ndarray] = []
        position_tols: List[np.ndarray] = []
        for col_id in bright_ids:
            offset = (
                np.asarray(columns[col_id]["xy_frac"], dtype=float) + phase
            ) @ L_px.T
            pts = cell_origins + offset[None, :]
            keep = (
                (pts[:, 0] > 0) & (pts[:, 0] < width)
                & (pts[:, 1] > 0) & (pts[:, 1] < height)
            )
            kept = pts[keep]
            positions.append(kept)
            position_tols.append(np.full(
                len(kept), col_radii[col_id], dtype=float))
        if not positions:
            break
        pts = np.vstack(positions)
        tol_vec = np.concatenate(position_tols)
        dist, idx = tree.query(pts, k=1)
        good = dist <= tol_vec
        if int(good.sum()) < 3:
            break
        diffs = peaks[idx[good]] - pts[good]
        frac_diffs = _frac_rows(diffs, L_px, np.zeros(2))
        frac_diffs -= np.rint(frac_diffs)
        mean_shift = frac_diffs.mean(axis=0)
        if float(np.linalg.norm(mean_shift)) < 1e-5:
            break
        phase = np.mod(phase + mean_shift, 1.0)
    # Final site positions for all columns.
    all_positions, col_ids, _ = _predicted_positions(
        cell_origins, L_px, columns, phase, width, height, 0.0)
    in_image = (
        (all_positions[:, 0] > 0) & (all_positions[:, 0] < width)
        & (all_positions[:, 1] > 0) & (all_positions[:, 1] < height)
    )
    all_positions = all_positions[in_image]
    col_ids = col_ids[in_image]
    if len(all_positions) == 0:
        return None
    # Explained detected peaks.
    col_tree = cKDTree(all_positions)
    peak_dist, _ = col_tree.query(peaks, k=1)
    explained = float(np.mean(peak_dist <= tol))
    # Phase quality on bright columns.
    bright_mask = np.isin(col_ids, bright_ids)
    if bright_mask.any():
        bdist, _ = tree.query(all_positions[bright_mask], k=1)
        bright_positions = all_positions[bright_mask]
        btols = np.asarray([
            col_radii[int(cid)] for cid in col_ids[bright_mask]
        ], dtype=float)
        bright_match = float(np.mean(bdist <= btols))
        bright_closeness = float(np.mean(
            np.exp(-(bdist / np.maximum(btols, 1e-6)) ** 2)))
    else:
        bright_match, bright_closeness = 0.0, 0.0
    # Column-dependent image contrast: compare local column prominence with
    # the reference HAADF column weights.
    radius = max(1, int(round(0.33 * spacing)))
    values = _sample_image_values(prepared, all_positions, radius)
    point_weights = np.asarray([
        float(columns[int(cid)].get("weight", 1.0)) for cid in col_ids
    ])
    if len(values) > 5 and float(np.std(values)) > 1e-9 and float(np.std(point_weights)) > 1e-9:
        corr = float(np.corrcoef(values, np.log1p(point_weights))[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    else:
        corr = 0.0
    # Per-column peak association fraction, to decide whether a column type
    # is directly observable in the image or carried by the reference prior.
    detect_flags: List[bool] = []
    for col_id in range(len(columns)):
        mask = col_ids == col_id
        if not mask.any():
            detect_flags.append(True)
            continue
        d, _ = tree.query(all_positions[mask], k=1)
        detect_flags.append(bool(
            float(np.mean(d <= col_radii[col_id])) >= 0.35))
    return {
        "phase": phase,
        "positions": all_positions,
        "column_ids": col_ids,
        "explained_peak_fraction": explained,
        "bright_match_fraction": bright_match,
        "bright_closeness": bright_closeness,
        "pattern_correlation": max(0.0, corr),
        "raw_pattern_correlation": corr,
        "column_detect": detect_flags,
    }


def match_reference_projection(
        analysis: Dict[str, Any],
        structures: Sequence[Any],
        *,
        pixel_size_angstrom: Optional[float],
        zone_axes: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    """Find the reference structure/zone that best explains the image."""
    if not analysis.get("ok") or not structures:
        return None
    axes = [str(z) for z in zone_axes] if zone_axes else list(DEFAULT_ZONE_AXES)
    V_img_px = np.asarray(analysis["V_px"], dtype=float)
    origin_img = np.asarray(analysis["origin_px"], dtype=float)
    projections: List[Dict[str, Any]] = []
    for structure in structures:
        for axis in axes:
            try:
                zone = parse_zone_axis(axis)
                projection = project_reference_candidate(structure, zone)
            except Exception:
                projection = None
            if projection is None:
                continue
            matches = _candidate_lattice_matches(
                V_img_px, projection["V_ref"], pixel_size_angstrom)
            for match in matches[:4]:
                row = dict(projection)
                row.update(match)
                row["candidate_key"] = (id(structure), axis)
                projections.append(row)
    if not projections:
        return None
    # Rank lattice-level candidates first, evaluate detailed alignment for a
    # shortlist so the whole search stays fast.
    projections.sort(
        key=lambda row: row["shape_error"] + row["complexity_penalty"])
    shortlist = projections[:32]
    best: Optional[Dict[str, Any]] = None
    for row in shortlist:
        try:
            alignment = _evaluate_alignment(
                analysis, row, row["L_px"], origin_img)
        except Exception:
            alignment = None
        if alignment is None:
            continue
        if alignment["bright_match_fraction"] < 0.35:
            continue
        if alignment["explained_peak_fraction"] < 0.35:
            continue
        # Combined reconstruction score: geometric lattice match + image
        # explanation + species contrast consistency.
        column_penalty = 0.01 * max(0, len(row["columns"]) - 1)
        score = (
            row["shape_error"]
            + row["complexity_penalty"]
            + column_penalty
            + 0.60 * (1.0 - alignment["explained_peak_fraction"])
            + 0.35 * (1.0 - alignment["bright_match_fraction"])
            + 0.15 * (1.0 - alignment["pattern_correlation"])
        )
        row = dict(row)
        row["score"] = float(score)
        row["alignment"] = alignment
        if best is None or score < best["score"]:
            best = row
    if best is None:
        return None
    alignment = best["alignment"]
    L_final = np.asarray(best["L_px"], dtype=float).copy()
    phase = np.asarray(alignment["phase"], dtype=float).copy()
    transform = np.eye(2)
    if np.linalg.det(L_final) < 0:
        transform = np.diag([-1.0, 1.0])
        L_final = L_final @ transform
        phase = phase @ transform
    columns: List[Dict[str, Any]] = []
    spacing_px = float(analysis["spacing_px"])
    transformed_raw: List[Dict[str, Any]] = []
    for column in best["columns"]:
        item = dict(column)
        frac = (np.asarray(column["xy_frac"], dtype=float) @ transform) % 1.0
        item["xy_frac"] = [float(frac[0]), float(frac[1])]
        transformed_raw.append(item)
    neighbor_dist = _column_neighbor_distances(transformed_raw, L_final)
    for index, column in enumerate(transformed_raw):
        item = dict(column)
        item["detect"] = bool(
            alignment["column_detect"][index]
            if index < len(alignment["column_detect"]) else True)
        radius = 0.42 * spacing_px
        if np.isfinite(neighbor_dist[index]):
            radius = min(
                radius,
                max(0.18 * spacing_px, 0.4 * float(neighbor_dist[index])))
        item["match_radius"] = float(radius)
        columns.append(item)
    # dominant species of the reference (for metadata only)
    species_counts: Dict[str, float] = {}
    for column in columns:
        for sym, count in column["species_counts"].items():
            species_counts[sym] = species_counts.get(sym, 0.0) + float(count)
    dominant_species = max(
        species_counts, key=lambda sym: species_counts[sym])
    lattice_origin = (
        origin_img + phase @ L_final.T)
    structure = best.get("structure")
    reference_meta = {
        "zone_axis": best["zone_axis"],
        "shape_error": float(best["shape_error"]),
        "complexity_penalty": float(best["complexity_penalty"]),
        "direction": best["direction"],
        "det": int(best["det"]),
        "explained_peak_fraction": float(
            alignment["explained_peak_fraction"]),
        "bright_match_fraction": float(
            alignment["bright_match_fraction"]),
        "pattern_correlation": float(alignment["pattern_correlation"]),
        "column_detect": [bool(x) for x in alignment["column_detect"]],
        "columns": len(columns),
        "n_modes": int(sum(len(col["modes"]) for col in columns)),
        "score": float(best["score"]),
    }
    if structure is not None:
        reference_meta["formula"] = str(structure.composition.reduced_formula)
    return {
        "lattice_px": L_final,
        "lattice_origin_px": lattice_origin,
        "columns": columns,
        "n_modes": int(sum(len(col["modes"]) for col in columns)),
        "dominant_species": str(dominant_species),
        "species_placeholder": False,
        "score": float(best["score"]),
        "reference_meta": reference_meta,
        "structure": structure,
        "phase": alignment["phase"],
    }
