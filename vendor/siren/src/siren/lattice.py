"""Reference-free lattice discovery from the snapshot's structure factor.

The reciprocal-space peaks of the species-weighted density define a
reciprocal basis; its inverse is the real-space lattice ``cell_matrix``
(columns are the lattice vectors).  Basis modes are found by histogramming
coordinates in that cell, so the procedure works for any Bravais lattice,
orthorhombic or triclinic.
"""
from __future__ import annotations

import itertools
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from .periodic import PeriodicBox

logger = logging.getLogger(__name__)


def species_weights(
        numbers: np.ndarray,
        use_elements: bool = True,
) -> np.ndarray:
    """Scattering weights for the structure factor.

    ``numbers`` are atomic numbers (0 for an unknown species).  With
    ``use_elements=False`` the weights are uniform, which is a purely
    geometric discovery path.
    """
    if not use_elements:
        return np.ones(len(numbers), dtype=float)
    weights = np.asarray(numbers, dtype=float)
    if np.any(weights <= 0):
        return np.ones(len(numbers), dtype=float)
    return weights


# FFT worker count.  ``-1`` uses all cores; the CLI sets a small default so
# an ordinary run does not occupy every core.  This is a resource guard, not
# a detection parameter.
fft_workers = -1


def set_fft_workers(workers: int) -> None:
    global fft_workers
    fft_workers = int(workers)


def structure_factor(
        pos: np.ndarray,
        box: PeriodicBox,
        n_grid: int,
        weights: np.ndarray,
) -> np.ndarray:
    """Species-weighted FFT structure factor on an n_grid^3 mesh."""
    start = time.time()
    grid = np.full(3, n_grid, dtype=np.int64)
    if box.orthorhombic:
        fractional = ((pos - box.origin) / box.lengths) % 1.0
    else:
        fractional = box.wrap_frac(box.frac(pos))
    scaled = fractional * grid
    base = np.floor(scaled).astype(np.int64)
    fraction = scaled - base
    base %= grid
    size = int(np.prod(grid))
    density = np.zeros(size)
    for dx in (0, 1):
        wx = fraction[:, 0] if dx else 1.0 - fraction[:, 0]
        ix = (base[:, 0] + dx) % grid[0]
        for dy in (0, 1):
            wy = fraction[:, 1] if dy else 1.0 - fraction[:, 1]
            iy = (base[:, 1] + dy) % grid[1]
            for dz in (0, 1):
                wz = fraction[:, 2] if dz else 1.0 - fraction[:, 2]
                iz = (base[:, 2] + dz) % grid[2]
                density += np.bincount(
                    (ix * grid[1] + iy) * grid[2] + iz,
                    weights=weights * wx * wy * wz,
                    minlength=size,
                )
    transform = sfft.fftn(
        density.reshape(tuple(grid)), workers=fft_workers)
    logger.debug("structure factor %s in %.1f s", tuple(grid),
                 time.time() - start)
    return (np.abs(transform) ** 2) / len(pos)


def find_peaks(
        structure: np.ndarray,
        box: PeriodicBox,
        rel_threshold: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local maxima of the structure factor and their reciprocal vectors."""
    start = time.time()
    grid = structure.shape
    maximum = ndimage.maximum_filter(structure, size=3, mode="wrap")
    index = np.argwhere(structure == maximum)
    values = structure[tuple(index.T)]
    h = index[:, 0].astype(np.int64)
    h[h >= grid[0] // 2] -= grid[0]
    k = index[:, 1].astype(np.int64)
    k[k >= grid[1] // 2] -= grid[1]
    l = index[:, 2].astype(np.int64)
    l[l >= grid[2] // 2] -= grid[2]
    if box.orthorhombic:
        q = 2.0 * np.pi * np.stack([
            h / box.lengths[0], k / box.lengths[1], l / box.lengths[2],
        ], axis=1)
    else:
        reciprocal = 2.0 * np.pi * np.linalg.inv(box.cell)
        q = np.stack([h, k, l], axis=1) @ reciprocal.T
    q_norm = np.linalg.norm(q, axis=1)
    keep = (values > rel_threshold * structure.max()) & (q_norm > 0.3)
    q, values, q_norm = q[keep], values[keep], q_norm[keep]
    logger.debug("peaks: %d above %.1e*Smax in %.1f s",
                 len(q), rel_threshold, time.time() - start)
    return q, values, q_norm


def refine_basis(
        qs: np.ndarray,
        vs: np.ndarray,
        qns: np.ndarray,
        reciprocal0: np.ndarray,
        n_iter: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    reciprocal = reciprocal0.copy()
    for _ in range(n_iter):
        try:
            n = np.rint(np.linalg.solve(reciprocal, qs.T)).T
        except np.linalg.LinAlgError:
            return reciprocal, np.full(len(qs), np.inf)
        rel = np.linalg.norm(qs - n @ reciprocal.T, axis=1) / qns
        good = rel < 0.02
        if good.sum() < 4:
            break
        Bt, *_ = np.linalg.lstsq(n[good], qs[good], rcond=None)
        reciprocal = Bt.T
    try:
        n = np.rint(np.linalg.solve(reciprocal, qs.T)).T
    except np.linalg.LinAlgError:
        return reciprocal, np.full(len(qs), np.inf)
    rel = np.linalg.norm(qs - n @ reciprocal.T, axis=1) / qns
    return reciprocal, rel


def infer_lattice_candidates(
        qs: np.ndarray,
        vs: np.ndarray,
        qns: np.ndarray,
        n_short: int = 26,
        n_use: int = 20000,
        n_keep: int = 32,
        equivalent_tol: float = 1e-3,
) -> List[Dict[str, Any]]:
    """Rank distinct reciprocal bases from the shortest peaks.

    The weighted peak fit alone grows with cell volume: a large enough cell
    has a dense reciprocal lattice that indexes a minority orientation
    approximately.  Several distinct candidates are returned so the caller
    can reject that overfitting in position space.  Bases that generate the
    same lattice are merged, keeping the best-fitting representative.
    """
    start = time.time()
    if len(qns) > n_use:
        use = np.argsort(qns)[:n_use]
        qs, vs, qns = qs[use], vs[use], qns[use]
    order = np.argsort(qns)[:n_short]
    candidates = qs[order]
    ranked: List[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, j, k in itertools.combinations(range(len(candidates)), 3):
        matrix = np.stack([candidates[i], candidates[j], candidates[k]],
                          axis=1)
        if abs(np.linalg.det(matrix)) < 0.05:
            continue
        reciprocal, rel = refine_basis(qs, vs, qns, matrix)
        if not np.isfinite(rel).all():
            continue
        determinant = abs(float(np.linalg.det(reciprocal)))
        if not np.isfinite(determinant) or determinant < 1e-8:
            continue
        fit = float(np.sum(vs * (rel < 1e-3)) / np.sum(vs))
        try:
            cell_matrix = 2.0 * np.pi * np.linalg.inv(reciprocal).T
        except np.linalg.LinAlgError:
            continue
        ranked.append((
            fit, determinant, reciprocal, cell_matrix, rel))
    ranked.sort(key=lambda item: (-item[0], -item[1]))
    kept: List[Dict[str, Any]] = []
    cell_matrices: List[np.ndarray] = []
    inverses: List[np.ndarray] = []
    for fit, det, reciprocal, cell_matrix, rel in ranked:
        duplicate = False
        for kept_cell, kept_inverse in zip(cell_matrices, inverses):
            change = cell_matrix @ kept_inverse
            rounded = np.rint(change)
            if (np.max(np.abs(change - rounded)) < equivalent_tol
                    and abs(abs(np.linalg.det(rounded)) - 1.0)
                    < equivalent_tol):
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(dict(
            fit=fit, det=det, reciprocal=reciprocal,
            cell_matrix=cell_matrix, rel=rel))
        cell_matrices.append(cell_matrix)
        inverses.append(np.linalg.inv(cell_matrix))
        if len(kept) >= n_keep:
            break
    logger.debug(
        "lattice candidates: %d distinct of %d in %.1f s",
        len(kept), len(ranked), time.time() - start)
    return kept


def infer_lattice(
        qs: np.ndarray,
        vs: np.ndarray,
        qns: np.ndarray,
        n_short: int = 26,
        n_use: int = 20000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Best reciprocal basis by weighted peak fit (smallest cell on ties)."""
    candidates = infer_lattice_candidates(
        qs, vs, qns, n_short=n_short, n_use=n_use, n_keep=1)
    if not candidates:
        raise ValueError("no valid lattice candidate")
    item = candidates[0]
    logger.debug(
        "lattice fit: weighted=%.4f |detB|=%.4f good=%d/%d",
        item["fit"], item["det"], int(np.sum(item["rel"] < 1e-3)),
        len(item["rel"]))
    return (item["cell_matrix"], item["reciprocal"], item["rel"],
            item["fit"])


def commensurate_cells(
        box: PeriodicBox,
        ncell_max: int = 8,
) -> List[Dict[str, Any]]:
    """Every sublattice of the snapshot box with 2..``ncell_max`` cells.

    A relaxed interface supercell has only a few coherent repeats, so its
    fundamental peaks can fall below the threshold of :func:`find_peaks` and
    never reach the candidate list.  The translation lattice is nevertheless
    commensurate with the box by construction.  Enumerating the Hermite
    normal forms of every integer matrix with determinant in
    ``[2, ncell_max]`` covers each distinct sublattice exactly once, using
    the row convention ``H = [[a, b, c], [0, d, e], [0, 0, f]]`` with
    ``0 <= b < d`` and ``0 <= c, e < f``.

    The trivial one-cell lattice is excluded: its one mode per atom would
    fit any snapshot perfectly.
    """
    cells: List[Dict[str, Any]] = []
    base = box.cell.T
    for determinant in range(2, int(ncell_max) + 1):
        for a in range(1, determinant + 1):
            if determinant % a:
                continue
            for d in range(1, determinant // a + 1):
                if (determinant // a) % d:
                    continue
                f = determinant // (a * d)
                for b in range(d):
                    for c in range(f):
                        for e in range(f):
                            hnf = np.array([
                                [a, b, c],
                                [0, d, e],
                                [0, 0, f],
                            ], dtype=float)
                            cells.append(dict(
                                cell_matrix=base @ np.linalg.inv(hnf),
                                ncell=int(determinant),
                                fit=0.0,
                            ))
    logger.debug("commensurate cells: %d up to ncell=%d",
                 len(cells), ncell_max)
    return cells


def lattice_params(cell_matrix: np.ndarray) -> np.ndarray:
    a = np.linalg.norm(cell_matrix[:, 0])
    b = np.linalg.norm(cell_matrix[:, 1])
    c = np.linalg.norm(cell_matrix[:, 2])
    alpha = np.degrees(np.arccos(np.dot(cell_matrix[:, 1], cell_matrix[:, 2]) / (b * c)))
    beta = np.degrees(np.arccos(np.dot(cell_matrix[:, 0], cell_matrix[:, 2]) / (a * c)))
    gamma = np.degrees(np.arccos(np.dot(cell_matrix[:, 0], cell_matrix[:, 1]) / (a * b)))
    return np.array([a, b, c, alpha, beta, gamma])


def find_modes(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        n_grid: int = 96,
        smooth: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    start = time.time()
    fractional = (np.linalg.solve(cell_matrix, pos.T).T) % 1.0
    grid = np.full(3, n_grid, dtype=np.int64)
    cells = np.floor(fractional * grid).astype(np.int64) % grid
    histogram = np.bincount(
        (cells[:, 0] * grid[1] + cells[:, 1]) * grid[2] + cells[:, 2],
        minlength=int(np.prod(grid)),
    ).reshape(tuple(grid)).astype(float)
    histogram = ndimage.gaussian_filter(histogram, sigma=smooth, mode="wrap")
    padded = np.pad(histogram, 1, mode="wrap")
    labels, n_labels = ndimage.label(
        padded > 0.02 * histogram.max(), structure=np.ones((3, 3, 3)))
    if n_labels == 0:
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=float)
    # All component centres in one pass over the padded grid.  The previous
    # per-label ``np.where`` materialised the whole grid once per component,
    # which made a candidate cell with many histogram peaks quadratic in the
    # grid volume and stalled the lattice search on large supercells.
    index = np.arange(1, n_labels + 1, dtype=np.int64)
    centers = np.asarray(
        ndimage.center_of_mass(padded, labels, index), dtype=float)
    weights = np.bincount(
        labels.ravel(), weights=padded.ravel(),
        minlength=n_labels + 1)[1:].astype(float)
    modes = ((centers - 1.0) / grid) % 1.0
    order = np.argsort(-weights)
    logger.debug("components: %d; weights max=%.0f min=%.1f in %.1f s",
                 len(modes), weights.max(), weights.min(),
                 time.time() - start)
    return modes[order], weights[order]


def mode_species(
        fractional: np.ndarray,
        types: np.ndarray,
        modes: np.ndarray,
        cell_matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    metric = cell_matrix.T @ cell_matrix
    best = np.zeros(len(fractional), np.int64)
    best_d2 = np.full(len(fractional), np.inf)
    for mode_index, mode in enumerate(modes):
        delta = fractional - mode
        delta -= np.rint(delta)
        d2 = np.einsum("ni,ij,nj->n", delta, metric, delta)
        better = d2 < best_d2
        best_d2[better] = d2[better]
        best[better] = mode_index
    values, counts = np.unique(types, return_counts=True)
    majority = int(values[np.argmax(counts)])
    expected = []
    for mode_index in range(len(modes)):
        selected = types[best == mode_index]
        if not len(selected):
            # A globally unoccupied mode is a collapsed histogram component,
            # not a species; the label is unused by any atom.
            expected.append(majority)
            continue
        values, counts = np.unique(selected, return_counts=True)
        expected.append(int(values[np.argmax(counts)]))
    return np.array(expected), best


def assign(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fractional = np.linalg.solve(cell_matrix, pos.T).T
    wrapped = fractional % 1.0
    metric = cell_matrix.T @ cell_matrix
    n = len(pos)
    best_d2 = np.full(n, np.inf)
    best_mode = np.zeros(n, np.int64)
    best_delta = np.zeros((n, 3))
    for mode_index, mode in enumerate(modes):
        delta = wrapped - mode
        delta -= np.rint(delta)
        d2 = np.einsum("ni,ij,nj->n", delta, metric, delta)
        better = d2 < best_d2
        best_d2[better] = d2[better]
        best_mode[better] = mode_index
        best_delta[better] = delta[better]
    site_fractional = fractional - best_delta
    cell_index = np.rint(site_fractional - modes[best_mode]).astype(np.int64)
    site_fractional = cell_index + modes[best_mode]
    displacement = pos - site_fractional @ cell_matrix.T
    return site_fractional, cell_index, best_mode, displacement


def refine_lattice(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes: np.ndarray,
        n_iter: int = 4,
) -> np.ndarray:
    for iteration in range(n_iter):
        site_fractional, cell_index, best_mode, displacement = assign(
            pos, cell_matrix, modes)
        residual = np.linalg.norm(displacement, axis=1)
        median = float(np.median(residual))
        cutoff = max(6.0 * median, 1e-8)
        good = residual < cutoff
        fitted, *_ = np.linalg.lstsq(
            site_fractional[good], pos[good], rcond=None)
        cell_matrix_new = fitted.T
        change = float(np.max(np.abs(cell_matrix_new - cell_matrix)))
        logger.debug(
            "refine %d: med|u|=%.5g max|u|=%.5g good=%d |dA|=%.3g",
            iteration, median, residual.max(), int(good.sum()), change)
        cell_matrix = cell_matrix_new
        if change < 1e-10:
            break
    return cell_matrix


def occupancy(
        pos: np.ndarray,
        ids: np.ndarray,
        cell_matrix: np.ndarray,
        modes: np.ndarray,
) -> Dict[str, Any]:
    site_fractional, cell_index, best_mode, displacement = assign(
        pos, cell_matrix, modes)
    residual = np.linalg.norm(displacement, axis=1)
    n_modes = len(modes)
    cell_keys, cell_inverse = np.unique(cell_index, axis=0,
                                        return_inverse=True)
    site_key = cell_inverse.astype(np.int64) * n_modes + best_mode
    total = len(cell_keys) * n_modes
    counts = np.bincount(site_key, minlength=total)
    empty = np.flatnonzero(counts == 0)
    crowded = np.flatnonzero(counts >= 2)
    extra = []
    for key in crowded:
        members = np.flatnonzero(site_key == key)
        members = members[np.argsort(residual[members])]
        extra.extend(members[1:].tolist())
    extra = np.asarray(sorted(extra), dtype=np.int64)
    if len(empty):
        vacancy_centers = (
            cell_keys[empty // n_modes]
            + modes[empty % n_modes]
        ) @ cell_matrix.T
    else:
        vacancy_centers = np.zeros((0, 3))
    logger.debug(
        "sites=%d cells=%d modes=%d empty=%d crowded=%d extra_atoms=%d",
        total, len(cell_keys), n_modes, len(empty), len(crowded), len(extra))
    return dict(
        residual=residual,
        empty=empty,
        crowded=crowded,
        extra=extra,
        vacancy_centers=vacancy_centers,
        total=total,
        site_key=site_key,
    )
