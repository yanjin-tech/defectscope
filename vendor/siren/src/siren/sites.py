"""Ideal sites, atom displacements, and local innovation fields.

The intrinsic field is defined only by the snapshot:

* lattice ``cell_matrix`` and basis modes from the structure factor,
* atom field ``u_i = x_i - assigned ideal site``,
* site field ``d_s`` = distance from ideal site s to the nearest atom,
* innovation ``du_i = |u_i - local geometric median of u|``.

No reference structure, chemical/geometric descriptor, or hand-set distance
threshold defines the field.
"""
from __future__ import annotations

import logging
import itertools
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import lattice, modes, progress
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Dimensionless numerical guards for lattice selection.  A larger cell that
# is a true superlattice reproduces the same ideal sites, so its position
# residual ties; the 1% margin absorbs mode-centre estimation noise and lets
# the smallest such cell win.  The absolute floor only separates a resolved
# displacement from floating-point noise.
selection_margin = 1.01
selection_floor_frac = 1e-6
commensurate_tol = 1e-3
rank_atoms = 50000

# Candidate scoring merges an over-segmented histogram down to the cell's
# mode count.  Greedy merging is quadratic in the number of components at
# every step and is only affordable for a small histogram; above this count
# the single-linkage merge is used, which is one O(m^2) pass in compiled
# code.  This is a cost guard on candidate scoring, not a basis decision.
merge_greedy_max = 256

# Progress interval of the candidate-scoring loop.  The loop is the long
# silent stage on a snapshot with many commensurate cells; the line reports
# work done, not a detection decision.
candidate_log_step = 10

# A candidate lattice must explain the population, not only its median: the
# 70th percentile of |u| stays inside the bulk of a minority population (a
# rotated grain, a defect cluster) up to ~30% of the atoms, while a cell that
# is not a true periodicity leaves a large fraction off-site.  The median is
# blind to exactly that failure.
selection_quantile = 0.7

# Real-space check of a candidate lattice: a translation is accepted when it
# maps this fraction of a fixed subsample onto a same-species atom within
# 0.35 of the first-shell distance.  A true periodicity maps essentially
# every atom, including in a defective structure (a vacancy removes a single
# partner); a wrong cell that merely indexes the same ideal lattice still
# maps about 92% of a dense structure, because the atoms themselves are not
# invariant under it.  The check is strict for exactly that reason.
translation_miss_frac = 0.01
translation_miss_min = 1
translation_tol_frac = 0.35
translation_probe_atoms = 2048
translation_prefilter_atoms = 128

# A cell must tile the atoms: its basis has an integral number of sites, so
# ``ncell * n_modes`` equals the atom count up to the vacancies and
# interstitials the detector reports.  A commensurate but false cell leaves a
# large non-integral remainder (a 12-cell of a 160-atom crystal has 13.33
# atoms per cell).  The allowance is the same "a few defects" scale as above.
tiling_miss_frac = 0.01
tiling_miss_min = 1

# The atom count is only a proxy for the direct question: does the basis
# explain the snapshot?  A dilute disordered guest -- a mobile cation off its
# site in a different place in every cell of an MD frame -- changes the count
# by more than the tiling allowance while the host lattice is intact.  The
# site model must explain the snapshot's supermajority; the remainder is the
# anomaly population the detector exists to report.  A second phase leaves a
# quarter or more of the atoms off the shared lattice and stays refused.
basis_cover_min = 0.9
# A histogram peak is a sublattice mode only when it carries a real fraction
# of a mode's population.  A disordered guest spreads over peaks that hold
# about one atom each, a few percent of the atoms per mode; a thermally
# broadened or damaged host mode keeps a quarter or more of its atoms in a
# secondary peak and must survive the cut.  Dropping the guest peaks before
# the merge keeps them out of the host basis, where they would otherwise
# drag framework modes together.
bulk_weight_frac = 0.1

# Heavy thermal displacement, a disordered region or a rotated grain lowers a
# true translation's hit rate, but all three cell vectors are weakened alike.
# A false cell has one or two directions that land in empty space, so the
# weakest vector falls far below the strongest.  The absolute floor keeps a
# uniformly bad cell from qualifying as "equally weak".
translation_relative_frac = 0.5
translation_floor_frac = 0.5

# A disordered cell can still be the true lattice when thermal motion or a
# defect population weakens its translations.  Such a candidate ranks above
# the unexplainable tier when the selection quantile of |u| stays below this
# fraction of the first-shell distance.  This is a ranking criterion, not an
# acceptance test: acceptance asks how many atoms the basis explains, because
# the typical displacement is set by the temperature, not by the cell.
residual_scale_frac = 0.1


def _refine_lattice(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes_array: np.ndarray,
        n_iter: int = 5,
) -> np.ndarray:
    for _ in range(n_iter):
        site_fractional, _, _, displacement = lattice.assign(
            pos, cell_matrix, modes_array)
        residual = np.linalg.norm(displacement, axis=1)
        # Fit the inner half of the residual distribution: a defect
        # population must not drag the ideal lattice toward itself.
        good = residual <= np.median(residual)
        fitted, *_ = np.linalg.lstsq(
            site_fractional[good], pos[good], rcond=None)
        cell_matrix_new = fitted.T
        change = float(np.max(np.abs(cell_matrix_new - cell_matrix)))
        cell_matrix = cell_matrix_new
        if change < 1e-10:
            break
    return cell_matrix


def _refine_modes(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes_array: np.ndarray,
        n_iter: int = 8,
) -> np.ndarray:
    """Iterative circular mean per basis mode, robust to defect atoms."""
    modes_array = np.array(modes_array, dtype=float, copy=True)
    for _ in range(n_iter):
        _, _, best_mode, displacement = lattice.assign(
            pos, cell_matrix, modes_array)
        fractional = (np.linalg.solve(cell_matrix, pos.T).T) % 1.0
        new_modes = modes_array.copy()
        for mode_index in range(len(modes_array)):
            selected = np.flatnonzero(best_mode == mode_index)
            if len(selected) == 0:
                continue
            residual = np.linalg.norm(displacement[selected], axis=1)
            threshold = max(2.0 * float(np.median(residual)), 1e-8)
            keep = selected[residual <= threshold]
            if len(keep) == 0:
                continue
            angle = 2.0 * np.pi * fractional[keep]
            new_modes[mode_index] = (
                np.arctan2(np.sin(angle).mean(0),
                           np.cos(angle).mean(0))
                / (2.0 * np.pi)
            ) % 1.0
        shift = float(np.max(
            np.abs(((new_modes - modes_array + 0.5) % 1.0) - 0.5)))
        modes_array = new_modes
        if shift < 1e-6:
            break
    return modes_array


def _mode_stats(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes_array: np.ndarray,
        ncell: int,
) -> Tuple[np.ndarray, np.ndarray]:
    _, cell_index, best_mode, _ = lattice.assign(pos, cell_matrix, modes_array)
    n_modes = len(modes_array)
    counts = np.bincount(best_mode, minlength=n_modes)
    occupancy = counts / float(ncell)
    rows = np.empty((len(pos), 4), np.int64)
    rows[:, 0] = best_mode
    rows[:, 1:] = cell_index
    unique = np.unique(rows, axis=0)
    coverage = np.bincount(unique[:, 0], minlength=n_modes) / float(ncell)
    return occupancy, coverage


def _bulk_components(
        raw_modes: np.ndarray,
        raw_weights: np.ndarray,
        n_modes: int,
        atoms_per_mode: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep the histogram peaks a sublattice can produce.

    A basis mode is occupied in nearly every cell, so its histogram weight
    is a real fraction of the average mode population.  A disordered guest
    is not a sublattice: a cloud of guest positions leaves many low-weight
    peaks, at most one atom per cell each, and merging those into the basis
    drags framework modes together.  Dropping them before the merge keeps
    the guest out of the host basis, where it would otherwise corrupt the
    ideal sites; the guest atoms then become the off-site population the
    detector reports.  If too few peaks survive the cut, the histogram is
    over-segmented rather than guest-contaminated, and every peak is kept.
    """
    raw_weights = np.asarray(raw_weights, dtype=float)
    keep = raw_weights >= bulk_weight_frac * float(atoms_per_mode)
    if int(keep.sum()) < int(n_modes):
        return raw_modes, raw_weights
    return np.asarray(raw_modes)[keep], raw_weights[keep]


def _merge_to(
        components: np.ndarray,
        component_weights: np.ndarray,
        cell_matrix: np.ndarray,
        n_modes: int,
) -> np.ndarray:
    # Greedy merging costs O((m - n_modes) * m^2) in Python; single-linkage
    # merging costs O(m^2) in compiled code.  A large over-segmented
    # histogram is a candidate-scoring problem, not a basis decision, so the
    # fast path is used whenever the greedy pass would dominate the run.
    if len(components) > 2 * n_modes or len(components) > merge_greedy_max:
        return modes.merge_modes_fast(
            components, component_weights, cell_matrix, n_modes)[0]
    return modes.merge_modes(components, component_weights, cell_matrix, n_modes)[0]


def _component_bulk(
        components: np.ndarray,
        modes_array: np.ndarray,
        bulk: np.ndarray,
        cell_matrix: np.ndarray,
) -> np.ndarray:
    metric = cell_matrix.T @ cell_matrix
    keep = np.empty(len(components), dtype=bool)
    for i, component in enumerate(components):
        delta = modes_array - component
        delta -= np.rint(delta)
        d2 = np.einsum("ni,ij,nj->n", delta, metric, delta)
        keep[i] = bool(bulk[int(np.argmin(d2))])
    return keep


def _consistent_modes(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes_array: np.ndarray,
        components: Optional[Tuple[np.ndarray, np.ndarray]],
        n_modes: int,
        ncell: int,
        max_iter: int = 6,
) -> Tuple[int, np.ndarray]:
    """Settle the mode count and the basis modes on the bulk lattice."""
    if components is None:
        return n_modes, modes_array
    component_modes, component_weights = components
    seen = set()
    for _ in range(max_iter):
        occupancy, coverage = _mode_stats(pos, cell_matrix, modes_array, ncell)
        bulk = coverage >= 0.5
        n_modes_new = int(np.floor(float(np.sum(occupancy[bulk])) + 0.5))
        if n_modes_new < 1 or n_modes_new > len(component_modes):
            break
        if n_modes_new == n_modes and bool(bulk.all()):
            break
        if n_modes_new in seen:
            break
        seen.add(n_modes)
        keep = (
            _component_bulk(component_modes, modes_array, bulk, cell_matrix)
            if not bool(bulk.all())
            else np.ones(len(component_modes), dtype=bool)
        )
        if keep.sum() < n_modes_new:
            keep = np.ones(len(component_modes), dtype=bool)
        n_modes = n_modes_new
        modes_array = _merge_to(
            component_modes[keep], component_weights[keep], cell_matrix, n_modes)
        modes_array = _refine_modes(pos, cell_matrix, modes_array)
    return n_modes, modes_array


def _probe_positions(
        pos: np.ndarray,
        max_atoms: int = rank_atoms,
        seed: int = 0,
) -> np.ndarray:
    """A fixed random subset for ranking candidate cells."""
    if len(pos) <= max_atoms:
        return pos
    rng = np.random.default_rng(seed)
    index = np.sort(rng.permutation(len(pos))[:max_atoms])
    return pos[index]


def _mode_residual(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        n_modes: int,
        modes_grid: int,
        spacing: float,
) -> Tuple[float, float]:
    """How well one cell's ideal sites explain the atoms.

    Returns the ``selection_quantile`` of |u| and the fraction of atoms the
    ideal sites explain within the translation tolerance.  The quantile
    ranks candidates: a cell that leaves a large minority off its sites is
    exposed, while a cell that explains almost every atom is unaffected by
    a small defect population.  The absolute quantile is not a validity
    test, because a finite-temperature snapshot vibrates around its ideal
    sites by that much; the explained fraction is.  The cell's own basis is
    discovered with the same histogram used by the full pipeline, so both
    numbers compare how well each candidate lattice explains the actual
    positions, not only the diffraction peaks.
    """
    for grid in (modes_grid, 2 * modes_grid):
        try:
            raw_modes, raw_weights = lattice.find_modes(
                pos, cell_matrix, n_grid=grid)
        except Exception:
            continue
        if len(raw_modes) < n_modes:
            continue
        raw_modes, raw_weights = _bulk_components(
            raw_modes, raw_weights, n_modes, len(pos) / float(n_modes))
        trial_modes = _merge_to(
            raw_modes, raw_weights, cell_matrix, n_modes)
        _, _, _, displacement = lattice.assign(
            pos, cell_matrix, trial_modes)
        residual = np.linalg.norm(displacement, axis=1)
        tolerance = translation_tol_frac * float(spacing)
        coverage = float((residual <= tolerance).mean())
        return float(np.quantile(residual, selection_quantile)), coverage
    return float("inf"), 0.0


def _species_trees(
        wrapped: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        reach: float,
) -> Dict[int, Any]:
    """One periodic neighbour tree per chemical species."""
    return {
        int(species): box.tree(wrapped[types == species], reach=reach)
        for species in np.unique(types)
    }


def _is_box_vector(box: PeriodicBox, shift: np.ndarray) -> bool:
    """Whether a shift is an integer combination of the snapshot box vectors."""
    fractional = np.asarray(shift, dtype=float) @ box.inv_cell
    return bool(np.max(np.abs(fractional - np.rint(fractional)))
                < commensurate_tol)


def _translation_match(
        wrapped: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        trees: Dict[int, Any],
        shift: np.ndarray,
        tolerance: float,
        index: np.ndarray,
) -> float:
    shifted = box.wrap(wrapped[index] + np.asarray(shift, dtype=float))
    # A shift by a full box vector maps every atom onto its own periodic
    # image; any other shift must land on a different atom.  Excluding the
    # self image closes the loophole where a shift shorter than the tolerance
    # would otherwise look perfectly periodic.
    exclude_self = not _is_box_vector(box, shift)
    hit = np.zeros(len(index), dtype=bool)
    for species, tree in trees.items():
        chosen = np.flatnonzero(types[index] == species)
        if not len(chosen):
            continue
        distance, _ = tree.query(
            shifted[chosen], 1, exclude_self=exclude_self)
        hit[chosen] = distance[:, 0] < tolerance
    return float(hit.mean())


def translation_match(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        shift: np.ndarray,
        tolerance: float,
        index: Optional[np.ndarray] = None,
) -> float:
    """Fraction of atoms whose image under ``shift`` lands on a same-species atom.

    A true lattice translation maps every atom onto the corresponding atom of
    the next cell, including in a defective structure (a vacancy removes a
    single partner).  A false translation maps only the few percent that
    happen to fall near an atom.
    """
    wrapped = box.wrap(pos)
    types = np.asarray(types)
    if index is None:
        index = np.arange(len(wrapped), dtype=np.int64)
    index = np.asarray(index, dtype=np.int64)
    trees = _species_trees(wrapped, types, box, tolerance)
    return _translation_match(
        wrapped, types, box, trees, shift, tolerance, index)


def _probe_index(pos: np.ndarray, max_atoms: int = translation_probe_atoms) -> np.ndarray:
    if len(pos) <= max_atoms:
        return np.arange(len(pos), dtype=np.int64)
    rng = np.random.default_rng(0)
    return np.sort(rng.permutation(len(pos))[:max_atoms])


def _accepts_translation(match: float, count: int) -> bool:
    """A true translation may miss the partner of a few defects.

    A fraction alone is scale dependent: one vacancy in a two-cell toy is
    already an 11% miss rate.  A false translation in a dense crystal still
    reaches about 92%, so the allowance stays far below that.
    """
    misses = (1.0 - float(match)) * int(count)
    allowed = max(float(translation_miss_min),
                  translation_miss_frac * int(count))
    return misses <= allowed + 1e-9


def _accepts_basis_size(n_atoms: int, n_sites: int) -> bool:
    """Whether an integral basis of ``n_sites`` sites can tile the snapshot."""
    misses = abs(int(n_atoms) - int(n_sites))
    allowed = max(float(tiling_miss_min), tiling_miss_frac * int(n_atoms))
    return misses <= allowed + 1e-9


def _basis_explains_atoms(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes_array: np.ndarray,
        spacing: float,
        cover_min: float = basis_cover_min,
) -> bool:
    """Whether the ideal sites account for the snapshot's supermajority.

    The site model may leave a defect population off-site -- that population
    is what the detector reports -- but it must explain the bulk.  The
    tolerance is the translation tolerance used to accept the lattice itself,
    so an atom counted here is an atom the periodic model already owns.  This
    is the direct form of the tiling question: the count can drift with a
    dilute guest, the coverage cannot.
    """
    _, _, _, displacement = lattice.assign(pos, cell_matrix, modes_array)
    distance = np.linalg.norm(displacement, axis=1)
    tolerance = translation_tol_frac * float(spacing)
    coverage = float((distance <= tolerance).mean())
    logger.info(
        "basis coverage: %.4f of %d atoms within %.3f A (need %.2f)",
        coverage, len(pos), tolerance, float(cover_min))
    return coverage >= float(cover_min)


def _accepts_translation_matches(matches: List[float]) -> bool:
    """Whether all three cell vectors translate the atoms equally well."""
    high = max(matches)
    low = min(matches)
    if high < translation_floor_frac:
        return False
    return low >= translation_relative_frac * high


def _cell_matches(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        cell_matrix: np.ndarray,
        spacing: float,
) -> Tuple[List[float], int]:
    """Translation match of every cell vector on a fixed probe."""
    wrapped = box.wrap(pos)
    types = np.asarray(types)
    index = _probe_index(pos)
    tolerance = translation_tol_frac * spacing
    trees = _species_trees(wrapped, types, box, tolerance)
    matches = [
        _translation_match(
            wrapped, types, box, trees, vector, tolerance, index)
        for vector in cell_matrix.T
    ]
    return matches, len(index)


def _is_translation_cell(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        cell_matrix: np.ndarray,
        spacing: float,
) -> bool:
    """Whether every cell vector is a true translation of the snapshot."""
    matches, count = _cell_matches(pos, types, box, cell_matrix, spacing)
    return all(_accepts_translation(match, count) for match in matches)


def _disordered_is_valid(
        item: Dict[str, Any],
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        spacing: float,
) -> bool:
    """Accept a tiling cell whose translations are weakened by disorder.

    The strict translation test assumes atoms of neighbouring cells sit at
    nearly the same position.  A large disordered region, a rotated grain or
    a defect cluster breaks that assumption, yet the cell can still be the
    ideal lattice.  Such a cell is accepted only when it tiles the atoms, all
    three vectors translate equally well, and the ideal sites explain the
    snapshot's supermajority within the translation tolerance.  The residual
    itself cannot be the test: a finite-temperature frame vibrates around
    its ideal sites by an amount set by the temperature, so what matters is
    how many atoms the basis explains, not how small the typical distance
    is.  A cell that indexes only a minority orientation still leaves more
    than a tenth of the atoms outside the tolerance.
    """
    if not _accepts_basis_size(
            len(pos), int(item["ncell"]) * int(item["n_modes"])):
        return False
    matches, _ = _cell_matches(
        pos, types, box, item["cell_matrix"], spacing)
    if not _accepts_translation_matches(matches):
        return False
    return float(item["coverage"]) >= basis_cover_min


def _real_space_cells(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        spacing: float,
        ncell_max: int = 8,
) -> List[Dict[str, Any]]:
    """Commensurate cells whose three vectors are true translations.

    The reciprocal path can miss a lattice whose fundamental peaks fall below
    the peak threshold (a supercell with only a few coherent repeats).  Such
    a lattice is still commensurate with the box, and it is exactly the
    lattice under which the atom positions are invariant, so a direct
    translation test finds it without any peak.
    """
    cells = lattice.commensurate_cells(box, ncell_max=ncell_max)
    wrapped = box.wrap(pos)
    types = np.asarray(types)
    index = _probe_index(pos)
    small = _probe_index(pos, max_atoms=translation_prefilter_atoms)
    tolerance = translation_tol_frac * spacing
    trees = _species_trees(wrapped, types, box, tolerance)
    kept: List[Dict[str, Any]] = []
    cell_matrices: List[np.ndarray] = []
    inverses: List[np.ndarray] = []
    for item in cells:
        # A small sample rejects almost every cell; only the survivors pay
        # for the full probe.
        if not _accepts_translation(
                min(
                    _translation_match(
                        wrapped, types, box, trees, vector, tolerance, small)
                    for vector in item["cell_matrix"].T),
                len(small)):
            continue
        matches = [
            _translation_match(
                wrapped, types, box, trees, vector, tolerance, index)
            for vector in item["cell_matrix"].T
        ]
        if not _accepts_translation(min(matches), len(index)):
            continue
        cell_matrix = item["cell_matrix"]
        duplicate = False
        for kept_cell, kept_inverse in zip(cell_matrices, inverses):
            change = cell_matrix @ kept_inverse
            rounded = np.rint(change)
            if (np.max(np.abs(change - rounded)) < commensurate_tol
                    and abs(abs(np.linalg.det(rounded)) - 1.0)
                    < commensurate_tol):
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(dict(item, match=float(min(matches))))
        cell_matrices.append(cell_matrix)
        inverses.append(np.linalg.inv(cell_matrix))
    logger.debug(
        "real-space cells: %d of %d pass the translation test",
        len(kept), len(cells))
    return kept


def _translation_cells(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        spacing: float,
        n_vectors: int = 48,
        n_short: int = 12,
        n_candidates: int = 8,
        max_length_frac: float = 2.5,
) -> List[Dict[str, Any]]:
    """Cells built from the most frequent real-space translation vectors.

    The reciprocal path can miss a lattice whose fundamental peaks are weak
    through systematic extinction, even when its vectors are exact
    translations.  The pair-difference histogram finds them without a peak:
    a true translation appears in nearly every atom's neighbourhood, while a
    basis vector appears only in the fraction of atoms that has a partner.
    Vectors are averaged within their histogram bin, triples are snapped to
    the box's integer supercell, filtered by atom-count tiling, and ordered
    by cell volume so the primitive cell is tried before its supercells.
    """
    sample = _probe_positions(pos, max_atoms=translation_probe_atoms)
    if len(sample) < 3:
        return []
    k = min(12, len(sample) - 1)
    if k < 1:
        return []
    _, neighbour = box.knn(sample, k)
    neighbour = np.asarray(neighbour, dtype=np.int64).reshape(len(sample), k)
    vectors = box.minimum_image(sample[neighbour] - sample[:, None, :])
    length = np.linalg.norm(vectors, axis=2)
    keep = (length > 0.5 * spacing) & (length < max_length_frac * spacing)
    vectors = vectors[keep]
    if len(vectors) == 0:
        return []
    step = 0.05 * float(spacing)
    keys = np.rint(vectors / step).astype(np.int64)
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    order = np.argsort(-counts)[:n_vectors]
    refined: List[np.ndarray] = []
    for bin_index in order:
        mask = np.all(keys == unique[bin_index], axis=1)
        refined.append(np.asarray(vectors[mask].mean(axis=0), dtype=float))
    distinct: List[np.ndarray] = []
    for vector in refined:
        if any(np.linalg.norm(vector - other) < 0.1 * spacing
               or np.linalg.norm(vector + other) < 0.1 * spacing
               for other in distinct):
            continue
        distinct.append(vector)
    wrapped = box.wrap(pos)
    types = np.asarray(types)
    index = _probe_index(pos)
    small = _probe_index(pos, max_atoms=translation_prefilter_atoms)
    tolerance = translation_tol_frac * float(spacing)
    trees = _species_trees(wrapped, types, box, tolerance)
    good: List[np.ndarray] = []
    for vector in distinct:
        match_small = _translation_match(
            wrapped, types, box, trees, vector, tolerance, small)
        if not _accepts_translation(match_small, len(small)):
            continue
        match = _translation_match(
            wrapped, types, box, trees, vector, tolerance, index)
        if _accepts_translation(match, len(index)):
            good.append(vector)
    if len(good) < 3:
        return []
    good.sort(key=lambda vector: float(np.linalg.norm(vector)))
    good = good[:n_short]
    found: List[Tuple[float, int, np.ndarray]] = []
    for triple in itertools.combinations(range(len(good)), 3):
        cell_matrix = np.stack([good[i] for i in triple], axis=1)
        volume = abs(float(np.linalg.det(cell_matrix)))
        if volume <= 0.1 * float(spacing) ** 3:
            continue
        fractional = np.linalg.inv(cell_matrix) @ box.cell.T
        rounded = np.rint(fractional)
        if np.max(np.abs(fractional - rounded)) > 0.5:
            continue
        ncell = int(round(abs(np.linalg.det(rounded))))
        if ncell < 2:
            continue
        snapped = box.cell.T @ np.linalg.inv(rounded)
        n_modes = int(round(len(pos) / float(ncell)))
        if n_modes < 1 or not _accepts_basis_size(len(pos), ncell * n_modes):
            continue
        verified = True
        for vector in snapped.T:
            match = _translation_match(
                wrapped, types, box, trees, vector, tolerance, index)
            if not _accepts_translation(match, len(index)):
                verified = False
                break
        if not verified:
            continue
        found.append((abs(float(np.linalg.det(snapped))), ncell, snapped))
    found.sort(key=lambda item: item[0])
    cells: List[Dict[str, Any]] = []
    seen: List[np.ndarray] = []
    for volume, ncell, snapped in found:
        inverse = np.linalg.inv(snapped)
        duplicate = False
        for kept_inverse in seen:
            change = snapped @ kept_inverse
            change_rounded = np.rint(change)
            if (np.max(np.abs(change - change_rounded)) < 1e-6
                    and abs(abs(np.linalg.det(change_rounded)) - 1.0)
                    < 1e-6):
                duplicate = True
                break
        if duplicate:
            continue
        seen.append(inverse)
        cells.append(dict(
            cell_matrix=snapped, ncell=ncell, fit=0.0))
        if len(cells) >= n_candidates:
            break
    logger.debug(
        "translation cells: %d good vectors, %d candidates",
        len(good), len(cells))
    return cells


# A peak-derived basis carries the strain of the snapshot.  Over a
# supercell with many repeats a one-percent lattice error is a large
# fraction of a cell, so a candidate is snapped to the nearest commensurate
# cell of the box before it is scored.  Half a cell is the largest offset
# that can still be corrected by snapping; beyond that the candidate is a
# different lattice rather than a strained one.
snap_frac_tol = 0.5

# An ideal-site assignment is unambiguous while the typical displacement
# stays below half a first-shell distance.  This is a dimensionless sanity
# bound on an admissible cell, not a detection threshold: the coverage test
# below is what decides whether the basis explains the bulk.
assignment_residual_frac = 0.5

# Candidate scoring groups cells by volume.  Cells of the same volume are
# the same lattice in different bases, so a few representatives per volume
# group are enough for the parsimony search.
volume_group_frac = 0.03
volume_group_members = 2
parsimony_eval_max = 96

# Above this basis size the selected cell is large enough that a smaller
# interchangeable cell may have been crowded out of the reciprocal
# candidate list by an over-large superlattice.  The threshold is a cost
# guard: ordinary crystal cells (including the 76-atom zeolite cell) sit
# below it, while a defect-repeat cell that absorbed the defect does not.
parsimony_modes_min = 64
# The parsimony pre-pass is cheap on a sampled snapshot; above this atom
# count the sampled scoring is no longer negligible and the established
# selection path is kept.
parsimony_pre_max_atoms = 50000
# Below this atom count the established selection is already cheap; the
# pre-pass is only worth its candidate generation on the larger snapshots
# where a defect-repeat supercell can crowd the candidate list.
parsimony_pre_min_atoms = 8000
# A basis with hundreds or thousands of modes is not a compact crystal
# motif; in a polycrystal or a defect-repeat supercell it is the whole
# atomic block, one mode per atom, and the lattice model stops being
# identifiable (and costs quadratic memory in the channels).  This is a
# resource guard, not a detection threshold: such snapshots are handled by
# the lattice-free channels instead.
max_basis_modes = 512


def _snap_cell(box: PeriodicBox, cell_matrix: np.ndarray):
    """Snap a candidate to the nearest commensurate cell of the box."""
    fractional = np.linalg.inv(cell_matrix) @ box.cell.T
    rounded = np.rint(fractional)
    if float(np.max(np.abs(fractional - rounded))) > snap_frac_tol:
        return None
    determinant = abs(float(np.linalg.det(rounded)))
    ncell = int(round(determinant))
    if ncell < 2 or abs(determinant - ncell) > 1e-6:
        return None
    return box.cell.T @ np.linalg.inv(rounded), ncell


def _score_candidate(
        item: Dict[str, Any],
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        modes_grid: int,
        spacing: float,
        sample: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Residual, coverage and translation rank of one snapped candidate."""
    residual, coverage = _mode_residual(
        sample, item["cell_matrix"], item["n_modes"], modes_grid, spacing)
    if not np.isfinite(residual):
        return None
    matches, count = _cell_matches(
        pos, types, box, item["cell_matrix"], spacing)
    if all(_accepts_translation(match, count) for match in matches):
        rank = 0
    elif (_accepts_translation_matches(matches)
          and coverage >= basis_cover_min):
        rank = 1
    else:
        rank = 2
    return dict(
        item, residual=residual, coverage=coverage, rank=rank,
        matches=[float(match) for match in matches])


def _select_parsimonious(
        candidates: List[Dict[str, Any]],
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        modes_grid: int,
        spacing: float,
) -> Optional[Dict[str, Any]]:
    """The smallest cell that explains the bulk positions.

    A defect that repeats with the snapshot box is itself a translation of
    the defective structure.  That superlattice reproduces every atom, so a
    strict translation test cannot tell it from the crystal lattice; it
    simply carries one basis mode per atom in the repeat and absorbs the
    defect.  The crystal lattice is the cell with the fewest modes that
    still explains the supermajority of atoms.  Candidates are tried in
    increasing mode count, and within one mode count one representative per
    cell-volume group is scored; the first admissible tier wins.
    """
    sample = _probe_positions(pos)
    snapped: List[Dict[str, Any]] = []
    for item in candidates:
        snapped_cell = _snap_cell(box, item["cell_matrix"])
        if snapped_cell is None:
            continue
        cell_matrix, ncell = snapped_cell
        n_modes = int(np.floor(len(pos) / float(ncell) + 0.5))
        if n_modes < 1 or n_modes > len(pos):
            continue
        if not _accepts_basis_size(len(pos), ncell * n_modes):
            continue
        snapped.append(dict(
            item, cell_matrix=cell_matrix, ncell=ncell, n_modes=n_modes))
    if not snapped:
        return None
    order = sorted(
        range(len(snapped)),
        key=lambda index: (snapped[index]["n_modes"],
                           -snapped[index]["fit"]))
    evaluated: List[Dict[str, Any]] = []
    tier_modes = None
    tier_seen: Dict[int, int] = {}
    evaluations = 0

    def finish_tier() -> Optional[Dict[str, Any]]:
        admissible = [
            record for record in evaluated
            if record["n_modes"] == tier_modes
            and record["rank"] <= 1
            and record["coverage"] >= basis_cover_min
            and record["residual"] <= assignment_residual_frac * spacing
        ]
        if not admissible:
            return None
        return min(admissible, key=lambda record: record["residual"])

    parsimony_iter = progress.iter(
        order, total=len(order), desc="parsimony", unit="cell")
    for index in parsimony_iter:
        item = snapped[index]
        if tier_modes is None:
            tier_modes = item["n_modes"]
        elif item["n_modes"] != tier_modes:
            chosen = finish_tier()
            if chosen is not None:
                logger.info(
                    "parsimony lattice: n_modes=%d residual %.4g "
                    "coverage %.4f rank %d (scored %d candidates)",
                    chosen["n_modes"], chosen["residual"],
                    chosen["coverage"], chosen["rank"], evaluations)
                return chosen
            tier_modes = item["n_modes"]
            tier_seen = {}
        if evaluations >= parsimony_eval_max:
            break
        volume = abs(float(np.linalg.det(item["cell_matrix"])))
        bucket = int(np.floor(
            np.log(max(volume, 1e-12)) / np.log1p(volume_group_frac)))
        if tier_seen.get(bucket, 0) >= volume_group_members:
            continue
        tier_seen[bucket] = tier_seen.get(bucket, 0) + 1
        evaluations += 1
        record = _score_candidate(
            item, pos, types, box, modes_grid, spacing, sample)
        if record is not None:
            evaluated.append(record)
    if tier_modes is not None:
        chosen = finish_tier()
        if chosen is not None:
            logger.info(
                "parsimony lattice: n_modes=%d residual %.4g "
                "coverage %.4f rank %d (scored %d candidates)",
                chosen["n_modes"], chosen["residual"],
                chosen["coverage"], chosen["rank"], evaluations)
            return chosen
    logger.debug(
        "parsimony lattice: no admissible tier after %d evaluations",
        evaluations)
    return None


def _select_lattice(
        candidates: List[Dict[str, Any]],
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        modes_grid: int,
        spacing: Optional[float] = None,
) -> Dict[str, Any]:
    """Pick the simplest candidate cell that explains the positions.

    ``fit`` alone prefers an over-large cell whose dense reciprocal lattice
    indexes a minority orientation approximately.  A valid cell must first
    tile the periodic box and the atoms (an integral basis), and must not be
    the trivial one-cell lattice; among those, the position residual must be
    at the level of the best candidate, and ties go to the fewest basis modes.
    Candidates whose vectors are true translations outrank cells that only
    explain the positions, so a dense reciprocal candidate cannot hide the
    real lattice.
    """
    sample = _probe_positions(pos)
    if spacing is None:
        if len(sample) > 1:
            distance, _ = box.knn(sample, 1)
            spacing = float(np.median(distance))
        else:
            spacing = 1.0
    scored: List[Dict[str, Any]] = []
    candidate_iter = progress.iter(
        enumerate(candidates, 1), total=len(candidates),
        desc="lattice candidates", unit="cell")
    for position, item in candidate_iter:
        if position % candidate_log_step == 0:
            logger.info(
                "candidate scoring: %d/%d (%d accepted)",
                position, len(candidates), len(scored))
        snapped = _snap_cell(box, item["cell_matrix"])
        if snapped is None:
            continue
        cell_matrix, ncell = snapped
        if ncell < 2:
            # The trivial cell has one ideal site per atom and explains every
            # snapshot; it carries no structural information.
            continue
        n_modes = int(np.floor(len(pos) / float(ncell) + 0.5))
        if n_modes < 1 or n_modes > len(pos):
            continue
        if not _accepts_basis_size(len(pos), ncell * n_modes):
            continue
        residual, coverage = _mode_residual(
            sample, cell_matrix, n_modes, modes_grid, spacing)
        if not np.isfinite(residual):
            continue
        matches, count = _cell_matches(
            pos, types, box, cell_matrix, spacing)
        if all(_accepts_translation(match, count) for match in matches):
            rank = 0
        elif (_accepts_translation_matches(matches)
              and residual <= residual_scale_frac * spacing):
            rank = 1
        else:
            rank = 2
        scored.append(dict(
            item, cell_matrix=cell_matrix, ncell=ncell, n_modes=n_modes,
            residual=residual, coverage=coverage, rank=rank))
    if not scored:
        raise ValueError("no admissible lattice candidate")
    best_rank = min(item["rank"] for item in scored)
    valid = [item for item in scored if item["rank"] == best_rank]
    best = min(valid, key=lambda item: item["residual"])
    limit = max(
        selection_margin * best["residual"],
        selection_floor_frac * spacing)
    pool = [
        item for item in valid if item["residual"] <= limit]
    chosen = min(
        pool, key=lambda item: (item["n_modes"], -item["fit"]))
    logger.info(
        "lattice selection: %d scored, rank %d, best residual %.4g; "
        "n_modes=%d residual %.4g fit %.4f",
        len(scored), best_rank, best["residual"], chosen["n_modes"],
        chosen["residual"], chosen["fit"])
    return chosen

def _discover(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        grid: int,
        modes_grid: int,
        weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if weights is None:
        weights = lattice.species_weights(types, use_elements=False)
    structure = lattice.structure_factor(pos, box, grid, weights)
    q, values, q_norm = lattice.find_peaks(structure, box)
    candidates = lattice.infer_lattice_candidates(q, values, q_norm)
    probe = _probe_positions(pos, max_atoms=translation_probe_atoms)
    if len(probe) > 1:
        distance, _ = box.knn(probe, 1)
        spacing = float(np.median(distance))
    else:
        spacing = 1.0
    selected = None
    parsimony_pre = False
    if parsimony_pre_min_atoms <= len(pos) <= parsimony_pre_max_atoms:
        # A long candidate list means the strict translation tiers are
        # crowded.  The parsimony pass is cheap (it stops at the first
        # admissible mode tier) and finds the compact crystal cell directly;
        # only fall back to the full tier scoring when it finds nothing.
        extended = lattice.infer_lattice_candidates(
            q, values, q_norm, n_keep=512)
        quick = _select_parsimonious(
            extended, pos, types, box, modes_grid, spacing)
        if quick is not None:
            selected = quick
            parsimony_pre = True
            logger.info(
                "parsimony pre-selection: n_modes=%d residual %.4g "
                "coverage %.4f",
                int(quick["n_modes"]), float(quick["residual"]),
                float(quick["coverage"]))
    if selected is None:
        try:
            selected = _select_lattice(
                candidates, pos, types, box, modes_grid, spacing=spacing)
        except ValueError:
            selected = None
    is_translation = (
        selected is not None
        and _is_translation_cell(
            pos, types, box, selected["cell_matrix"], spacing))
    # The real-space translation fallback is a rescue for a lattice whose
    # fundamental peaks are extinguished.  A candidate that already explains
    # the supermajority of atoms needs no rescue, and skipping it keeps the
    # established path unchanged for ordinary crystals.
    needs_translation = (
        selected is None
        or float(selected.get("coverage", 1.0)) < basis_cover_min)
    if len(pos) <= rank_atoms and not parsimony_pre:
        # The peak-derived cell can describe the true lattice in a nearly
        # degenerate basis: all three vectors are true translations, but two
        # are huge supercell combinations, so the cell passes the translation
        # test and the compact basis is never tried.  The commensurate cells
        # of the box always contain that compact basis, so score them
        # alongside the peak candidates.
        cells = _real_space_cells(pos, types, box, spacing)
        if needs_translation:
            cells += _translation_cells(pos, types, box, spacing)
        if cells:
            try:
                refined = _select_lattice(
                    list(candidates) + cells, pos, types, box, modes_grid,
                    spacing=spacing)
            except ValueError:
                refined = None
            if refined is not None:
                selected = refined
                is_translation = _is_translation_cell(
                    pos, types, box, selected["cell_matrix"], spacing)
    # A large selected basis may be a defect superlattice that repeats with
    # the box.  That superlattice reproduces every atom, so a strict
    # translation test cannot tell it from the crystal lattice; it carries
    # one basis mode per atom in the repeat and absorbs the defect.  Search
    # the fuller reciprocal candidate list for the smallest cell that still
    # explains the bulk positions and translates equally in all directions.
    if (selected is not None
            and int(selected["n_modes"]) > parsimony_modes_min):
        extended = lattice.infer_lattice_candidates(
            q, values, q_norm, n_keep=512)
        better = _select_parsimonious(
            extended, pos, types, box, modes_grid, spacing)
        if (better is not None
                and int(better["n_modes"]) < int(selected["n_modes"])):
            logger.info(
                "parsimony override: %d -> %d basis modes "
                "(coverage %.3f, residual %.4g)",
                int(selected["n_modes"]), int(better["n_modes"]),
                float(better["coverage"]), float(better["residual"]))
            selected = better
            is_translation = _is_translation_cell(
                pos, types, box, selected["cell_matrix"], spacing)
    if selected is None:
        raise ValueError(
            "snapshot has no identifiable non-trivial translation "
            "periodicity; a single unit cell has one ideal site per atom, "
            "and a commensurate cell whose basis does not tile the atom "
            "count cannot support structural anomaly detection. Provide a "
            "snapshot whose simulation box contains at least two "
            "independent repeats of the cell; replicating this frame does "
            "not add information.")
    if not is_translation and not _disordered_is_valid(
            selected, pos, types, box, spacing):
        raise ValueError(
            "snapshot has no identifiable non-trivial translation "
            f"periodicity (selected ncell={selected['ncell']}, "
            f"basis modes={selected.get('n_modes', 0)}, "
            f"periodic fit={float(selected.get('fit', 0.0)):.3f}, "
            f"coverage={float(selected.get('coverage', 0.0)):.3f}); a single "
            "unit cell has one ideal site per atom, so structural anomalies "
            "are not identifiable. Provide a snapshot whose simulation box "
            "contains at least two independent repeats of the cell; "
            "replicating this frame does not add information.")
    cell_matrix = selected["cell_matrix"]
    fit = selected["fit"]
    ncell = selected["ncell"]
    n_modes = selected["n_modes"]
    if n_modes > max_basis_modes:
        raise ValueError(
            f"the identified cell has {n_modes} basis modes "
            f"(limit {max_basis_modes}); a snapshot whose smallest admissible "
            "cell is a large atomic block has no compact global lattice and "
            "is analysed with the lattice-free channels")

    fractional = (np.linalg.solve(cell_matrix, pos.T).T) % 1.0
    chosen, last_error, components = None, None, None
    for mode_grid in (modes_grid, int(round(1.5 * modes_grid)),
                      2 * modes_grid):
        try:
            raw_modes, raw_weights = lattice.find_modes(
                pos, cell_matrix, n_grid=mode_grid)
            raw_modes, raw_weights = _bulk_components(
                raw_modes, raw_weights, n_modes, len(pos) / float(n_modes))
            trial_modes, trial_weights = raw_modes, raw_weights
            if len(trial_modes) > n_modes:
                trial_modes = _merge_to(
                    trial_modes, trial_weights, cell_matrix, n_modes)
            elif len(trial_modes) < n_modes:
                raise RuntimeError(
                    f"only {len(trial_modes)} histogram modes < "
                    f"n_modes={n_modes} at grid {mode_grid}")
            trial_types, _ = lattice.mode_species(
                fractional, types, trial_modes, cell_matrix)
            chosen = (trial_modes, trial_weights, trial_types)
            components = (raw_modes, raw_weights)
            break
        except Exception as error:  # try a finer histogram grid
            last_error = error
    if chosen is None:
        # A candidate cell whose histogram cannot be decomposed into its
        # basis modes is not a usable global lattice.  Raise the same
        # ValueError class as the other lattice refusals so the caller can
        # fall back to the lattice-free channels instead of crashing.
        raise ValueError(
            f"the identified cell has {n_modes} basis modes, but the "
            f"histogram did not resolve them at grids "
            f"{modes_grid}, {int(round(1.5 * modes_grid))}, "
            f"{2 * modes_grid} ({last_error}); the snapshot is analysed "
            "with the lattice-free channels")
    modes_array, _, mode_types = chosen
    cell_matrix = _refine_lattice(pos, cell_matrix, modes_array)
    # Snap the refined lattice to exact box commensurability.
    supercell_ref = np.rint(np.linalg.inv(cell_matrix) @ box.cell.T).astype(int)
    cell_matrix = box.cell.T @ np.linalg.inv(supercell_ref)
    modes_array = _refine_modes(pos, cell_matrix, modes_array)
    n_modes, modes_array = _consistent_modes(
        pos, cell_matrix, modes_array, components, n_modes, ncell)
    # Dropping an unoccupied mode is legitimate only when its atoms are
    # absent too (a vacancy ordering), and then the product still matches.
    # A dilute disordered guest breaks the count without breaking the host
    # lattice, so the product is not the decision: the basis is refused only
    # when it also fails to explain the snapshot's atoms.
    if (not _accepts_basis_size(len(pos), ncell * n_modes)
            and not _basis_explains_atoms(
                pos, cell_matrix, modes_array, spacing)):
        raise ValueError(
            "the identified cell does not tile the atoms after mode "
            f"consistency: {ncell} cells x {n_modes} modes = "
            f"{ncell * n_modes} ideal sites for {len(pos)} atoms.  The "
            "snapshot is a single unit cell of this lattice, or its "
            "disorder is too extensive for a reference lattice; provide a "
            "snapshot whose simulation box contains at least two "
            "independent repeats of the true cell.")
    mode_types, _ = lattice.mode_species(
        (np.linalg.solve(cell_matrix, pos.T).T) % 1.0, types, modes_array, cell_matrix)
    logger.debug(
        "lattice: ncell=%d n_modes=%d fit=%.4f det=%.3f",
        ncell, n_modes, fit, np.linalg.det(cell_matrix))
    return dict(
        cell_matrix=cell_matrix, modes=modes_array, mtypes=mode_types, n_modes=n_modes,
        ncell=ncell, fit=fit)


def discover(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        grid: int = 256,
        modes_grid: int = 96,
        weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Discover the lattice and basis modes without emitting output."""
    return _discover(pos, types, box, grid, modes_grid, weights=weights)


def _complete_cell_origins(
        representative: np.ndarray,
        cell_matrix: np.ndarray,
        box: PeriodicBox,
        n_expected: int,
        tol: float,
) -> np.ndarray:
    """Add cell origins that a vacancy removed from the observed list.

    When the basis has one atom, a vacancy can remove the only atom in a
    cell, so ``cluster_origins`` sees fewer origins than the lattice contains.
    Enumerate the integer translations of the cell lattice inside the box and
    append only the missing origins.  This is geometric completion of the
    lattice, not a detection threshold; it lets the vacancy channel see the
    empty ideal site.
    """
    if len(representative) >= int(n_expected) or len(representative) == 0:
        return representative
    # cell_matrix columns are the cell vectors; box.cell rows are the box
    # vectors, so box.cell = supercell @ cell_matrix.T.  Expressing the box
    # in the cell basis and the cell translations in the box basis both
    # need the same transpose, which matters for non-orthogonal cells.
    supercell = box.cell @ np.linalg.inv(cell_matrix).T
    rounded = np.rint(supercell)
    if np.max(np.abs(supercell - rounded)) > 1e-6:
        return representative
    determinant = int(round(abs(float(np.linalg.det(rounded)))))
    if determinant != int(n_expected) or determinant <= 0:
        return representative
    inverse = np.linalg.inv(rounded)
    corners = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
    bounds = corners @ rounded
    low = np.floor(bounds.min(axis=0)).astype(int) - 1
    high = np.ceil(bounds.max(axis=0)).astype(int) + 1
    origins = list(representative)
    for cell in itertools.product(
            range(low[0], high[0] + 1),
            range(low[1], high[1] + 1),
            range(low[2], high[2] + 1)):
        cell = np.asarray(cell, dtype=float)
        fractional = cell @ inverse
        if np.any(fractional < -1e-8) or np.any(fractional >= 1.0 - 1e-8):
            continue
        candidate = box.wrap(
            representative[0] + cell_matrix @ cell)
        if any(float(box.distance(candidate, other)) < tol
               for other in origins):
            continue
        origins.append(candidate)
        if len(origins) >= int(n_expected):
            break
    out = np.asarray(origins, dtype=float)
    logger.debug(
        "cell origins: observed %d, completed to %d (expected %d)",
        len(representative), len(out), int(n_expected))
    return out


def build_sites(
        pos: np.ndarray,
        types: np.ndarray,
        lattice_result: Dict[str, Any],
        box: PeriodicBox,
        tol: float = 0.25,
) -> Dict[str, Any]:
    """Periodic ideal-site list from clustered cell origins + basis modes."""
    cell_matrix = lattice_result["cell_matrix"]
    modes_array = lattice_result["modes"]
    site_fractional, cell_index, best_mode, assignment_u = lattice.assign(
        pos, cell_matrix, modes_array)
    origin = cell_index @ cell_matrix.T
    component, n_component, pairs, n_unique = modes.cluster_origins(
        origin, box, tol)
    n_modes = len(modes_array)
    representative = np.zeros((n_component, 3))
    for index in range(len(component) - 1, -1, -1):
        representative[component[index]] = origin[index]
    representative = _complete_cell_origins(
        representative, cell_matrix, box,
        int(lattice_result.get("ncell", n_component)), tol)
    n_component = len(representative)
    basis = modes_array @ cell_matrix.T
    delta = pos - (representative[component] + basis[best_mode])
    delta = box.minimum_image(delta)
    sites = (representative[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    site_component = np.repeat(np.arange(n_component), n_modes)
    site_mode = np.tile(np.arange(n_modes), n_component)
    return dict(
        sites=sites,
        site_comp=site_component,
        site_mode=site_mode,
        comp=component,
        best_m=best_mode,
        n_int=cell_index,
        ncomp=n_component,
        u=delta,
        u_assign=assignment_u,
        sf=site_fractional,
        pairs=pairs,
        nuk=n_unique,
    )


def repair_assignment(
        pos: np.ndarray,
        site_data: Dict[str, Any],
        n_modes: int,
        box: PeriodicBox,
        k: int = 12,
        n_iter: int = 3,
        frac: float = 0.5,
        cand_mult: float = 5.0,
) -> Dict[str, Any]:
    """Re-assign atoms to the ideal site predicted by local coherence."""
    n = len(pos)
    posw = box.wrap(pos)
    sitesw = box.wrap(site_data["sites"])
    site_of = site_data["comp"].astype(np.int64) * n_modes + site_data["best_m"]
    counts = np.bincount(site_of, minlength=len(sitesw))
    u = site_data["u"].copy()
    for _ in range(n_iter):
        _, neighbours = box.knn(posw, k=min(k, n - 1))
        u_bar = u[neighbours].mean(axis=1)
        predicted = box.wrap(posw - u_bar)
        residual = np.linalg.norm(u - u_bar, axis=1)
        threshold = max(cand_mult * float(np.median(residual)), 1e-12)
        candidate = np.flatnonzero(residual > threshold)
        if len(candidate) == 0:
            break
        order = candidate[np.argsort(-residual[candidate])]
        _, site_index = box.query_against(sitesw, predicted[order], k=1)
        moved = 0
        for atom, site in zip(order, site_index):
            site = int(site)
            if counts[site] == 0 and site != site_of[atom]:
                dvec = box.minimum_image(predicted[atom] - sitesw[site])
                if float(np.linalg.norm(dvec)) < frac * residual[atom]:
                    counts[site_of[atom]] -= 1
                    counts[site] += 1
                    site_of[atom] = site
                    u[atom] = box.minimum_image(posw[atom] - sitesw[site])
                    moved += 1
        if moved == 0:
            break
    out = dict(site_data)
    out["comp"] = site_of // n_modes
    out["best_m"] = site_of % n_modes
    out["u"] = u
    out["site_of"] = site_of
    return out


def _geometric_median(
        x: np.ndarray,
        n_iter: int = 6,
        eps: float = 1e-12,
) -> np.ndarray:
    """Weiszfeld geometric median of (n, k, 3) displacements."""
    median = x.mean(axis=1)
    for _ in range(n_iter):
        distance = np.linalg.norm(x - median[:, None, :], axis=2)
        weight = 1.0 / np.maximum(distance, eps)
        median = np.einsum("nk,nkc->nc", weight, x) / np.maximum(
            weight.sum(axis=1, keepdims=True), eps)
    return median


def fields(
        pos: np.ndarray,
        types: np.ndarray,
        site_data: Dict[str, Any],
        box: PeriodicBox,
        k: int = 12,
        chunk: int = 100000,
) -> Dict[str, Any]:
    """Site field d, atom field |u|, and local innovation du."""
    posw = box.wrap(pos)
    sitesw = box.wrap(site_data["sites"])
    d, nearest = box.query_against(posw, sitesw, k=1)
    k_neighbours = min(k, len(posw) - 1)
    u = site_data["u"]
    du = np.empty(len(posw))
    for start in range(0, len(posw), chunk):
        end = min(start + chunk, len(posw))
        _, neighbour_index = box.knn_subset(
            posw, np.arange(start, end), k_neighbours)
        local = _geometric_median(u[neighbour_index])
        du[start:end] = np.linalg.norm(u[start:end] - local, axis=1)
    residual = np.linalg.norm(u, axis=1)
    return dict(
        d=d, nearest=nearest, du=du, resid=residual, k=k_neighbours)


def analyze_snapshot(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        k: int = 12,
        grid: int = 256,
        modes_grid: int = 96,
        weights: Optional[np.ndarray] = None,
        lattice_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    start = time.time()
    if lattice_result is None:
        lattice_result = discover(
            pos, types, box, grid=grid, modes_grid=modes_grid, weights=weights)
    site_data = build_sites(pos, types, lattice_result, box)
    site_data = repair_assignment(
        pos, site_data, lattice_result["n_modes"], box, k=k)
    field_data = fields(pos, types, site_data, box, k=k)
    expected = lattice_result["mtypes"][site_data["best_m"]]
    mismatch = types != expected
    return dict(
        lattice=lattice_result,
        sites=site_data,
        fields=field_data,
        expected_species=expected,
        species_mismatch=mismatch,
        elapsed=time.time() - start,
    )


def occupancy(
        site_data: Dict[str, Any],
        n_modes: int,
) -> Dict[str, np.ndarray]:
    """Site occupancy from the assignment: 0 = vacancy-like, 2+ = crowded."""
    counts = np.bincount(
        site_data["comp"] * n_modes + site_data["best_m"],
        minlength=site_data["ncomp"] * n_modes,
    )
    return dict(
        counts=counts,
        empty=np.flatnonzero(counts == 0),
        crowded=np.flatnonzero(counts >= 2),
    )


def excess_occupants(
        site_data: Dict[str, Any],
        n_modes: int,
) -> np.ndarray:
    """Atoms that cannot fit on their assigned ideal site.

    An ideal site hosts one atom.  At a site with ``count >= 2`` occupants,
    the ``count - 1`` atoms farthest from the site cannot be its host; they
    are the excess atoms left by the local rearrangement.  The nearest
    occupant stays unflagged because, without a reference structure, it is
    the best candidate for the atom that belongs to that site.
    """
    counts = occupancy(site_data, n_modes)["counts"]
    site_of = site_data.get("site_of")
    if site_of is None:
        site_of = (
            np.asarray(site_data["comp"], dtype=np.int64) * n_modes
            + np.asarray(site_data["best_m"], dtype=np.int64))
    else:
        site_of = np.asarray(site_of, dtype=np.int64)
    u_norm = np.linalg.norm(
        np.asarray(site_data["u"], dtype=float), axis=1)
    order = np.lexsort((-u_norm, site_of))
    sorted_site = site_of[order]
    new_group = np.ones(len(order), dtype=bool)
    new_group[1:] = sorted_site[1:] != sorted_site[:-1]
    group_start = np.flatnonzero(new_group)
    group_id = np.cumsum(new_group) - 1
    rank = np.arange(len(order), dtype=np.int64) - group_start[group_id]
    flag = np.zeros(len(site_of), dtype=bool)
    flag[order] = rank < (counts[sorted_site] - 1)
    return flag
