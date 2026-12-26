"""Planar-defect detection from layer stacking words.

A phase interface, a stacking fault or a twin changes the *basis*, not the
translation lattice: the two phases can share the same lattice vectors, so
the global ideal-site model absorbs both and reports nothing.  What changes
at the interface is the stacking of planes along one axis.

The detector works on objects that are intrinsic to the snapshot:

1. Project the atoms on one box axis.  The inter-layer gaps form one class
   separated from the intra-layer gaps by a large ratio; the mid-planes of
   the wide gaps cut the stack into layers.  No distance is set by hand.
2. For every pair of layers, find the in-plane translation that puts the
   largest fraction of one layer's atoms onto same-species atoms of the
   other.  Layers of one phase match almost completely; layers of different
   phases match only partially.
3. The same/different cut is the largest significant gap in that fraction
   distribution (``decision.gap_sig``).  Layers are grouped into types by
   mutual matching.
4. The type word along the axis is segmented into runs that repeat with a
   period.  A run must show its period at least twice.  The word is treated
   as cyclic: a phase block may straddle the periodic boundary, and the
   rotation with the fewest runs is the one that does not cut a block.
5. The two layers on both sides of every junction between two runs are the
   planar defect.  A bulk crystal words a single periodic run and gives no
   junction.

Nothing here uses a reference structure, a defect label, a hand-built
descriptor or a material-specific distance.  ``layer_tol_frac`` is a matching
tolerance relative to the snapshot's own first-shell distance, and
``layer_sig_min`` is a numerical resolution guard for the pair distribution,
not a physical threshold.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import decision, fields
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Gap class ratio that separates inter-layer from intra-layer spacings.
layer_ratio_min = 3.0
# Inter-layer spacings of one stack are nearly equal: buckling and thermal
# displacement spread them, but they stay one class.  A projection through a
# 3D framework has gaps spanning a continuum, and a few symmetry-equivalent
# atoms sharing a projection must not turn that continuum into a stack.  The
# coefficient of variation is a shape guard on the gap class, not a physical
# length.
layer_gap_cv_max = 0.5
# In-plane matching tolerance as a fraction of the first-shell distance.
layer_tol_frac = 0.15
# Resolution guard for the layer-pair match distribution.  A two-block split
# of n(n-1) pair fractions leaves a gap far above the local spacing; a
# continuum of thermal values does not reach this gap-to-spacing ratio.
layer_sig_min = 12.0
# Cost guards, not detection thresholds.  The pairwise layer match is
# quadratic in the layer count: a large supercell cut into hundreds of
# planes is a bulk crystal, and running the pair loop on it would dominate
# the whole detection.  Interface snapshots have a few tens of layers.
layer_max_layers = 64
# Pair-count budget of the full match matrix.  A stack beyond it is a bulk
# or polycrystalline projection; the adjacent-layer pre-check has already
# failed to rule it out as a single stack, and the quadratic matrix would
# dominate the run without changing the answer.  Resource guard, not a
# detection threshold.
layer_max_pairs = 400
layer_shift_atoms = 64
layer_score_atoms = 256
layer_seed = 0
# Progress interval of the pairwise layer match matrix.  The matrix is the
# long silent stage on a many-layer projection; the line reports work done,
# not a detection decision.
layer_log_step = 8
# A stack whose adjacent layers all match at the same high level is one
# phase: there is no junction to segment, and the full pair matrix is pure
# cost.  The pre-check is relative to the stack's own median match, so it
# does not set a physical threshold; a phase boundary always leaves a low
# adjacent pair and falls through to the full matrix.
layer_precheck_median = 0.9
layer_precheck_frac = 0.9
# A stack whose adjacent matches are all the same (all high, or all low)
# has no phase junction: the full pair matrix cannot find a significant
# split.  Only a spread in the adjacent matches can mark a boundary.
layer_precheck_spread = 0.15
# A projected stack whose inter-layer gap is below half the first-shell
# distance is not a family of atomic planes.  Successive planes of a 3D
# crystal cannot be that close without their atoms interpenetrating, so the
# projection is reading two interleaved sublattices (an HCP cell along a
# close-packed row) as a stack.  This is a geometric consistency guard on
# the snapshot's own first-shell distance, not a material spacing.
layer_spacing_frac = 0.5


def _gap_class(
        frac_axis: np.ndarray,
        ratio_min: float = layer_ratio_min,
        spacing_cv_max: float = layer_gap_cv_max,
) -> Tuple[np.ndarray, np.ndarray]:
    """Selected inter-layer gaps and the mid-planes that cut the stack."""
    values = np.sort(np.asarray(frac_axis, dtype=float) % 1.0)
    if len(values) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    gaps = np.diff(np.concatenate([values, [values[0] + 1.0]]))
    ordered = np.sort(gaps)[::-1]
    ratios = ordered[:-1] / np.maximum(ordered[1:], 1e-300)
    above = np.flatnonzero(ratios >= float(ratio_min))
    if len(above) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    index = int(above[0])
    selected = ordered[:index + 1]
    spread = float(selected.std() / max(float(selected.mean()), 1e-300))
    if spread > float(spacing_cv_max):
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    cut = 0.5 * (ordered[index] + ordered[index + 1])
    centers = (values + 0.5 * gaps) % 1.0
    return selected, np.sort(centers[gaps >= cut])


def layer_split(
        frac_axis: np.ndarray,
        ratio_min: float = layer_ratio_min,
        spacing_cv_max: float = layer_gap_cv_max,
) -> np.ndarray:
    """Mid-planes that cut one axis into layers.

    The projected coordinates are sorted modulo one.  The inter-layer gaps
    form one class, much wider than the intra-layer gaps (atoms of one
    buckled plane are close together), and that class is tight: the gaps
    between successive planes differ only by buckling and displacement.  The
    first ratio ``>= ratio_min`` from the largest gap down isolates the
    class, and its coefficient of variation must stay below
    ``spacing_cv_max``; otherwise the projection is a 3D framework, not a
    stack, and no cut is returned.  Every gap at or above the cut is an
    inter-layer gap; the boundary is its mid-plane.
    """
    _, boundaries = _gap_class(frac_axis, ratio_min, spacing_cv_max)
    return boundaries


def layer_labels(
        frac_axis: np.ndarray,
        boundaries: np.ndarray,
) -> np.ndarray:
    """Layer index of every atom; the layer across the seam is one layer."""
    values = np.asarray(frac_axis, dtype=float) % 1.0
    boundaries = np.asarray(boundaries, dtype=float)
    if len(boundaries) == 0:
        return np.zeros(len(values), dtype=np.int64)
    labels = np.searchsorted(boundaries, values)
    labels[labels == len(boundaries)] = 0
    return labels.astype(np.int64)


def plane_frame(
        cell: np.ndarray,
        axis: int,
) -> Tuple[List[int], np.ndarray]:
    """The two in-plane cell vectors, projected perpendicular to ``axis``.

    A displacement between two atoms of one layer has no component along
    the layer normal, so projecting the other two cell vectors onto the
    plane gives the right Cartesian metric for the in-plane fractional
    coordinates.
    """
    cell = np.asarray(cell, dtype=float)
    normal = cell[axis] / np.linalg.norm(cell[axis])
    axes = [index for index in range(3) if index != axis]
    vectors = cell[axes] - np.outer(cell[axes] @ normal, normal)
    return axes, vectors


def layer_match_fraction(
        frac: np.ndarray,
        numbers: np.ndarray,
        cell: np.ndarray,
        axis: int,
        a_index: np.ndarray,
        b_index: np.ndarray,
        tol: float,
        shift_atoms: int = layer_shift_atoms,
        score_atoms: int = layer_score_atoms,
        seed: int = layer_seed,
) -> float:
    """Fraction of layer B that lands on same-species atoms of layer A.

    Candidate in-plane translations are all differences between
    same-species atom pairs of the two layers.  The best one is scored on
    the whole layer (sampled above ``score_atoms`` atoms for cost).  A pair
    without a common species has no candidate and scores ``0``.
    """
    frac = np.asarray(frac, dtype=float)
    numbers = np.asarray(numbers)
    a_index = np.asarray(a_index, dtype=np.int64)
    b_index = np.asarray(b_index, dtype=np.int64)
    if len(a_index) == 0 or len(b_index) == 0:
        return 0.0
    axes, vectors = plane_frame(cell, axis)
    plane = frac[:, axes]
    rng = np.random.default_rng(seed)
    a_use = (
        a_index if len(a_index) <= score_atoms
        else np.sort(rng.choice(a_index, int(score_atoms), replace=False)))
    b_use = (
        b_index if len(b_index) <= score_atoms
        else np.sort(rng.choice(b_index, int(score_atoms), replace=False)))
    shift_use = (
        b_use if len(b_use) <= shift_atoms
        else np.sort(rng.choice(b_use, int(shift_atoms), replace=False)))
    pa = plane[a_use]
    pb = plane[b_use]
    ta = numbers[a_use]
    tb = numbers[b_use]
    p_shift = plane[shift_use]
    t_shift = numbers[shift_use]

    candidates: List[np.ndarray] = []
    for species in np.unique(t_shift):
        same_a = pa[ta == species]
        same_b = p_shift[t_shift == species]
        if len(same_a) == 0 or len(same_b) == 0:
            continue
        candidates.append(
            (same_a[None, :, :] - same_b[:, None, :]).reshape(-1, 2))
    if not candidates:
        return 0.0
    shifts = np.concatenate(candidates, axis=0)
    grid = np.round(shifts / (0.25 * float(tol)))
    _, unique = np.unique(grid, axis=0, return_index=True)
    shifts = shifts[unique]

    best = 0.0
    for shift in shifts:
        delta = (pb[:, None, :] + shift - pa[None, :, :] + 0.5) % 1.0 - 0.5
        distance = np.linalg.norm(delta @ vectors, axis=2)
        matched = ((tb[:, None] == ta[None, :])
                   & (distance < float(tol))).any(axis=1)
        best = max(best, float(matched.mean()))
        if best == 1.0:
            break
    return best


def layer_match_matrix(
        frac: np.ndarray,
        numbers: np.ndarray,
        cell: np.ndarray,
        axis: int,
        labels: np.ndarray,
        tol: float,
) -> np.ndarray:
    """Pairwise in-plane match fraction of every two layers."""
    labels = np.asarray(labels, dtype=np.int64)
    n_layers = int(labels.max()) + 1 if len(labels) else 0
    members = [np.flatnonzero(labels == index) for index in range(n_layers)]
    match = np.eye(n_layers, dtype=float)
    for i in range(n_layers):
        if (i + 1) % layer_log_step == 0:
            logger.info(
                "layer axis %d: matched %d/%d rows",
                axis, i + 1, n_layers)
        for j in range(n_layers):
            if i == j:
                continue
            match[i, j] = layer_match_fraction(
                frac, numbers, cell, axis, members[i], members[j], tol)
    return match


def layer_types(
        match: np.ndarray,
        cut: float,
) -> np.ndarray:
    """Group layers that match each other above ``cut`` into one type.

    The relation is mutual: two layers are the same type only when each
    maps onto the other, so a one-way partial match cannot merge them.
    Types are numbered by first appearance along the axis.
    """
    match = np.asarray(match, dtype=float)
    n_layers = len(match)
    if n_layers == 0:
        return np.zeros(0, dtype=np.int64)
    if cut <= 0.0:
        return np.zeros(n_layers, dtype=np.int64)
    same = (np.minimum(match, match.T) >= float(cut))
    np.fill_diagonal(same, False)
    rows, columns = np.nonzero(np.triu(same, 1))
    graph = coo_matrix(
        (np.ones(len(rows)), (rows, columns)),
        shape=(n_layers, n_layers))
    _, components = connected_components(graph, directed=False)
    order: Dict[int, int] = {}
    types = np.empty(n_layers, dtype=np.int64)
    for index, component in enumerate(components):
        types[index] = order.setdefault(int(component), len(order))
    return types


def periodic_segments(
        sequence: np.ndarray,
) -> List[Tuple[int, int, Optional[int]]]:
    """Split a type word into runs whose period is seen at least twice.

    Greedy left to right.  At each start the longest run that repeats a
    period is taken; when two periods give the same end, the smaller one
    wins.  A layer that begins no repeated run is a singleton
    (``period=None``), which is how a reconstructed interface plane appears.
    """
    values = np.asarray(sequence)
    length = len(values)
    segments: List[Tuple[int, int, Optional[int]]] = []
    start = 0
    while start < length:
        best_end = start + 1
        best_period: Optional[int] = None
        for period in range(1, (length - start) // 2 + 1):
            if not np.array_equal(
                    values[start:start + period],
                    values[start + period:start + 2 * period]):
                continue
            end = start + 2 * period
            while end < length and values[end] == values[end - period]:
                end += 1
            if end > best_end or (end == best_end and best_period is None):
                best_end = end
                best_period = period
        segments.append((start, best_end, best_period))
        start = best_end
    return segments


def cyclic_segments(
        sequence: np.ndarray,
) -> Tuple[int, List[Tuple[int, int, Optional[int]]]]:
    """Segment a cyclic word from the rotation with the fewest runs.

    The layer word has no first layer: the cell boundary is arbitrary.  If
    a phase block straddles that boundary, a linear greedy cuts the block
    into two pieces and reports spurious junctions.  Rotating the word to
    the start of a block gives the fewest runs; ties keep the smallest
    rotation.
    """
    values = np.asarray(sequence)
    n_layers = len(values)
    if n_layers == 0:
        return 0, []
    best_start = 0
    best_segments: Optional[List[Tuple[int, int, Optional[int]]]] = None
    best_key: Optional[Tuple[int, int]] = None
    for start in range(n_layers):
        segments = periodic_segments(np.roll(values, -start))
        periodic = sum(
            end - begin for begin, end, period in segments
            if period is not None)
        key = (len(segments), -int(periodic))
        if best_key is None or key < best_key:
            best_key = key
            best_start = start
            best_segments = segments
    assert best_segments is not None
    return best_start, best_segments


def segment_junction_pairs(
        start: int,
        segments: Sequence[Tuple[int, int, Optional[int]]],
        n_layers: int,
) -> List[Tuple[int, int]]:
    """Layer pairs on both sides of every run junction, seam included."""
    pairs: List[Tuple[int, int]] = []
    if len(segments) < 2:
        return pairs
    for index in range(len(segments)):
        left_end = segments[index][1]
        right_begin = (
            segments[index + 1][0] if index + 1 < len(segments) else 0)
        left_layer = int((start + left_end - 1) % n_layers)
        right_layer = int((start + right_begin) % n_layers)
        pairs.append((left_layer, right_layer))
    return pairs


def segment_junctions(
        start: int,
        segments: Sequence[Tuple[int, int, Optional[int]]],
        n_layers: int,
) -> np.ndarray:
    """Sorted layer indices that touch a run junction."""
    layers = set()
    for left, right in segment_junction_pairs(start, segments, n_layers):
        layers.add(left)
        layers.add(right)
    if not layers:
        return np.zeros(0, dtype=np.int64)
    return np.array(sorted(layers), dtype=np.int64)


def analyze(
        pos: np.ndarray,
        numbers: np.ndarray,
        box: PeriodicBox,
        tol_frac: float = layer_tol_frac,
        sig_min: float = layer_sig_min,
        max_layers: int = layer_max_layers,
) -> Dict[str, Any]:
    """Run the layer channel on every box axis and return the 2D flags.

    An axis contributes only when its type word contains at least one run
    with a verified period and at least one junction between runs.  A bulk
    crystal is a single periodic run and contributes nothing.
    """
    pos = np.asarray(pos, dtype=float)
    numbers = np.asarray(numbers)
    n_atoms = len(pos)
    frac = box.frac(pos)
    nn = fields.nn_scale(pos, box)
    tol = float(tol_frac) * nn
    cutoff = fields.object_cutoff(pos, box)

    details: List[Dict[str, Any]] = []
    for axis in range(3):
        gaps, boundaries = _gap_class(frac[:, axis])
        spacing = 0.0 if len(gaps) == 0 else float(gaps.mean())
        if spacing * float(box.heights[axis]) < layer_spacing_frac * nn:
            boundaries = np.zeros(0, dtype=float)
        labels = layer_labels(frac[:, axis], boundaries)
        n_layers = int(labels.max()) + 1 if len(labels) else 0
        detail: Dict[str, Any] = dict(
            axis=axis, n_layers=n_layers, boundaries=boundaries,
            labels=labels, active=False, cut=0.0, k=0, sig=0.0,
            types=np.zeros(n_layers, dtype=np.int64), segments=[],
            junctions=[], layers=np.zeros(0, dtype=np.int64),
            match=np.zeros((0, 0), dtype=float))
        if 2 <= n_layers <= int(max_layers):
            members = [
                np.flatnonzero(labels == index)
                for index in range(n_layers)]
            adjacent = np.array([
                layer_match_fraction(
                    frac, numbers, box.cell, axis,
                    members[index], members[index + 1], tol)
                for index in range(n_layers - 1)
            ])
            median = float(np.median(adjacent)) if len(adjacent) else 0.0
            spread = (
                (float(adjacent.max()) - float(adjacent.min()))
                / max(median, 1e-12))
            uniform = spread <= layer_precheck_spread
            high_uniform = (
                median >= layer_precheck_median
                and float(adjacent.min()) >= layer_precheck_frac * median)
            if uniform or high_uniform:
                logger.info(
                    "layer axis %d: %d layers, adjacent match %.3f..%.3f "
                    "(spread %.3f) -> single stack", axis, n_layers,
                    float(adjacent.min()), float(adjacent.max()), spread)
                details.append(detail)
                continue
            if n_layers * (n_layers - 1) > layer_max_pairs:
                logger.info(
                    "layer axis %d: %d layers exceed the %d-pair budget, "
                    "skipped", axis, n_layers, layer_max_pairs)
                details.append(detail)
                continue
            logger.info(
                "layer axis %d: %d layers, matching %d pairs",
                axis, n_layers, n_layers * (n_layers - 1))
            match = layer_match_matrix(
                frac, numbers, box.cell, axis, labels, tol)
            logger.info("layer axis %d: match matrix done", axis)
            off_diagonal = match[~np.eye(n_layers, dtype=bool)]
            # The majority phase can own more than half of all layer pairs,
            # so the same/different split is searched over almost the whole
            # distribution, not only its top half.
            cut, k, sig = decision.gap_sig(
                off_diagonal, floor=0.0, frac_max=0.9)
            detail.update(match=match, cut=float(cut), k=int(k),
                          sig=float(sig))
            if k > 0 and sig >= float(sig_min):
                types = layer_types(match, cut)
                start, segments = cyclic_segments(types)
                periodic = any(
                    period is not None
                    for _, _, period in segments)
                pairs = segment_junction_pairs(start, segments, n_layers)
                # A phase interface has a few blocks.  A defect cell whose
                # layer registry changes at almost every layer is a
                # fragmented small stack, not an interface; activating it
                # would paint the whole cell as a plane.
                max_junctions = max(2, n_layers // 3)
                if len(pairs) > max_junctions:
                    logger.info(
                        "layer axis %d: %d junctions in %d layers -> "
                        "fragmented stack, skipped", axis, len(pairs),
                        n_layers)
                    detail.update(
                        types=types, segments=segments, junctions=[],
                        layers=np.zeros(0, dtype=np.int64), active=False)
                else:
                    layers = segment_junctions(start, segments, n_layers)
                    detail.update(
                        types=types, segments=segments, junctions=pairs,
                        layers=layers,
                        active=bool(periodic and len(pairs) > 0))
        details.append(detail)

    active = [detail for detail in details if detail["active"]]
    flag = np.zeros(n_atoms, dtype=bool)
    objects: List[Dict[str, Any]] = []
    for detail in active:
        member = np.isin(detail["labels"], detail["layers"])
        flag |= member
        for left, right in detail["junctions"]:
            selected = np.flatnonzero(
                (detail["labels"] == left) | (detail["labels"] == right))
            if len(selected) == 0:
                continue
            found = fields.objects(
                np.isin(np.arange(n_atoms), selected).astype(float),
                pos, box, cutoff, 0.5, min_size=1)
            for obj in found:
                obj["dim"] = "2D"
                obj["axis"] = int(detail["axis"])
                obj["layers"] = [int(left), int(right)]
                objects.append(obj)
    objects.sort(key=lambda obj: -obj["n"])

    best = max(active, key=lambda item: item["sig"]) if active else None
    logger.debug(
        "layers: tol=%.3f active_axes=%s objects=%d atoms=%d",
        tol, [detail["axis"] for detail in active], len(objects),
        int(flag.sum()))
    return dict(
        flag=flag,
        objects=objects,
        axes=details,
        axis=None if best is None else int(best["axis"]),
        n_layers=0 if best is None else int(best["n_layers"]),
        cut=0.0 if best is None else float(best["cut"]),
        k=0 if best is None else int(best["k"]),
        sig=0.0 if best is None else float(best["sig"]),
        types=(
            np.zeros(0, dtype=np.int64) if best is None
            else np.asarray(best["types"], dtype=np.int64)),
        segments=[] if best is None else best["segments"],
        junctions=[] if best is None else best["junctions"],
        layers=(
            np.zeros(0, dtype=np.int64) if best is None
            else np.asarray(best["layers"], dtype=np.int64)),
        tol=float(tol),
    )
