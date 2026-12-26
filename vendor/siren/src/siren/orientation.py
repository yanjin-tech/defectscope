"""Local orientation field and multi-domain segmentation.

A coherent crystal domain is not only a region of low affine residual: it
also has one local orientation.  A grain boundary, twin boundary, or
dislocation wall is where that orientation changes abruptly.  The field is
built from the local deformation gradient already produced by
``fields.local_affine_field``:

    A = I + F,       A = R S   (polar decomposition)

``R`` is the local rigid rotation.  Comparing ``R_i`` with the rotations of
its nearest neighbours gives a misorientation angle; a connected region above
the ordered crystal's own angular tail is an orientation boundary.  Cutting
the neighbour graph where the misorientation exceeds that same level splits
the snapshot into domains.  No reference orientation, grain label, or
material-specific angle is supplied.
"""
from __future__ import annotations

import logging
from itertools import product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from . import regions
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Dimensionless numerical guard.  Orientation is a direction, so thermal
# libration broadens its tail more than a scalar residual; the ordered core's
# extreme tail is therefore multiplied by a larger envelope than the affine
# region channel.  It is not a physical grain-boundary angle.
orientation_envelope_factor = 3.0
domain_neighbors = 6
# Numerical guards, not physical angles or distances.  A shell is the run of
# ideal neighbour distances before the first clear relative gap; the residual
# floor only keeps an exact-zero field away from a zero detection level.
first_shell_gap = 1.1
residual_envelope_factor = 3.0
orientation_floor = 1e-6
# A template must carry more correspondences than the trimmed fit keeps, or a
# permuted nearest-neighbour match can fit exactly and the ICP lands on a
# point-group copy far from the local rotation.  The twelve shortest ideal
# vectors are still a local neighbour set, and at the default trim they leave
# nine correspondences, enough redundancy to reject a wrong match by its
# residual.
min_template_vectors = 12


def local_rotation(gradient: np.ndarray) -> np.ndarray:
    """Polar rotation ``R`` of the local deformation gradient ``I + F``."""
    gradient = np.asarray(gradient, dtype=float)
    if gradient.ndim != 3 or gradient.shape[1:] != (3, 3):
        raise ValueError(
            f"gradient must have shape (N, 3, 3), got {gradient.shape}")
    deformation = np.eye(3)[None] + gradient
    deformation = np.nan_to_num(
        deformation, nan=0.0, posinf=0.0, neginf=0.0)
    left, _, right = np.linalg.svd(deformation)
    rotation = left @ right
    flip = np.linalg.det(rotation) < 0.0
    if np.any(flip):
        right = right.copy()
        right[flip, -1, :] *= -1.0
        rotation = left @ right
    return rotation


def quaternions(rotation: np.ndarray) -> np.ndarray:
    """Unit quaternion ``(x, y, z, w)`` for each rotation matrix."""
    rotation = np.asarray(rotation, dtype=float)
    return Rotation.from_matrix(rotation).as_quat()


def rotation_angle(
        first: np.ndarray,
        second: np.ndarray,
) -> np.ndarray:
    """Angle in radians between two rotation fields."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape:
        raise ValueError(
            f"rotation shapes {first.shape} and {second.shape} differ")
    first_unit = quaternions(first)
    second_unit = quaternions(second)
    dot = np.abs(np.einsum("ni,ni->n", first_unit, second_unit))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def shell_template(
        cell_matrix: np.ndarray,
        modes: np.ndarray,
        mode: int,
        max_neighbors: int = 32,
        cell_range: int = 3,
) -> np.ndarray:
    """Ideal neighbour vectors around a site of one basis mode.

    Every basis mode in every nearby cell is a possible neighbour.  The
    vectors are sorted by length and cut at the first clear relative gap in
    that list.  That gap is the structural first coordination shell of the
    discovered lattice; it is not a distance chosen for this material.  A
    first shell smaller than ``min_template_vectors`` is extended through
    the distance shell that contains the ``min_template_vectors``-th nearest
    vector: with only a few vectors the trimmed fit leaves too few redundant
    correspondences, so a permuted match can fit exactly and the rotation
    lands on a symmetry copy.
    """
    cell_matrix = np.asarray(cell_matrix, dtype=float)
    modes = np.asarray(modes, dtype=float)
    if cell_matrix.shape != (3, 3):
        raise ValueError(
            f"cell_matrix must have shape (3, 3), got {cell_matrix.shape}")
    if modes.ndim != 2 or modes.shape[1] != 3:
        raise ValueError(f"modes must have shape (M, 3), got {modes.shape}")
    mode = int(mode)
    if mode < 0 or mode >= len(modes):
        raise ValueError(f"mode {mode} outside 0..{len(modes) - 1}")
    basis = modes @ cell_matrix.T
    origin = basis[mode]
    shifts = np.array(
        [np.asarray(index, dtype=float) @ cell_matrix.T
         for index in product(
             range(-cell_range, cell_range + 1), repeat=3)])
    vectors = (shifts[:, None, :] + basis[None, :, :] - origin)
    vectors = vectors.reshape(-1, 3)
    length = np.linalg.norm(vectors, axis=1)
    keep = length > 1e-8
    vectors, length = vectors[keep], length[keep]
    order = np.argsort(length)
    vectors = vectors[order][:max_neighbors]
    length = length[order][:max_neighbors]
    if len(length) < 2:
        return vectors
    ratio = length[1:] / np.maximum(length[:-1], 1e-30)
    gaps = np.flatnonzero(ratio > first_shell_gap)
    count = int(gaps[0]) + 1 if len(gaps) else len(length)
    if count < min_template_vectors and len(length) >= min_template_vectors:
        # The cut can fall inside a degenerate distance shell.  Taking only
        # the first vectors of that shell would leave symmetry-equivalent
        # neighbours out of the template, so the actual nearest-neighbour
        # set need not match it.  Extend through the whole shell that
        # contains the ``min_template_vectors``-th vector.
        boundary = length[min_template_vectors - 1]
        count = int(np.searchsorted(
            length, boundary * (1.0 + 1e-9)))
    return vectors[:count]


def kabsch_rotation(
        template: np.ndarray,
        actual: np.ndarray,
) -> np.ndarray:
    """Proper rotation ``R`` with ``actual[k] ~= R template[k]``.

    Both arrays have shape ``(N, K, 3)`` and row ``k`` is already the matched
    pair.  The SVD correction keeps the result a rotation, never a reflection.
    """
    template = np.asarray(template, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if template.shape != actual.shape:
        raise ValueError(
            f"template {template.shape} and actual {actual.shape} differ")
    count = len(template)
    scatter = np.einsum("nki,nkj->nij", actual, template)
    left, _, right = np.linalg.svd(scatter)
    flip = np.sign(np.linalg.det(left @ right))
    correction = np.zeros((count, 3, 3))
    correction[:, 0, 0] = 1.0
    correction[:, 1, 1] = 1.0
    correction[:, 2, 2] = flip
    return left @ correction @ right


def _trimmed_rotation(
        template: np.ndarray,
        matched: np.ndarray,
        keep: np.ndarray,
) -> np.ndarray:
    """Per-atom Kabsch fit on the selected correspondences."""
    spread = np.broadcast_to(template, (len(matched),) + template.shape)
    template_keep = np.take_along_axis(spread, keep[:, :, None], axis=1)
    matched_keep = np.take_along_axis(matched, keep[:, :, None], axis=1)
    return kabsch_rotation(template_keep, matched_keep)


def _shell_rotation(
        posw: np.ndarray,
        box: PeriodicBox,
        tree: Any,
        template: np.ndarray,
        query: np.ndarray,
        n_iter: int,
        trim: float,
        chunk: int,
        initial: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """ICP rotation of the actual shell around each queried atom."""
    query = np.asarray(query, dtype=np.int64)
    count = len(template)
    scale = float(np.min(np.linalg.norm(template, axis=1)))
    trim_count = max(1, int(np.ceil(float(trim) * count)))
    if initial is None:
        start_rotation = None
    else:
        start_rotation = np.asarray(initial, dtype=float)
        if start_rotation.shape != (len(query), 3, 3):
            raise ValueError(
                f"initial must have shape ({len(query)}, 3, 3), "
                f"got {start_rotation.shape}")
    rotation = np.empty((len(query), 3, 3), dtype=float)
    residual = np.empty(len(query), dtype=float)
    for start in range(0, len(query), chunk):
        end = min(start + chunk, len(query))
        selected = query[start:end]
        _, index = tree.knn(selected, count)
        actual = box.minimum_image(posw[index] - posw[selected, None, :])
        if start_rotation is None:
            current = np.tile(np.eye(3), (end - start, 1, 1))
        else:
            # A symmetric first shell has several point-group-equivalent
            # matches with a low residual.  Starting from the local affine
            # rotation keeps the ICP in the basin of the physically continuous
            # orientation instead of an arbitrary symmetry copy.
            current = np.array(start_rotation[start:end], dtype=float, copy=True)
        for _ in range(int(n_iter)):
            rotated = np.einsum("kj,nij->nki", template, current)
            distance = np.linalg.norm(
                rotated[:, :, None, :] - actual[:, None, :, :], axis=3)
            match = np.argmin(distance, axis=2)
            matched = np.take_along_axis(
                actual, match[:, :, None], axis=1)
            if trim_count < count:
                # Trimmed ICP: one neighbour displaced by a thermal tail or
                # a defect must not drag the whole shell rotation.  Refit on
                # the closest correspondences only; the dropped ones still
                # enter the residual reported below.
                deviation = np.linalg.norm(matched - rotated, axis=2)
                keep = np.argpartition(
                    deviation, trim_count - 1, axis=1)[:, :trim_count]
                current = _trimmed_rotation(template, matched, keep)
            else:
                current = kabsch_rotation(
                    np.broadcast_to(
                        template, (end - start,) + template.shape),
                    matched)
        rotated = np.einsum("kj,nij->nki", template, current)
        distance = np.linalg.norm(
            rotated[:, :, None, :] - actual[:, None, :, :], axis=3)
        match = np.argmin(distance, axis=2)
        matched = np.take_along_axis(actual, match[:, :, None], axis=1)
        deviation = np.linalg.norm(matched - rotated, axis=2)
        residual[start:end] = (
            np.sort(deviation, axis=1)[:, :trim_count].mean(axis=1)
            / max(scale, 1e-30))
        rotation[start:end] = current
    return rotation, residual


def shell_rotation(
        pos: np.ndarray,
        box: PeriodicBox,
        template: np.ndarray,
        query: Optional[np.ndarray] = None,
        n_iter: int = 6,
        trim: float = 0.7,
        chunk: int = 10000,
        initial: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """ICP rotation and residual from the actual neighbour shell.

    The template comes from the discovered lattice, so no reference
    orientation is involved.  The residual is the trimmed mean mismatch,
    divided by the first-shell distance, and is dimensionless.  ``initial``
    gives one starting rotation per queried atom; it selects the physical
    branch when the shell is symmetric enough to match a point-group copy.
    """
    template = np.asarray(template, dtype=float)
    if template.ndim != 2 or template.shape[1] != 3:
        raise ValueError(
            f"template must have shape (K, 3), got {template.shape}")
    posw = box.wrap(pos)
    n = len(posw)
    if query is None:
        query = np.arange(n, dtype=np.int64)
    else:
        query = np.asarray(query, dtype=np.int64)
    count = min(len(template), n - 1)
    if n < 2 or count < 1 or len(query) == 0:
        return (
            np.tile(np.eye(3), (len(query), 1, 1)),
            np.full(len(query), np.inf))
    template = template[:count]
    tree = box.tree(posw, k=count)
    return _shell_rotation(
        posw, box, tree, template, query, n_iter, trim, chunk,
        initial=initial)


def _residual_level(residual: np.ndarray) -> float:
    """Data-derived acceptance level for the shell-match residual."""
    residual = np.asarray(residual, dtype=float)
    finite = residual[np.isfinite(residual)]
    if len(finite) == 0:
        return float("inf")
    low = finite[finite <= float(np.median(finite))]
    tail = float(np.quantile(low, regions.core_tail_quantile))
    return max(residual_envelope_factor * tail, orientation_floor)


def position_orientation(
        pos: np.ndarray,
        box: PeriodicBox,
        cell_matrix: np.ndarray,
        modes: np.ndarray,
        mode_types: np.ndarray,
        mode_index: np.ndarray,
        n_iter: int = 6,
        trim: float = 0.7,
        chunk: int = 10000,
        initial: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Local rotation from the actual neighbour shell around each atom.

    A rotated grain is a different lattice orientation, not a different
    point-defect field.  The global ideal-site assignment can label that
    grain with the matrix's basis modes, so its displacement ``u`` no longer
    carries the grain rotation.  Here the rotation is read from positions
    only: the actual first shell is matched to the ideal shell of the
    discovered lattice.

    ``initial`` is one starting rotation per atom, normally the polar
    rotation of the local affine field.  A symmetric first shell has several
    point-group-equivalent matches with a nearly equal residual; starting
    from the continuous affine rotation keeps the ICP on the physical branch
    instead of a symmetry copy.

    The assigned mode is tried first.  Atoms whose match fails are retried
    against the other basis modes of the same species, which covers a rotated
    domain whose sites were assigned to the wrong matrix mode.  The match
    with the lowest residual wins.
    """
    pos = np.asarray(pos, dtype=float)
    mode_types = np.asarray(mode_types, dtype=np.int64)
    mode_index = np.asarray(mode_index, dtype=np.int64)
    n = len(pos)
    if initial is not None:
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (n, 3, 3):
            raise ValueError(
                f"initial must have shape ({n}, 3, 3), got {initial.shape}")
    if n == 0:
        return dict(
            rotation=np.zeros((0, 3, 3)), residual=np.zeros(0),
            reliable=np.zeros(0, dtype=bool), mode=np.zeros(0, np.int64),
            template_size=np.zeros(0, dtype=np.int64),
            level=float("inf"))
    if mode_index.shape != (n,):
        raise ValueError(
            f"mode_index must have shape ({n},), got {mode_index.shape}")
    if n < 2:
        return dict(
            rotation=np.tile(np.eye(3), (n, 1, 1)),
            residual=np.full(n, np.inf),
            reliable=np.zeros(n, dtype=bool),
            mode=mode_index.copy(),
            template_size=np.zeros(n, dtype=np.int64),
            level=float("inf"))
    posw = box.wrap(pos)
    templates: Dict[int, np.ndarray] = {
        int(mode): shell_template(cell_matrix, modes, int(mode))
        for mode in range(len(modes))}
    max_template = max(len(template) for template in templates.values())
    count = min(max_template, n - 1)
    tree = box.tree(posw, k=count)
    rotation = np.tile(np.eye(3), (n, 1, 1))
    residual = np.full(n, np.inf)
    matched_mode = mode_index.copy()
    for mode in np.unique(mode_index):
        template = templates[int(mode)]
        selected = np.flatnonzero(mode_index == mode)
        found, score = _shell_rotation(
            posw, box, tree, template[:count], selected,
            n_iter, trim, chunk,
            initial=None if initial is None else initial[selected])
        rotation[selected] = found
        residual[selected] = score
        matched_mode[selected] = mode
    level = _residual_level(residual)
    pending = residual > level
    if pending.any():
        for mode in np.unique(mode_index[pending]):
            same = np.flatnonzero(
                (mode_types == mode_types[int(mode)])
                & (np.arange(len(mode_types)) != int(mode)))
            selected = np.flatnonzero(pending & (mode_index == mode))
            for candidate in same:
                candidate = int(candidate)
                template = templates[candidate]
                found, score = _shell_rotation(
                    posw, box, tree, template[:count], selected,
                    n_iter, trim, chunk,
                    initial=None if initial is None else initial[selected])
                better = score < residual[selected]
                if better.any():
                    chosen = selected[better]
                    rotation[chosen] = found[better]
                    residual[chosen] = score[better]
                    matched_mode[chosen] = candidate
    level = _residual_level(residual)
    reliable = residual <= level
    template_size = np.array(
        [min(len(templates[int(mode)]), count) for mode in matched_mode],
        dtype=np.int64)
    return dict(
        rotation=rotation,
        residual=residual,
        reliable=reliable,
        mode=matched_mode,
        template_size=template_size,
        level=float(level),
    )


def neighbor_misorientation(
        rotation: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        k: int = 12,
        chunk: int = 50000,
        mode: str = "mean",
) -> np.ndarray:
    """Angle between each local rotation and its neighbours' rotations.

    ``mode='mean'`` averages the k pair angles; ``mode='max'`` keeps the
    largest one.  The mean is smoother and is the default; the maximum is
    useful when a boundary cuts only part of the first shell.
    """
    rotation = np.asarray(rotation, dtype=float)
    posw = box.wrap(pos)
    n = len(posw)
    if n <= 1:
        return np.zeros(n, dtype=float)
    k = min(int(k), n - 1)
    if k <= 0:
        return np.zeros(n, dtype=float)
    unit = quaternions(rotation)
    tree = box.tree(posw, k=k)
    angle = np.empty(n, dtype=float)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        _, index = tree.knn(np.arange(start, end), k)
        dot = np.abs(np.einsum(
            "nkc,nc->nk", unit[index], unit[start:end]))
        local = 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))
        if mode == "max":
            angle[start:end] = local.max(axis=1)
        else:
            angle[start:end] = local.mean(axis=1)
    return angle


def _shape(
        points: np.ndarray,
        box: PeriodicBox,
        cutoff: float,
) -> Dict[str, Any]:
    """Center, radius of gyration, shape anisotropy, and 0D/1D/2D/3D label."""
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return dict(center=np.zeros(3), rg=0.0, pr=3.0, dim="0D")
    if len(points) == 1:
        return dict(center=points[0], rg=0.0, pr=3.0, dim="0D")
    delta = box.minimum_image(points - points[0])
    unwrapped = points[0] + delta
    center = unwrapped.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(np.cov((unwrapped - center).T))
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = float(eigenvalues.sum())
    pr = float(total * total / max(
        float((eigenvalues * eigenvalues).sum()), 1e-30))
    rg = float(np.sqrt(total))
    if rg < 2.0 * cutoff and pr > 2.5:
        dimension = "0D"
    elif pr < 1.5:
        dimension = "1D"
    elif pr < 2.5:
        dimension = "2D"
    else:
        dimension = "3D"
    return dict(center=center, rg=rg, pr=pr, dim=dimension)


def _mean_quaternion(unit: np.ndarray) -> np.ndarray:
    """Dominant eigenvector of the quaternion scatter matrix."""
    unit = np.asarray(unit, dtype=float)
    scatter = unit.T @ unit
    _, vectors = np.linalg.eigh(scatter)
    mean = vectors[:, -1]
    if mean[3] < 0.0:
        mean = -mean
    norm = float(np.linalg.norm(mean))
    return mean / max(norm, 1e-30)


def _misorientation(
        first: np.ndarray,
        second: np.ndarray,
) -> float:
    dot = float(np.clip(abs(np.dot(first, second)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def segment_domains(
        rotation: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        angle_level: float,
        k: int = domain_neighbors,
        cutoff: float = 1.5,
        min_size: int = 3,
        chunk: int = 50000,
        valid: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Connected orientation domains cut where neighbour misorientation wins.

    Every valid atom is connected to its k nearest valid neighbours when the
    pair misorientation is at most ``angle_level``.  Connected components are
    the domains; components smaller than ``min_size`` are discarded.  Atoms
    with ``valid=False`` cannot join a domain and receive label ``-1``; they
    are the atoms whose local shell could not be matched to the lattice.
    The largest domain is the orientation reference for the reported
    misorientation of the other domains, so no external reference is needed.
    """
    rotation = np.asarray(rotation, dtype=float)
    posw = box.wrap(pos)
    n = len(posw)
    if valid is None:
        valid = np.ones(n, dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (n,):
            raise ValueError(
                f"valid must have shape ({n},), got {valid.shape}")
    if n == 0:
        return dict(
            labels=np.zeros(0, dtype=np.int64), objects=[],
            n_domains=0, angle_level=float(angle_level),
            min_size=int(min_size))
    unit = quaternions(rotation)
    if n == 1:
        if not bool(valid[0]):
            return dict(
                labels=np.full(1, -1, dtype=np.int64), objects=[],
                n_domains=0, angle_level=float(angle_level),
                min_size=int(min_size))
        shape = _shape(posw, box, cutoff)
        mean = _mean_quaternion(unit)
        objects = [dict(
            n=1, center=shape["center"], rg=shape["rg"],
            pr=shape["pr"], dim=shape["dim"],
            mean_quaternion=mean, misorientation_deg=0.0,
            atoms=np.array([0], dtype=np.int64))]
        return dict(
            labels=np.zeros(1, dtype=np.int64), objects=objects,
            n_domains=1, angle_level=float(angle_level),
            min_size=int(min_size))

    k = min(int(k), n - 1)
    tree = box.tree(posw, k=k)
    row_parts: List[np.ndarray] = []
    column_parts: List[np.ndarray] = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        _, index = tree.knn(np.arange(start, end), k)
        dot = np.abs(np.einsum(
            "nkc,nc->nk", unit[index], unit[start:end]))
        angle = 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))
        keep = angle <= float(angle_level)
        keep &= valid[index] & valid[start:end, None]
        if not keep.any():
            continue
        rows = np.broadcast_to(
            np.arange(start, end, dtype=np.int64)[:, None], index.shape)
        row_parts.append(rows[keep])
        column_parts.append(index[keep].astype(np.int64))
    if row_parts:
        rows = np.concatenate(row_parts)
        columns = np.concatenate(column_parts)
        graph = coo_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, columns)),
            shape=(n, n))
        _, labels = connected_components(graph, directed=False)
    else:
        labels = np.arange(n, dtype=np.int64)

    counts = np.bincount(labels)
    ordered = [
        int(component) for component in np.argsort(-counts)
        if counts[component] >= int(min_size)
    ]
    remap = np.full(len(counts), -1, dtype=np.int64)
    objects: List[Dict[str, Any]] = []
    means: List[np.ndarray] = []
    for component in ordered:
        selected = np.flatnonzero(labels == component)
        selected = selected[valid[selected]]
        if len(selected) == 0:
            continue
        new_index = len(objects)
        remap[component] = new_index
        shape = _shape(posw[selected], box, cutoff)
        mean = _mean_quaternion(unit[selected])
        objects.append(dict(
            n=int(len(selected)),
            center=shape["center"],
            rg=shape["rg"],
            pr=shape["pr"],
            dim=shape["dim"],
            mean_quaternion=mean,
            misorientation_deg=0.0,
            atoms=selected,
        ))
        means.append(mean)
    if means:
        reference = means[0]
        for obj, mean in zip(objects, means):
            obj["misorientation_deg"] = _misorientation(mean, reference)
    domain_labels = remap[labels]
    domain_labels[~valid] = -1
    return dict(
        labels=domain_labels, objects=objects,
        n_domains=len(objects), angle_level=float(angle_level),
        min_size=int(min_size))


def analyze(
        gradient: Optional[np.ndarray],
        pos: np.ndarray,
        box: PeriodicBox,
        cutoff: float,
        n_modes: int,
        k: int = 12,
        domain_k: int = domain_neighbors,
        envelope: Optional[float] = None,
        core: Optional[np.ndarray] = None,
        chunk: int = 50000,
        cell_matrix: Optional[np.ndarray] = None,
        modes: Optional[np.ndarray] = None,
        mode_types: Optional[np.ndarray] = None,
        mode_index: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Local rotations, orientation boundaries, and multi-domain segmentation.

    With ``cell_matrix``, ``modes`` and ``mode_index`` the rotation is read
    from the actual neighbour shell (positions only).  The polar rotation of
    ``gradient``, when given, only starts the shell match so a symmetric
    first shell cannot trap it on a point-group-equivalent branch; the
    reported rotation is still the shell rotation.  Without the cell, modes
    and mode index, the cheaper gradient path is used, which is valid only
    while the global ideal-site assignment stays coherent across the
    snapshot.
    """
    position = None
    if (cell_matrix is not None and modes is not None
            and mode_index is not None):
        if mode_types is None:
            mode_types = np.zeros(len(modes), dtype=np.int64)
        position = position_orientation(
            pos, box, cell_matrix, modes, mode_types, mode_index,
            chunk=min(int(chunk), 10000),
            initial=None if gradient is None else local_rotation(gradient))
        rotation = position["rotation"]
        shell_reliable = position["reliable"]
        residual = position["residual"]
        residual_level = position["level"]
        shell_used = shell_reliable
        agreement = float("inf")
        reliable = shell_reliable
        jump = neighbor_misorientation(
            rotation, pos, box, k=k, chunk=chunk)
        reference_core = regions.ordered_core(jump, pos, box, cutoff)
        reference_core &= reliable
        if not reference_core.any():
            reference_core = reliable
        boundary = regions.disorder_regions(
            jump, pos, box, cutoff, n_modes, k=k, chunk=chunk,
            envelope=(
                orientation_envelope_factor
                if envelope is None else envelope),
            core=reference_core, floor=orientation_floor)
        domain_data = segment_domains(
            rotation, pos, box, boundary["level"], k=domain_k,
            cutoff=cutoff, min_size=max(3, int(n_modes)), chunk=chunk,
            valid=reliable)
        method = "shell"
    else:
        if gradient is None:
            raise ValueError(
                "gradient is required without cell_matrix/modes/mode_index")
        rotation = local_rotation(gradient)
        reliable = np.ones(len(pos), dtype=bool)
        shell_reliable = reliable
        shell_used = reliable
        agreement = float("inf")
        residual = np.zeros(len(pos), dtype=float)
        residual_level = 0.0
        jump = neighbor_misorientation(
            rotation, pos, box, k=k, chunk=chunk)
        boundary = regions.disorder_regions(
            jump, pos, box, cutoff, n_modes, k=k, chunk=chunk,
            envelope=(
                orientation_envelope_factor
                if envelope is None else envelope),
            core=core)
        domain_data = segment_domains(
            rotation, pos, box, boundary["level"], k=domain_k,
            cutoff=cutoff, min_size=max(3, int(n_modes)), chunk=chunk)
        method = "gradient"
    logger.debug(
        "orientation: method=%s level=%.4g rad flags=%d boundary_objects=%d "
        "domains=%d",
        method, boundary["level"], int(boundary["flag"].sum()),
        len(boundary["objects"]), domain_data["n_domains"])
    return dict(
        rotation=rotation,
        quaternion=quaternions(rotation),
        jump=jump,
        score=boundary["score"],
        flag=boundary["flag"],
        objects=boundary["objects"],
        core=boundary["core"],
        core_tail=boundary["core_tail"],
        level=boundary["level"],
        envelope=boundary["envelope"],
        core_size=boundary["core_size"],
        domains=domain_data["objects"],
        domain_labels=domain_data["labels"],
        n_domains=domain_data["n_domains"],
        domain_angle=domain_data["angle_level"],
        residual=residual,
        reliable=reliable,
        shell_reliable=shell_reliable,
        shell_used=shell_used,
        agreement_level=agreement,
        residual_level=residual_level,
        mode=(
            None if position is None
            else position["mode"]),
        method=method,
    )
