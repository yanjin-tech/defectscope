"""Local affine and jump fields on an arbitrary periodic cell.

The crystal's own structural law is the local affine displacement field:
inside a coherent domain ``u(x)`` is affine (translation + rotation +
strain).  An anomaly is where that local model fails, where a site is empty
or crowded, or where the species is wrong.

These are intrinsic fields of the snapshot; nothing here uses a reference
structure or a hand-set physical threshold.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from . import sites
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)


def _wls(
        design: np.ndarray,
        un: np.ndarray,
        w: Optional[np.ndarray],
        ridge: float,
) -> np.ndarray:
    if w is None:
        normal_matrix = np.einsum("nkf,nkg->nfg", design, design)
        normal_rhs = np.einsum("nkf,nkc->nfc", design, un)
    else:
        normal_matrix = np.einsum("nkf,nkg,nk->nfg", design, design, w)
        normal_rhs = np.einsum("nkf,nkc,nk->nfc", design, un, w)
    normal_matrix = normal_matrix + ridge * np.eye(4)[None]
    return np.linalg.solve(normal_matrix, normal_rhs)


def local_affine_field(
        pos: np.ndarray,
        u: np.ndarray,
        box: PeriodicBox,
        k: int = 16,
        chunk: int = 50000,
        ridge: float = 1e-9,
        trim: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leave-one-out local affine prediction residual a and gradient F.

    For each atom i, fit ``u_j = c + F (x_j - x_i)`` over its k neighbours j
    and predict ``u_i = c`` (since ``x_i - x_i = 0``).  ``a_i = |u_i - c|``.
    A coherent domain (translation + rotation + strain) is absorbed by c and
    F; only a non-affine or discontinuous displacement leaves a residual.

    The fit is trimmed: the neighbour with the largest residual is removed
    and the fit repeated.  Without it one defect in the neighbourhood pulls c
    and fabricates anomalies on all k neighbours.
    """
    posw = box.wrap(pos)
    n = len(posw)
    k = min(k, n - 1)
    tree = box.tree(posw, k=k)
    a = np.empty(n)
    gradient = np.empty((n, 3, 3))
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        _, index = tree.knn(np.arange(start, end), k)
        r = posw[index] - posw[start:end, None, :]
        r = box.minimum_image(r)
        design = np.concatenate([np.ones((end - start, k, 1)), r], axis=2)
        un = u[index]
        beta = _wls(design, un, None, ridge)
        if trim > 0:
            predicted = np.einsum("nkf,nfc->nkc", design, beta)
            residual = np.linalg.norm(un - predicted, axis=2)
            weight = np.ones(design.shape[:2])
            worst = np.argmax(residual, axis=1)
            weight[np.arange(end - start), worst] = 0.0
            beta = _wls(design, un, weight, ridge)
        prediction = beta[:, 0, :]
        a[start:end] = np.linalg.norm(u[start:end] - prediction, axis=1)
        # F[c, d] = du_c / dr_d
        gradient[start:end] = beta[:, 1:, :].transpose(0, 2, 1)
    return a, gradient


def affine_jump(
        gradient: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        k: int = 12,
        chunk: int = 50000,
) -> np.ndarray:
    """Deviation of F_i from the mean F of its k neighbours (boundary score)."""
    posw = box.wrap(pos)
    n = len(posw)
    k = min(k, n - 1)
    tree = box.tree(posw, k=k)
    jump = np.empty(n)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        _, index = tree.knn(np.arange(start, end), k)
        local = gradient[index].mean(axis=1)
        jump[start:end] = np.linalg.norm(gradient[start:end] - local, axis=(1, 2))
    return jump


def nn_scale(
        pos: np.ndarray,
        box: PeriodicBox,
        sample: int = 20000,
        seed: int = 0,
        q: float = 0.5,
) -> float:
    """Typical first-shell distance (median nearest-neighbour distance).

    The median is set by the majority framework and is not moved by a
    minority of under-coordinated atoms, so it is a robust local length
    scale rather than a detection threshold.
    """
    posw = box.wrap(pos)
    n = len(posw)
    tree = box.tree(posw, k=1)
    if n > sample:
        index = np.random.default_rng(seed).choice(n, sample, replace=False)
        query = posw[index]
    else:
        query = posw
    distance, _ = tree.query(query, k=min(2, n))
    return float(np.quantile(distance[:, -1], q))


object_cutoff_factor = 1.5


def object_cutoff(
        pos: np.ndarray,
        box: PeriodicBox,
        factor: float = object_cutoff_factor,
        **kwargs: Any,
) -> float:
    """Connectivity radius for grouping flagged atoms into one object.

    This is a morphology scale, not a detection threshold: whether an atom
    is flagged is decided per channel before grouping, and the radius only
    decides whether two flagged atoms are reported as one object.
    """
    return float(factor * nn_scale(pos, box, **kwargs))


# Two dimensionless guards on the shape of a connected object.  ``thin_layers``
# counts a principal direction as one atomic layer when its full width is
# below this many first-shell distances; ``small_rg_layers`` calls an object
# point-like when its radius of gyration is below this many first-shell
# distances.  Both are measured against the snapshot's own d_nn, not against
# a material-specific length.
thin_layers = 2.0
small_rg_layers = 2.5

# Local dimensionality refinement.  A closed void surface, a grain-boundary
# network or a curved shell has no globally thin direction, so its covariance
# spans three dimensions even though its atoms are locally on a two-dimensional
# manifold.  The local participation ratio of the object's own neighbour cloud
# separates that surface from a genuinely space-filling volume.
local_dimension_neighbors = 8
local_dimension_sample = 2000
local_dimension_min_atoms = 12
local_pr_line = 1.5
local_pr_plane = 2.5


def plane_boundary(
        atoms: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        spacing: float,
) -> np.ndarray:
    """Boundary atoms of a planar object in its own plane.

    A finite two-dimensional defect is bounded by a one-dimensional defect:
    the stacking fault of a partial dislocation loop is the surface, the
    partial loop itself is the boundary.  The principal direction with the
    smallest variance is the plane normal; atoms with fewer in-plane
    neighbours than the layer's own mode are on the rim.  The rule uses only
    the object's geometry and the snapshot's first-shell distance.
    """
    atoms = np.asarray(atoms, dtype=np.int64)
    if len(atoms) < 8:
        return np.zeros(0, dtype=np.int64)
    x = np.asarray(pos)[atoms]
    delta = box.minimum_image(x - x.mean(axis=0))
    covariance = np.cov(delta.T)
    values, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, 0]
    height = delta @ normal
    in_plane = delta - height[:, None] * normal[None, :]
    tree = cKDTree(in_plane)
    candidates = tree.query_ball_point(in_plane, 1.2 * spacing)
    count = np.array([
        sum(abs(height[j] - height[index]) < 0.5 * spacing
            for j in neighbours if j != index)
        for index, neighbours in enumerate(candidates)
    ], dtype=np.int64)
    mode = int(np.bincount(count).argmax())
    if mode < 4:
        return np.zeros(0, dtype=np.int64)
    rim = count < mode - 1
    return atoms[rim]


def robust_z(x: np.ndarray, trim: float = 0.95) -> np.ndarray:
    """Standardize by the lower-95% trimmed mean/std."""
    x = np.asarray(x, dtype=float)
    quantile = float(np.quantile(x, trim))
    bulk = x[x <= quantile]
    mean = float(bulk.mean())
    scale = float(bulk.std())
    if (not np.isfinite(mean)) or (not np.isfinite(scale)) or scale < 1e-12:
        mean = float(np.median(x))
        scale = max(float(np.std(x)), 1e-12)
    return (x - mean) / scale


def _local_dimension(
        pos: np.ndarray,
        atoms: np.ndarray,
        box: PeriodicBox,
        spacing: float,
) -> Optional[tuple[str, bool]]:
    """Intrinsic dimension and whether a connected 3D core survives."""
    atoms = np.asarray(atoms, dtype=np.int64)
    if len(atoms) < int(local_dimension_min_atoms):
        return None
    points = pos[atoms]
    if len(atoms) > int(local_dimension_sample):
        local_take = np.sort(np.random.default_rng(0).choice(
            len(atoms), int(local_dimension_sample), replace=False))
    else:
        local_take = np.arange(len(atoms), dtype=np.int64)
    k = min(int(local_dimension_neighbors) + 1, len(atoms))
    try:
        _, neighbours = box.query_against(points, points[local_take], k=k)
    except ValueError:
        # A sparse object subset can beat the triclinic periodic tree's
        # reach expansion.  Local dimensionality is an optional refinement;
        # keep the global dimension rather than aborting the channel.
        logger.debug("local dimension skipped: periodic neighbour query failed")
        return None
    ratios = []
    ratio_indices = []
    for local, row in zip(local_take, neighbours):
        row = np.asarray(row, dtype=np.int64)
        row = row[row != local]
        if len(row) < 3:
            continue
        delta = box.minimum_image(points[row] - points[local])
        delta = delta - delta.mean(axis=0)
        values = np.linalg.eigvalsh(np.cov(delta.T))
        values = np.clip(values, 0.0, None)
        total = float(values.sum())
        if total <= 1e-30:
            continue
        ratios.append(total * total / max(
            float((values * values).sum()), 1e-30))
        ratio_indices.append(int(local))
    if not ratios:
        return None
    ratios_array = np.asarray(ratios, dtype=float)
    median = float(np.median(ratios_array))
    dimension = "3D"
    if median < float(local_pr_line):
        dimension = "1D"
    elif median < float(local_pr_plane):
        dimension = "2D"
    # A locally 2D shell can surround a genuine 3D core.  Distinguish the
    # two by asking whether the locally 3D atoms form a connected core; a
    # pure curved shell has none.
    has_core = False
    core = ratios_array >= float(local_pr_plane)
    if core.any():
        core_atoms = np.asarray(ratio_indices, dtype=np.int64)[core]
        if len(core_atoms) >= 3:
            core_points = points[core_atoms]
            # Local 3D environments inside a damaged volume are not
            # necessarily first-neighbour contiguous; use the object's
            # own association scale, widened by one layer, only to test
            # whether they form a core rather than isolated surface noise.
            pairs = box.pairs(
                core_points,
                2.0 * float(spacing) * float(object_cutoff_factor))
            if len(pairs):
                graph = coo_matrix(
                    (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                    shape=(len(core_atoms), len(core_atoms)))
                _, labels = connected_components(graph, directed=False)
                counts = np.bincount(labels)
                has_core = bool(
                    counts.max() >= int(local_dimension_min_atoms))
    return dimension, has_core


def objects(
        score: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        cutoff: float,
        threshold: float,
        min_size: int = 3,
        spacing: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Connected high-score objects with periodic-aware shape descriptors.

    ``rg`` is the radius of gyration and ``pr = (sum ev)^2 / sum ev^2`` is 1
    for a line, 2 for a plane, 3 for a compact cloud.  The 0D/1D/2D/3D label
    is decided by how many principal directions are only one atomic layer
    thick, not by the eigenvalue ratios alone: a compact but anisotropic
    damage volume has ``pr`` near 2 yet is many layers thick in every
    direction, and must not be reported as a plane.  A direction is thin
    when its full width ``4 sqrt(ev)`` is below ``thin_layers`` times the
    first-shell distance; an object whose ``rg`` is below
    ``small_rg_layers`` times that distance is point-like.  A 2D/3D object
    can then be downgraded by the local participation ratio of its own
    neighbour cloud: a closed void surface, grain-boundary network or
    curved shell has no globally thin direction, but its atoms are locally
    on a two-dimensional manifold.
    """
    score = np.asarray(score, dtype=float)
    flag = score >= threshold
    index = np.flatnonzero(flag)
    if len(index) == 0:
        return []
    if spacing is None:
        spacing = float(cutoff) / object_cutoff_factor
    spacing = max(float(spacing), 1e-12)
    posw = box.wrap(pos)
    x = posw[index]
    pairs = box.pairs(x, cutoff)
    if len(pairs) == 0:
        labels = np.arange(len(index))
        n_components = len(index)
    else:
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        columns = np.concatenate([pairs[:, 1], pairs[:, 0]])
        graph = coo_matrix(
            (np.ones(len(rows)), (rows, columns)),
            shape=(len(index), len(index)),
        )
        n_components, labels = connected_components(
            graph, directed=False)
    out = []
    for component in range(n_components):
        selected = np.flatnonzero(labels == component)
        if len(selected) < min_size:
            continue
        xc = x[selected]
        peak = float(np.max(score[index[selected]]))
        if len(selected) < 2:
            out.append(dict(
                n=1, center=xc[0], rg=0.0, pr=3.0, dim="0D",
                peak=peak, atoms=index[selected]))
            continue
        fractional = box.frac(xc) % 1.0
        # A direction is extended when the object wraps the periodic cell:
        # the largest gap between its sorted fractional coordinates is less
        # than half the cell.  A compact cluster, even one sitting across a
        # boundary, leaves a gap larger than half the cell and is not
        # extended.  This is what separates a dislocation line (one extended
        # direction, infinite through the boundary) from a finite cluster of
        # point defects that happens to be elongated.
        spans = tuple(
            bool(np.diff(np.concatenate([
                np.sort(fractional[:, axis]),
                [np.sort(fractional[:, axis])[0] + 1.0],
            ])).max() < 0.5)
            for axis in range(3)
        )
        angle = 2.0 * np.pi * fractional
        mean_fractional = (
            np.arctan2(np.sin(angle).mean(axis=0),
                       np.cos(angle).mean(axis=0))
            / (2.0 * np.pi)
        ) % 1.0
        center = mean_fractional @ box.cell
        delta = box.minimum_image(xc - center)
        eigenvalues = np.linalg.eigvalsh(np.cov(delta.T))
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        total = float(eigenvalues.sum())
        pr = float(total * total / max(
            float((eigenvalues * eigenvalues).sum()), 1e-30))
        rg = float(np.sqrt(total))
        widths = 4.0 * np.sqrt(eigenvalues)
        thin = int((widths < thin_layers * spacing).sum())
        extended = int(sum(spans))
        if extended:
            # The number of directions an object wraps is its topological
            # extent: one wrapped direction is a line, two a surface.  A
            # grain boundary plane that spans two box axes must stay 2D even
            # when the periodic unwrapping makes its participation ratio
            # look line-like.  Only a fully spanning object is ambiguous (a
            # curved line can wrap all three axes), so the participation
            # ratio decides there: one dominant eigenvalue is a curve, two a
            # surface, three a volume.
            if extended == 1:
                dimension = "1D"
            elif extended == 2:
                # A line along a skew cell vector can wrap two fractional
                # axes, and a grain-boundary plane also wraps two.  The
                # participation ratio separates them: one dominant
                # eigenvalue is still a line, two comparable ones a plane.
                dimension = "1D" if pr < 1.5 else "2D"
            elif pr < 1.5:
                dimension = "1D"
            elif pr < 2.5:
                dimension = "2D"
            else:
                dimension = "3D"
        elif rg < small_rg_layers * spacing:
            dimension = "0D"
        elif pr < 1.5:
            # One eigenvalue dominates the point cloud.  This is a line
            # even when its local neighbour shell is a tube surface: a screw
            # dislocation core has a 2D local shell but a 1D global extent.
            dimension = "1D"
        elif thin >= 2:
            dimension = "1D"
        elif thin == 1:
            # One thin direction normally means a plane.  A curved
            # dislocation line also has one thin direction, but its point
            # cloud spans the curvature plane; the participation ratio
            # separates it: one eigenvalue dominates a line (pr < 1.5),
            # two comparable eigenvalues a plane (pr ~ 2).
            dimension = "1D" if pr < 1.5 else "2D"
        else:
            dimension = "3D"
        if (dimension in ("2D", "3D")
                and len(selected) >= int(local_dimension_min_atoms)):
            local_info = _local_dimension(
                posw, index[selected], box, spacing)
            if local_info is not None:
                local, has_core = local_info
                rank = {"1D": 1, "2D": 2, "3D": 3}
                # Do not erase a real 3D core just because its surfaces
                # dominate the local-neighbour shells.  A curved shell has
                # no such core; a thick damaged volume does.
                if not (dimension == "3D" and local in ("1D", "2D")
                        and has_core):
                    if rank[local] < rank[dimension]:
                        dimension = local
        out.append(dict(
            n=int(len(selected)), center=center, rg=rg, pr=pr,
            dim=dimension, peak=peak, atoms=index[selected],
            spans=spans))
    out.sort(key=lambda obj: -obj["peak"])
    return out


def general_fields(
        result: Dict[str, Any],
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        k_affine: int = 16,
        k_jump: int = 12,
        cutoff_atom: Optional[float] = None,
        cutoff_site: Optional[float] = None,
) -> Dict[str, Any]:
    """All anomaly channels and their robust z-scores."""
    u = result["sites"]["u"]
    a, gradient = local_affine_field(pos, u, box, k=k_affine)
    jump = affine_jump(gradient, pos, box, k=k_jump)
    d = result["fields"]["d"]
    occupancy = sites.occupancy(result["sites"], result["lattice"]["n_modes"])
    species = result["species_mismatch"].astype(np.float64)
    if cutoff_atom is None:
        cutoff_atom = nn_scale(pos, box)
    site_positions = result["sites"]["sites"]
    if cutoff_site is None:
        cutoff_site = nn_scale(site_positions, box)
    connection_atom = object_cutoff(pos, box)
    connection_site = object_cutoff(site_positions, box)
    z = dict(
        affine=robust_z(a),
        du=robust_z(result["fields"]["du"]),
        resid=robust_z(result["fields"]["resid"]),
        d=robust_z(d),
        jump=robust_z(jump),
    )
    return dict(
        a=a, affine=a, gradient=gradient, jump=jump, d=d, occ=occupancy, species=species,
        z=z,
        du=result["fields"]["du"],
        resid=result["fields"]["resid"],
        sites=site_positions,
        cutoff_atom=cutoff_atom,
        cutoff_site=cutoff_site,
        conn_atom=connection_atom,
        conn_site=connection_site,
    )
