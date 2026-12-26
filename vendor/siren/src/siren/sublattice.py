"""Sublattice comparison: the snapshot's own spatial instances as reference.

A structure with several equivalent spatial instances -- two MoS2 layers,
two grains, two domains -- contains its own reference.  This module
identifies spatial sublattices as connected components of the first-shell
bond graph, pairs components with the same composition, and measures the
relative in-plane registry vector between each equivalent pair.

A constant registry is a stacking vector.  A spatially varying registry is
an interlayer/domain anomaly: the same sublattice is not related to its
partner in the same way everywhere.  The decision uses the detector's own
continuous-tail rule on the local registry residual; no reference structure
and no material-specific distance is used.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import fields
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Resource/meaning guards, not detection thresholds.
max_atoms = 200000
min_atoms = 100
min_component_atoms = 20
max_components = 64
max_pairs = 8
# First-shell bond cutoff as a multiple of the snapshot's nearest-neighbour
# distance.  The same dimensionless gap guard used by the coordination
# channel; a bond shorter than this belongs to the first shell.
bond_frac = 1.1
# Local registry smoothing depth.  A morphology/statistics scale: enough
# neighbours to average thermal noise, small enough to resolve a boundary.
neighbor_k = 8
# Reporting resolution of the stacking vector modes (Angstrom).  This is a
# presentation bin, not a detection threshold.
mode_digits = 1
# Registry-grid cell size in units of the first-shell distance.  The
# boundary fraction is a reporting diagnostic, not a detection threshold.
registry_cell_layers = 4.0


def _component_labels(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
) -> Tuple[np.ndarray, np.ndarray]:
    """Connected components of the first-shell bond graph."""
    cutoff = float(bond_frac) * fields.nn_scale(pos, box)
    pairs = box.pairs(pos, cutoff)
    n = len(pos)
    if len(pairs) == 0:
        return np.arange(n, dtype=np.int64), np.ones(n, dtype=np.int64)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    columns = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = coo_matrix(
        (np.ones(len(rows)), (rows, columns)), shape=(n, n))
    n_components, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64), np.bincount(labels)


def _composition(
        types: np.ndarray,
        labels: np.ndarray,
        label: int,
) -> Tuple[int, ...]:
    values, counts = np.unique(types[labels == label], return_counts=True)
    return tuple(sorted((int(v), int(c)) for v, c in zip(values, counts)))


def _equivalent_pairs(
        types: np.ndarray,
        labels: np.ndarray,
        sizes: np.ndarray,
) -> List[Tuple[int, int]]:
    """Components with identical composition, largest pairs first."""
    signatures: Dict[Tuple[int, ...], List[int]] = {}
    for label in range(len(sizes)):
        if sizes[label] < int(min_component_atoms):
            continue
        signature = _composition(types, labels, label)
        signatures.setdefault(signature, []).append(label)
    pairs: List[Tuple[int, int]] = []
    for group in signatures.values():
        group = sorted(group, key=lambda label: -int(sizes[label]))
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                pairs.append((int(group[i]), int(group[j])))
    pairs.sort(key=lambda pair: -(sizes[pair[0]] + sizes[pair[1]]))
    return pairs[:int(max_pairs)]


def _stacking_frame(
        pos: np.ndarray,
        labels: np.ndarray,
        pair: Tuple[int, int],
        box: PeriodicBox,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Normal and the two in-plane axes of the combined equivalent pair."""
    a, b = pair
    points = pos[(labels == a) | (labels == b)]
    if len(points) < 3:
        return None
    delta = box.minimum_image(points - points.mean(axis=0))
    covariance = np.cov(delta.T)
    values, vectors = np.linalg.eigh(covariance)
    if values[0] < 0.0 or values[1] <= 1e-12:
        return None
    # A layered pair is thin along one principal direction.  A pair of
    # compact grains has no such direction; the in-plane registry would be
    # an arbitrary projection.
    if values[0] > 0.1 * values[1]:
        return None
    normal = vectors[:, 0]
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        return None
    return normal / length, vectors[:, 1], vectors[:, 2]


def _boundary_fraction(
        points: np.ndarray,
        vectors: np.ndarray,
        axes: Tuple[np.ndarray, np.ndarray],
        cell: float,
) -> float:
    """Fraction of grid cells whose registry differs from a neighbour.

    The grid is a reporting resolution (``registry_cell_layers`` times the
    first-shell distance), not a detection threshold.  A uniform registry
    gives zero; a domain wall gives a nonzero value.
    """
    if len(points) < 3:
        return 0.0
    u = points @ axes[0]
    v = points @ axes[1]
    iu = np.floor((u - u.min()) / float(cell)).astype(np.int64)
    iv = np.floor((v - v.min()) / float(cell)).astype(np.int64)
    nx = int(iu.max()) + 1
    ny = int(iv.max()) + 1
    if nx * ny > 1000000:
        return 0.0
    keys = iu * ny + iv
    grid: Dict[Tuple[int, int], Tuple[float, ...]] = {}
    for key in np.unique(keys):
        selected = keys == key
        if int(selected.sum()) < 3:
            continue
        vector = np.round(
            np.median(vectors[selected], axis=0), int(mode_digits))
        grid[(int(key) // ny, int(key) % ny)] = tuple(
            float(value) for value in vector)
    if not grid:
        return 0.0
    boundary = 0
    for (x, y), vector in grid.items():
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = grid.get((x + dx, y + dy))
            if other is not None and other != vector:
                boundary += 1
                break
    return float(boundary) / float(len(grid))


def _registry_for_species(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        labels: np.ndarray,
        pair: Tuple[int, int],
        species: int,
        normal: np.ndarray,
        axes: Tuple[np.ndarray, np.ndarray],
) -> Optional[Dict[str, Any]]:
    a, b = pair
    index_a = np.flatnonzero((labels == a) & (types == species))
    index_b = np.flatnonzero((labels == b) & (types == species))
    if len(index_a) < 2 or len(index_b) < 2:
        return None
    points_a = pos[index_a]
    points_b = pos[index_b]
    distance, match = box.query_against(points_b, points_a, k=1)
    vector = box.minimum_image(points_b[match] - points_a)
    in_plane = vector - np.outer(vector @ normal, normal)

    # Local registry: median of the same-species neighbours in the same
    # component.  This is a local reference; the residual is the anomaly
    # field.
    k = min(int(neighbor_k) + 1, len(points_a))
    _, neighbours = box.query_against(points_a, points_a, k=k)
    residual = np.zeros(len(points_a), dtype=float)
    for i in range(len(points_a)):
        row = np.asarray(neighbours[i], dtype=np.int64)
        row = row[row != i]
        if len(row) == 0:
            continue
        local = np.median(in_plane[row], axis=0)
        residual[i] = float(np.linalg.norm(in_plane[i] - local))

    keys = np.round(in_plane, int(mode_digits))
    values, counts = np.unique(keys, axis=0, return_counts=True)
    order = np.argsort(-counts)[:8]
    modes = [
        {"vector": values[i].tolist(), "count": int(counts[i])}
        for i in order
    ]
    quantiles = np.quantile(
        residual, [0.5, 0.9, 0.95, 0.99, 1.0]).tolist()

    # The detector's own continuous-tail rule.  Imported lazily because the
    # decision module orchestrates the channels and imports this module.
    from .decision import continuous, floor_frac
    channel = continuous(
        "sublattice", residual, floor_frac * fields.nn_scale(pos, box))
    flag = np.asarray(channel["flag"], dtype=bool)
    boundary = _boundary_fraction(
        points_a, in_plane, axes,
        float(registry_cell_layers) * fields.nn_scale(pos, box))
    return dict(
        species=int(species),
        n=int(len(index_a)),
        index=index_a,
        flag=flag,
        modes=modes,
        spread=float(np.linalg.norm(np.std(in_plane, axis=0))),
        residual_quantiles=[float(value) for value in quantiles],
        cut=float(channel["cut"]),
        significance=float(channel["sig"]),
        active=bool(channel["active"]),
        n_flags=int(flag.sum()),
        boundary_fraction=float(boundary),
    )


def analyze(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
) -> Dict[str, Any]:
    """Identify spatial sublattices and compare equivalent pairs."""
    pos = np.asarray(pos, dtype=float)
    types = np.asarray(types)
    n = len(pos)
    empty = dict(
        components=[], pairs=[], n_components=0, n_pairs=0,
        n_flags=0, heterogeneous=False)
    if n < int(min_atoms) or n > int(max_atoms):
        return empty
    labels, sizes = _component_labels(pos, types, box)
    n_components = int(len(sizes))
    if n_components < 2 or n_components > int(max_components):
        return empty
    pairs = _equivalent_pairs(types, labels, sizes)
    if not pairs:
        return empty
    components = []
    for label in range(n_components):
        if sizes[label] < int(min_component_atoms):
            continue
        components.append({
            "label": int(label),
            "n": int(sizes[label]),
            "composition": {
                int(value): int(count)
                for value, count in _composition(types, labels, label)
            },
        })
    pair_reports = []
    total_flags = 0
    heterogeneous = False
    for a, b in pairs:
        frame = _stacking_frame(pos, labels, (a, b), box)
        if frame is None:
            continue
        normal, axis_one, axis_two = frame
        species_reports = []
        for species in np.unique(types):
            report = _registry_for_species(
                pos, types, box, labels, (a, b), int(species), normal,
                (axis_one, axis_two))
            if report is None:
                continue
            species_reports.append(report)
            total_flags += report["n_flags"]
            heterogeneous = heterogeneous or report["active"]
        if not species_reports:
            continue
        pair_reports.append({
            "a": int(a),
            "b": int(b),
            "normal": normal.tolist(),
            "species": [
                {key: value for key, value in report.items()
                 if key not in ("index", "flag")}
                for report in species_reports
            ],
            "n_flags": int(sum(
                report["n_flags"] for report in species_reports)),
        })
    logger.info(
        "sublattice: components=%d pairs=%d registry_flags=%d "
        "heterogeneous=%s", n_components, len(pair_reports),
        total_flags, heterogeneous)
    return dict(
        components=components,
        pairs=pair_reports,
        n_components=n_components,
        n_pairs=len(pair_reports),
        n_flags=int(total_flags),
        heterogeneous=bool(heterogeneous),
    )
