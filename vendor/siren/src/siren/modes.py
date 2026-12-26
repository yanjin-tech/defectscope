"""Basis-mode merging, refinement, and cell-origin clustering."""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

from . import lattice
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Above this many histogram modes the dense n x n single-linkage matrix
# would dominate memory; switch to a Delaunay graph and an MST-based cut.
dense_mode_limit = 4096


def merge_modes(
        modes: np.ndarray,
        weights: np.ndarray,
        cell_matrix: np.ndarray,
        n_modes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    modes = [mode.copy() for mode in modes]
    weights = [float(weight) for weight in weights]
    metric = cell_matrix.T @ cell_matrix
    while len(modes) > n_modes:
        n = len(modes)
        best = (np.inf, 0, 1)
        for i in range(n):
            for j in range(i + 1, n):
                delta = modes[j] - modes[i]
                delta -= np.rint(delta)
                d2 = float(delta @ metric @ delta)
                if d2 < best[0]:
                    best = (d2, i, j)
        _, i, j = best
        delta = modes[j] - modes[i]
        delta -= np.rint(delta)
        wi, wj = weights[i], weights[j]
        total = wi + wj
        modes[i] = (modes[i] + delta * wj / total) % 1.0
        weights[i] = total
        del modes[j]
        del weights[j]
    return np.array(modes), np.array(weights)


def merge_modes_fast(
        modes: np.ndarray,
        weights: np.ndarray,
        cell_matrix: np.ndarray,
        n_modes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge over-segmented histogram modes to ``n_modes`` in one shot."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    matrix = np.asarray(modes, float)
    weight = np.asarray(weights, float)
    n = len(matrix)
    if n <= n_modes:
        return matrix, weight
    if n > dense_mode_limit:
        return _merge_modes_delaunay(matrix, weight, cell_matrix, n_modes)
    metric = cell_matrix.T @ cell_matrix
    distance = np.empty((n, n))
    for i in range(n):
        delta = matrix - matrix[i]
        delta -= np.rint(delta)
        distance[i] = np.einsum("ni,ij,nj->n", delta, metric, delta)
    distance = np.sqrt(np.maximum(distance, 0.0))
    distance = 0.5 * (distance + distance.T)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="single")
    labels = fcluster(tree, n_modes, criterion="maxclust")
    merged, merged_weights = [], []
    for label in np.unique(labels):
        selected = labels == label
        angle = 2.0 * np.pi * matrix[selected]
        local_weights = weight[selected]
        mean = (np.arctan2(
            (np.sin(angle) * local_weights[:, None]).sum(0),
            (np.cos(angle) * local_weights[:, None]).sum(0),
        ) / (2.0 * np.pi)) % 1.0
        merged.append(mean)
        merged_weights.append(float(local_weights.sum()))
    return np.array(merged), np.array(merged_weights)


def _merge_modes_delaunay(
        matrix: np.ndarray,
        weight: np.ndarray,
        cell_matrix: np.ndarray,
        n_modes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact periodic single-linkage merge through a Delaunay graph.

    The modes live on a 3D torus.  Replicating the unit cell 3x3x3 and
    triangulating the replicas makes the central cell's Delaunay graph
    periodic: a simplex crossing a cell face appears with the central
    copy of one endpoint.  The Euclidean MST is a subgraph of the
    Delaunay graph; cutting the ``n_modes - 1`` longest MST edges gives
    the same single-linkage partition as the dense path, without the
    O(n^2) distance matrix.
    """
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    from scipy.spatial import Delaunay, QhullError

    n = len(matrix)
    if n <= n_modes:
        return matrix, weight

    shifts = np.array(
        [(i, j, k) for i in (-1, 0, 1)
         for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)
    center = int(np.flatnonzero(np.all(shifts == 0.0, axis=1))[0])
    replicas = (matrix[None, :, :] + shifts[:, None, :]) @ cell_matrix.T
    try:
        triangulation = Delaunay(replicas.reshape(-1, 3))
    except QhullError as error:
        raise ValueError(
            "periodic mode Delaunay failed; lattice model unavailable"
        ) from error

    simplices = triangulation.simplices
    offset = center * n
    central = (simplices >= offset) & (simplices < offset + n)
    selected = simplices[central.any(axis=1)]

    pair_indices = ((0, 1), (0, 2), (0, 3),
                    (1, 2), (1, 3), (2, 3))
    low_parts, high_parts = [], []
    for first, second in pair_indices:
        a = selected[:, first] % n
        b = selected[:, second] % n
        keep = a != b
        low_parts.append(np.minimum(a[keep], b[keep]))
        high_parts.append(np.maximum(a[keep], b[keep]))
    low = np.concatenate(low_parts)
    high = np.concatenate(high_parts)

    delta = matrix[high] - matrix[low]
    delta -= np.rint(delta)
    metric = cell_matrix.T @ cell_matrix
    squared = np.einsum("ni,ij,nj->n", delta, metric, delta)
    distances = np.sqrt(np.maximum(squared, 0.0))
    key = low.astype(np.int64) * n + high
    unique, inverse = np.unique(key, return_inverse=True)
    edge_distance = np.full(len(unique), np.inf, dtype=float)
    np.minimum.at(edge_distance, inverse, distances)
    edge_distance = np.maximum(edge_distance, 1e-12)
    edge_low = unique // n
    edge_high = unique % n
    graph = csr_matrix(
        (edge_distance, (edge_low, edge_high)), shape=(n, n))
    graph = graph + graph.T

    n_components, _ = connected_components(graph, directed=False)
    if n_components > 1:
        raise ValueError(
            "periodic mode Delaunay graph is disconnected; "
            "lattice model unavailable")

    tree_mst = minimum_spanning_tree(graph).tocoo()
    order = np.argsort(tree_mst.data)[::-1]
    keep = order[n_modes - 1:]
    keep_graph = coo_matrix(
        (np.ones(len(keep)), (tree_mst.row[keep], tree_mst.col[keep])),
        shape=(n, n))
    _, labels = connected_components(keep_graph, directed=False)

    merged, merged_weights = [], []
    for label in np.unique(labels):
        selected = labels == label
        angle = 2.0 * np.pi * matrix[selected]
        local_weights = weight[selected]
        mean = (np.arctan2(
            (np.sin(angle) * local_weights[:, None]).sum(0),
            (np.cos(angle) * local_weights[:, None]).sum(0),
        ) / (2.0 * np.pi)) % 1.0
        merged.append(mean)
        merged_weights.append(float(local_weights.sum()))
    return np.array(merged), np.array(merged_weights)


def refine_modes(
        pos: np.ndarray,
        cell_matrix: np.ndarray,
        modes: np.ndarray,
        n_iter: int = 8,
) -> np.ndarray:
    for iteration in range(n_iter):
        _, _, best_mode, _ = lattice.assign(pos, cell_matrix, modes)
        fractional = (np.linalg.solve(cell_matrix, pos.T).T) % 1.0
        new_modes = []
        for mode_index in range(len(modes)):
            selected = fractional[best_mode == mode_index]
            angle = 2.0 * np.pi * selected
            new_modes.append((np.arctan2(
                np.sin(angle).mean(0), np.cos(angle).mean(0),
            ) / (2.0 * np.pi)) % 1.0)
        new_modes = np.array(new_modes)
        shift = np.max(np.abs(((new_modes - modes + 0.5) % 1.0) - 0.5))
        modes = new_modes
        logger.debug("mode refine %d: max shift %.4g", iteration, shift)
        if shift < 1e-6:
            break
    return modes


def cluster_origins(
        origins: np.ndarray,
        box: PeriodicBox,
        tol: float = 0.25,
) -> Tuple[np.ndarray, int, np.ndarray, int]:
    """Group cell origins that differ only by lattice translation."""
    if box.orthorhombic:
        wrapped = (origins - box.origin) % box.lengths
        wrapped = np.minimum(
            wrapped, np.nextafter(box.lengths, 0.0))
        key = np.rint(wrapped * 1000.0).astype(np.int64)
        key = (key[:, 0] * 1_000_000 + key[:, 1]) * 1_000_000 + key[:, 2]
        unique_keys, inverse = np.unique(key, return_inverse=True)
        representative = np.zeros((len(unique_keys), 3))
        for index in range(len(wrapped) - 1, -1, -1):
            # Absolute coordinates: PeriodicBox.tree shifts by the origin
            # internally, so feeding local [0, L) points would shift twice.
            representative[inverse[index]] = wrapped[index] + box.origin
        tree = box.tree(representative, reach=tol)
        pairs = tree.query_pairs(tol)
    else:
        fractional = box.wrap_frac(box.frac(origins))
        key = np.rint(fractional * 1000.0).astype(np.int64)
        key = (key[:, 0] * 1_000_000 + key[:, 1]) * 1_000_000 + key[:, 2]
        unique_keys, inverse = np.unique(key, return_inverse=True)
        fractional_rep = np.zeros((len(unique_keys), 3))
        for index in range(len(fractional) - 1, -1, -1):
            fractional_rep[inverse[index]] = fractional[index]
        representative = box.cart(fractional_rep)
        tree = box.tree(representative, reach=tol)
        pairs = tree.query_pairs(tol)

    parent = np.arange(len(unique_keys))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        root_a, root_b = find(int(a)), find(int(b))
        if root_a != root_b:
            parent[root_b] = root_a
    roots = np.array([find(x) for x in range(len(unique_keys))])
    _, component = np.unique(roots, return_inverse=True)
    logger.debug(
        "cell-origin clusters: %d (unique keys %d, pairs %d)",
        len(np.unique(component)), len(unique_keys), len(pairs))
    return component[inverse], len(np.unique(component)), pairs, len(
        unique_keys)
