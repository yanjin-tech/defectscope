"""Local bond-topology signature, a lattice-free structural observable.

A displacement field can be arbitrarily small while the bond network has
already changed: a small dislocation loop in an otherwise perfect crystal
moves its core atoms by a fraction of a bond, yet their first-neighbour
connectivity is no longer the bulk connectivity.  The common-neighbour
signature of the first shell (the CNA idea) is a discrete, material-free
read-out of that connectivity.  The bulk signature is the snapshot's own
most frequent signature; every atom whose signature differs from its
species' majority is a local-topology defect.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .periodic import PeriodicBox

signature_neighbors = 12
signature_max_atoms = 200000
signature_min_object = 10
# A small cell has too few atoms for a meaningful bulk signature majority;
# the topology fallback is for extended snapshots, not single defect cells.
signature_min_atoms = 500
signature_line_max = 1000


def signature_distance(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        k: int = signature_neighbors,
) -> Optional[np.ndarray]:
    """L1 distance of each atom's common-neighbour signature to its bulk.

    ``0`` means the atom has the majority first-shell connectivity of its
    species.  A positive integer is exact local-topology evidence.  The
    function returns ``None`` when the snapshot is too large for the
    neighbour-set pass, so the caller can skip the channel without changing
    the established pipeline.
    """
    pos = np.asarray(pos)
    n = len(pos)
    if n > signature_max_atoms or n < 4:
        return None
    types = np.asarray(types)
    k = min(int(k), n - 1)
    posw = box.wrap(pos)
    _, index = box.knn(posw, k)
    neighbour = [set(row.tolist()) for row in index]
    bins = k + 1
    signature = np.zeros((n, bins), dtype=np.int16)
    for i in range(n):
        row = index[i]
        own = neighbour[i]
        for a in range(k):
            j = int(row[a])
            near_j = neighbour[j]
            for b in range(a + 1, k):
                l = int(row[b])
                if l in near_j:
                    common = len(near_j & neighbour[l])
                    signature[i, min(common, bins - 1)] += 1
    distance = np.zeros(n, dtype=np.int64)
    for species in np.unique(types):
        selected = types == species
        values, counts = np.unique(
            signature[selected], axis=0, return_counts=True)
        majority = values[int(np.argmax(counts))]
        distance[selected] = np.abs(
            signature[selected] - majority[None, :]).sum(axis=1)
    return distance
