"""Chemical interface channel for coherent heterostructures.

A heterostructure can share one translation lattice.  The global ideal-site
model then absorbs both phases into a large basis and reports no defect: the
interface is part of the periodic repeat.  The layer channel is blind to it
when the two phases have the same stacking along every box axis, and the
species channel is blind to it because every basis mode has a fixed species.
What remains is the first-shell chemistry: in GaN a Ga atom is surrounded by
N, in ZnO a Zn atom by O, while at the interface Ga-O and Zn-N bonds appear.

The first shell is the atom's own neighbour-distance gap: the largest
relative gap in its sorted first neighbours.  An atom whose first shell
contains more than one species is a chemical-boundary atom.  A random alloy
also has mixed shells, but its mixed atoms percolate in three dimensions;
only a two-dimensional connected object that spans two periodic directions
is reported.  Nothing here uses a reference structure or a material-specific
distance.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from . import fields
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Neighbour depth.  It must exceed the largest first-shell coordination
# number (12 for close packing) so the gap to the second shell is inside the
# window.  A query cost cap, not a detection threshold.
neighbor_k = 16
# A snapshot with fewer atoms cannot define a local chemical environment
# population; this is a meaning/cost guard, not a physical length.
min_atoms = 100
# A chemical interface is a two-dimensional object.  Smaller objects are
# point-defect chemical clusters (antisites, isolated solutes), not an
# interface.
min_object = 10
# The per-atom shell pass is for heterostructure supercells.  Cascades and
# million-atom snapshots are covered by the displacement and topology
# channels; this is a resource guard.
max_atoms = 200000
# An interface sheet spans at least two periodic directions.  A finite
# two-dimensional cluster is a planar defect, not a heterointerface.
interface_dimension = "2D"


def _mixed_first_shell(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        k: int = neighbor_k,
) -> np.ndarray:
    """Whether each atom's first shell contains more than one species."""
    pos = np.asarray(pos, dtype=float)
    types = np.asarray(types)
    n = len(pos)
    if n < 2:
        return np.zeros(n, dtype=bool)
    k = min(int(k), n - 1)
    distance, index = box.knn(box.wrap(pos), k)
    mixed = np.zeros(n, dtype=bool)
    for i in range(n):
        d = np.asarray(distance[i], dtype=float)
        order = np.argsort(d)
        d = d[order]
        neighbours = np.asarray(index[i], dtype=np.int64)[order]
        if len(d) < 2:
            continue
        ratios = np.divide(
            d[1:], d[:-1], out=np.zeros_like(d[1:]),
            where=np.isfinite(d[:-1]) & (d[:-1] > 1e-12))
        cut = int(np.argmax(ratios)) + 1
        shell = neighbours[:cut]
        if np.unique(types[shell]).size > 1:
            mixed[i] = True
    return mixed


def analyze(
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        k: int = neighbor_k,
        min_object: int = min_object,
) -> Dict[str, Any]:
    """Flag atoms in two-dimensional first-shell chemical boundaries."""
    pos = np.asarray(pos, dtype=float)
    types = np.asarray(types)
    n = len(pos)
    flag = np.zeros(n, dtype=bool)
    empty = dict(
        flag=flag, objects=[], n_atoms=n, raw_flags=0,
        shell_k=int(min(int(k), max(n - 1, 0))))
    if n < int(min_atoms) or n > int(max_atoms):
        return empty
    mixed = _mixed_first_shell(pos, types, box, k=k)
    raw = int(mixed.sum())
    if raw == 0:
        return empty
    # If more than half of the atoms have a mixed shell, the mixing is the
    # bulk structure (a random or high-entropy alloy), not a localized
    # interface.  This is a meaning guard on the snapshot, not a detection
    # threshold: a heterointerface leaves the two bulk phases unmixed.
    if raw > 0.5 * n:
        logger.info(
            "chemical channel: raw=%d of %d is bulk mixing, skipped",
            raw, n)
        return dict(
            flag=flag, objects=[], n_atoms=n, raw_flags=raw,
            shell_k=int(min(int(k), n - 1)))
    cutoff = fields.object_cutoff(pos, box)
    found = fields.objects(
        mixed.astype(float), pos, box, cutoff, 0.5,
        min_size=int(min_object))
    accepted = [
        obj for obj in found
        if str(obj.get("dim")) == interface_dimension
        and sum(bool(value) for value in obj.get("spans", ())) >= 2
    ]
    for obj in accepted:
        flag[np.asarray(obj["atoms"], dtype=np.int64)] = True
    accepted.sort(key=lambda obj: -int(obj["n"]))
    logger.info(
        "chemical channel: raw=%d objects=%d interfaces=%d atoms=%d",
        raw, len(found), len(accepted), int(flag.sum()))
    return dict(
        flag=flag, objects=accepted, n_atoms=n, raw_flags=raw,
        shell_k=int(min(int(k), n - 1)))
