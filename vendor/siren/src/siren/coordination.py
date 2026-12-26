"""Local coordination channel: the lattice-free fallback.

A polycrystal has no single global lattice: every grain contributes its own
reciprocal peaks, the peaks smear, and every lattice-dependent channel is
skipped.  What survives a missing global lattice is the local coordination
shell.  The number of neighbours an atom has inside its first shell is an
integer observable of the snapshot itself: fcc gives 12, bcc 8, rock salt
6, and any other structure gives whatever its own majority gives.

Nothing here is prescribed.  The shell radius is the snapshot's own
nearest-neighbour distance times the same dimensionless first-shell gap
guard used by ``orientation.shell_template`` (1.1).  Different species have
different normal counts: in MoS2, S has three Mo neighbours and Mo has six S
neighbours; in Ga2O3, Ga has tetrahedral and octahedral sites.  The normal
set is therefore read per species from the snapshot's own count histogram:
every count that owns at least ``normal_min`` of that species is normal.  A
species is eligible only when one of its counts owns at least
``majority_min``; otherwise its atoms are not judged.  This is a statistical
guard against random alloys, where no environment is dominant.

An atom whose count is not in its species' normal set is at a grain
boundary, a surface, a cavity or a junction.  The flagged atoms are grouped
into connected objects exactly like every other region channel.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import fields
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# First-shell separation: an atom's first shell is the run of neighbours
# before the first clear relative gap in its neighbour distances.  1.1 is
# the same dimensionless guard used to build the orientation shell; it is
# not a distance chosen for a material.
shell_gap = 1.1
# A crystalline majority must own at least this fraction of the atoms,
# otherwise the snapshot has no dominant local order and a "wrong" count
# does not mean anything.  Liquid-like or amorphous snapshots fall below it.
majority_min = 0.5
# A count that owns at least this fraction of a species is one of its normal
# environments.  This is a statistical guard for multi-site compounds (Ga2O3)
# and dilute boundaries, not a physical coordination threshold.
normal_min = 0.1
# Below this atom count a small cell or cluster has no statistical majority:
# the surfaces dominate and the reciprocal/layer channels already describe
# the snapshot.  This is a cost and meaning guard, not a detection threshold.
min_atoms = 1000
# Neighbour-query depth.  It must exceed any plausible coordination number
# (fcc 12, bcc 8+6, icosahedral 12) so the count is not truncated; it is a
# query cost cap, not a detection threshold.
neighbor_k = 24
# Chunk size of the neighbour query, chosen so the distance block stays
# around 40 MB on a three-million-atom snapshot.  No physical meaning.
chunk_atoms = 200000


def count_neighbors(
        pos: np.ndarray,
        box: PeriodicBox,
        cutoff: float,
        k: int = neighbor_k,
        chunk: int = chunk_atoms,
) -> np.ndarray:
    """Number of other atoms within ``cutoff`` of every atom."""
    pos = np.asarray(pos, dtype=float)
    count = np.zeros(len(pos), dtype=np.int64)
    if len(pos) == 0:
        return count
    tree = box.tree(pos, k=int(k))
    step = max(1, int(chunk))
    for start in range(0, len(pos), step):
        index = np.arange(
            start, min(start + step, len(pos)), dtype=np.int64)
        distance, _ = tree.knn(index, int(k))
        count[index] = (distance < float(cutoff)).sum(axis=1)
    return count


def majority_count(
        count: np.ndarray,
) -> Tuple[int, float]:
    """Most frequent integer count and the fraction of atoms that share it."""
    values, frequencies = np.unique(
        np.asarray(count, dtype=np.int64), return_counts=True)
    if len(values) == 0:
        return 0, 0.0
    best = int(np.argmax(frequencies))
    total = int(frequencies.sum())
    return int(values[best]), float(frequencies[best]) / float(total)


def analyze(
        pos: np.ndarray,
        box: PeriodicBox,
        types: Optional[np.ndarray] = None,
        shell_frac: float = shell_gap,
        majority_min: float = majority_min,
        normal_min: float = normal_min,
        k: int = neighbor_k,
        chunk: int = chunk_atoms,
) -> Dict[str, Any]:
    """Measure per-species coordination and flag deviations.

    Each species has its own normal count set, read from the snapshot's
    count histogram.  A species is eligible when one count owns at least
    ``majority_min`` of its atoms.  Every eligible atom whose count is not
    in its species' normal set is flagged, and the flagged atoms are grouped
    into connected objects with ``fields.objects``.
    """
    pos = np.asarray(pos, dtype=float)
    n_atoms = len(pos)
    if types is None:
        types = np.zeros(n_atoms, dtype=np.int64)
    else:
        types = np.asarray(types)
        if len(types) != n_atoms:
            raise ValueError(
                f"types must have length {n_atoms}, got {len(types)}")
    shell = float(fields.nn_scale(pos, box))
    cutoff = float(shell_frac) * shell
    count = count_neighbors(pos, box, cutoff, k=k, chunk=chunk)
    majority, fraction = majority_count(count)
    normal: Dict[int, List[int]] = {}
    majorities: Dict[int, int] = {}
    species_fraction: Dict[int, float] = {}
    species_eligible: Dict[int, bool] = {}
    flag = np.zeros(n_atoms, dtype=bool)
    score = np.zeros(n_atoms, dtype=float)
    for species in np.unique(types):
        selected = types == species
        values, frequencies = np.unique(
            count[selected], return_counts=True)
        fractions = frequencies / float(selected.sum())
        keep = fractions >= float(normal_min)
        values_keep = [int(value) for value in values[keep]]
        normal[int(species)] = values_keep
        best = int(np.argmax(fractions))
        majorities[int(species)] = int(values[best])
        species_fraction[int(species)] = float(fractions[best])
        eligible_species = bool(
            fractions[best] >= float(majority_min))
        species_eligible[int(species)] = eligible_species
        if not eligible_species:
            continue
        accepted = np.asarray(values_keep, dtype=float)
        selected_count = count[selected]
        flag[selected] = ~np.isin(selected_count, accepted)
        score[selected] = np.min(
            np.abs(selected_count[:, None] - accepted[None, :]),
            axis=1)
    eligible = bool(any(species_eligible.values()))
    objects: List[Dict[str, Any]] = []
    if flag.any():
        objects = fields.objects(
            flag.astype(float), pos, box,
            fields.object_cutoff(pos, box), 0.5, min_size=1)
    logger.debug(
        "coordination: shell=%.3f cutoff=%.3f normal=%s "
        "eligible=%s flags=%d objects=%d",
        shell, cutoff, normal, species_eligible,
        int(flag.sum()), len(objects))
    return dict(
        flag=flag,
        count=count,
        score=score,
        majority=int(majority),
        fraction=float(fraction),
        eligible=eligible,
        active=bool(flag.any()),
        shell=shell,
        cutoff=cutoff,
        objects=objects,
        n_atoms=int(n_atoms),
        normal=normal,
        majorities=majorities,
        species_fraction=species_fraction,
        species_eligible=species_eligible,
    )
