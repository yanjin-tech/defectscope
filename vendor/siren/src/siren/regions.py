"""Region-level disorder detection.

The point-defect channels decide on individual atoms against one global
ideal-site model.  Extended defects (dislocation cores, grain boundaries,
twins, melt zones) are not point-like: their signature is a connected region
where the local crystal order is lost or reoriented.

This module adds one region-level field on top of the existing local affine
residual.  The field is smoothed over the first neighbour shell, the ordered
matrix is identified as the largest connected low-residual component, and the
region level is set from that component's own extreme tail.  Nothing here
uses a defect label, a reference structure, or a material-specific distance.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import fields
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# Defect dimensionality written to the XYZ ``defect_code`` column.
dimension_codes = {"0D": 1, "1D": 2, "2D": 3, "3D": 4}

# Dimensionless numerical guards.  They describe how far a region must stand
# out from the ordered matrix, not how large a physical defect must be.
core_seed_quantile = 0.5
core_tail_quantile = 0.999
envelope_factor = 2.0


def smooth_field(
        score: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        k: int = 12,
        chunk: int = 50000,
) -> np.ndarray:
    """Mean of ``score`` over the k nearest other atoms (self excluded)."""
    score = np.asarray(score, dtype=float)
    posw = box.wrap(pos)
    n = len(posw)
    if n <= 1:
        return score.copy()
    k = min(k, n)
    tree = box.tree(posw, k=k)
    smoothed = np.empty(n, dtype=float)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        _, index = tree.knn(np.arange(start, end), k)
        smoothed[start:end] = score[index].mean(axis=1)
    return smoothed


def ordered_core(
        score: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        cutoff: float,
        quantile: float = core_seed_quantile,
) -> np.ndarray:
    """Largest connected component of the low-score half of the snapshot.

    The seed threshold is a quantile of the snapshot's own score, so it moves
    with temperature.  The largest component is the ordered matrix; a
    localized disordered region is excluded because it is not connected to
    that matrix through low-score atoms.
    """
    score = np.asarray(score, dtype=float)
    seed = score <= float(np.quantile(score, quantile))
    objects = fields.objects(
        seed.astype(float), pos, box, cutoff, 0.5, min_size=1)
    if not objects:
        return seed
    largest = max(objects, key=lambda obj: obj["n"])
    core = np.zeros(len(score), dtype=bool)
    core[largest["atoms"]] = True
    return core


def disorder_regions(
        score: np.ndarray,
        pos: np.ndarray,
        box: PeriodicBox,
        cutoff: float,
        n_modes: int,
        k: int = 12,
        chunk: int = 50000,
        min_size: Optional[int] = None,
        envelope: Optional[float] = None,
        core: Optional[np.ndarray] = None,
        floor: float = 0.0,
) -> Dict[str, Any]:
    """Connected regions whose smoothed local order exceeds the ordered core.

    The comparison level is ``envelope_factor`` times the 99.9th percentile
    of the ordered core's smoothed score.  That is the same idea as the
    point-channel tail guard: a region must exceed the extreme tail of the
    ordered matrix, not one thermal fluctuation.  ``min_size`` defaults to one
    basis repeat (``n_modes``), so an isolated hot atom cannot become a
    region.
    """
    score = np.asarray(score, dtype=float)
    smoothed = smooth_field(score, pos, box, k=k, chunk=chunk)
    if core is None:
        core = ordered_core(score, pos, box, cutoff)
    else:
        core = np.asarray(core, dtype=bool)
        if core.shape != score.shape:
            raise ValueError(
                f"core must have shape {score.shape}, got {core.shape}")
    core_score = smoothed[core]
    if len(core_score) == 0:
        core_score = smoothed
    tail = float(np.quantile(core_score, core_tail_quantile))
    factor = envelope_factor if envelope is None else float(envelope)
    floor = float(floor)
    if (not np.isfinite(tail)) or tail <= 0.0:
        level = floor
    else:
        level = max(float(factor * tail), floor)
    if level <= 0.0:
        level = float("inf")
    raw_flag = smoothed >= level
    if min_size is None:
        min_size = max(3, int(n_modes))
    objects = fields.objects(
        raw_flag.astype(float), pos, box, cutoff, 0.5,
        min_size=min_size)
    for obj in objects:
        atoms = obj["atoms"]
        obj["mean_score"] = float(smoothed[atoms].mean())
        obj["max_score"] = float(smoothed[atoms].max())
        obj["peak"] = obj["max_score"]
    objects.sort(key=lambda obj: -obj["n"])
    flag = np.zeros(len(score), dtype=bool)
    for obj in objects:
        flag[obj["atoms"]] = True
    logger.debug(
        "regions: core=%d tail=%.4g level=%.4g raw=%d objects=%d atoms=%d",
        int(core.sum()), tail, level, int(raw_flag.sum()),
        len(objects), int(flag.sum()))
    return dict(
        score=smoothed,
        flag=flag,
        raw_flag=raw_flag,
        objects=objects,
        core=core,
        core_tail=tail,
        level=level,
        envelope=float(factor),
        core_size=int(core.sum()),
        min_size=int(min_size),
    )


def defect_codes(
        n_atoms: int,
        objects: Sequence[Dict[str, Any]],
        point_flag: Optional[np.ndarray] = None,
        region: bool = True,
) -> np.ndarray:
    """Encode the dimensionality of every defect in one integer column.

    ``0`` lattice (no defect), ``1`` point (0D), ``2`` line (1D),
    ``3`` plane (2D), ``4`` volume (3D).  An atom that belongs to several
    connected objects takes the highest dimensionality present.  ``objects``
    must be the extended-region objects only (disorder, orientation,
    interface, coordination); ``point_flag`` is the per-atom site/channel
    evidence and always writes 1, so a cluster of point defects stays point
    evidence instead of being reported as a line or a plane.  With
    ``region=False`` the extended objects are omitted and only point
    evidence is written.
    """
    codes = np.zeros(int(n_atoms), dtype=np.int8)
    for obj in objects:
        dimension = str(obj["dim"])
        if dimension not in dimension_codes:
            raise ValueError(f"unknown object dimension {dimension!r}")
        code = dimension_codes[dimension]
        if not region and code > 1:
            continue
        atoms = np.asarray(obj["atoms"], dtype=np.int64)
        codes[atoms] = np.maximum(codes[atoms], code)
    if point_flag is not None:
        point = np.asarray(point_flag, dtype=bool)
        if point.shape != codes.shape:
            raise ValueError(
                f"point_flag must have shape {codes.shape}, got {point.shape}")
        codes[point] = np.maximum(codes[point], 1)
    return codes
