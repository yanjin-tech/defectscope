"""Reference-free decision layer.

No reference structure and no physical descriptor are used.  The split is
located from the data itself; three fixed, dimensionless numerical guards
keep the split out of floating-point noise and the extreme tail of a
unimodal distribution.

Three kinds of evidence:

``discrete``
    Ideal-site occupancy (0 = vacancy, >= 2 = crowded), the excess occupants
    of an over-occupied site, and species mismatch.  Exact evidence: an empty
    ideal site is a vacancy by construction, and a site with two occupants
    has at least one atom that cannot belong there.
``split``
    Per continuous channel, the split is the largest gap in the sorted
    scores that is significant relative to the local spacing (a separated
    mode, not a smooth continuum) and that lies above the numerical
    resolution floor ``1e-6 * first-shell distance``.
``tail null``
    A GPD fitted to the bulk below the split predicts how many atoms should
    exceed it.  A population is accepted only if the observed count exceeds
    that prediction by 10x.
``coordination``
    A polycrystal carries no global lattice and no layer stack along a box
    axis.  The snapshot's own local coordination count is then the remaining
    observable: the first-shell distance and the majority integer count are
    read from the data, and atoms whose count differs from the majority are
    flagged.  This channel runs only as that fallback.

The detection is the union of active channels grouped into connected
objects.  Each object reports its driving channels and 0D/1D/2D/3D shape.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from . import chemical, coordination, fields, layers, orientation, regions, sites, sublattice
from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

# A small cell with a valid lattice and exact point-defect evidence is a
# point-defect supercell; its layer registry is too short for phase
# segmentation.  Resource/applicability guard, not a detection threshold.
layer_min_lattice_atoms = 1000

# Dimensionless numerical guards.  They do not encode a material or a
# defect type: they only separate a resolved mode from floating-point noise
# and from the smooth tail of a unimodal distribution.
sig_min = 30.0
fdr_ratio = 10.0
# Numerical floor as a fraction of the nearest-neighbour scale.  Cell
# refinement and mode reconstruction leave ~1e-6 A residuals even on a
# perfect crystal; without this floor a dense numerical band can produce a
# spuriously significant gap (sig ~ 1e294 on two discrete levels).  1e-4 of
# ~2 A is 2e-4 A, far below any physical displacement.
floor_frac = 1e-4


def gap_sig(
        x: np.ndarray,
        floor: float = 0.0,
        frac_min: float = 1e-6,
        frac_max: float = 0.5,
        win: int = 500,
) -> Tuple[float, int, float]:
    """Largest split whose gap is significant against the local spacing.

    The search is restricted to splits with ``xs[k-1] > floor``.  At 0 K the
    bulk scores are floating-point noise spanning many decades; without the
    floor the maximum-significance split is always found inside that noise.
    """
    xs = np.sort(np.asarray(x, dtype=float))[::-1]
    n = len(xs)
    a = max(1, int(frac_min * n))
    b = min(n - 1, int(frac_max * n))
    if b <= a:
        return float(floor), 0, 0.0
    delta = xs[:-1] - xs[1:]
    cumulative = np.concatenate([[0.0], np.cumsum(delta)])
    k = np.arange(a, b + 1)
    low = np.minimum(k, n - 1)
    high = np.minimum(low + win, n - 1)
    count = np.maximum(high - low, 1)
    scale = (cumulative[high] - cumulative[low]) / count
    significance = delta[k - 1] / np.maximum(scale, 1e-300)
    valid = xs[k - 1] > floor
    if not valid.any():
        return float(floor), 0, 0.0
    significance = np.where(valid, significance, -np.inf)
    best = int(np.argmax(significance))
    cut_index = int(k[best])
    cut = float(0.5 * (xs[cut_index - 1] + xs[cut_index]))
    return cut, cut_index, float(significance[best])


def gpd_exceedance(x: np.ndarray, cut: float) -> float:
    """Expected count above ``cut`` from a GPD fitted to the bulk below it."""
    xs = np.sort(np.asarray(x, dtype=float))
    bulk = xs[xs < cut]
    n = len(xs)
    if len(bulk) < 5000:
        return float("nan")
    threshold = float(np.quantile(bulk, 0.99))
    exceedance = bulk[bulk > threshold] - threshold
    if len(exceedance) < 50:
        return float("nan")
    try:
        shape, _loc, scale = stats.genpareto.fit(exceedance, floc=0.0)
        survival = (len(exceedance) / n) * stats.genpareto.sf(
            max(cut - threshold, 0.0), shape, loc=0.0, scale=scale)
        return float(survival * n)
    except Exception:
        return float("nan")


def auc(score: np.ndarray, mask: np.ndarray) -> float:
    """Area under the ROC curve, for scoring against a reference."""
    from scipy.stats import rankdata
    mask = np.asarray(mask, dtype=bool)
    n_positive, n_negative = int(mask.sum()), len(mask) - int(mask.sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    rank = rankdata(score)
    return float(
        (rank[mask].sum() - n_positive * (n_positive + 1) / 2.0)
        / (n_positive * n_negative))


def continuous(
        name: str,
        score: np.ndarray,
        floor: float,
        gt: Optional[np.ndarray] = None,
        sel: Optional[np.ndarray] = None,
        site: bool = False,
) -> Dict[str, Any]:
    """One continuous channel: split, numerical floor, self-null tail test."""
    score = np.asarray(score, dtype=float)
    if sel is None:
        sel = np.ones(len(score), dtype=bool)
    selected = score[sel]
    flag = np.zeros(len(score), dtype=bool)
    cut, k, significance = gap_sig(selected, floor=floor)
    expected = gpd_exceedance(selected, cut) if k > 0 else float("nan")
    if k == 0 or cut <= floor:
        active = False
    elif np.isfinite(expected):
        active = (
            significance >= sig_min
            and k / max(expected, 1e-300) >= fdr_ratio
        )
    else:
        active = significance >= sig_min and k >= 3
    if active:
        flag[sel] = selected >= cut
    return dict(
        name=name, score=score, cut=cut, k=k, sig=significance,
        nexp=expected, active=active, flag=flag, sel=sel, site=site,
    )


def hard_species(
        types: np.ndarray,
        expected: np.ndarray,
        gt: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact species mismatch against the ideal-site species."""
    flag = types != expected
    return dict(
        name="species", cut=0.5, k=int(flag.sum()), sig=None, nexp=None,
        active=bool(flag.any()), flag=flag)


def hard_excess(result: Dict[str, Any]) -> Dict[str, Any]:
    """Exact excess occupants of over-occupied ideal sites."""
    flag = sites.excess_occupants(
        result["sites"], result["lattice"]["n_modes"])
    return dict(
        name="excess", cut=0.5, k=int(flag.sum()), sig=None, nexp=None,
        active=bool(flag.any()), flag=flag)


def hard_occupancy(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Empty and crowded ideal sites; returns site-length flags."""
    n_modes = result["lattice"]["n_modes"]
    occupancy = sites.occupancy(result["sites"], n_modes)
    empty = (occupancy["counts"] == 0).reshape(
        result["sites"]["ncomp"], n_modes)
    crowded = (occupancy["counts"] >= 2).reshape(
        result["sites"]["ncomp"], n_modes)
    rows = []
    for name, mask in (("vacancy", empty), ("crowded", crowded)):
        rows.append(dict(
            name=name, cut=0.5, k=int(mask.sum()), sig=None, nexp=None,
            active=bool(mask.any()), flag=mask.ravel(), site=True))
    return rows


def evaluate(
        tag: str,
        pos: np.ndarray,
        types: np.ndarray,
        box: PeriodicBox,
        gt: Optional[np.ndarray] = None,
        site_gt: Optional[np.ndarray] = None,
        modes_grid: int = 96,
        grid: int = 256,
        weights: Optional[np.ndarray] = None,
        lattice_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run every channel on one snapshot and group the active flags.

    The layer channel needs only positions, species and the box, so it runs
    even when the snapshot supports no single global lattice (a phase
    interface mixes two bases on one lattice, a small cell has no repeat to
    verify).  In that case the lattice-dependent channels are skipped and
    the layer channel is the whole detection.
    """
    start = time.time()
    lattice_error: Optional[str] = None
    logger.info(
        "lattice discovery: %d atoms, grid %d, modes grid %d",
        len(pos), int(grid), int(modes_grid))
    try:
        result = sites.analyze_snapshot(
            pos, types, box, k=12, modes_grid=modes_grid, grid=grid,
            weights=weights, lattice_result=lattice_result)
    except ValueError as error:
        # Species weights sharpen the structure factor, but on a small
        # distorted defect supercell they can make the peak basis favour
        # one sublattice and fail the position-space tests.  The geometric
        # (uniform-weight) discovery is the same algorithm without that
        # aid; retry it before declaring the lattice unavailable.
        if weights is not None:
            logger.info(
                "weighted lattice discovery failed (%s); retrying with "
                "uniform weights", error)
            try:
                result = sites.analyze_snapshot(
                    pos, types, box, k=12, modes_grid=modes_grid,
                    grid=grid, weights=None)
            except ValueError as uniform_error:
                logger.info(
                    "lattice model unavailable: %s", uniform_error)
                result = None
                lattice_error = str(uniform_error)
        else:
            logger.info("lattice model unavailable: %s", error)
            result = None
            lattice_error = str(error)
    if result is not None:
        logger.info(
            "lattice model: %d ideal sites, %d modes, %d cells",
            len(result["sites"]["sites"]),
            int(result["lattice"]["n_modes"]),
            int(result["lattice"]["ncell"]))
    channels: List[Dict[str, Any]] = []
    objects: List[Dict[str, Any]] = []
    site_objects: List[Dict[str, Any]] = []
    domain = None
    region_data: Dict[str, Any] = {}
    orientation_data: Dict[str, Any] = {}
    coordination_data: Dict[str, Any] = {}
    chemical_data: Dict[str, Any] = {}
    sublattice_data: Dict[str, Any] = {}
    if result is not None:
        general = fields.general_fields(
            result, pos, types, box, k_affine=16)
        site_positions = result["sites"]["sites"]
        atom_scale = general["cutoff_atom"]
        site_scale = general["cutoff_site"]
        atom_floor = floor_frac * atom_scale
        site_floor = floor_frac * site_scale

        channels.append(continuous(
            "d_site", result["fields"]["d"], site_floor,
            gt=site_gt, site=True))
        channels.append(continuous(
            "du", general["du"], atom_floor, gt=gt))
        channels.append(continuous(
            "resid", general["resid"], atom_floor, gt=gt))
        channels.append(continuous(
            "affine", general["a"], atom_floor, gt=gt))
        channels.append(continuous(
            "jump", general["jump"], atom_floor, gt=gt))
        region_data = regions.disorder_regions(
            general["a"], pos, box, general["conn_atom"],
            result["lattice"]["n_modes"], floor=atom_floor)
        channels.append(dict(
            name="disorder", cut=region_data["level"],
            k=int(region_data["flag"].sum()), sig=None, nexp=None,
            active=bool(region_data["flag"].any()), flag=region_data["flag"],
            site=False, region=True, score=region_data["score"],
            objects=region_data["objects"],
            core_size=region_data["core_size"],
            core_tail=region_data["core_tail"],
        ))
        orientation_data = orientation.analyze(
            general["gradient"], pos, box, general["conn_atom"],
            result["lattice"]["n_modes"],
            cell_matrix=result["lattice"]["cell_matrix"],
            modes=result["lattice"]["modes"],
            mode_types=result["lattice"]["mtypes"],
            mode_index=result["sites"]["best_m"])
        channels.append(dict(
            name="orientation", cut=orientation_data["level"],
            k=int(orientation_data["flag"].sum()), sig=None, nexp=None,
            active=bool(orientation_data["flag"].any()),
            flag=orientation_data["flag"], site=False, region=True,
            score=orientation_data["score"],
            objects=orientation_data["objects"],
            core_size=orientation_data["core_size"],
            core_tail=orientation_data["core_tail"],
            domains=orientation_data["domains"],
            n_domains=orientation_data["n_domains"],
            reliable=int(orientation_data["shell_reliable"].sum()),
            shell_used=int(orientation_data["shell_used"].sum()),
            agreement_level=orientation_data["agreement_level"],
            residual_level=orientation_data["residual_level"],
        ))
        channels.append(hard_species(
            types, result["expected_species"], gt=gt))
        channels.append(hard_excess(result))
        channels.extend(hard_occupancy(result))

        # Objects are built from the gauge-invariant channels only.  resid and
        # d_site are not translation-gauge invariant: a rigidly shifted or
        # rotated domain is flagged wholesale, so they describe an extended
        # displaced domain instead of localizing the anomaly.
        gauge_channels = ("resid", "d_site")
        atom_rows = [
            channel for channel in channels
            if channel.get("active") and not channel.get("site")
            and not channel.get("region")
            and len(channel["flag"]) == len(pos)
        ]
        local_rows = [
            channel for channel in atom_rows
            if channel["name"] not in gauge_channels
        ]
        if local_rows:
            union = np.zeros(len(pos), dtype=bool)
            for channel in local_rows:
                union |= channel["flag"]
            objects = fields.objects(
                union.astype(float), pos, box, general["conn_atom"], 0.5,
                min_size=1)
            for obj in objects:
                atoms = obj["atoms"]
                obj["channels"] = [
                    channel["name"] for channel in local_rows
                    if channel["flag"][atoms].any()
                ]
                if gt is not None:
                    obj["inside"] = float(gt[atoms].mean())

        for channel in atom_rows:
            if channel["name"] in gauge_channels:
                found = fields.objects(
                    channel["flag"].astype(float), pos, box,
                    general["conn_atom"], 0.5, min_size=1)
                largest = max(found, key=lambda obj: obj["n"]) if found else None
                domain = dict(
                    name=channel["name"], n=int(channel["flag"].sum()),
                    nobj=len(found),
                    dim=None if largest is None else largest["dim"],
                    rg=None if largest is None else largest["rg"],
                )

        site_rows = [
            channel for channel in channels
            if channel.get("active") and channel.get("site")
        ]
        if site_rows:
            union_site = np.zeros(len(site_positions), dtype=bool)
            for channel in site_rows:
                union_site |= np.asarray(channel["flag"], dtype=bool)
            site_objects = fields.objects(
                union_site.astype(float), site_positions, box,
                general["conn_site"], 0.5, min_size=1)
            for obj in site_objects:
                selected = obj["atoms"]
                obj["channels"] = [
                    channel["name"] for channel in site_rows
                    if np.asarray(channel["flag"], dtype=bool)[selected].any()
                ]
                if site_gt is not None:
                    obj["inside"] = float(
                        np.asarray(site_gt, dtype=bool)[selected].mean())
    else:
        general = None
        atom_scale = fields.nn_scale(pos, box)
        site_scale = atom_scale

    point_evidence = any(
        np.asarray(channel.get("flag", [])).any()
        for channel in channels
        if channel["name"] in ("d_site", "species", "excess",
                               "vacancy", "crowded"))
    if (result is not None and len(pos) < layer_min_lattice_atoms
            and point_evidence):
        # A small cell with a valid lattice and exact point-defect evidence
        # is a point-defect supercell, not a phase stack.  Its eight-layer
        # registry fluctuations are too short for phase segmentation and
        # would paint the cell as a planar interface.
        logger.info(
            "layer channel skipped: small lattice cell with exact point "
            "evidence")
        interface_data = dict(
            flag=np.zeros(len(pos), dtype=bool), objects=[], axis=None,
            n_layers=0, cut=0.0, k=0, sig=0.0,
            types=np.zeros(0, dtype=np.int64), segments=[], junctions=[],
            layers=np.zeros(0, dtype=np.int64), tol=0.0)
    else:
        logger.info("layer channel: %d atoms", len(pos))
        interface_data = layers.analyze(pos, types, box)
    interface_flag = np.asarray(interface_data["flag"], dtype=bool)
    channels.append(dict(
        name="interface", cut=interface_data["cut"],
        k=int(interface_flag.sum()), sig=interface_data["sig"], nexp=None,
        active=bool(interface_flag.any()), flag=interface_flag,
        site=False, region=True, score=interface_flag.astype(float),
        objects=interface_data["objects"],
        axis=interface_data["axis"],
        n_layers=interface_data["n_layers"],
    ))

    # A coherent heterostructure can share one global lattice: the ideal-site
    # basis then contains both phases and the interface is part of the repeat.
    # The layer channel is blind when both phases stack along the same axis,
    # and every basis mode has a fixed species, so the species channel is
    # blind too.  The first-shell chemistry is not: it changes across the
    # boundary.  The channel is lattice-free; the layer channel owns a
    # stacking interface when it finds one, so it runs only when that channel
    # is silent.
    if (not interface_flag.any()
            and len(pos) >= chemical.min_atoms):
        logger.info("chemical interface channel: %d atoms", len(pos))
        chemical_data = chemical.analyze(pos, types, box)
        chemical_flag = np.asarray(chemical_data["flag"], dtype=bool)
        channels.append(dict(
            name="chemical", cut=0.5,
            k=int(chemical_flag.sum()), sig=None, nexp=None,
            active=bool(chemical_flag.any()),
            flag=chemical_flag, site=False, region=True,
            score=chemical_flag.astype(float),
            objects=chemical_data["objects"],
            raw_flags=int(chemical_data.get("raw_flags", 0)),
        ))

    # A polycrystal carries no single global lattice and no layer stack along
    # any box axis: both the lattice channels and the layer channel are
    # silent.  What remains is the local coordination count, whose majority
    # and shell distance are read from the snapshot itself.  It is a
    # fallback, so it runs only in that situation and only on a snapshot
    # large enough to carry a statistical majority.
    if (result is None and not interface_flag.any()
            and len(pos) >= coordination.min_atoms):
        logger.info("coordination channel: %d atoms", len(pos))
        coordination_data = coordination.analyze(pos, box, types=types)
        coordination_flag = np.asarray(
            coordination_data["flag"], dtype=bool)
        channels.append(dict(
            name="coordination", cut=coordination_data["shell"],
            k=int(coordination_flag.sum()), sig=None, nexp=None,
            active=bool(coordination_flag.any()),
            flag=coordination_flag, site=False, region=True,
            score=np.asarray(coordination_data["score"], dtype=float),
            objects=coordination_data["objects"],
            shell=float(coordination_data["shell"]),
            cutoff=float(coordination_data["cutoff"]),
            majority=int(coordination_data["majority"]),
            fraction=float(coordination_data["fraction"]),
            eligible=bool(coordination_data["eligible"]),
        ))

    # A snapshot with no global lattice can still contain equivalent spatial
    # instances: two MoS2 layers, two domains, two grains.  The sublattice
    # comparison is descriptive: it reports the relative registry vector and
    # whether that registry is uniform or spatially heterogeneous.  It does
    # not write defect codes; the current prototype cannot yet segment a
    # continuous registry field into clean domain walls.
    if result is None and len(pos) >= sublattice.min_atoms:
        logger.info("sublattice channel: %d atoms", len(pos))
        sublattice_data = sublattice.analyze(pos, types, box)

    logger.debug("[%s] N=%d sites=%d n_modes=%d in %.1f s",
                 tag, len(pos),
                 0 if result is None else len(result["sites"]["sites"]),
                 0 if result is None else result["lattice"]["n_modes"],
                 time.time() - start)
    return dict(
        res=result, g=general, chans=channels, objects=objects,
        site_objects=site_objects, domain=domain, regions=region_data,
        orientation=orientation_data, interface=interface_data,
        coordination=coordination_data,
        chemical=chemical_data,
        sublattice=sublattice_data,
        nn=float(atom_scale),
        conn_atom=float(fields.object_cutoff(pos, box)),
        lattice_error=lattice_error)

