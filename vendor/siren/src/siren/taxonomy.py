"""Human-readable defect taxonomy layered on top of the detector.

The detection algorithm is unchanged.  This module only reads the exact
site/occupancy/species channels, the connected objects, and the orientation
domains, and assigns names such as vacancy, interstitial, antisite or grain
boundary.  A straight line object gets an edge/screw/mixed character from
the median displacement projection onto its line direction; loops and compact
cores are intentionally reported as unresolved.  A planar two-domain boundary
gets a tilt/twist/mixed tag from the domain rotation axis and its plane normal.
Labels that need a further geometric analysis (a Burgers circuit for
loops/partials, a CSL/mirror test for twins, composition clustering for
precipitates) are left unresolved instead of guessed.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from . import fields

# A conventional naming boundary for low/high-angle grain boundaries.  This
# is a reporting convention, not a detection threshold; detection still uses
# the data-driven decision layer.
low_angle_max_deg = 15.0


# Internal generic objects still have a known geometric class.  Keep that
# class as the primary type and put the missing physical character in a tag.
# This avoids turning a detected line/plane/volume into a single
# information-free "unresolved" bucket.
present_evidence = {
    "line_defect": ("line_defect", "line_character_pending"),
    "line_defect_unresolved": ("line_defect", "line_character_pending"),
    "dislocation_loop_unresolved": ("line_defect", "loop_character_pending"),
    "planar_defect": ("planar_defect", "planar_type_pending"),
    "disordered_plane": ("planar_defect", "disorder_plane_evidence"),
    "volume_defect": ("volume_defect", "volume_type_pending"),
    "site_anomaly": ("site_anomaly", "site_distance_evidence"),
    "orientation_anomaly": ("orientation_anomaly", "orientation_evidence"),
    "grain_boundary": ("grain_boundary", "grain_boundary_evidence"),
}


def _present_type(kind: str) -> tuple[str, Optional[str]]:
    """Return the public geometric class and the missing-character tag."""
    return present_evidence.get(str(kind), (str(kind), None))


def _type_symbols(types: np.ndarray, symbols: np.ndarray) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for value in np.unique(types):
        index = np.flatnonzero(types == value)[0]
        mapping[int(value)] = str(symbols[index])
    return mapping


def _fmt_counter(counter: Counter) -> str:
    if not counter:
        return "-"
    return ", ".join(f"{key} {value:,}" for key, value in
                     counter.most_common())


def _clusters(
        flag: np.ndarray,
        points: np.ndarray,
        box,
        cutoff: float,
        min_size: int = 2,
) -> int:
    flag = np.asarray(flag, dtype=bool)
    if int(flag.sum()) < int(min_size):
        return 0
    found = fields.objects(
        flag.astype(float), points, box, cutoff, 0.5,
        min_size=int(min_size))
    return int(len(found))


def _frenkel_like(
        vac_index: np.ndarray,
        excess_index: np.ndarray,
        site_positions: np.ndarray,
        site_mode: np.ndarray,
        mtypes: np.ndarray,
        positions: np.ndarray,
        types: np.ndarray,
        box,
        cutoff: float,
) -> int:
    if len(vac_index) == 0 or len(excess_index) == 0:
        return 0
    vacancy_type = mtypes[site_mode[vac_index]]
    excess_type = types[excess_index]
    paired = 0
    for species in set(int(v) for v in vacancy_type) & set(
            int(v) for v in excess_type):
        vacancy_points = site_positions[vac_index[vacancy_type == species]]
        excess_points = positions[excess_index[excess_type == species]]
        if len(vacancy_points) == 0 or len(excess_points) == 0:
            continue
        distance, _ = box.query_against(excess_points, vacancy_points, k=1)
        paired += int((distance <= float(cutoff)).sum())
    return int(paired)


def _quaternion_angle_deg(first: Any, second: Any) -> float:
    """Misorientation angle between two scalar-last quaternions."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return float("nan")
    dot = float(np.clip(abs(np.dot(a / na, b / nb)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def _quaternion_axis(first: Any, second: Any) -> Optional[np.ndarray]:
    """Rotation axis of ``conj(first) * second`` for scalar-last quaternions."""
    q1 = np.asarray(first, dtype=float)
    q2 = np.asarray(second, dtype=float)
    n1 = float(np.linalg.norm(q1))
    n2 = float(np.linalg.norm(q2))
    if n1 <= 0.0 or n2 <= 0.0:
        return None
    q1 = q1 / n1
    q2 = q2 / n2
    v1, w1 = q1[:3], q1[3]
    v2, w2 = q2[:3], q2[3]
    vector = w1 * v2 - w2 * v1 - np.cross(v1, v2)
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        return None
    return vector / length


def _tilt_twist_character(
        domains: List[Dict[str, Any]],
        first_index: int,
        second_index: int,
        boundary_normal: np.ndarray,
) -> tuple[Optional[str], Optional[float]]:
    """Name a planar boundary from its rotation axis and plane normal."""
    try:
        axis = _quaternion_axis(
            domains[int(first_index)]["mean_quaternion"],
            domains[int(second_index)]["mean_quaternion"])
    except (IndexError, KeyError, TypeError):
        return None, None
    if axis is None:
        return None, None
    normal = np.asarray(boundary_normal, dtype=float)
    length = float(np.linalg.norm(normal))
    if length <= 0.0:
        return None, None
    dot = abs(float(axis @ (normal / length)))
    # Naming convention only: axis in the plane = tilt, axis normal = twist.
    if dot <= 0.25:
        return "tilt_boundary", dot
    if dot >= 0.75:
        return "twist_boundary", dot
    return "mixed_boundary", dot


def _line_objects(detector: Any) -> List[Dict[str, Any]]:
    """Group code-2 atoms and estimate line character from displacement.

    A straight 1D object gets an edge/screw/mixed estimate from the median
    projection of the ideal-site displacement onto the line direction.  A
    loop or a compact 2D/3D core is left as unresolved; this is a character
    estimate, not a Burgers-vector calculation.
    """
    detection = getattr(detector, "detection", None) or {}
    res = detection.get("res")
    code = np.asarray(getattr(detector, "defect_code", []), dtype=np.int64)
    if res is None or not np.any(code == 2):
        return []
    pos = np.asarray(detector.positions, dtype=float)
    box = detector.structure.box
    cutoff = float(fields.object_cutoff(pos, box))
    u = np.asarray(res["sites"]["u"], dtype=float)
    shell = float(fields.nn_scale(pos, box))
    floor = 1e-4 * shell
    found = fields.objects(
        (code == 2).astype(float), pos, box, cutoff, 0.5, min_size=1)
    records: List[Dict[str, Any]] = []
    for obj in found:
        atoms = np.asarray(obj.get("atoms", []), dtype=np.int64)
        dim = str(obj.get("dim", "?"))
        kind = ("line_defect_unresolved" if dim in ("0D", "1D")
                else "dislocation_loop_unresolved")
        ratio = None
        # A finite 1D cluster is not evidence of a straight dislocation line:
        # it may be a rim, a string of point defects or a loop fragment.  The
        # edge/screw/mixed projection is applied only to a line that threads
        # a periodic direction; otherwise the object remains unresolved.
        if dim == "1D" and len(atoms) >= 3 and any(obj.get("spans", ())):
            points = pos[atoms]
            delta = box.minimum_image(points - points.mean(axis=0))
            values, vectors = np.linalg.eigh(np.cov(delta.T))
            direction = vectors[:, -1]
            local_u = u[atoms]
            magnitude = float(np.median(np.linalg.norm(local_u, axis=1)))
            if magnitude > floor:
                parallel = float(np.median(np.abs(local_u @ direction)))
                perpendicular = float(np.median(np.linalg.norm(
                    local_u - np.outer(local_u @ direction, direction),
                    axis=1)))
                ratio = float(parallel / max(perpendicular, floor))
                if not np.isfinite(ratio):
                    ratio = None
                elif ratio >= 2.0:
                    kind = "screw_dislocation"
                elif ratio <= 0.5:
                    kind = "edge_dislocation"
                else:
                    kind = "mixed_dislocation"
        records.append({
            "type": kind,
            "source": "line",
            "dim": dim,
            "n": int(len(atoms)),
            "rg": float(obj.get("rg", 0.0)),
            "atoms": atoms,
            "character_ratio": ratio,
        })
    return records


def _object_records(detection: Dict[str, Any], detector: Any = None):
    """Object records with their atom/site membership preserved."""
    counts: Counter = Counter()
    records: List[Dict[str, Any]] = []

    def add(key: str, label: str, source: str) -> None:
        data = detection.get(key, {}) or {}
        if isinstance(data, list):
            objects_for_key = data
        else:
            objects_for_key = data.get("objects", [])
        for obj in objects_for_key:
            dim = str(obj.get("dim", "?"))
            if key == "objects":
                if dim == "1D":
                    kind = "line_defect_unresolved"
                elif dim == "2D":
                    kind = "planar_defect"
                elif dim == "3D":
                    kind = "volume_defect"
                else:
                    kind = "point_cluster"
            elif key == "site_objects":
                kind = "site_defect_object"
            elif key == "regions":
                kind = "disordered_plane" if dim == "2D" else "disordered_region"
            elif key == "coordination" and dim == "1D":
                kind = "line_defect_unresolved"
            elif key == "topology":
                if dim == "1D":
                    kind = "line_defect_unresolved"
                elif dim == "2D":
                    kind = "planar_defect"
                elif dim == "3D":
                    kind = "volume_defect"
                else:
                    kind = "point_cluster"
            else:
                kind = label
            angle = None
            angle_source = None
            boundary_character = None
            tilt_twist_dot = None
            domain_support = ()
            spans = tuple(bool(value) for value in obj.get("spans", ()))
            if key == "orientation":
                atoms = np.asarray(obj.get("atoms", []), dtype=np.int64)
                jump = np.asarray(data.get("jump", []), dtype=float)
                labels = np.asarray(data.get("domain_labels", []), dtype=np.int64)
                if (len(labels) and len(atoms)
                        and int(atoms.max()) < len(labels)):
                    local = labels[atoms]
                    values, numbers = np.unique(
                        local[local >= 0], return_counts=True)
                    domain_support = tuple(
                        int(v) for v in values[np.argsort(numbers)[::-1][:2]])
                if (len(jump) and len(atoms)
                        and int(atoms.max()) < len(jump)):
                    angle = float(np.degrees(np.median(jump[atoms])))
                    if not np.isfinite(angle):
                        angle = None
                n_atoms = int(obj.get("n", 0))
                enough_domains = len(domain_support) >= 2
                if enough_domains:
                    local = labels[atoms]
                    support = [int(np.sum(local == value))
                               for value in domain_support]
                    enough_domains = min(support) >= max(3, 0.10 * n_atoms)
                angle_source = "jump"
                if enough_domains:
                    domains = data.get("domains", [])
                    try:
                        first = domains[int(domain_support[0])]["mean_quaternion"]
                        second = domains[int(domain_support[1])]["mean_quaternion"]
                        domain_angle = _quaternion_angle_deg(first, second)
                        if np.isfinite(domain_angle):
                            angle = domain_angle
                            angle_source = "domains"
                    except (IndexError, KeyError, TypeError):
                        pass
                if int(sum(spans)) >= 2 or enough_domains:
                    if angle is None:
                        kind = "grain_boundary"
                    elif angle < float(low_angle_max_deg):
                        kind = "grain_boundary_low_angle"
                    else:
                        kind = "grain_boundary_high_angle"
                else:
                    kind = "orientation_anomaly"
                if (kind.startswith("grain_boundary") and dim == "2D"
                        and int(sum(spans)) >= 2 and enough_domains
                        and detector is not None):
                    positions = np.asarray(
                        getattr(detector, "positions", []), dtype=float)
                    box = getattr(getattr(detector, "structure", None),
                                  "box", None)
                    if (box is not None and len(atoms) >= 3
                            and int(atoms.max()) < len(positions)):
                        points = positions[atoms]
                        delta = box.minimum_image(
                            points - points.mean(axis=0))
                        _, vectors = np.linalg.eigh(np.cov(delta.T))
                        normal = vectors[:, 0]
                        boundary_character, tilt_twist_dot = (
                            _tilt_twist_character(
                                data.get("domains", []),
                                domain_support[0], domain_support[1], normal))
                        if boundary_character:
                            counts[boundary_character] += 1
            counts[kind] += 1
            records.append({
                "type": kind,
                "source": source,
                "dim": dim,
                "n": int(obj.get("n", 0)),
                "rg": float(obj.get("rg", 0.0)),
                "misorientation_deg": angle,
                "misorientation_source": angle_source,
                "boundary_character": boundary_character,
                "tilt_twist_dot": tilt_twist_dot,
                "spans": spans,
                "domain_support": domain_support,
                "atoms": np.asarray(obj.get("atoms", []), dtype=np.int64),
            })

    add("regions", "disordered_region", "disorder")
    add("orientation", "grain_boundary", "orientation")
    add("interface", "planar_interface", "interface")
    add("chemical", "heterointerface", "chemical")
    add("coordination", "void_or_surface", "coordination")
    add("topology", "topology_object", "topology")
    add("objects", "atom_channel_object", "atom")
    add("site_objects", "site_defect_object", "site")
    records.sort(key=lambda item: -item["n"])
    return counts, records


def _object_taxonomy(
        detection: Dict[str, Any], detector: Any = None) -> Dict[str, Any]:
    counts, records = _object_records(detection, detector)
    objects = [
        {key: value for key, value in record.items() if key != "atoms"}
        for record in records
    ]
    return {"counts": counts, "objects": objects}


def _domain_taxonomy(detection: Dict[str, Any]) -> Dict[str, Any]:
    counts: Counter = Counter()
    domains: List[Dict[str, Any]] = []
    data = detection.get("orientation", {}) or {}
    for domain in data.get("domains", []):
        angle = float(domain.get("misorientation_deg", 0.0))
        kind = "low_angle_grain_domain" if angle < low_angle_max_deg \
            else "high_angle_grain_domain"
        counts[kind] += 1
        domains.append({
            "type": kind,
            "n": int(domain.get("n", 0)),
            "dim": str(domain.get("dim", "?")),
            "misorientation_deg": angle,
        })
    return {"counts": counts, "domains": domains}


def classify(detector: Any) -> Dict[str, Any]:
    """Return a user-facing taxonomy for one detector result."""
    detection = getattr(detector, "detection", None)
    if not detection:
        return {"counts": {}, "by_species": {}, "objects": [],
                "domains": [], "unresolved": []}
    structure = getattr(detector, "structure", None)
    types = np.asarray(getattr(detector, "types", []))
    symbols = np.asarray(getattr(structure, "symbols", []), dtype=str)
    channels = getattr(detector, "channels", None) or {}
    res = detection.get("res")
    n_atoms = len(types)
    type_symbol = _type_symbols(types, symbols) if n_atoms else {}

    def type_name(value: Any) -> str:
        return type_symbol.get(int(value), str(int(value)))

    def flag(name: str, length: int) -> np.ndarray:
        channel = channels.get(name)
        if channel is None:
            return np.zeros(length, dtype=bool)
        values = np.asarray(channel.get("flag", []), dtype=bool)
        if len(values) != length:
            return np.zeros(length, dtype=bool)
        return values

    counts: Counter = Counter()
    by_species: Dict[str, Counter] = {}
    point_available = res is not None
    if point_available:
        site_data = res["sites"]
        lattice = res["lattice"]
        sites = np.asarray(site_data["sites"], dtype=float)
        site_mode = np.asarray(site_data["site_mode"], dtype=np.int64)
        mtypes = np.asarray(lattice["mtypes"], dtype=np.int64)
        expected_atom = np.asarray(res["expected_species"], dtype=np.int64)
        host_types = {int(value) for value in np.unique(mtypes)}
        vacancy_flag = flag("vacancy", len(sites))
        crowded_flag = flag("crowded", len(sites))
        excess_flag = flag("excess", n_atoms)
        species_flag = flag("species", n_atoms)
        vacancy_index = np.flatnonzero(vacancy_flag)
        excess_index = np.flatnonzero(excess_flag)
        species_index = np.flatnonzero(species_flag)

        vacancy_species = Counter(
            type_name(mtypes[site_mode[index]])
            for index in vacancy_index)
        counts["vacancy_sites"] = int(len(vacancy_index))
        counts["crowded_sites"] = int(crowded_flag.sum())
        by_species["vacancy"] = vacancy_species

        interstitial_species = Counter(type_name(types[i]) for i in excess_index)
        self_interstitial = sum(
            int(types[i]) in host_types for i in excess_index)
        counts["interstitial_atoms"] = int(len(excess_index))
        counts["self_interstitial_atoms"] = int(self_interstitial)
        counts["foreign_interstitial_atoms"] = int(
            len(excess_index) - self_interstitial)
        by_species["interstitial"] = interstitial_species

        antisite_pairs: Counter = Counter()
        substitutional_pairs: Counter = Counter()
        antisite_count = 0
        substitutional_count = 0
        for index in species_index:
            actual = int(types[index])
            expected = int(expected_atom[index])
            pair = f"{type_name(actual)}→{type_name(expected)}"
            if actual in host_types and actual != expected:
                antisite_pairs[pair] += 1
                antisite_count += 1
            else:
                substitutional_pairs[pair] += 1
                substitutional_count += 1
        counts["species_mismatch_atoms"] = int(len(species_index))
        counts["antisite_atoms"] = int(antisite_count)
        counts["substitutional_atoms"] = int(substitutional_count)
        by_species["antisite_pairs"] = antisite_pairs
        by_species["substitutional_pairs"] = substitutional_pairs

        cutoff = float(fields.object_cutoff(
            np.asarray(getattr(detector, "positions", sites), dtype=float),
            structure.box))
        counts["frenkel_like_sites"] = _frenkel_like(
            vacancy_index, excess_index, sites, site_mode, mtypes,
            np.asarray(detector.positions, dtype=float), types,
            structure.box, cutoff)
        counts["vacancy_clusters"] = _clusters(
            vacancy_flag, sites, structure.box, cutoff)
        counts["interstitial_clusters"] = _clusters(
            excess_flag, np.asarray(detector.positions, dtype=float),
            structure.box, cutoff)
        counts["species_mismatch_clusters"] = _clusters(
            species_flag, np.asarray(detector.positions, dtype=float),
            structure.box, cutoff)

    object_counts, object_records = _object_records(detection, detector)
    line_records = _line_objects(detector)

    def line_overlap(record: Dict[str, Any], other: Dict[str, Any]) -> float:
        first = set(np.asarray(record.get("atoms", []), dtype=np.int64).tolist())
        second = set(np.asarray(other.get("atoms", []), dtype=np.int64).tolist())
        if not first or not second:
            return 0.0
        return len(first & second) / float(len(first))

    matched_object_lines = set()
    for index, record in enumerate(object_records):
        if record.get("type") != "line_defect_unresolved":
            continue
        if any(line_overlap(record, line) >= 0.9 for line in line_records):
            matched_object_lines.add(index)
    counts.update(object_counts)
    counts["line_defect_unresolved"] = max(
        0, int(object_counts.get("line_defect_unresolved", 0))
        - len(matched_object_lines))
    for record in line_records:
        counts[str(record["type"])] += 1
    counts["line_objects_unresolved"] = int(
        counts.get("line_defect_unresolved", 0)
        + counts.get("dislocation_loop_unresolved", 0))
    unresolved_counts = {
        kind: int(counts.get(kind, 0))
        for kind in present_evidence
    }
    counts["unresolved_character_objects"] = int(
        sum(unresolved_counts.values()))
    counts["line_objects_dim"] = int(sum(
        1 for record in object_records if str(record.get("dim")) == "1D"))
    counts["planar_objects_dim"] = int(sum(
        1 for record in object_records if str(record.get("dim")) == "2D"))
    counts["volume_objects_dim"] = int(sum(
        1 for record in object_records if str(record.get("dim")) == "3D"))
    object_data = {
        "counts": object_counts,
        "objects": [
            {key: value for key, value in record.items() if key != "atoms"}
            for index, record in enumerate(object_records)
            if index not in matched_object_lines
        ],
    }
    counts["grain_boundary_objects"] = int(
        object_data["counts"].get("grain_boundary", 0)
        + object_data["counts"].get("grain_boundary_low_angle", 0)
        + object_data["counts"].get("grain_boundary_high_angle", 0))
    counts["planar_interface_objects"] = int(
        object_data["counts"].get("planar_interface", 0))
    counts["heterointerface_objects"] = int(
        object_data["counts"].get("heterointerface", 0))
    counts["void_or_surface_objects"] = int(
        object_data["counts"].get("void_or_surface", 0))
    counts["disordered_region_objects"] = int(
        object_data["counts"].get("disordered_region", 0)
        + object_data["counts"].get("disordered_plane", 0))
    counts["atom_channel_objects"] = int(
        object_data["counts"].get("point_cluster", 0)
        + object_data["counts"].get("line_defect_unresolved", 0)
        + object_data["counts"].get("planar_defect", 0)
        + object_data["counts"].get("volume_defect", 0))
    counts["site_defect_objects"] = int(
        object_data["counts"].get("site_defect_object", 0))

    domain_data = _domain_taxonomy(detection)
    counts.update(domain_data["counts"])
    counts["low_angle_domains"] = int(
        domain_data["counts"].get("low_angle_grain_domain", 0))
    counts["high_angle_domains"] = int(
        domain_data["counts"].get("high_angle_grain_domain", 0))

    unresolved = [
        "dislocation loops: character resolvable only from a Burgers circuit "
        "(not a straight-line projection)",
        "twin: requires CSL/mirror validation (v3)",
        "precipitate / second phase: requires composition clustering (v3)",
    ]
    if int(counts.get("line_objects_unresolved", 0)) > 0:
        unresolved.append(
            "loop / compact-line objects keep an unresolved character")

    notes = [
        "edge/screw/mixed labels use the median displacement projection "
        "onto the line direction and a 2:1 naming split; they are character "
        "estimates, not Burgers vectors",
        "a rare coordination count with no majority is accepted only when "
        "it forms a periodic 1D column (line fallback)",
        "grain-boundary low/high angle uses the domain-pair rotation when "
        "two domains support the object, otherwise its local orientation "
        "jump; an object needs two periodic spans or two-sided domain support "
        "and is otherwise reported as an orientation anomaly",
        "interstitials are exact excess occupants at crowded sites, not "
        "necessarily isolated interstitials",
        "Frenkel-like pairs use the object cutoff as an association scale",
        "low/high-angle grain-domain names use the conventional 15 degree "
        "boundary; tilt/twist/mixed split the rotation axis against the "
        "boundary normal using a 0.25/0.75 naming margin; detection itself "
        "does not",
        "antisite/substitutional split uses the detected host species set",
    ]
    return {
        "point_model": bool(point_available),
        "counts": {key: int(value) for key, value in counts.items()},
        "by_species": {
            key: dict(value) for key, value in by_species.items()},
        "objects": object_data["objects"] + [
            {key: value for key, value in record.items() if key != "atoms"}
            for record in line_records],
        "domains": domain_data["domains"],
        "notes": notes,
        "unresolved": unresolved,
    }


def annotate(detector: Any):
    """Per-atom and per-site labels for the structure file.

    Returns ``(atom_type, atom_tags, atom_id, site_type, site_tags, site_id)``.
    ``defect_code`` is not touched; these are additional extxyz properties.
    """
    detection = getattr(detector, "detection", None) or {}
    types = np.asarray(getattr(detector, "types", []), dtype=np.int64)
    positions = np.asarray(getattr(detector, "positions", []), dtype=float)
    symbols = np.asarray(
        getattr(getattr(detector, "structure", None), "symbols", []),
        dtype=str)
    channels = getattr(detector, "channels", None) or {}
    res = detection.get("res")
    n_atoms = len(types)
    n_sites = 0 if res is None else len(res["sites"]["sites"])
    atom_type = np.full(n_atoms, "none", dtype=object)
    atom_tags = [set() for _ in range(n_atoms)]
    atom_id = np.full(n_atoms, -1, dtype=np.int64)
    atom_rank = np.zeros(n_atoms, dtype=np.int64)
    site_type = np.full(n_sites, "none", dtype=object)
    site_tags = [set() for _ in range(n_sites)]
    site_id = np.full(n_sites, -1, dtype=np.int64)
    site_rank = np.zeros(n_sites, dtype=np.int64)

    def flag(name: str, length: int) -> np.ndarray:
        channel = channels.get(name)
        if channel is None:
            return np.zeros(length, dtype=bool)
        values = np.asarray(channel.get("flag", []), dtype=bool)
        return values if len(values) == length else np.zeros(length, dtype=bool)

    if res is not None:
        site_data = res["sites"]
        lattice = res["lattice"]
        site_mode = np.asarray(site_data["site_mode"], dtype=np.int64)
        mtypes = np.asarray(lattice["mtypes"], dtype=np.int64)
        expected = np.asarray(res["expected_species"], dtype=np.int64)
        host_types = {int(v) for v in np.unique(mtypes)}
        vacancy = flag("vacancy", n_sites)
        d_site = flag("d_site", n_sites)
        crowded = flag("crowded", n_sites)
        excess = flag("excess", n_atoms)
        species = flag("species", n_atoms)
        for index in np.flatnonzero(vacancy):
            site_type[index] = "vacancy"
            site_tags[index].update(("vacancy",))
        for index in np.flatnonzero(d_site & ~vacancy):
            site_type[index] = "site_anomaly"
            site_tags[index].update(
                ("site_anomaly", "site_distance_evidence", "d_site"))
        for index in np.flatnonzero(crowded):
            if site_type[index] == "none":
                site_type[index] = "crowded_site"
            site_tags[index].update(("crowded_site",))
        for index in np.flatnonzero(excess):
            kind = ("self_interstitial" if int(types[index]) in host_types
                    else "foreign_interstitial")
            atom_type[index] = kind
            atom_tags[index].update(("interstitial", kind))
        for index in np.flatnonzero(species):
            actual = int(types[index])
            kind = ("antisite" if actual in host_types
                    and actual != int(expected[index])
                    else "substitutional")
            if atom_type[index] == "none" or atom_type[index].endswith(
                    "interstitial"):
                atom_type[index] = kind
            atom_tags[index].update((kind,))

    _, records = _object_records(detection, detector)
    line_records = _line_objects(detector)
    rank_of = {"0D": 0, "1D": 1, "2D": 2, "3D": 3}
    for object_id, record in enumerate(records, start=1):
        rank = rank_of.get(str(record["dim"]), 0)
        atoms = np.asarray(record["atoms"], dtype=np.int64)
        if record["source"] == "site":
            for index in atoms:
                if index < 0 or index >= n_sites:
                    continue
                site_tags[index].add(record["type"])
                if rank >= site_rank[index]:
                    site_rank[index] = rank
                    site_id[index] = object_id
                if site_type[index] == "none":
                    site_type[index] = record["type"]
        else:
            for index in atoms:
                if index < 0 or index >= n_atoms:
                    continue
                public_type, evidence = _present_type(record["type"])
                atom_tags[index].add(public_type)
                if evidence:
                    atom_tags[index].add(evidence)
                if (record.get("source") == "orientation"
                        and record.get("misorientation_deg") is not None):
                    atom_tags[index].add(
                        f"misorientation_{float(record['misorientation_deg']):.1f}deg")
                if record.get("boundary_character"):
                    atom_tags[index].add(str(record["boundary_character"]))
                if rank >= atom_rank[index]:
                    atom_rank[index] = rank
                    atom_id[index] = object_id
                if atom_type[index] == "none":
                    atom_type[index] = public_type

    for offset, record in enumerate(line_records, start=len(records) + 1):
        rank = rank_of.get(str(record["dim"]), 0)
        for index in np.asarray(record["atoms"], dtype=np.int64):
            if index < 0 or index >= n_atoms:
                continue
            public_type, evidence = _present_type(record["type"])
            atom_tags[index].add(public_type)
            if evidence:
                atom_tags[index].add(evidence)
            atom_rank[index] = max(atom_rank[index], rank)
            atom_id[index] = offset
            atom_type[index] = public_type

    codes = np.asarray(
        getattr(detector, "defect_code", np.zeros(n_atoms, dtype=int)),
        dtype=np.int64)
    fallback = {1: "point_defect", 2: "line_defect",
                3: "planar_defect", 4: "volume_defect"}
    fallback_evidence = {
        1: "point_evidence", 2: "line_character_pending",
        3: "planar_type_pending", 4: "volume_type_pending"}
    for index in range(n_atoms):
        code = int(codes[index]) if index < len(codes) else 0
        if code > 0 and atom_type[index] == "none":
            atom_type[index] = fallback.get(code, "unresolved")
            if code in fallback_evidence:
                atom_tags[index].add(fallback_evidence[code])
        if atom_type[index] != "none":
            atom_tags[index].add(str(atom_type[index]))
    for index in range(n_sites):
        if site_type[index] != "none":
            site_tags[index].add(str(site_type[index]))

    atom_tags_out = np.array(
        ["|".join(sorted(tags)) if tags else "none" for tags in atom_tags],
        dtype=object)
    site_tags_out = np.array(
        ["|".join(sorted(tags)) if tags else "none" for tags in site_tags],
        dtype=object)
    return (atom_type, atom_tags_out, atom_id,
            site_type, site_tags_out, site_id)


def compact_report_lines(taxonomy: Dict[str, Any]) -> List[str]:
    """Short user-facing taxonomy block for the normal CLI report."""
    counts = taxonomy.get("counts", {})
    if not taxonomy.get("point_model"):
        return ["  exact point model: unavailable"]
    return [
        f"  vacancies        : {counts.get('vacancy_sites', 0):,}",
        f"  interstitials    : {counts.get('interstitial_atoms', 0):,} "
        f"(self {counts.get('self_interstitial_atoms', 0):,}, "
        f"foreign {counts.get('foreign_interstitial_atoms', 0):,})",
        f"  substitutional   : {counts.get('substitutional_atoms', 0):,}; "
        f"antisite {counts.get('antisite_atoms', 0):,}; "
        f"crowded {counts.get('crowded_sites', 0):,}",
        f"  Frenkel-like     : {counts.get('frenkel_like_sites', 0):,}",
        f"  grain boundaries : {counts.get('grain_boundary_objects', 0):,}",
        f"  dislocations     : edge {counts.get('edge_dislocation', 0):,}, "
        f"screw {counts.get('screw_dislocation', 0):,}, mixed "
        f"{counts.get('mixed_dislocation', 0):,}",
        f"  line objects     : {counts.get('line_objects_dim', 0):,}",
        f"  planar objects   : {counts.get('planar_objects_dim', 0):,}",
        f"  volume objects   : {counts.get('volume_objects_dim', 0):,}",
    ]


def report_lines(taxonomy: Dict[str, Any]) -> List[str]:
    """Compact report block for the CLI."""
    counts = taxonomy.get("counts", {})
    by_species = taxonomy.get("by_species", {})
    lines = []
    if taxonomy.get("point_model"):
        lines.append(
            f"  vacancies        : {counts.get('vacancy_sites', 0):,} "
            f"({_fmt_counter(Counter(by_species.get('vacancy', {})))})")
        lines.append(
            f"  interstitials    : {counts.get('interstitial_atoms', 0):,} "
            f"(self {counts.get('self_interstitial_atoms', 0):,}, "
            f"foreign {counts.get('foreign_interstitial_atoms', 0):,})")
        lines.append(
            f"  crowded sites    : {counts.get('crowded_sites', 0):,}")
        lines.append(
            f"  substitutional   : {counts.get('substitutional_atoms', 0):,} "
            f"({_fmt_counter(Counter(by_species.get('substitutional_pairs', {})))})")
        lines.append(
            f"  antisite         : {counts.get('antisite_atoms', 0):,} "
            f"({_fmt_counter(Counter(by_species.get('antisite_pairs', {})))})")
    else:
        lines.append("  exact point taxonomy: unavailable (no lattice model)")
    lines.append(
        f"  Frenkel-like     : {counts.get('frenkel_like_sites', 0):,} "
        f"paired vacancy sites")
    lines.append(
        f"  clusters         : vacancy {counts.get('vacancy_clusters', 0):,}, "
        f"interstitial {counts.get('interstitial_clusters', 0):,}, "
        f"species {counts.get('species_mismatch_clusters', 0):,}")
    lines.append(
        f"  grain boundaries : {counts.get('grain_boundary_objects', 0):,} "
        f"objects (low-angle "
        f"{counts.get('grain_boundary_low_angle', 0):,}, high-angle "
        f"{counts.get('grain_boundary_high_angle', 0):,}); domains low-angle "
        f"{counts.get('low_angle_domains', 0):,}, high-angle "
        f"{counts.get('high_angle_domains', 0):,}")
    lines.append(
        f"  GB character     : tilt {counts.get('tilt_boundary', 0):,}, "
        f"twist {counts.get('twist_boundary', 0):,}, mixed "
        f"{counts.get('mixed_boundary', 0):,} (planar, two-domain objects)")
    lines.append(
        f"  orientation anom.: {counts.get('orientation_anomaly', 0):,} "
        f"objects (local misorientation without a spanning/two-sided boundary)")
    lines.append(
        f"  dislocations     : edge {counts.get('edge_dislocation', 0):,}, "
        f"screw {counts.get('screw_dislocation', 0):,}, mixed "
        f"{counts.get('mixed_dislocation', 0):,}")
    lines.append(
        f"  character pending: {counts.get('unresolved_character_objects', 0):,} "
        f"objects (line {counts.get('line_defect_unresolved', 0):,}, "
        f"loop {counts.get('dislocation_loop_unresolved', 0):,}, "
        f"orientation {counts.get('orientation_anomaly', 0):,})")
    lines.append(
        f"  planar interfaces: {counts.get('planar_interface_objects', 0):,}; "
        f"heterointerfaces {counts.get('heterointerface_objects', 0):,}; "
        f"void/surface {counts.get('void_or_surface_objects', 0):,}")
    lines.append(
        f"  disordered regions: {counts.get('disordered_region_objects', 0):,}; "
        f"line objects unresolved {counts.get('line_objects_unresolved', 0):,}")
    lines.append(
        "  note             : interstitial = excess occupant; Frenkel-like "
        "uses object cutoff; edge/screw is a projection estimate; 15 deg and "
        "the low/high split are naming conventions")
    unresolved = taxonomy.get("unresolved", [])
    if unresolved:
        lines.append("  unresolved       :")
        lines.extend(f"    - {item}" for item in unresolved)
    return lines
