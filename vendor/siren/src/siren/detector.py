"""Top-level detector: read a structure, run the channels, write the XYZ.

This module is silent.  It returns dictionaries; the CLI is the only place
that prints a report.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from . import decision, fields, parent_basis, regions, resources, symmetry, taxonomy, topology
from .structure import Structure, read_structure, supercell_repeats

logger = logging.getLogger(__name__)


class StructuralAnomalyDetector:
    """Reference-free crystal structural-anomaly detector.

    Parameters
    ----------
    input_path
        VASP/POSCAR/CONTCAR, CIF, XYZ/extxyz, LAMMPS data or LAMMPS dump.
    output_path
        Output extxyz path.  Defaults to ``<input stem>_anomaly.xyz``.
    format
        Format override; normally inferred.
    frame
        Frame index for multi-frame inputs (dump, xyz).
    elements
        Element symbols ordered by sorted LAMMPS atom type, for data/dump
        files that do not carry chemical symbols.
    atom_style
        LAMMPS data atom-style override.
    weight_by_element
        Use atomic numbers as structure-factor weights when chemical symbols
        are known.  With False, or when symbols are unknown, the discovery
        is purely geometric (uniform weights).
    auto_supercell
        Expand the snapshot before lattice discovery until it contains at
        least ``min_atoms`` atoms, so the reciprocal peaks and the tail fit
        have enough signal.  The output XYZ then describes the expanded
        snapshot.
    supercell
        Explicit ``(n_a, n_b, n_c)`` repeats, overriding ``auto_supercell``.
    min_atoms
        Target atom count for ``auto_supercell``.  The default 6000 exceeds
        the 5000-point bulk needed by the generalized-Pareto tail fit.
    min_repeats
        Minimum repeats along every axis under ``auto_supercell``.  Two
        repeats are what a peak finder needs to resolve a cell.
    max_atoms
        Safety cap for ``auto_supercell``; growth stops here.
    """

    atom_channels = (
        "du", "resid", "affine", "jump", "species", "excess")
    region_channels = (
        "disorder", "orientation", "interface", "coordination",
        "chemical")

    def __init__(
            self,
            input_path: Union[str, Path],
            output_path: Optional[Union[str, Path]] = None,
            format: Optional[str] = None,
            frame: int = -1,
            structure: Optional[Structure] = None,
            lattice_result: Optional[Dict[str, Any]] = None,
            elements: Optional[Sequence[str]] = None,
            atom_style: Optional[str] = None,
            tag: Optional[str] = None,
            grid: int = 256,
            modes_grid: int = 96,
            write_ghosts: bool = True,
            write_regions: bool = True,
            weight_by_element: bool = True,
            unwrap_images: bool = False,
            auto_supercell: bool = False,
            supercell: Optional[Sequence[int]] = None,
            min_atoms: int = 6000,
            min_repeats: int = 1,
            max_atoms: int = 200000,
    ) -> None:
        self.input_path = Path(input_path)
        self.output_path = (
            Path(output_path)
            if output_path is not None
            else self.input_path.with_name(
                self.input_path.stem + "_anomaly.xyz")
        )
        self.format = format
        self.frame = frame
        self._preloaded_structure = structure
        self._lattice_result = lattice_result
        self.elements = list(elements) if elements is not None else None
        self.atom_style = atom_style
        self.tag = tag if tag is not None else self.input_path.stem
        self.grid = grid
        self.modes_grid = modes_grid
        self.write_ghosts = write_ghosts
        self.write_regions = write_regions
        self.weight_by_element = weight_by_element
        self.unwrap_images = unwrap_images
        self.auto_supercell = bool(auto_supercell)
        self.supercell = (
            tuple(int(value) for value in supercell)
            if supercell is not None else None)
        self.min_atoms = int(min_atoms)
        self.min_repeats = int(min_repeats)
        self.max_atoms = int(max_atoms)
        resources.apply()
        self.supercell_repeats: tuple[int, int, int] = (1, 1, 1)
        self.n_atoms_input: int = 0

        self.structure: Optional[Structure] = None
        self.positions: Optional[np.ndarray] = None
        self.types: Optional[np.ndarray] = None
        self.ids: Optional[np.ndarray] = None
        self.detection: Optional[Dict[str, Any]] = None
        self.channels: Optional[Dict[str, Dict[str, Any]]] = None
        self.atom_flag: Optional[np.ndarray] = None
        self.region_flag: Optional[np.ndarray] = None
        self.orientation_flag: Optional[np.ndarray] = None
        self.domain_labels: Optional[np.ndarray] = None
        self.site_flag: Optional[np.ndarray] = None
        self.defect_code: Optional[np.ndarray] = None
        self.elapsed: float = 0.0
        self.summary: Optional[Dict[str, Any]] = None
        self.n_rows: int = 0

    def load_snapshot(self) -> Structure:
        if self._preloaded_structure is not None:
            structure = self._preloaded_structure
        else:
            structure = read_structure(
                self.input_path,
                format=self.format,
                frame=self.frame,
                elements=self.elements,
                atom_style=self.atom_style,
                unwrap_images=self.unwrap_images,
            )
        self.n_atoms_input = structure.n_atoms
        repeats = (1, 1, 1)
        if self.supercell is not None:
            if (len(self.supercell) != 3
                    or any(value < 1 for value in self.supercell)):
                raise ValueError(
                    "supercell must be three positive integers, got "
                    f"{self.supercell}")
            repeats = self.supercell
        elif self.auto_supercell:
            repeats = supercell_repeats(
                structure.cell_lengths, structure.n_atoms,
                min_atoms=self.min_atoms,
                min_repeats=self.min_repeats,
                max_atoms=self.max_atoms)
        if repeats != (1, 1, 1):
            logger.info(
                "expanding %s by %d x %d x %d: %d -> %d atoms",
                self.input_path, repeats[0], repeats[1], repeats[2],
                structure.n_atoms,
                structure.n_atoms * repeats[0] * repeats[1] * repeats[2])
            structure = structure.expanded(repeats)
        self.supercell_repeats = repeats
        self.structure = structure
        self.positions = self.structure.positions
        self.types = self.structure.types
        self.ids = self.structure.ids
        logger.info(
            "read %s: %d atoms, format=%s, cell=%s",
            self.input_path, self.structure.n_atoms,
            self.structure.format, self.structure.cell_lengths.round(3))
        return self.structure

    def _weights(self) -> Optional[np.ndarray]:
        if self.structure is None:
            return None
        if not self.weight_by_element:
            return None
        numbers = self.structure.numbers
        if np.any(numbers <= 0):
            return None
        return numbers.astype(float)

    def _element_counts(self) -> List[Dict[str, Any]]:
        """Element symbols and counts read from the structure itself."""
        assert self.structure is not None
        symbols = np.asarray(self.structure.symbols, dtype=str)
        unique, counts = np.unique(symbols, return_counts=True)
        return [
            {"symbol": str(symbol), "count": int(count)}
            for symbol, count in zip(unique, counts)
        ]

    def detect_anomalies(self) -> Dict[str, Any]:
        if self.positions is None:
            self.load_snapshot()
        assert self.structure is not None
        start = time.time()
        self.detection = decision.evaluate(
            self.tag,
            self.positions,
            self.types,
            self.structure.box,
            grid=self.grid,
            modes_grid=self.modes_grid,
            weights=self._weights(),
            lattice_result=self._lattice_result,
        )
        self.elapsed = time.time() - start
        self.channels = {
            channel["name"]: channel
            for channel in self.detection["chans"]
        }
        # A 0D orientation object immediately around an exact point defect
        # is the elastic/symmetry halo of that defect, not a second point
        # defect.  Keep this association narrow: only 0D orientation
        # objects are merged; extended orientation lines and the atom
        # channels are untouched.
        excess = self.channels.get("excess")
        exact_positions = []
        if excess is not None:
            exact_flag = np.asarray(excess.get("flag", []), dtype=bool)
            if exact_flag.any():
                exact_positions.append(self.positions[exact_flag])
        vacancy = self.channels.get("vacancy")
        if vacancy is not None and self.detection.get("res") is not None:
            vacancy_flag = np.asarray(vacancy.get("flag", []), dtype=bool)
            sites = np.asarray(
                self.detection["res"]["sites"]["sites"], dtype=float)
            if len(vacancy_flag) == len(sites) and vacancy_flag.any():
                exact_positions.append(sites[vacancy_flag])
        exact_points = (
            np.vstack(exact_positions)
            if exact_positions else np.zeros((0, 3), dtype=float))
        if len(exact_points):
            cutoff = float(fields.object_cutoff(
                self.positions, self.structure.box))
            data = self.detection.get("orientation", {}) or {}
            objects_for_key = (
                data.get("objects", []) if isinstance(data, dict) else [])
            kept = []
            suppressed = np.zeros(len(self.positions), dtype=bool)
            for obj in objects_for_key:
                atoms = np.asarray(obj.get("atoms", []), dtype=np.int64)
                if (str(obj.get("dim")) != "0D" or not len(atoms)
                        or len(atoms) > 32):
                    kept.append(obj)
                    continue
                distance, _ = self.structure.box.query_against(
                    exact_points, self.positions[atoms], k=1)
                if bool(np.all(distance <= cutoff)):
                    suppressed[atoms] = True
                else:
                    kept.append(obj)
            if suppressed.any():
                logger.info(
                    "merged %d orientation-halo atoms into exact point defects",
                    int(suppressed.sum()))
                data["objects"] = kept
                if "flag" in data:
                    data["flag"] = np.asarray(
                        data["flag"], bool) & ~suppressed
                channel = self.channels.get("orientation")
                if channel is not None:
                    channel["flag"] = np.asarray(
                        channel.get("flag", []), bool) & ~suppressed
                    channel["k"] = int(np.asarray(
                        channel["flag"], bool).sum())
                    channel["active"] = bool(channel["k"])
                    channel["objects"] = kept
        self.atom_flag = np.zeros(len(self.positions), dtype=bool)
        for name in self.atom_channels:
            channel = self.channels.get(name)
            if channel is not None:
                self.atom_flag |= np.asarray(channel["flag"], bool)
        # A compact 0D atom/disorder object that contains an exact point
        # defect, or lies wholly inside its first association shell, is the
        # defect's elastic halo.  Extended objects are never merged here.
        if len(exact_points):
            halo_cutoff = float(fields.object_cutoff(
                self.positions, self.structure.box))
            excess_flag = np.asarray(
                (self.channels.get("excess", {}) or {}).get(
                    "flag", np.zeros(len(self.positions), dtype=bool)),
                dtype=bool)
            atom_objects = self.detection.get("objects", []) or []
            dropped_atoms = np.zeros(len(self.positions), dtype=bool)
            kept_objects = []
            for obj in atom_objects:
                atoms = np.asarray(obj.get("atoms", []), dtype=np.int64)
                if str(obj.get("dim")) != "0D" or not len(atoms):
                    kept_objects.append(obj)
                    continue
                distance, _ = self.structure.box.query_against(
                    exact_points, self.positions[atoms], k=1)
                # A compact 0D atom-channel object that contains the
                # exact defect itself is that defect's relaxation cloud,
                # even when its outer shell exceeds one association
                # radius.  A smaller object without the exact atom is
                # accepted only when all of it lies in the halo.
                contains_exact = bool(np.any(excess_flag[atoms]))
                if contains_exact or (
                        len(atoms) <= 64
                        and bool(np.all(distance <= halo_cutoff))):
                    dropped_atoms[atoms] = True
                else:
                    kept_objects.append(obj)
            if dropped_atoms.any():
                halo_only = dropped_atoms & ~excess_flag
                if halo_only.any():
                    for name in ("du", "resid", "affine", "jump"):
                        channel = self.channels.get(name)
                        if channel is None:
                            continue
                        channel["flag"] = np.asarray(
                            channel.get("flag", []), bool) & ~halo_only
                        channel["k"] = int(np.asarray(
                            channel["flag"], bool).sum())
                        channel["active"] = bool(channel["k"])
                    self.atom_flag = np.zeros(
                        len(self.positions), dtype=bool)
                    for name in self.atom_channels:
                        channel = self.channels.get(name)
                        if channel is not None:
                            self.atom_flag |= np.asarray(
                                channel["flag"], bool)
                    if self.atom_flag.any():
                        self.detection["objects"] = fields.objects(
                            self.atom_flag.astype(float), self.positions,
                            self.structure.box, halo_cutoff, 0.5,
                            min_size=1)
                    else:
                        self.detection["objects"] = []
            region_data = self.detection.get("regions", {}) or {}
            if isinstance(region_data, dict):
                region_objects = region_data.get("objects", []) or []
                kept_regions = []
                dropped_regions = np.zeros(
                    len(self.positions), dtype=bool)
                for obj in region_objects:
                    atoms = np.asarray(
                        obj.get("atoms", []), dtype=np.int64)
                    if (str(obj.get("dim")) != "0D" or not len(atoms)
                            or len(atoms) > 64):
                        kept_regions.append(obj)
                        continue
                    distance, _ = self.structure.box.query_against(
                        exact_points, self.positions[atoms], k=1)
                    if bool(np.all(distance <= halo_cutoff)):
                        dropped_regions[atoms] = True
                    else:
                        kept_regions.append(obj)
                if dropped_regions.any():
                    for name in ("disorder",):
                        channel = self.channels.get(name)
                        if channel is not None:
                            channel["flag"] = np.asarray(
                                channel.get("flag", []), bool) & ~dropped_regions
                            channel["k"] = int(np.asarray(
                                channel["flag"], bool).sum())
                            channel["active"] = bool(channel["k"])
                            channel["objects"] = kept_regions
                    region_data["objects"] = kept_regions
        self.region_flag = np.zeros(len(self.positions), dtype=bool)
        for name in self.region_channels:
            channel = self.channels.get(name)
            if channel is not None:
                self.region_flag |= np.asarray(channel["flag"], bool)
        orientation = self.channels.get("orientation")
        if orientation is None:
            self.orientation_flag = None
            self.domain_labels = None
        else:
            self.orientation_flag = np.asarray(orientation["flag"], bool)
            self.domain_labels = np.asarray(
                self.detection["orientation"]["domain_labels"],
                dtype=np.int64)
        site_names = ("d_site", "vacancy")
        n_sites = (
            0 if self.detection["res"] is None
            else len(self.detection["res"]["sites"]["sites"]))
        self.site_flag = np.zeros(n_sites, dtype=bool)
        for name in site_names:
            channel = self.channels.get(name)
            if channel is not None:
                self.site_flag |= np.asarray(channel["flag"], bool)
        # Only extended objects set a defect dimensionality.  A cluster of
        # atoms flagged by a site/atom channel is point evidence, and its
        # members stay code 1 even when the cluster is large or elongated.
        # The exception is an object that wraps the periodic cell: a
        # dislocation line threads the cell and is infinite through the
        # boundary, so its flagged cloud has no gap larger than half the
        # cell along the line direction.  `fields.objects` marks that with
        # `spans`; only such atom-channel objects set a code above 1.
        objects: List[Dict[str, Any]] = []
        for source, key in (
                ("regions", "regions"), ("orientation", "orientation"),
                ("interface", "interface"), ("coordination", "coordination"),
                ("chemical", "chemical")):
            for obj in self.detection.get(key, {}).get("objects", []):
                objects.append(dict(obj, source=source))
        if self.atom_flag.any():
            cutoff = fields.object_cutoff(
                self.positions, self.structure.box)
            atom_objects = fields.objects(
                self.atom_flag.astype(float), self.positions,
                self.structure.box, cutoff, 0.5, min_size=3)
            objects += [
                dict(obj, source="atom") for obj in atom_objects
                if any(obj.get("spans", ()))]
        self.defect_code = regions.defect_codes(
            len(self.positions), objects, self.atom_flag,
            region=self.write_regions)
        # A finite planar defect is bounded by a line: the stacking fault of
        # a partial dislocation loop is the surface, the partial loop is its
        # rim.  The atoms on the in-plane rim of a detected two-dimensional
        # object are that boundary; marking them turns the edge of a plane
        # into a recognized one-dimensional defect.  This is a post-process
        # of the existing objects, not a new field.
        self.n_fault_boundary = 0
        self.topology_objects = []
        interface_planes = any(
            str(obj.get("dim")) == "2D"
            for obj in self.detection.get(
                "interface", {}).get("objects", []))
        chemical_planes = any(
            str(obj.get("dim")) == "2D"
            for obj in self.detection.get(
                "chemical", {}).get("objects", []))
        if self.write_regions and not interface_planes:
            spacing = fields.object_cutoff(
                self.positions, self.structure.box) / fields.object_cutoff_factor
            rim_sources = ("atom", "topology", "regions",
                           "orientation", "coordination")
            rim_objects = list(objects) + [
                dict(obj, source="topology") for obj in self.topology_objects]
            for obj in rim_objects:
                if (str(obj.get("dim")) != "2D"
                        or obj.get("source") not in rim_sources
                        or int(obj.get("n", 0)) < 20):
                    continue
                atoms = np.asarray(obj["atoms"], dtype=np.int64)
                rim = fields.plane_boundary(
                    atoms, self.positions, self.structure.box, spacing)
                if len(rim) < 3:
                    continue
                rim = rim[self.defect_code[rim] == 3]
                self.defect_code[rim] = 2
                self.n_fault_boundary += int(len(rim))
        # Local bond topology.  A small dislocation loop barely moves its
        # core atoms, so every displacement channel can stay silent while
        # the first-shell connectivity is already non-bulk.  The common-
        # neighbour signature is discrete: the bulk signature is the
        # snapshot's own majority, and a connected object of non-majority
        # atoms is a topological defect.  Small objects are the core of a
        # dislocation loop and are written as line defects; the pass is
        # skipped above the signature size guard and when a planar interface
        # already owns the extended-defect explanation.
        self.n_topology_line = 0
        self.n_topology_objects = 0
        self.topology_objects = []
        occupancy_evidence = bool(self.site_flag is not None
                                  and self.site_flag.any())
        for name in ("excess", "crowded"):
            channel = self.channels.get(name)
            if (channel is not None
                    and np.asarray(channel.get("flag", [])).any()):
                occupancy_evidence = True
        if (self.write_regions and not interface_planes
                and not chemical_planes
                and not occupancy_evidence
                and not np.any(self.defect_code == 2)
                and len(self.positions) >= topology.signature_min_atoms
                and self.detection.get("res") is not None
                and self.positions is not None):
            distance = topology.signature_distance(
                self.positions, self.types, self.structure.box)
            if distance is not None:
                cutoff = fields.object_cutoff(
                    self.positions, self.structure.box)
                found = fields.objects(
                    (distance > 0).astype(float), self.positions,
                    self.structure.box, cutoff, 0.5,
                    min_size=topology.signature_min_object)
                self.topology_objects = found
                self.detection["topology"] = {
                    "objects": found,
                    "flag": distance > 0,
                    "distance": distance,
                }
                dimension_codes = {
                    "0D": 1, "1D": 2, "2D": 3, "3D": 4}
                for obj in found:
                    if int(obj["n"]) > topology.signature_line_max:
                        continue
                    atoms = np.asarray(obj["atoms"], dtype=np.int64)
                    self.n_topology_objects += 1
                    code = dimension_codes.get(str(obj.get("dim")), 1)
                    if code == 2:
                        self.n_topology_line += int(len(atoms))
                    self.defect_code[atoms] = np.maximum(
                        self.defect_code[atoms], code)
        return self.detection

    def _lattice_header(self) -> str:
        assert self.structure is not None
        box = self.structure.box
        if box.orthorhombic:
            lengths = box.lengths
            lattice = (
                f"{lengths[0]:.8f} 0 0 0 {lengths[1]:.8f} 0 0 0 "
                f"{lengths[2]:.8f}")
        else:
            cell = box.cell
            lattice = " ".join(f"{value:.8f}" for value in cell.ravel())
        origin = " ".join(f"{value:.8f}" for value in box.origin)
        return (
            f'Lattice="{lattice}" Origin="{origin}" '
            f'Properties=species:S:1:pos:R:3:defect_type:S:1:'
            f'defect_id:I:1:defect_tags:S:1:defect_code:I:1'
        )

    def write_xyz(self) -> int:
        """Write extxyz with species, positions, labels and defect_code.

        ``defect_code`` remains the last column and keeps its 0-4 meaning.
        ``defect_type`` is the primary human-readable label, ``defect_tags``
        lists all overlapping labels, and ``defect_id`` groups an atom or
        ghost site with its connected object.
        """
        if self.defect_code is None or self.detection is None:
            self.detect_anomalies()
        assert self.structure is not None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        species = np.asarray(self.structure.symbols, dtype=str)
        position_parts: List[np.ndarray] = [self.positions]
        species_parts: List[np.ndarray] = [species]
        atom_codes = self.defect_code.astype(np.int32)
        flag_parts: List[np.ndarray] = [atom_codes]

        atom_types, atom_tags, atom_ids, site_types, site_tags, site_ids = (
            taxonomy.annotate(self))
        type_parts: List[np.ndarray] = [atom_types]
        tag_parts: List[np.ndarray] = [atom_tags]
        id_parts: List[np.ndarray] = [atom_ids]

        vacancy_channel = self.channels.get("vacancy")
        ghost_flag = (
            np.asarray(vacancy_channel.get("flag", []), dtype=bool)
            if vacancy_channel is not None
            else np.zeros(0, dtype=bool))
        ghost_index = (
            np.flatnonzero(ghost_flag)
            if self.write_ghosts and len(ghost_flag) == len(self.site_flag)
            else np.array([], dtype=np.int64)
        )
        if len(ghost_index):
            sites = self.detection["res"]["sites"]["sites"]
            ghost_positions = self.structure.box.wrap(sites[ghost_index])
            species_parts.append(np.full(len(ghost_index), "Va"))
            position_parts.append(ghost_positions)
            flag_parts.append(np.ones(len(ghost_index), dtype=np.int32))
            type_parts.append(np.asarray(site_types[ghost_index], dtype=object))
            tag_parts.append(np.asarray(site_tags[ghost_index], dtype=object))
            id_parts.append(np.asarray(site_ids[ghost_index], dtype=np.int64))

        all_species = np.concatenate(species_parts)
        all_positions = np.vstack(position_parts)
        all_flags = np.concatenate(flag_parts)
        all_types = np.concatenate(type_parts)
        all_tags = np.concatenate(tag_parts)
        all_ids = np.concatenate(id_parts)
        frame = pd.DataFrame({
            "species": all_species,
            "x": all_positions[:, 0],
            "y": all_positions[:, 1],
            "z": all_positions[:, 2],
            "defect_type": all_types,
            "defect_id": all_ids,
            "defect_tags": all_tags,
            "defect_code": all_flags,
        })
        with open(self.output_path, "w") as handle:
            handle.write(f"{len(frame)}\n{self._lattice_header()}\n")
            frame.to_csv(
                handle, sep=" ", index=False, header=False,
                float_format="%.4f")

        self.n_rows = len(frame)
        logger.info(
            "wrote %s: %d rows (%d atoms + %d ghosts)",
            self.output_path, self.n_rows, len(self.positions),
            len(ghost_index))
        return self.n_rows

    @staticmethod
    def _number(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        value = float(value)
        return value if np.isfinite(value) else None

    @staticmethod
    def _format_number(value: Optional[float], spec: str = ".4g") -> str:
        return "-" if value is None else format(value, spec)

    def build_summary(self) -> Dict[str, Any]:
        if self.detection is None:
            self.detect_anomalies()
        assert self.structure is not None
        channels: List[Dict[str, Any]] = []
        for channel in self.detection["chans"]:
            channels.append({
                "name": channel["name"],
                "kind": "site" if channel.get("site") else "atom",
                "active": bool(channel.get("active", False)),
                "flags": int(np.asarray(channel["flag"]).sum()),
                "cut": self._number(channel.get("cut")),
                "k": int(channel.get("k", 0)),
                "sig": self._number(channel.get("sig")),
                "nexp": self._number(channel.get("nexp")),
                "region": bool(channel.get("region", False)),
            })

        result = self.detection
        lattice_result = (
            result["res"]["lattice"] if result["res"] is not None else None)
        field = result["g"]
        site_positions = (
            result["res"]["sites"]["sites"]
            if result["res"] is not None else np.zeros((0, 3)))
        region_data = result.get("regions", {})
        interface_data = result.get("interface", {})
        interface_objects = []
        for region in interface_data.get("objects", []):
            interface_objects.append({
                "n": int(region["n"]),
                "dim": str(region["dim"]),
                "rg": float(region["rg"]),
                "pr": float(region["pr"]),
                "axis": int(region.get("axis", -1)),
                "layers": [int(value) for value in region.get("layers", [])],
                "center": np.asarray(region["center"], float).tolist(),
            })
        region_objects = []
        for region in region_data.get("objects", []):
            region_objects.append({
                "n": int(region["n"]),
                "dim": str(region["dim"]),
                "rg": float(region["rg"]),
                "pr": float(region["pr"]),
                "peak": float(region["peak"]),
                "mean_score": float(region["mean_score"]),
                "max_score": float(region["max_score"]),
                "center": np.asarray(region["center"], float).tolist(),
            })
        coordination_data = result.get("coordination", {})
        chemical_data = result.get("chemical", {})
        chemical_objects = []
        for region in chemical_data.get("objects", []):
            chemical_objects.append({
                "n": int(region["n"]),
                "dim": str(region["dim"]),
                "rg": float(region["rg"]),
                "pr": float(region["pr"]),
                "center": np.asarray(region["center"], float).tolist(),
            })
        coordination_objects = []
        for region in coordination_data.get("objects", []):
            coordination_objects.append({
                "n": int(region["n"]),
                "dim": str(region["dim"]),
                "rg": float(region["rg"]),
                "pr": float(region["pr"]),
                "center": np.asarray(region["center"], float).tolist(),
            })
        orientation_data = result.get("orientation", {})
        orientation_objects = []
        for region in orientation_data.get("objects", []):
            orientation_objects.append({
                "n": int(region["n"]),
                "dim": str(region["dim"]),
                "rg": float(region["rg"]),
                "pr": float(region["pr"]),
                "peak": float(region["peak"]),
                "mean_score": float(region["mean_score"]),
                "max_score": float(region["max_score"]),
                "center": np.asarray(region["center"], float).tolist(),
            })
        domain_objects = []
        for domain in orientation_data.get("domains", []):
            domain_objects.append({
                "n": int(domain["n"]),
                "dim": str(domain["dim"]),
                "rg": float(domain["rg"]),
                "pr": float(domain["pr"]),
                "misorientation_deg": float(
                    domain["misorientation_deg"]),
                "center": np.asarray(domain["center"], float).tolist(),
            })
        n_disorder_flags = int(np.asarray(
            self.channels.get(
                "disorder", {}).get("flag", np.zeros(0, dtype=bool)),
            bool).sum())
        n_orientation_flags = int(np.asarray(
            self.channels.get(
                "orientation", {}).get("flag", np.zeros(0, dtype=bool)),
            bool).sum())
        interface_channel = self.channels.get("interface", {})
        n_interface_flags = int(np.asarray(
            interface_channel.get("flag", np.zeros(0, dtype=bool)),
            bool).sum())
        n_chemical_flags = int(np.asarray(
            chemical_data.get(
                "flag", np.zeros(0, dtype=bool)), bool).sum())
        n_region_flags = (
            int(self.region_flag.sum())
            if self.region_flag is not None else 0)
        n_region_only = (
            int((self.region_flag & ~self.atom_flag).sum())
            if self.region_flag is not None else 0)
        codes = (
            np.asarray(self.defect_code, dtype=np.int64)
            if self.defect_code is not None
            else self.atom_flag.astype(np.int64))
        n_flag = [int((codes == code).sum()) for code in range(5)]
        n_atom_flags_all = int((codes > 0).sum())
        # Whether a defect has a meaning at all.  A defect is defined
        # relative to an ordered reference: a vacancy is an empty lattice
        # site, an interstitial an atom off it.  When the whole snapshot is
        # disordered (a melt or a glass), no global lattice exists and the
        # zero flag counts below mean "no reference", not "no anomaly".
        # This is a statement about applicability, not a detection decision;
        # it changes no channel and no flag.
        reference_quality = "no_global_lattice"
        if lattice_result is not None:
            ncell = int(lattice_result.get("ncell", 0))
            n_modes = int(lattice_result.get("n_modes", 0))
            if n_modes > 0 and ncell < n_modes:
                reference_state = "ambiguous_reference"
                reference_quality = "under_replicated"
                reference_note = (
                    f"{ncell} independent cell repeats for {n_modes} basis "
                    "modes; the basis is under-determined, so 0 flags are "
                    "not a clean-crystal claim")
            else:
                reference_state = "periodic_crystal"
                reference_quality = "well_determined"
                reference_note = "lattice-defect channels applicable"
        elif (n_atom_flags_all > 0
              or bool(coordination_data.get("eligible", False))):
            reference_state = "lattice_free"
            reference_note = (
                "no global lattice; local-order channels only "
                "(anomalies are not lattice defects)")
        else:
            reference_state = "no_ordered_reference"
            reference_note = (
                "no ordered matrix identified (non-crystalline, fully "
                "disordered, or under-replicated); 0 flags means no "
                "reference, not no anomaly")
        space_group: Dict[str, Any] = {}
        if (lattice_result is not None
                and len(self.positions) <= 1000):
            space_group = symmetry.analyze(
                self.structure.cell, self.positions, self.types,
                symprec=1e-4 * float(fields.nn_scale(
                    self.positions, self.structure.box)),
            ) or {}
        parent_data: Dict[str, Any] = {}
        if reference_quality == "under_replicated":
            parent_data = parent_basis.search(
                self.positions, self.types, self.structure.box,
                int(lattice_result.get("ncell", 0)),
                max_atoms=2000,
            )
        type_symbols: Dict[int, str] = {}
        if self.structure is not None and self.types is not None:
            symbols = np.asarray(self.structure.symbols, dtype=str)
            for type_id in np.unique(self.types):
                selected = self.types == type_id
                if selected.any():
                    type_symbols[int(type_id)] = str(symbols[selected][0])
        sublattice_data = result.get("sublattice", {})
        for pair in sublattice_data.get("pairs", []):
            for species in pair.get("species", []):
                species["symbol"] = type_symbols.get(
                    int(species["species"]), str(species["species"]))
        coordination_environments = []
        normal_counts = coordination_data.get("normal", {})
        normal_majorities = coordination_data.get("majorities", {})
        normal_fractions = coordination_data.get("species_fraction", {})
        normal_eligible = coordination_data.get("species_eligible", {})
        for type_id, values in normal_counts.items():
            type_int = int(type_id)
            coordination_environments.append({
                "type": type_int,
                "symbol": type_symbols.get(type_int, str(type_int)),
                "normal": [int(value) for value in values],
                "majority": int(normal_majorities.get(type_int, -1)),
                "fraction": self._number(
                    normal_fractions.get(type_int)),
                "eligible": bool(normal_eligible.get(type_int, False)),
            })
        self.summary = {
            "input": str(self.input_path),
            "output": str(self.output_path),
            "format": self.structure.format,
            "frame": self.structure.frame,
            "tag": self.tag,
            "n_atoms": int(len(self.positions)),
            "n_atoms_input": int(self.n_atoms_input),
            "elements": self._element_counts(),
            "supercell": [int(value) for value in self.supercell_repeats],
            "n_sites": int(len(site_positions)),
            "n_modes": (
                0 if lattice_result is None else int(lattice_result["n_modes"])),
            "ncell": (
                0 if lattice_result is None else int(lattice_result["ncell"])),
            "cell": self.structure.cell.tolist(),
            "origin": self.structure.box.origin.tolist(),
            "orthorhombic": bool(self.structure.box.orthorhombic),
            "lattice_model": bool(lattice_result is not None),
            "lattice_error": result.get("lattice_error"),
            "reference_state": reference_state,
            "reference_quality": reference_quality,
            "reference_note": reference_note,
            "space_group": space_group,
            "parent_basis": parent_data,
            "d_nn": float(result["nn"]),
            "conn_atom": float(result["conn_atom"]),
            "d_site": None if field is None else float(field["cutoff_site"]),
            "conn_site": None if field is None else float(field["conn_site"]),
            "n_atom_flags": int(self.atom_flag.sum()),
            "n_flag_lattice": n_flag[0],
            "n_flag_point": n_flag[1],
            "n_flag_line": n_flag[2],
            "n_flag_plane": n_flag[3],
            "n_flag_volume": n_flag[4],
            "n_fault_boundary": int(getattr(self, "n_fault_boundary", 0)),
            "n_topology_line": int(getattr(self, "n_topology_line", 0)),
            "n_topology_objects": int(
                getattr(self, "n_topology_objects", 0)),
            "n_disorder_flags": n_disorder_flags,
            "n_orientation_flags": n_orientation_flags,
            "n_interface_flags": n_interface_flags,
            "n_interface_objects": int(len(interface_objects)),
            "interface_axis": self._number(interface_data.get("axis")),
            "interface_layers": [
                int(value) for value in interface_data.get("layers", [])],
            "interface_cut": self._number(interface_data.get("cut")),
            "interface_sig": self._number(interface_data.get("sig")),
            "interface_objects": interface_objects,
            "n_coordination_flags": int(np.asarray(
                coordination_data.get(
                    "flag", np.zeros(0, dtype=bool)), bool).sum()),
            "n_coordination_objects": int(len(coordination_objects)),
            "coordination_objects": coordination_objects,
            "n_chemical_flags": n_chemical_flags,
            "n_chemical_objects": int(len(chemical_objects)),
            "chemical_objects": chemical_objects,
            "coordination_majority": (
                None if "majority" not in coordination_data
                else int(coordination_data["majority"])),
            "coordination_fraction": self._number(
                coordination_data.get("fraction")),
            "coordination_shell": self._number(
                coordination_data.get("shell")),
            "coordination_cutoff": self._number(
                coordination_data.get("cutoff")),
            "coordination_eligible": bool(
                coordination_data.get("eligible", False)),
            "coordination_environments": coordination_environments,
            "sublattice": sublattice_data,
            "n_sublattice_components": int(
                sublattice_data.get("n_components", 0)),
            "n_sublattice_pairs": int(
                sublattice_data.get("n_pairs", 0)),
            "sublattice_heterogeneous": bool(
                sublattice_data.get("heterogeneous", False)),
            "n_region_flags": n_region_flags,
            "n_region_only": n_region_only,
            "n_atom_flags_all": n_atom_flags_all,
            "n_ghosts": int(np.asarray(
                (self.channels.get("vacancy", {}) or {}).get(
                    "flag", np.zeros(0, dtype=bool)), bool).sum()),
            "n_objects": int(len(result["objects"])),
            "n_site_objects": int(len(result["site_objects"])),
            "n_region_objects": int(len(region_objects)),
            "regions": region_objects,
            "n_orientation_objects": int(len(orientation_objects)),
            "orientation_regions": orientation_objects,
            "orientation_level": self._number(
                orientation_data.get("level")),
            "orientation_envelope": self._number(
                orientation_data.get("envelope")),
            "orientation_residual_level": self._number(
                orientation_data.get("residual_level")),
            "orientation_agreement_level": self._number(
                orientation_data.get("agreement_level")),
            "n_orientation_reliable": int(np.asarray(
                orientation_data.get("shell_reliable",
                                     np.zeros(0, dtype=bool)),
                dtype=bool).sum()),
            "n_orientation_shell": int(np.asarray(
                orientation_data.get("shell_used",
                                     np.zeros(0, dtype=bool)),
                dtype=bool).sum()),
            "n_domains": int(orientation_data.get("n_domains", 0)),
            "domains": domain_objects,
            "elapsed_s": round(float(self.elapsed), 1),
            "channels": channels,
        }
        self.summary["defect_types"] = taxonomy.classify(self)
        return self.summary

    def report_text(self, summary: Optional[Dict[str, Any]] = None) -> str:
        """Compact user-facing report.

        The JSON summary remains the complete machine-readable record.  This
        report intentionally keeps only the provenance, reference state,
        dimensional counts and defect taxonomy needed to interpret an output
        file; channel tables and per-object diagnostics are not printed.
        """
        if summary is None:
            summary = (
                self.summary
                if self.summary is not None
                else self.build_summary())
        labels = {
            "periodic_crystal": "periodic crystal",
            "lattice_free": "lattice-free (no global lattice)",
            "no_ordered_reference": "none (no ordered matrix identified)",
            "ambiguous_reference": "ambiguous (under-replicated basis)",
        }
        reference_state = summary.get("reference_state", "periodic_crystal")
        sites = (
            f"{summary['n_sites']}" if summary.get("lattice_model") else "-")
        modes = (
            f"{summary['n_modes']}" if summary.get("lattice_model") else "-")
        lines = [
            "SIREN detector",
            f"input            : {summary['input']}",
            f"atoms            : {summary['n_atoms']}   "
            f"ideal sites: {sites}   modes: {modes}",
            "elements         : " + ", ".join(
                f"{item['symbol']} {item['count']}"
                for item in summary["elements"]),
            f"reference        : "
            f"{labels.get(reference_state, reference_state)}",
            f"reference quality: {summary.get('reference_quality', '-')}",
            f"applicability    : {summary.get('reference_note', '-')}",
        ]
        space_group = summary.get("space_group") or {}
        if space_group:
            lines.insert(5, (
                f"space group      : {space_group.get('symbol', '-')} "
                f"({space_group.get('number', '-')})"))
        parent = summary.get("parent_basis") or {}
        if parent:
            lines.append(
                f"parent basis    : {parent.get('status', '-')}")
        if not summary.get("lattice_model"):
            lines.append(
                "note             : no ordered reference; code 0 is "
                "unclassified, not a lattice site")
        lines.append(
            f"result           : lattice {summary['n_flag_lattice']:,}, "
            f"point {summary['n_flag_point']:,}, "
            f"line {summary['n_flag_line']:,}, "
            f"plane {summary['n_flag_plane']:,}, "
            f"volume {summary['n_flag_volume']:,}; "
            f"vacancy ghosts {summary['n_ghosts']:,}")
        if summary.get("n_ghosts"):
            lines.append(
                "ghost note       : Va rows are extra code-1 rows; they are "
                "not counted in the point-atom histogram")
        defect_types = summary.get("defect_types") or {}
        if defect_types:
            lines += ["", "defect types"]
            lines += taxonomy.compact_report_lines(defect_types)
        lines += [
            f"elapsed          : {summary['elapsed_s']} s",
            f"output           : {summary.get('output') or '-'}",
        ]
        return "\n".join(lines)

    def write_summary(
            self,
            report_path: Optional[Union[str, Path]] = None,
            json_path: Optional[Union[str, Path]] = None,
            summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        if summary is None:
            summary = (
                self.summary
                if self.summary is not None
                else self.build_summary())
        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self.report_text(summary) + "\n")
        if json_path is not None:
            path = Path(json_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as handle:
                json.dump(summary, handle, indent=2, ensure_ascii=False)

    def run(self) -> Dict[str, Any]:
        self.load_snapshot()
        self.detect_anomalies()
        summary = self.build_summary()
        self.write_xyz()
        summary["n_rows"] = self.n_rows
        return summary
