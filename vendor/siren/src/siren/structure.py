"""Unified structure input.

Supported inputs:

* VASP POSCAR / CONTCAR / *.vasp
* CIF
* extxyz / xyz
* LAMMPS data (``atom_style`` atomic, charge, molecular, full, bond, angle,
  dihedral, improper, sphere, ellipsoid, body, electron, peri, meso,
  template, wavepacket, spin, edpd, tdpd)
* LAMMPS dump / lammpstrj (orthogonal or triclinic, any frame)

The internal representation is a :class:`Structure`: Cartesian positions, a
3x3 cell whose *rows* are the lattice vectors, an origin, per-atom chemical
numbers and symbols, and optional LAMMPS ids/types.  ASE is used for VASP,
CIF, XYZ and dump parsing; LAMMPS data is parsed here because ASE's reader
rejects some valid files (for example a blank line between ``Velocities`` and
its first record).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from ase.data import atomic_masses, atomic_numbers, chemical_symbols
from ase.io import iread as ase_iread
from ase.io import read as ase_read

from .periodic import PeriodicBox

logger = logging.getLogger(__name__)

_supported_formats = (
    "vasp", "cif", "extxyz", "xyz",
    "lammps-data", "lammps-dump-text",
)

_format_aliases = {
    "poscar": "vasp",
    "contcar": "vasp",
    "vasp": "vasp",
    "cif": "cif",
    "xyz": "extxyz",
    "extxyz": "extxyz",
    "lammps": "lammps-data",
    "lammps-data": "lammps-data",
    "data": "lammps-data",
    "dump": "lammps-dump-text",
    "lammps-dump": "lammps-dump-text",
    "lammps-dump-text": "lammps-dump-text",
    "lammpstrj": "lammps-dump-text",
}

_suffix_formats = {
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".contcar": "vasp",
    ".cif": "cif",
    ".xyz": "extxyz",
    ".extxyz": "extxyz",
    ".data": "lammps-data",
    ".lmp": "lammps-data",
    ".lammps": "lammps-data",
    ".dump": "lammps-dump-text",
    ".lammpstrj": "lammps-dump-text",
    ".trj": "lammps-dump-text",
}

# x, y, z column indices for the LAMMPS atom styles this package knows.
# The id column is always 0; the type column comes from _style_type_column.
_style_xyz_columns: Dict[str, Tuple[int, int, int]] = {
    "atomic": (2, 3, 4),
    "charge": (3, 4, 5),
    "molecular": (3, 4, 5),
    "bond": (3, 4, 5),
    "angle": (3, 4, 5),
    "dihedral": (3, 4, 5),
    "improper": (3, 4, 5),
    "full": (4, 5, 6),
    "sphere": (4, 5, 6),
    "ellipsoid": (3, 4, 5),
    "body": (2, 3, 4),
    "electron": (6, 7, 8),
    "peri": (4, 5, 6),
    "meso": (5, 6, 7),
    "template": (4, 5, 6),
    "wavepacket": (9, 10, 11),
    "spin": (2, 3, 4),
    "edpd": (4, 5, 6),
    "tdpd": (5, 6, 7),
}

_style_type_column = {
    "molecular": 2,
    "bond": 2,
    "angle": 2,
    "dihedral": 2,
    "improper": 2,
    "full": 2,
    "template": 2,
}


@dataclass
class Structure:
    """A periodic atomistic snapshot in a 3x3 cell."""

    positions: np.ndarray
    numbers: np.ndarray
    symbols: np.ndarray
    cell: np.ndarray
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3, float))
    pbc: np.ndarray = field(
        default_factory=lambda: np.ones(3, dtype=bool))
    ids: Optional[np.ndarray] = None
    types: Optional[np.ndarray] = None
    source: Optional[str] = None
    frame: Optional[int] = None
    format: Optional[str] = None
    has_chemical_symbols: bool = False

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        n = len(self.positions)
        self.cell = np.asarray(self.cell, dtype=float)
        if self.cell.shape != (3, 3):
            raise ValueError("cell must have shape (3, 3)")
        self.origin = np.asarray(self.origin, dtype=float)
        if self.origin.shape != (3,):
            raise ValueError("origin must have shape (3,)")
        self.pbc = np.asarray(self.pbc, dtype=bool)
        if self.pbc.shape != (3,):
            raise ValueError("pbc must have shape (3,)")
        self.symbols = np.asarray(self.symbols, dtype=str)
        if len(self.symbols) != n:
            raise ValueError("symbols length does not match positions")
        self.numbers = np.asarray(self.numbers, dtype=np.int64)
        if len(self.numbers) != n:
            raise ValueError("numbers length does not match positions")
        if self.ids is None:
            self.ids = np.arange(1, n + 1, dtype=np.int64)
        else:
            self.ids = np.asarray(self.ids, dtype=np.int64)
            if len(self.ids) != n:
                raise ValueError("ids length does not match positions")
        if self.types is None:
            self.types = self.numbers.copy()
        else:
            self.types = np.asarray(self.types, dtype=np.int64)
            if len(self.types) != n:
                raise ValueError("types length does not match positions")
        self._box = PeriodicBox(self.cell, self.origin, self.pbc)

    @property
    def n_atoms(self) -> int:
        return len(self.positions)

    @property
    def box(self) -> PeriodicBox:
        return self._box

    @property
    def cell_lengths(self) -> np.ndarray:
        return np.linalg.norm(self.cell, axis=1)

    def expanded(self, repeats: Tuple[int, int, int]) -> "Structure":
        """Repeat this snapshot into a larger periodic supercell.

        The cell rows are multiplied by the repeats, and every atom is
        copied at the corresponding lattice translation.  Species, types,
        origin and periodic flags are preserved; atom ids are renumbered
        because the copies are new atoms.
        """
        repeats = tuple(int(value) for value in repeats)
        if len(repeats) != 3 or any(value < 1 for value in repeats):
            raise ValueError(
                f"repeats must be three positive integers, got {repeats}")
        if repeats == (1, 1, 1):
            return Structure(
                positions=self.positions.copy(),
                numbers=self.numbers.copy(),
                symbols=self.symbols.copy(),
                cell=self.cell.copy(),
                origin=self.origin.copy(),
                pbc=self.pbc.copy(),
                types=self.types.copy() if self.types is not None else None,
                source=self.source,
                frame=self.frame,
                format=self.format,
                has_chemical_symbols=self.has_chemical_symbols,
            )
        offsets = np.array([
            np.asarray(index, dtype=float) @ self.cell
            for index in np.ndindex(*repeats)])
        positions = np.concatenate([
            self.positions + offset for offset in offsets])
        numbers = np.tile(self.numbers, len(offsets))
        symbols = np.tile(self.symbols, len(offsets))
        types = (
            np.tile(self.types, len(offsets))
            if self.types is not None else None)
        cell = np.diag(np.asarray(repeats, dtype=float)) @ self.cell
        box = PeriodicBox(cell, self.origin, self.pbc)
        return Structure(
            positions=box.wrap(positions),
            numbers=numbers,
            symbols=symbols,
            cell=cell,
            origin=self.origin.copy(),
            pbc=self.pbc.copy(),
            types=types,
            source=self.source,
            frame=self.frame,
            format=self.format,
            has_chemical_symbols=self.has_chemical_symbols,
        )


def supercell_repeats(
        cell_lengths: np.ndarray,
        n_atoms: int,
        min_atoms: int = 6000,
        min_repeats: int = 1,
        max_atoms: int = 200000,
) -> Tuple[int, int, int]:
    """Smallest balanced integer supercell reaching ``min_atoms``.

    The axis with the shortest current edge grows first, so the expanded
    cell stays as compact as the lattice allows instead of making one long
    needle.  ``min_repeats`` guarantees at least that many repeats along
    every axis, which is what the reciprocal peak finder needs to resolve a
    cell at all.  Growth stops at ``max_atoms``.
    """
    lengths = np.asarray(cell_lengths, dtype=float)
    if lengths.shape != (3,) or np.any(lengths <= 0):
        raise ValueError(
            f"cell_lengths must be three positive lengths, got {lengths}")
    n_atoms = int(n_atoms)
    if n_atoms < 1:
        raise ValueError(f"n_atoms must be positive, got {n_atoms}")
    repeats = np.full(3, max(1, int(min_repeats)), dtype=np.int64)
    target = max(int(min_atoms), 1)
    cap = max(int(max_atoms), n_atoms)
    initial = n_atoms * int(np.prod(repeats))
    if initial > cap:
        raise ValueError(
            f"minimum repeats {tuple(int(v) for v in repeats)} would create "
            f"{initial} atoms, above the {cap}-atom cap")
    while n_atoms * int(np.prod(repeats)) < target:
        edges = lengths * repeats
        trial = repeats.copy()
        trial[int(np.argmin(edges))] += 1
        if n_atoms * int(np.prod(trial)) > cap:
            break
        repeats = trial
    return tuple(int(value) for value in repeats)  # type: ignore[return-value]


def read_structure(
        path: Union[str, Path],
        format: Optional[str] = None,
        frame: int = -1,
        elements: Optional[Sequence[str]] = None,
        atom_style: Optional[str] = None,
        unwrap_images: bool = False,
) -> Structure:
    """Read one snapshot from any supported format.

    Parameters
    ----------
    path
        Input file.
    format
        Format override.  If omitted it is inferred from the file name and
        the first line.  Accepted aliases are listed in
        ``_format_aliases``.
    frame
        Frame index for multi-frame files (LAMMPS dump, XYZ).  Negative
        indices count from the end; ``-1`` is the last frame.
    elements
        Element symbols in the order of the sorted LAMMPS atom types, for
        example ``["Ga", "O"]``.  Ignored for formats that already carry
        chemical symbols.
    atom_style
        LAMMPS data atom style override.  Normally read from the
        ``Atoms # style`` comment.
    unwrap_images
        Apply LAMMPS image flags when reading data.  The default is False:
        coordinates are used exactly as stored, which is what the detector
        and the delivered XYZ expect.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"structure file not found: {path}")
    fmt = _normalise_format(format) if format is not None else _guess_format(path)
    if fmt == "lammps-data":
        return _read_lammps_data(
            path, elements=elements, atom_style=atom_style,
            unwrap_images=unwrap_images)
    if fmt == "lammps-dump-text":
        return _read_lammps_dump(path, frame=frame, elements=elements)
    if fmt == "extxyz":
        return _read_xyz(path, frame=frame)
    return _read_ase(path, fmt=fmt, frame=frame)


def read_trajectory(
        path: Union[str, Path],
        format: Optional[str] = None,
        elements: Optional[Sequence[str]] = None,
        atom_style: Optional[str] = None,
        unwrap_images: bool = False,
) -> List[Structure]:
    """Read every frame of a supported trajectory into a list.

    Multi-frame XYZ/extxyz and LAMMPS dump files are streamed/read once.
    Single-snapshot formats return a one-element list.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"structure file not found: {path}")
    fmt = _normalise_format(format) if format is not None else _guess_format(path)
    if fmt == "extxyz":
        return _read_xyz_frames(path)
    if fmt == "lammps-dump-text":
        return _read_lammps_dump_frames(path, elements=elements)
    return [read_structure(
        path, format=fmt, frame=-1, elements=elements,
        atom_style=atom_style, unwrap_images=unwrap_images)]


def iter_trajectory(
        path: Union[str, Path],
        format: Optional[str] = None,
        elements: Optional[Sequence[str]] = None,
        atom_style: Optional[str] = None,
        unwrap_images: bool = False,
):
    """Yield trajectory frames one at a time.

    LAMMPS dump frames are streamed through ASE and multi-frame XYZ is read
    line by line, so the complete trajectory is never materialised.
    Single-snapshot formats yield a single frame.  ``read_trajectory``
    remains the eager list-returning convenience wrapper.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"structure file not found: {path}")
    fmt = _normalise_format(format) if format is not None else _guess_format(path)
    if fmt == "lammps-dump-text":
        yield from _iter_lammps_dump_frames(path, elements=elements)
        return
    if fmt == "extxyz":
        yield from _iter_xyz_frames(path)
        return
    yield read_structure(
        path, format=fmt, frame=-1, elements=elements,
        atom_style=atom_style, unwrap_images=unwrap_images)


def _normalise_format(format: str) -> str:
    key = str(format).strip().lower()
    if key not in _format_aliases:
        raise ValueError(
            f"unsupported format {format!r}; supported formats are "
            f"{', '.join(_supported_formats)}")
    return _format_aliases[key]


def _guess_format(path: Path) -> str:
    name = path.name.lower()
    if name in ("poscar", "contcar") or name.endswith(
            (".poscar", ".contcar", ".vasp")):
        return "vasp"
    suffix = path.suffix.lower()
    if suffix in _suffix_formats:
        return _suffix_formats[suffix]
    try:
        with open(path, "r", errors="replace") as handle:
            first = handle.readline().strip()
            second = handle.readline().strip()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if first.startswith("LAMMPS data file"):
        return "lammps-data"
    if first.startswith("ITEM: TIMESTEP"):
        return "lammps-dump-text"
    if second.startswith("Lattice=") or "Properties=" in second:
        return "extxyz"
    if first.isdigit() and second:
        # Standard XYZ: atom count followed by a free-form comment.
        return "extxyz"
    if first.startswith("data_") or "loop_" in first:
        return "cif"
    # VASP POSCAR: first line is a comment, second line has three numbers.
    fields = second.split()
    if len(fields) >= 3:
        try:
            [float(value) for value in fields[:3]]
        except ValueError:
            pass
        else:
            return "vasp"
    raise ValueError(
        f"cannot infer the format of {path}; pass format= explicitly "
        f"({', '.join(_supported_formats)})")


# --------------------------------------------------------------------------
# LAMMPS data
# --------------------------------------------------------------------------
def _read_lammps_data(
        path: Path,
        elements: Optional[Sequence[str]] = None,
        atom_style: Optional[str] = None,
        unwrap_images: bool = False,
) -> Structure:
    count = None
    bounds: Dict[str, Tuple[float, float]] = {}
    tilt = np.zeros(3, dtype=float)
    style = atom_style
    masses: Dict[int, float] = {}
    atoms_line = None

    with open(path, "r", errors="replace") as handle:
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("Atoms section not found in LAMMPS data")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) == 2 and fields[1].lower() == "atoms":
                count = int(fields[0])
                continue
            if len(fields) >= 4 and fields[-2:] in (
                    ["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]):
                bounds[fields[-2][0]] = (float(fields[0]), float(fields[1]))
                continue
            if len(fields) >= 6 and fields[-3:] == ["xy", "xz", "yz"]:
                tilt[:] = [float(fields[0]), float(fields[1]),
                           float(fields[2])]
                continue
            if fields[0].lower() == "masses":
                while True:
                    position = handle.tell()
                    mass_line = handle.readline()
                    if not mass_line:
                        break
                    stripped_mass = mass_line.strip()
                    if not stripped_mass:
                        # Many writers put a blank line right after the
                        # section title; it is not the end of the section.
                        if masses:
                            break
                        continue
                    parts = stripped_mass.split()
                    if len(parts) >= 2 and parts[0].isdigit():
                        masses[int(parts[0])] = float(parts[1])
                        continue
                    # A new section header: let the outer loop read it.
                    handle.seek(position)
                    break
                continue
            if fields[0].lower() == "atoms":
                atoms_line = stripped
                if len(fields) > 1:
                    comment = " ".join(fields[1:]).lstrip("# ").strip()
                    if comment:
                        style = comment.split()[0].lower()
                break

    if count is None or len(bounds) != 3:
        raise ValueError("LAMMPS data header is missing atoms or box bounds")
    if count <= 0:
        raise ValueError("LAMMPS data contains no atoms")

    atom_lines: List[str] = []
    with open(path, "r", errors="replace") as handle:
        # Skip to the Atoms section again; this keeps the header pass simple.
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("Atoms section not found")
            if line.strip().startswith("Atoms"):
                break
        while len(atom_lines) < count:
            line = handle.readline()
            if not line:
                raise ValueError(
                    f"LAMMPS data ended after {len(atom_lines)} of {count} atoms")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            stripped = stripped.split("#", 1)[0].strip()
            if not stripped:
                continue
            atom_lines.append(stripped)
    array = np.fromstring(" ".join(atom_lines), sep=" ").reshape(count, -1)
    if array.shape[1] < 5:
        raise ValueError(
            f"expected at least 5 columns in the Atoms section, got "
            f"{array.shape[1]}")

    xyz_columns, type_column, image_columns = _atom_columns(
        array, style, atoms_line)
    ids = array[:, 0].astype(np.int64)
    types = array[:, type_column].astype(np.int64)
    positions = np.ascontiguousarray(array[:, xyz_columns], dtype=float)

    lower = np.array([
        bounds["x"][0], bounds["y"][0], bounds["z"][0]], dtype=float)
    lengths = np.array([
        bounds["x"][1] - lower[0],
        bounds["y"][1] - lower[1],
        bounds["z"][1] - lower[2]], dtype=float)
    # A tilt of 1e-14 is numerical noise from write_data, not a triclinic
    # cell.  Treat anything below 1e-10 as zero, matching the old reader.
    if np.max(np.abs(tilt)) < 1e-10:
        tilt[:] = 0.0
    cell = np.array([
        [lengths[0], 0.0, 0.0],
        [tilt[0], lengths[1], 0.0],
        [tilt[1], tilt[2], lengths[2]],
    ], dtype=float)
    if unwrap_images and image_columns is not None:
        positions = positions + array[:, image_columns] @ cell

    symbols, numbers, has_symbols = _symbols_for_types(
        types, masses, elements)
    return Structure(
        positions=positions,
        numbers=numbers,
        symbols=symbols,
        cell=cell,
        origin=lower,
        pbc=np.ones(3, dtype=bool),
        ids=ids,
        types=types,
        source=str(path),
        frame=None,
        format="lammps-data",
        has_chemical_symbols=has_symbols,
    )


def _atom_columns(
        array: np.ndarray,
        style: Optional[str],
        atoms_line: Optional[str],
) -> Tuple[Tuple[int, int, int], int, Optional[Tuple[int, int, int]]]:
    """Return (xyz columns, type column, optional image-flag columns)."""
    n_columns = array.shape[1]
    key = (style or "").lower()
    if key in _style_xyz_columns:
        xyz = _style_xyz_columns[key]
        type_column = _style_type_column.get(key, 1)
        if max(xyz) >= n_columns:
            raise ValueError(
                f"atom_style {key} needs at least {max(xyz) + 1} columns, "
                f"got {n_columns}")
        image_columns = None
        if n_columns >= max(xyz) + 4:
            candidate = np.arange(max(xyz) + 1, max(xyz) + 4)
            if _integer_like(array[:, candidate]):
                image_columns = (candidate[0], candidate[1], candidate[2])
        return xyz, type_column, image_columns

    # Unknown style: the safest general rule is that x, y, z are the last
    # three columns before an optional integer image-flag triplet.
    if n_columns >= 8 and _integer_like(array[:, -3:]):
        xyz = (n_columns - 6, n_columns - 5, n_columns - 4)
        image = (n_columns - 3, n_columns - 2, n_columns - 1)
    else:
        xyz = (n_columns - 3, n_columns - 2, n_columns - 1)
        image = None
    type_column = 1
    if atoms_line is not None:
        logger.debug("atom style %r not recognised; using columns %s",
                     style, xyz)
    return xyz, type_column, image


def _integer_like(values: np.ndarray) -> bool:
    sample = np.asarray(values[:min(len(values), 2000)], dtype=float)
    if sample.size == 0:
        return False
    return bool(np.all(np.isfinite(sample))
                and np.all(sample == np.rint(sample)))


def _symbols_for_types(
        types: np.ndarray,
        masses: Dict[int, float],
        elements: Optional[Sequence[str]],
) -> Tuple[np.ndarray, np.ndarray, bool]:
    unique_types = np.unique(types)
    symbols_by_type: Dict[int, str] = {}
    if elements is not None and len(elements) != len(unique_types):
        # An explicit list is an override for files without chemical
        # symbols, not a requirement.  A stale list (for example, an example
        # script whose element list no longer matches the input) must not
        # abort the run: fall back to the masses the file carries.
        logger.warning(
            "ignoring %d element symbols %s: the structure has %d atom "
            "types %s; reading species from the file instead",
            len(elements), list(elements), len(unique_types),
            unique_types.tolist())
        elements = None
    if elements is not None:
        for atom_type, symbol in zip(unique_types, elements):
            symbols_by_type[int(atom_type)] = str(symbol).strip().capitalize()
    elif masses:
        for atom_type in unique_types:
            atom_type = int(atom_type)
            mass = masses.get(atom_type)
            symbols_by_type[atom_type] = (
                _symbol_from_mass(mass) if mass is not None
                else f"T{atom_type}")
    else:
        for atom_type in unique_types:
            symbols_by_type[int(atom_type)] = f"T{int(atom_type)}"

    symbols = np.array(
        [symbols_by_type[int(atom_type)] for atom_type in types], dtype=str)
    numbers = np.array(
        [atomic_numbers.get(symbol, 0) for symbol in symbols], dtype=np.int64)
    has_symbols = bool(np.all(numbers > 0))
    return symbols, numbers, has_symbols


def _symbol_from_mass(mass: float) -> str:
    index = int(np.argmin(np.abs(atomic_masses - mass)))
    reference = float(atomic_masses[index])
    if reference <= 0.0:
        return "X"
    if abs(reference - mass) / reference > 0.2:
        return "X"
    return chemical_symbols[index]


# --------------------------------------------------------------------------
# LAMMPS dump
# --------------------------------------------------------------------------
def _read_lammps_dump(
        path: Path,
        frame: int,
        elements: Optional[Sequence[str]] = None,
) -> Structure:
    atoms = ase_read(path, format="lammps-dump-text", index=frame)
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    types = np.asarray(atoms.arrays["type"], dtype=np.int64) \
        if "type" in atoms.arrays else numbers.copy()
    if elements is not None:
        symbols, numbers, _ = _symbols_for_types(types, {}, elements)
    ids = np.asarray(atoms.arrays["id"], dtype=np.int64) \
        if "id" in atoms.arrays else np.arange(1, len(positions) + 1)
    origin = _dump_origin(path)
    return Structure(
        positions=positions,
        numbers=numbers,
        symbols=symbols,
        cell=cell,
        origin=origin,
        pbc=np.ones(3, dtype=bool),
        ids=ids,
        types=types,
        source=str(path),
        frame=frame,
        format="lammps-dump-text",
        has_chemical_symbols=bool(np.all(numbers > 0)),
    )


def _iter_lammps_dump_frames(
        path: Path,
        elements: Optional[Sequence[str]] = None,
):
    """Yield each LAMMPS-dump frame without materialising the trajectory."""
    origin = _dump_origin(path)
    found = False
    for index, atoms in enumerate(
            ase_iread(path, format="lammps-dump-text")):
        found = True
        positions = np.asarray(atoms.positions, dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float)
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
        types = np.asarray(atoms.arrays["type"], dtype=np.int64) \
            if "type" in atoms.arrays else numbers.copy()
        if elements is not None:
            symbols, numbers, _ = _symbols_for_types(types, {}, elements)
        ids = np.asarray(atoms.arrays["id"], dtype=np.int64) \
            if "id" in atoms.arrays else np.arange(1, len(positions) + 1)
        yield Structure(
            positions=positions,
            numbers=numbers,
            symbols=symbols,
            cell=cell,
            origin=origin,
            pbc=np.ones(3, dtype=bool),
            ids=ids,
            types=types,
            source=str(path),
            frame=index,
            format="lammps-dump-text",
            has_chemical_symbols=bool(np.all(numbers > 0)),
        )
    if not found:
        raise ValueError(f"no frame found in {path}")


def _read_lammps_dump_frames(
        path: Path,
        elements: Optional[Sequence[str]] = None,
) -> List[Structure]:
    """Read every frame of a LAMMPS dump."""
    return list(_iter_lammps_dump_frames(path, elements=elements))


def _dump_origin(path: Path) -> np.ndarray:
    """Read the first frame's box origin from a LAMMPS dump header.

    ASE does not expose the lower box bound, and the origin is only a gauge
    for periodic distances; it matters for writing ghost positions in the
    same frame as the atoms.  The first frame's origin is used for every
    frame; a cascade dump has a fixed box.
    """
    try:
        with open(path, "r", errors="replace") as handle:
            for _ in range(10_000):
                line = handle.readline()
                if not line:
                    break
                if line.startswith("ITEM: BOX BOUNDS"):
                    bounds = []
                    for _axis in range(3):
                        bounds.append([
                            float(value) for value in
                            handle.readline().split()])
                    return _dump_lower_bound(bounds)
    except (OSError, ValueError):
        pass
    return np.zeros(3, dtype=float)


def _dump_lower_bound(bounds: List[List[float]]) -> np.ndarray:
    if len(bounds) != 3:
        return np.zeros(3, dtype=float)
    if len(bounds[0]) >= 3:
        xlo_bound, _, xy = bounds[0][:3]
        ylo_bound, _, xz = bounds[1][:3]
        zlo, _, yz = bounds[2][:3]
        xlo = xlo_bound - min(0.0, xy, xz, xy + xz)
        ylo = ylo_bound - min(0.0, yz)
        return np.array([xlo, ylo, zlo], dtype=float)
    return np.array([bounds[0][0], bounds[1][0], bounds[2][0]], dtype=float)


# --------------------------------------------------------------------------
# XYZ / extended XYZ
# --------------------------------------------------------------------------
_XYZ_PADDING = 5.0
_CHEMICAL_SYMBOL_SET = set(chemical_symbols)
_CHEMICAL_NUMBER = {
    symbol: number for number, symbol in enumerate(chemical_symbols)}


def _is_xyz_symbol(token: str) -> bool:
    """Whether a bare XYZ token can serve as a species label."""
    return bool(token) and (
        token in _CHEMICAL_SYMBOL_SET or token[0].isalpha())


def _xyz_float_list(value: str, expected: int, label: str) -> List[float]:
    values = value.split()
    if len(values) != expected:
        raise ValueError(
            f"XYZ {label} needs {expected} values, got {len(values)}")
    try:
        return [float(item) for item in values]
    except ValueError as error:
        raise ValueError(f"invalid XYZ {label}: {value!r}") from error


def _xyz_comment_fields(
        comment: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
           Optional[Dict[str, Tuple[int, int]]]]:
    """Parse Lattice/Origin/Properties keys from an XYZ comment line."""
    cell = None
    origin = None
    lattice = re.search(
        r'Lattice\s*=\s*["\']([^"\']+)["\']', comment)
    if lattice is not None:
        values = _xyz_float_list(lattice.group(1), 9, "Lattice")
        cell = np.asarray(values, dtype=float).reshape(3, 3)
    origin_match = re.search(
        r'Origin\s*=\s*["\']([^"\']+)["\']', comment)
    if origin_match is not None:
        origin = np.asarray(
            _xyz_float_list(origin_match.group(1), 3, "Origin"),
            dtype=float)
    fields = None
    properties = re.search(r'Properties\s*=\s*([^\s]+)', comment)
    if properties is not None:
        parts = properties.group(1).split(":")
        if len(parts) % 3:
            raise ValueError(
                f"XYZ Properties must be name:type:count triples, got "
                f"{properties.group(1)!r}")
        fields = {}
        cursor = 0
        for index in range(0, len(parts), 3):
            name = parts[index]
            try:
                count = int(parts[index + 2])
            except ValueError as error:
                raise ValueError(
                    f"invalid XYZ property count in {parts!r}") from error
            fields[name] = (cursor, count)
            cursor += count
        if ("species" not in fields or "pos" not in fields
                or fields["species"][1] != 1 or fields["pos"][1] != 3):
            raise ValueError(
                "XYZ Properties must contain species:S:1 and pos:R:3")
    return cell, origin, fields


def _xyz_atom_record(
        line: str,
        fields: Optional[Dict[str, Tuple[int, int]]],
) -> Tuple[str, np.ndarray]:
    tokens = line.split()
    if fields is not None:
        species_start = fields["species"][0]
        pos_start = fields["pos"][0]
        needed = max(species_start + 1, pos_start + 3)
        if len(tokens) < needed:
            raise ValueError(f"short XYZ atom line: {line!r}")
        position = np.asarray(
            _xyz_float_list(
                " ".join(tokens[pos_start:pos_start + 3]), 3, "position"),
            dtype=float)
        return tokens[species_start], position
    if len(tokens) >= 4 and _is_xyz_symbol(tokens[0]):
        position = np.asarray(
            _xyz_float_list(" ".join(tokens[1:4]), 3, "position"),
            dtype=float)
        return tokens[0], position
    if len(tokens) >= 4 and _is_xyz_symbol(tokens[-1]):
        position = np.asarray(
            _xyz_float_list(" ".join(tokens[0:3]), 3, "position"),
            dtype=float)
        return tokens[-1], position
    raise ValueError(
        f"cannot parse XYZ atom line {line!r}; expected "
        "'symbol x y z' or 'x y z symbol'")


def _iter_xyz_frames(path: Path):
    """Yield standard or extended XYZ frames while reading line by line.

    Standard XYZ has no periodic cell.  Such a frame is assigned a
    non-interacting bounding box (positions plus a 5 A vacuum margin) so the
    lattice-free channels can still run; a periodic crystal should be
    supplied as extended XYZ with a ``Lattice="..."`` comment.
    """
    warned_no_cell = False
    index = 0
    try:
        handle = open(path, "r", errors="replace")
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    with handle:
        while True:
            line = handle.readline()
            while line and not line.strip():
                line = handle.readline()
            if not line:
                break
            try:
                count = int(line.split()[0])
            except (ValueError, IndexError) as error:
                raise ValueError(
                    f"invalid XYZ atom count in {path}: {line!r}") from error
            comment = handle.readline()
            if not comment:
                raise ValueError(f"XYZ frame in {path} has no comment line")
            atom_lines = []
            while len(atom_lines) < count:
                line = handle.readline()
                if not line:
                    raise ValueError(
                        f"XYZ frame in {path} declares {count} atoms but "
                        f"ends after {len(atom_lines)}")
                if line.strip():
                    atom_lines.append(line.rstrip("\r\n"))
            cell, origin, fields = _xyz_comment_fields(comment.rstrip("\r\n"))
            symbols = []
            positions = []
            for line in atom_lines:
                symbol, position = _xyz_atom_record(line, fields)
                symbols.append(symbol)
                positions.append(position)
            positions_array = np.asarray(positions, dtype=float)
            if cell is None:
                low = positions_array.min(axis=0)
                high = positions_array.max(axis=0)
                extent = np.maximum(high - low, 1e-6)
                cell = np.diag(extent + 2.0 * _XYZ_PADDING)
                origin = low - _XYZ_PADDING
                if not warned_no_cell:
                    logger.warning(
                        "%s has no Lattice= in its XYZ comment; using a "
                        "non-interacting bounding box.  For a periodic "
                        "crystal, provide an extended XYZ with Lattice=\"...\".",
                        path)
                    warned_no_cell = True
            if origin is None:
                origin = np.zeros(3, dtype=float)
            numbers = np.array([
                _CHEMICAL_NUMBER.get(symbol, 0)
                for symbol in symbols
            ], dtype=np.int64)
            symbols_array = np.asarray(symbols, dtype=str)
            if np.all(numbers > 0):
                types = numbers.copy()
            else:
                _, inverse = np.unique(symbols_array, return_inverse=True)
                types = (inverse.astype(np.int64) + 1)
            yield Structure(
                positions=positions_array,
                numbers=numbers,
                symbols=symbols_array,
                cell=cell,
                origin=origin,
                pbc=np.ones(3, dtype=bool),
                ids=np.arange(1, len(positions_array) + 1),
                types=types,
                source=str(path),
                frame=index,
                format="extxyz",
                has_chemical_symbols=bool(np.all(numbers > 0)),
            )
            index += 1
    if index == 0:
        raise ValueError(f"no XYZ frame found in {path}")


def _read_xyz_frames(path: Path) -> List[Structure]:
    """Read all XYZ/extxyz frames into a list."""
    return list(_iter_xyz_frames(path))


def _read_xyz(path: Path, frame: int = -1) -> Structure:
    structures = _read_xyz_frames(path)
    index = int(frame)
    if index < 0:
        index = len(structures) + index
    if index < 0 or index >= len(structures):
        raise ValueError(
            f"XYZ frame {frame} out of range for {len(structures)} frames")
    return structures[index]


# --------------------------------------------------------------------------
# ASE-backed formats
# --------------------------------------------------------------------------
def _read_ase(path: Path, fmt: str, frame: int) -> Structure:
    ase_format = {"vasp": "vasp", "cif": "cif"}[fmt]
    atoms = ase_read(path, format=ase_format, index=frame)
    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(np.linalg.det(cell)) < 1e-12:
        raise ValueError(
            f"{path} has no 3D periodic cell; the detector needs a crystal")
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not pbc.all():
        raise ValueError(
            f"{path} is not periodic in all three directions "
            f"(pbc={pbc.tolist()}); the detector needs a 3D crystal")
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    return Structure(
        positions=positions,
        numbers=numbers,
        symbols=symbols,
        cell=cell,
        origin=_xyz_origin(path),
        pbc=pbc,
        ids=np.arange(1, len(positions) + 1),
        types=numbers.copy(),
        source=str(path),
        frame=frame,
        format=fmt,
        has_chemical_symbols=bool(np.all(numbers > 0)),
    )


def _xyz_origin(path: Path) -> np.ndarray:
    """Parse ``Origin="..."`` from an extxyz comment line, if present."""
    if path.suffix.lower() not in (".xyz", ".extxyz"):
        return np.zeros(3, dtype=float)
    try:
        with open(path, "r", errors="replace") as handle:
            handle.readline()
            comment = handle.readline()
    except OSError:
        return np.zeros(3, dtype=float)
    match = re.search(r'Origin="([^"]+)"', comment)
    if not match:
        return np.zeros(3, dtype=float)
    values = match.group(1).split()
    if len(values) != 3:
        return np.zeros(3, dtype=float)
    return np.array([float(value) for value in values], dtype=float)
