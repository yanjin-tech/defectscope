"""Candidate 3D structure loading and composition filtering."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

from pymatgen.core import Composition, Structure


@dataclass
class Candidate:
    id: str
    path: Path
    structure: Any
    composition: str

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "path": str(self.path),
            "composition": self.composition,
        }


def load_structure(path: str | Path) -> Any:
    path = Path(path)
    try:
        return Structure.from_file(str(path))
    except Exception:
        # VASP/xyz/other formats can be read by ASE.
        from ase.io import read

        atoms = read(str(path))
        return Structure(
            atoms.cell.array,
            atoms.get_chemical_symbols(),
            atoms.get_scaled_positions(),
            to_unit_cell=True,
            coords_are_cartesian=False,
        )


def _wanted_elements(elements: Sequence[str]) -> set[str]:
    return {str(x).strip().capitalize() for x in elements if str(x).strip()}


def _composition_matches(structure: Any, elements: Sequence[str],
                         composition: Optional[str]) -> bool:
    present = {str(el.symbol) for el in structure.composition.elements}
    wanted = _wanted_elements(elements)
    if wanted and present != wanted:
        return False
    if composition:
        try:
            target = Composition(composition)
            if structure.composition.reduced_formula != target.reduced_formula:
                return False
        except Exception:
            return False
    return True


def candidate_paths(explicit: Sequence[str], library: Optional[str]) -> List[Path]:
    paths: List[Path] = []
    for value in explicit:
        p = Path(value).expanduser()
        if p.exists() and p.is_file():
            paths.append(p.resolve())
    if library:
        root = Path(library).expanduser()
        if root.is_dir():
            suffixes = {".cif", ".vasp", ".poscar", ".xyz", ".extxyz", ".data"}
            for p in sorted(root.rglob("*")):
                if p.is_file() and (p.suffix.lower() in suffixes
                                    or p.name.upper() in {"POSCAR", "CONTCAR"}):
                    paths.append(p.resolve())
        else:
            raise FileNotFoundError(f"candidate library does not exist: {root}")
    # De-duplicate while preserving order.
    seen = set()
    unique: List[Path] = []
    for p in paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def load_candidates(paths: Iterable[Path], elements: Sequence[str] = (),
                    composition: Optional[str] = None) -> List[Candidate]:
    out: List[Candidate] = []
    used_ids: dict[str, int] = {}
    for path in paths:
        try:
            structure = load_structure(path)
        except Exception as exc:
            raise ValueError(f"cannot load candidate structure {path}: {exc}") from exc
        if not _composition_matches(structure, elements, composition):
            continue
        base = path.stem
        count = used_ids.get(base, 0)
        used_ids[base] = count + 1
        ident = base if count == 0 else f"{base}_{count + 1}"
        out.append(Candidate(
            id=ident,
            path=Path(path),
            structure=structure,
            composition=structure.composition.reduced_formula,
        ))
    return out
