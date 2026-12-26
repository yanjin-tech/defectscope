"""Automatic 3D crystal candidate generation (no user-supplied CIF)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from pymatgen.core import Composition

from .candidates import Candidate

# A practical first-pass set of common inorganic space groups.  The caller can
# override this by supplying one space group explicitly.
DEFAULT_SPACE_GROUPS = (
    1, 2, 12, 14, 15, 62, 63, 64, 186, 194, 221, 225, 227, 229,
)


def _composition_counts(composition: str) -> tuple[list[str], list[int]]:
    comp = Composition(composition).reduced_composition
    species: List[str] = []
    counts: List[int] = []
    for element, amount in comp.element_composition.items():
        count = int(round(float(amount)))
        if count <= 0:
            continue
        species.append(str(element.symbol))
        counts.append(count)
    if not species:
        raise ValueError(f"cannot derive element counts from composition {composition!r}")
    if sum(counts) > 192:
        raise ValueError(
            f"automatic candidate generation is limited to a small unit cell; "
            f"composition {composition!r} has {sum(counts)} atoms")
    return species, counts


def _image_lattice_matrix(image_lattice: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    if not image_lattice or image_lattice.get("unit") not in ("angstrom", "pixel"):
        return None
    vectors = image_lattice.get("vectors")
    if vectors is None:
        return None
    arr = np.asarray(vectors, dtype=float)
    if arr.shape != (2, 2):
        return None
    a2 = arr[:, 0]
    b2 = arr[:, 1]
    c_len = max(float(np.linalg.norm(a2)), float(np.linalg.norm(b2)), 1e-6)
    matrix = np.array([
        [a2[0], a2[1], 0.0],
        [b2[0], b2[1], 0.0],
        [0.0, 0.0, c_len],
    ], dtype=float)
    if abs(float(np.linalg.det(matrix))) < 1e-8:
        return None
    return matrix


def generate_auto_candidates(
        composition: str,
        output_dir: str | Path,
        *,
        space_group: Optional[int] = None,
        image_lattice: Optional[Dict[str, Any]] = None,
        max_candidates: int = 24,
        per_group: int = 2,
        seed: int = 2026,
) -> List[Candidate]:
    """Generate 3D candidate structures from a composition using PyXtal.

    This is an automatic reconstruction baseline: the user no longer supplies
    a CIF.  It does not claim that the generated candidates are the unique
    solution; image-based projection ranking is still required.
    """
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice

    species, counts = _composition_counts(composition)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = [int(space_group)] if space_group is not None else list(DEFAULT_SPACE_GROUPS)
    matrix = _image_lattice_matrix(image_lattice)
    candidates: List[Candidate] = []
    index = 0
    def add_structure(group: int, structure: Any) -> None:
        nonlocal index
        index += 1
        ident = f"auto_{group}_{index:03d}"
        path = out / f"{ident}.cif"
        try:
            structure.to(filename=str(path), fmt="cif")
        except Exception:
            return
        candidates.append(Candidate(
            id=ident,
            path=path,
            structure=structure,
            composition=structure.composition.reduced_formula,
        ))

    def try_group(group: int, attempt: int, lattice: Any) -> None:
        if len(candidates) >= max_candidates:
            return
        try:
            xtal = pyxtal()
            xtal.from_random(
                3, group, species, counts,
                lattice=lattice,
                seed=int(seed + 1000 * group + attempt),
                max_count=20,
            )
            add_structure(group, xtal.to_pymatgen())
        except Exception:
            if lattice is None or group == 1:
                return
            try:
                xtal = pyxtal()
                xtal.from_random(
                    3, 1, species, counts, lattice=lattice,
                    seed=int(seed + 1000 * group + attempt),
                    max_count=20,
                )
                add_structure(1, xtal.to_pymatgen())
            except Exception:
                return

    for group in groups:
        for attempt in range(per_group):
            if len(candidates) >= max_candidates:
                return candidates
            lattice = None
            if matrix is not None:
                lattice = Lattice(
                    None, volume=abs(float(np.linalg.det(matrix))),
                    matrix=matrix)
            try_group(group, attempt, lattice)

    # If the image-derived lattice is too small/distorted for a physically
    # valid crystal, do not leave the page with no structure: fall back to an
    # unconstrained lattice and let image-pattern ranking decide.  The raw
    # scale warning still travels through the run result.
    if not candidates and matrix is not None:
        for group in groups:
            for attempt in range(per_group):
                if len(candidates) >= max_candidates:
                    return candidates
                try_group(group, attempt + 100, None)
    if not candidates:
        for attempt in range(max(2, per_group)):
            if len(candidates) >= max_candidates:
                return candidates
            try_group(1, attempt + 200, None)
    return candidates
