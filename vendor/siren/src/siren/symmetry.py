"""Crystallographic symmetry diagnostics.

This module provides the group-theoretic reference information used by the
detector: space-group type, primitive cell, operation count and the number of
symmetry-independent atoms.  It does not use an external reference structure,
a material descriptor or a trained model.  ``spglib`` is used only as a
deterministic crystallographic symmetry engine.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import spglib


def analyze(
        cell: np.ndarray,
        positions: np.ndarray,
        numbers: np.ndarray,
        symprec: float,
) -> Optional[Dict[str, Any]]:
    """Return the space group and primitive-cell summary, or None."""
    cell_array = np.asarray(cell, dtype=float)
    # spglib expects fractional coordinates, while Structure stores Cartesian.
    fractional = np.asarray(positions, dtype=float) @ np.linalg.inv(cell_array)
    try:
        dataset = spglib.get_symmetry_dataset(
            (cell_array, fractional, np.asarray(numbers, dtype=np.int64)),
            symprec=float(symprec),
        )
    except Exception:
        return None
    if dataset is None:
        return None
    primitive = None
    try:
        primitive = spglib.standardize_cell(
            (cell_array, fractional, np.asarray(numbers, dtype=np.int64)),
            to_primitive=True,
            no_idealize=True,
            symprec=float(symprec),
        )
    except Exception:
        pass
    equivalent = np.asarray(
        getattr(dataset, "equivalent_atoms", np.arange(len(positions))),
        dtype=np.int64)
    wyckoffs = getattr(dataset, "wyckoffs", ())
    return {
        "number": int(getattr(dataset, "number", 0)),
        "symbol": str(getattr(dataset, "international", "?")),
        "hall_number": int(getattr(dataset, "hall_number", 0)),
        "n_operations": int(len(getattr(dataset, "rotations", ()))),
        "n_equivalent_atoms": int(len(np.unique(equivalent))),
        "n_wyckoff_labels": int(len(set(wyckoffs))) if wyckoffs else 0,
        "n_primitive_atoms": (
            None if primitive is None else int(len(primitive[1]))),
    }


def equivalent_cells(
        cell_a: np.ndarray,
        cell_b: np.ndarray,
        tol: float = 1e-6,
) -> bool:
    """Whether two primitive cell descriptions are integer-related.

    This is the affine basis-change test.  It is deliberately limited to
    equal-volume cell descriptions; a primitive cell and a centered
    conventional cell have different volumes and are not related by a
    unimodular matrix.
    """
    a = np.asarray(cell_a, dtype=float)
    b = np.asarray(cell_b, dtype=float)
    try:
        change = np.linalg.inv(a) @ b
    except np.linalg.LinAlgError:
        return False
    rounded = np.rint(change)
    if np.max(np.abs(change - rounded)) > float(tol):
        return False
    return abs(abs(float(np.linalg.det(rounded))) - 1.0) <= float(tol)
