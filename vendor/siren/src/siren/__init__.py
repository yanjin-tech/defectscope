"""SIREN: reference-free crystal structural-anomaly detection.

The package discovers the crystal's own lattice and basis modes from a
snapshot, builds the ideal-site and displacement fields, and decides which
atoms or sites are anomalous from the data alone.  It does not use a
reference structure, a hand-picked descriptor, or a human-set distance
threshold.

Quick start::

    from siren import read_structure, StructuralAnomalyDetector

    structure = read_structure("POSCAR")
    detector = StructuralAnomalyDetector("POSCAR", output_path="out.xyz")
    summary = detector.run()
"""
from __future__ import annotations

from .detector import StructuralAnomalyDetector
from .periodic import PeriodicBox
from .structure import Structure, iter_trajectory, read_structure, read_trajectory
from .trajectory import write_annotated_trajectory

__version__ = "0.4.0"

__all__ = [
    "StructuralAnomalyDetector",
    "PeriodicBox",
    "Structure",
    "read_structure",
    "read_trajectory",
    "iter_trajectory",
    "write_annotated_trajectory",
    "__version__",
]
