"""Run SIREN on a selected candidate or observed structure."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .candidates import load_structure


def _siren_src() -> Path:
    env = os.environ.get("SIREN_PATH")
    candidates = []
    if env:
        candidates.append(Path(env).expanduser())
    # defectscope/src/defectscope/siren_bridge.py -> beta-Ga2O3/siren/src
    candidates.append(Path(__file__).resolve().parents[3] / "siren" / "src")
    for path in candidates:
        if (path / "siren").is_dir():
            return path
    raise RuntimeError(
        "cannot locate SIREN source; set SIREN_PATH to the directory containing "
        "the siren package")


def run_siren(
        candidate_path: str | Path,
        out_dir: str | Path,
        *,
        supercell: Sequence[int] = (2, 2, 2),
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        structure = load_structure(candidate_path)
        structure.make_supercell([int(x) for x in supercell])
        siren_input = out / "siren_input.cif"
        structure.to(filename=str(siren_input), fmt="cif")
        src = _siren_src()
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from siren import StructuralAnomalyDetector

        extxyz = out / "siren_output.xyz"
        detector = StructuralAnomalyDetector(
            input_path=str(siren_input),
            output_path=str(extxyz),
        )
        summary = detector.run()
        return {
            "ok": True,
            "summary": summary,
            "input_path": str(siren_input),
            "output_path": str(extxyz),
        }
    except Exception as exc:
        return {
            "ok": False,
            "summary": None,
            "input_path": None,
            "output_path": None,
            "error": str(exc),
        }


def run_siren_observed(
        structure_path: str | Path,
        out_dir: str | Path,
        *,
        lattice_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run SIREN directly on an observed extxyz structure.

    The extxyz file keeps the exact lattice orientation in which the observed
    structure and its image-derived lattice model were built, so the file is
    passed through without a CIF round trip.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        source = Path(structure_path)
        siren_input = out / f"siren_input{source.suffix or '.xyz'}"
        shutil.copy2(source, siren_input)
        src = _siren_src()
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from siren import StructuralAnomalyDetector

        extxyz = out / "siren_output.xyz"
        detector = StructuralAnomalyDetector(
            input_path=str(siren_input),
            output_path=str(extxyz),
            lattice_result=lattice_result,
        )
        summary = detector.run()
        return {
            "ok": True,
            "summary": summary,
            "input_path": str(siren_input),
            "output_path": str(extxyz),
        }
    except Exception as exc:
        return {
            "ok": False,
            "summary": None,
            "input_path": None,
            "output_path": None,
            "error": str(exc),
        }
