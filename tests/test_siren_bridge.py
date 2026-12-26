from __future__ import annotations

from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from defectscope.siren_bridge import run_siren


def test_siren_bridge_runs_on_small_crystal(tmp_path: Path):
    structure = Structure(Lattice.cubic(4.0), ["Cu"], [[0, 0, 0]])
    cif = tmp_path / "cu.cif"
    structure.to(filename=str(cif))
    result = run_siren(cif, tmp_path / "siren", supercell=(2, 2, 2))
    if not result["ok"] and "cannot locate SIREN" in (result.get("error") or ""):
        pytest.skip(result["error"])
    assert result["ok"] is True
    assert result["output_path"]
    assert Path(result["output_path"]).exists()
