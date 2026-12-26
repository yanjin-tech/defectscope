from __future__ import annotations

from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

from defectscope.viewer import (
    _matterviz_structure,
    load_siren_ghosts,
    structure_figure,
)


def test_viewer_marks_siren_va_ghosts(tmp_path: Path):
    structure = Structure(Lattice.cubic(4.0), ["Cu"], [[0, 0, 0]])
    cif = tmp_path / "cu.cif"
    structure.to(filename=str(cif))
    siren = tmp_path / "siren_output.xyz"
    siren.write_text(
        "2\n"
        'Lattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3:'
        "defect_type:S:1:defect_id:I:1:defect_tags:S:1:defect_code:I:1\n"
        "Cu 0.0 0.0 0.0 none -1 none 0\n"
        "Va 2.0 2.0 2.0 vacancy 1 site_defect_object|vacancy 1\n"
    )
    ghosts = load_siren_ghosts(siren, Structure.from_file(str(cif)))
    assert len(ghosts) == 1
    assert np.allclose(ghosts[0]["abc"], [0.5, 0.5, 0.5], atol=1e-6)
    data = _matterviz_structure(cif, siren_output=siren)
    ghost_sites = [site for site in data["sites"] if site["label"] == "Va"]
    assert len(ghost_sites) == 1
    assert ghost_sites[0]["species"][0]["element"] == "Va"
    fig = structure_figure(cif, siren_output=siren)
    assert "Va 空位" in [trace.name for trace in fig.data]
