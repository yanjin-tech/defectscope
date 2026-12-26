from __future__ import annotations

from pathlib import Path

from pymatgen.core import Lattice, Structure

from defectscope.contracts import RunRequest
from defectscope.image import save_png
from defectscope.pipeline import run_pipeline
from defectscope.projection import project_structure


def test_pipeline_selects_matching_bulk_candidate(tmp_path: Path):
    structure = Structure(Lattice.cubic(4.0), ["Cu"], [[0, 0, 0]])
    candidate = tmp_path / "candidate.cif"
    structure.to(filename=str(candidate))
    projection = project_structure(
        structure, "001", pixel_size_angstrom=0.2,
        shape=(256, 256), imaging_mode="uniform")
    image_path = tmp_path / "stem.png"
    save_png(image_path, projection["image"])
    result = run_pipeline(
        RunRequest(
            image_path=str(image_path),
            pixel_size_angstrom=0.2,
            elements=["Cu"],
            candidate_cifs=[str(candidate)],
            run_siren=False,
        ),
        root=tmp_path / "runs",
    )
    assert result.selected_candidate == "candidate"
    assert result.candidates
    assert result.candidates[0].score is not None
    assert result.candidates[0].score < 0.02
    assert result.image_lattice is not None
    assert (Path(result.artifacts["input_image"]).parent.parent / "result.json").exists()
