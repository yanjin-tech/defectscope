from __future__ import annotations

from pathlib import Path

from defectscope.contracts import RunRequest
from defectscope.generators import generate_auto_candidates
from defectscope.pipeline import run_pipeline


def test_auto_generator_uses_image_lattice():
    from defectscope.image import load_image, preprocess_image
    from defectscope.lattice2d import detect_lattice_2d

    image = preprocess_image(load_image("examples/simple_cubic_projection.png"))
    lattice = detect_lattice_2d(image, pixel_size=0.2)
    candidates = generate_auto_candidates(
        "Cu", Path("/tmp/defectscope_auto_test"),
        space_group=221, image_lattice=lattice, max_candidates=4, per_group=2)
    assert candidates
    assert all(c.composition == "Cu" for c in candidates)
    assert all(c.path.exists() for c in candidates)


def test_pipeline_builds_observed_structure_without_user_cif(tmp_path: Path):
    result = run_pipeline(
        RunRequest(
            image_path="examples/simple_cubic_projection.png",
            pixel_size_angstrom=0.2,
            elements=["Cu"],
            composition="Cu",
            space_group=221,
            run_siren=False,
        ),
        root=tmp_path / "runs",
    )
    assert result.observed is not None
    assert result.observed["ok"] is True
    assert result.observed["n_columns"] > 0
    assert result.observed["n_sites"] >= result.observed["n_columns"]
    assert result.selected_candidate is None
    assert Path(result.artifacts["observed_cif"]).exists()
    assert Path(result.artifacts["observed_xyz"]).exists()
