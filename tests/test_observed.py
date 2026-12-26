from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from defectscope.lattice2d import detect_lattice_2d
from defectscope.observed import build_observed_structure


def defective_square_image() -> np.ndarray:
    pixel = 0.2
    spacing = 4.0
    shape = 256
    missing = {(0, 0), (1, 0), (0, 1), (2, 2)}
    image = np.zeros((shape, shape), dtype=float)
    for i in range(-20, 21):
        for j in range(-20, 21):
            x = i * spacing / pixel + shape / 2
            y = j * spacing / pixel + shape / 2
            if 10 < x < shape - 10 and 10 < y < shape - 10:
                if (i, j) in missing:
                    continue
                image[int(round(y)), int(round(x))] += 1.0
    image = gaussian_filter(image, 1.5)
    return image / image.max()


def test_observed_structure_records_missing_columns(tmp_path: Path):
    image = defective_square_image()
    lattice = detect_lattice_2d(image, pixel_size=0.2)
    assert lattice is not None
    result = build_observed_structure(
        image, lattice, 0.2,
        elements=["Cu"], composition=None,
        output_dir=tmp_path / "observed",
    )
    assert result["ok"] is True
    assert result["n_sites"] == 100
    assert result["n_columns"] == 96
    assert result["n_vacancies"] == 4
    missing_pixels = sorted(
        tuple(np.round(site["ideal_pixel"]).astype(int).tolist())
        for site in result["sites"] if not site["occupied"]
    )
    assert missing_pixels == [(128, 128), (128, 148), (148, 128), (168, 168)]
    assert result["unit"] == "angstrom"
    assert result["cell_lengths"][0] == pytest.approx(40.0, abs=0.05)
    assert Path(result["paths"]["observed_xyz"]).exists()
    assert Path(result["paths"]["observed_cif"]).exists()
    assert Path(result["paths"]["observed_columns"]).exists()
    assert Path(result["paths"]["observed_overlay"]).exists()
    spec = result["_lattice_spec"]
    assert spec["ncell"] == 100
    assert spec["n_modes"] == 1
    assert spec["modes"].shape == (1, 3)
    assert spec["cell_matrix"].shape == (3, 3)

    # The fractional basis mode must place SIREN's ideal sites on the same
    # observed lattice grid as the measured column positions.
    from ase.io import read

    atoms = read(result["paths"]["observed_xyz"])
    fractional = np.linalg.solve(spec["cell_matrix"], atoms.positions.T).T
    delta = fractional - spec["modes"][0]
    delta -= np.rint(delta)
    assert np.all(np.linalg.norm(delta[:, :2], axis=1) < 0.1)


def test_observed_structure_ghosts_match_missing_columns(tmp_path: Path):
    from defectscope.siren_bridge import run_siren_observed

    image = defective_square_image()
    lattice = detect_lattice_2d(image, pixel_size=0.2)
    result = build_observed_structure(
        image, lattice, 0.2,
        elements=["Cu"], composition=None,
        output_dir=tmp_path / "observed",
    )
    raw = run_siren_observed(
        result["paths"]["observed_xyz"], tmp_path / "siren",
        lattice_result=result["_lattice_spec"],
    )
    if not raw["ok"] and "cannot locate SIREN" in (raw.get("error") or ""):
        pytest.skip(raw["error"])
    assert raw["ok"] is True
    summary = raw["summary"]
    assert summary["reference_state"] == "periodic_crystal"
    assert summary["n_sites"] == 100
    assert summary["n_atoms"] == 96
    assert summary["n_ghosts"] == 4
    assert summary["defect_types"]["counts"]["vacancy_sites"] == 4
