from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Structure
from scipy.ndimage import gaussian_filter

from defectscope.image import preprocess_image
from defectscope.lattice2d import detect_lattice_2d
from defectscope.materialsdb import _structures_from_payload, reduced_formula_alpha
from defectscope.observed import analyze_columns, build_observed_structure
from defectscope.reference_match import (
    match_reference_projection,
    parse_zone_axis,
    project_reference_candidate,
)


def cscl_projected_image() -> np.ndarray:
    pixel = 0.2
    shape = 256
    lattice = Lattice.cubic(4.0)
    structure = Structure(lattice, ["Cs", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    projection = project_reference_candidate(structure, (0, 0, 1))
    assert projection is not None
    theta = math.radians(25.0)
    rotation = np.array([
        [math.cos(theta), -math.sin(theta)],
        [math.sin(theta), math.cos(theta)],
    ])
    center = np.array([shape / 2.0, shape / 2.0])
    image = np.zeros((shape, shape), dtype=float)
    amplitudes = {0: 1.0, 1: 0.55}
    for i in range(-10, 11):
        for j in range(-10, 11):
            for index, column in enumerate(projection["columns"]):
                frac = np.asarray(column["xy_frac"], dtype=float) + [i, j]
                physical = frac @ projection["V_ref"].T
                point = center + rotation @ physical / pixel
                if 15 < point[0] < shape - 15 and 15 < point[1] < shape - 15:
                    image[int(round(point[1])), int(round(point[0]))] += amplitudes.get(index, 0.5)
    image = gaussian_filter(image, 1.5)
    return image / image.max()


def test_projection_extracts_species_columns():
    structure = Structure(
        Lattice.cubic(4.0), ["Cs", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    projection = project_reference_candidate(structure, (0, 0, 1))
    assert projection is not None
    assert projection["n_modes"] == 2
    species = sorted(
        col["dominant_species"] for col in projection["columns"])
    assert species == ["Cl", "Cs"]


def test_reference_match_builds_multielement_observed_structure(tmp_path: Path):
    image = cscl_projected_image()
    prepared = preprocess_image(image)
    lattice = detect_lattice_2d(prepared, pixel_size=0.2)
    assert lattice is not None
    analysis = analyze_columns(prepared, lattice, 0.2)
    assert analysis["ok"] is True
    structure = Structure(
        Lattice.cubic(4.0), ["Cs", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    match = match_reference_projection(
        analysis, [structure], pixel_size_angstrom=0.2, zone_axes=["001"])
    assert match is not None
    assert match["reference_meta"]["formula"] == "CsCl"
    assert match["reference_meta"]["zone_axis"] == "001"
    columns = {col["dominant_species"] for col in match["columns"]}
    assert columns == {"Cs", "Cl"}
    result = build_observed_structure(
        prepared, lattice, 0.2,
        output_dir=tmp_path / "observed",
        template=match, analysis=analysis,
    )
    assert result["ok"] is True
    assert result["n_modes"] == 2
    counts = result["species_counts"]
    assert counts.get("Cs", 0) > 0
    assert counts.get("Cl", 0) > 0
    assert result["n_vacancies"] == 0
    spec = result["_lattice_spec"]
    assert spec["n_modes"] == 2
    assert sorted(int(x) for x in spec["mtypes"]) == [17, 55]
    assert Path(result["paths"]["observed_cif"]).exists()
    assert Path(result["paths"]["observed_xyz"]).exists()


def test_optimade_payload_parsing_offline():
    payload = {
        "data": [{
            "id": "test-1",
            "type": "structures",
            "attributes": {
                "lattice_vectors": [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
                "cartesian_site_positions": [[0, 0, 0], [2, 2, 2]],
                "species_at_sites": ["Cs", "Cl"],
                "nsites": 2,
                "space_group_it_number": 221,
            },
        }]
    }
    rows = _structures_from_payload(
        payload, "test", Composition("CsCl"), None)
    assert len(rows) == 1
    assert rows[0].formula == "CsCl"
    assert rows[0].space_group == 221
    assert len(rows[0].structure) == 2
    assert _structures_from_payload(
        payload, "test", Composition("NaCl"), None) == []
    assert reduced_formula_alpha("CrSBr", []) == "BrCrS"
    assert reduced_formula_alpha("Ga2O3", []) == "Ga2O3"
    assert parse_zone_axis("1-10") == (1, -1, 0)
    assert parse_zone_axis("001") == (0, 0, 1)
