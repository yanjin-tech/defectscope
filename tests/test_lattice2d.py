from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from defectscope.lattice2d import detect_lattice_2d, lattice_error


def square_image(pixel_size: float = 0.2, spacing: float = 4.0,
                 shape: int = 256) -> np.ndarray:
    image = np.zeros((shape, shape), dtype=float)
    for i in range(-20, 21):
        for j in range(-20, 21):
            x = (i * spacing + spacing / 2) / pixel_size + shape / 2
            y = (j * spacing + spacing / 2) / pixel_size + shape / 2
            if 0 <= x < shape and 0 <= y < shape:
                image[int(round(y)), int(round(x))] += 1.0
    image = gaussian_filter(image, 1.5)
    return image / image.max()


def test_detects_synthetic_square_lattice():
    image = square_image()
    result = detect_lattice_2d(image, pixel_size=0.2)
    assert result is not None
    assert result["unit"] == "angstrom"
    assert np.allclose(result["lengths"], [4.0, 4.0], atol=0.03)
    assert abs(result["angle_deg"] - 90.0) < 0.2


def test_lattice_error_is_rotation_invariant():
    ref = {"unit": "angstrom", "lengths": [4.0, 4.0], "angle_deg": 90.0}
    same = {"unit": "angstrom", "lengths": [4.02, 3.98], "angle_deg": 89.0}
    other = {"unit": "angstrom", "lengths": [5.0, 5.0], "angle_deg": 60.0}
    assert lattice_error(ref, same) < 0.03
    assert lattice_error(ref, other) > 0.1
