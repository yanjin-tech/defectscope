"""2D reciprocal-space lattice evidence from a projected STEM image."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max


def _window(shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def _reduce_2d(vectors: np.ndarray) -> np.ndarray:
    """Gauss-reduce two real-space lattice vectors (columns)."""
    b1 = np.asarray(vectors[:, 0], dtype=float).copy()
    b2 = np.asarray(vectors[:, 1], dtype=float).copy()
    for _ in range(32):
        if np.dot(b2, b2) < np.dot(b1, b1):
            b1, b2 = b2, b1
        denom = float(np.dot(b1, b1))
        if denom <= 0:
            break
        mu = int(round(float(np.dot(b1, b2)) / denom))
        if mu == 0:
            break
        b2 = b2 - mu * b1
    if np.dot(b1, b2) < 0:
        b2 = -b2
    # Make a right-handed basis for stable serialisation.
    if np.linalg.det(np.column_stack([b1, b2])) < 0:
        b2 = -b2
    return np.column_stack([b1, b2])


def detect_lattice_2d(
        image: np.ndarray,
        pixel_size: Optional[float] = None,
        *,
        max_peaks: int = 80,
        min_distance: int = 2,
        threshold_rel: float = 0.08,
) -> Optional[Dict[str, Any]]:
    """Return a reduced 2D real-space lattice from image FFT peaks.

    The return value is in Angstrom when ``pixel_size`` is given, otherwise
    in pixel units.  The detector is intentionally conservative: it returns
    ``None`` when no two independent reciprocal peaks are found.
    """
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2 or min(arr.shape) < 8:
        return None
    arr = arr - np.mean(arr)
    arr = arr * _window(arr.shape)
    spectrum = np.fft.fftshift(np.fft.fft2(arr))
    power = np.abs(spectrum)
    # Log compression keeps weak fundamental peaks visible beside the bright
    # zero-frequency/low-frequency background.
    power_log = np.log1p(power)
    coords = peak_local_max(
        power_log,
        min_distance=min_distance,
        threshold_rel=threshold_rel,
        exclude_border=False,
        num_peaks=max_peaks,
    )
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    def _offset(a: float, b: float, c: float) -> float:
        denom = a - 2.0 * b + c
        return 0.5 * (a - c) / denom if abs(denom) > 1e-15 else 0.0

    peaks: List[Tuple[float, float, float]] = []
    for y, x in coords:
        iy, ix = int(y), int(x)
        dy = _offset(power_log[iy - 1, ix], power_log[iy, ix],
                     power_log[iy + 1, ix]) if 0 < iy < h - 1 else 0.0
        dx = _offset(power_log[iy, ix - 1], power_log[iy, ix],
                     power_log[iy, ix + 1]) if 0 < ix < w - 1 else 0.0
        fy = (iy + dy - cy) / float(h)
        fx = (ix + dx - cx) / float(w)
        if abs(fy) + abs(fx) < 2.0 / max(h, w):
            continue
        if pixel_size is not None:
            fy /= float(pixel_size)
            fx /= float(pixel_size)
        peaks.append((float(power[iy, ix]), float(fx), float(fy)))
    if len(peaks) < 2:
        return None
    peaks.sort(key=lambda item: item[0], reverse=True)
    # Keep the strongest peaks, then choose the shortest independent pair.
    candidates = peaks[:max(8, min(len(peaks), 28))]
    best: Optional[Tuple[float, np.ndarray, np.ndarray, int, int]] = None
    for i in range(len(candidates)):
        a_i, qxi, qyi = candidates[i]
        q1 = np.array([qxi, qyi], dtype=float)
        for j in range(i + 1, len(candidates)):
            a_j, qxj, qyj = candidates[j]
            q2 = np.array([qxj, qyj], dtype=float)
            cross = float(q1[0] * q2[1] - q1[1] * q2[0])
            n1, n2 = np.linalg.norm(q1), np.linalg.norm(q2)
            if n1 <= 0 or n2 <= 0 or abs(cross) < 0.15 * n1 * n2:
                continue
            # Prefer short, strong, non-parallel reciprocal vectors.
            score = (n1 + n2) / max(a_i + a_j, 1e-12)
            if best is None or score < best[0]:
                best = (score, q1, q2, i, j)
    if best is None:
        return None
    _, q1, q2, i, j = best
    reciprocal = np.column_stack([q1, q2])
    try:
        real = np.linalg.inv(reciprocal).T
    except np.linalg.LinAlgError:
        return None
    if np.linalg.det(real) < 0:
        real[:, 1] *= -1.0
    real = _reduce_2d(real)
    lengths = sorted(float(np.linalg.norm(real[:, k])) for k in range(2))
    angle = float(np.degrees(np.arccos(np.clip(
        np.dot(real[:, 0], real[:, 1])
        / max(np.linalg.norm(real[:, 0]) * np.linalg.norm(real[:, 1]), 1e-12),
        -1.0, 1.0))))
    # Keep the reported angle in 0..90 for rotation-invariant matching.
    angle = min(angle, 180.0 - angle)
    return {
        "unit": "angstrom" if pixel_size is not None else "pixel",
        "pixel_size_angstrom": pixel_size,
        "vectors": real.tolist(),
        "lengths": lengths,
        "angle_deg": angle,
        "reciprocal_peaks": [
            {"amplitude": candidates[i][0], "q": [candidates[i][1], candidates[i][2]]},
            {"amplitude": candidates[j][0], "q": [candidates[j][1], candidates[j][2]]},
        ],
    }


def lattice_error(reference: Optional[Dict[str, Any]],
                  candidate: Optional[Dict[str, Any]]) -> Optional[float]:
    """Rotation-invariant 2D lattice mismatch (dimensionless)."""
    if reference is None or candidate is None:
        return None
    if reference.get("unit") != candidate.get("unit"):
        return None
    r = np.asarray(reference["lengths"], dtype=float)
    c = np.asarray(candidate["lengths"], dtype=float)
    if len(r) != 2 or len(c) != 2 or np.any(r <= 0) or np.any(c <= 0):
        return None
    shape_error = float(np.sum(np.abs(np.log(r / c))))
    angle_error = abs(float(reference["angle_deg"]) - float(candidate["angle_deg"])) / 90.0
    return shape_error + angle_error
