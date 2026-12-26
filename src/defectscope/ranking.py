"""Rank 3D candidate structures against image-derived 2D lattice evidence."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve
from skimage.transform import resize

from .candidates import Candidate
from .lattice2d import detect_lattice_2d, lattice_error
from .projection import DEFAULT_ZONE_AXES, parse_zone_axis, project_structure


def _as_axes(zone_axes: Sequence[str]) -> List[str]:
    if not zone_axes:
        return list(DEFAULT_ZONE_AXES)
    return [str(z) for z in zone_axes]


def _orientation_variants(image: np.ndarray) -> List[np.ndarray]:
    variants: List[np.ndarray] = []
    for k in range(4):
        rotated = np.rot90(image, k)
        variants.append(rotated)
        variants.append(np.fliplr(rotated))
    return variants


def _pattern_similarity(observed: np.ndarray, projected: np.ndarray) -> Optional[float]:
    if observed.size == 0 or projected.size == 0:
        return None
    obs = np.asarray(observed, dtype=float)
    cand = np.asarray(projected, dtype=float)
    if obs.shape != cand.shape:
        cand = resize(cand, obs.shape, anti_aliasing=True, preserve_range=True)
    obs = obs - obs.mean()
    obs_norm = float(np.sqrt(np.sum(obs * obs)))
    if obs_norm <= 1e-12:
        return None
    best = -1.0
    for variant in _orientation_variants(cand):
        variant = variant - variant.mean()
        denom = float(np.sqrt(np.sum(variant * variant)))
        if denom <= 1e-12:
            continue
        corr = fftconvolve(obs, variant[::-1, ::-1], mode="same")
        value = float(np.max(corr) / (obs_norm * denom))
        if value > best:
            best = value
    if best < -1.0:
        return None
    return max(0.0, min(1.0, best))


def rank_candidates(
        image_lattice: Optional[Dict[str, Any]],
        candidates: Sequence[Candidate],
        *,
        pixel_size_angstrom: Optional[float],
        image_shape: Tuple[int, int],
        zone_axes: Sequence[str] = (),
        imaging_mode: str = "HAADF",
        observed_image: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    axes = _as_axes(zone_axes)
    shape = (max(64, min(int(image_shape[0]), 256)),
             max(64, min(int(image_shape[1]), 256)))
    results: List[Dict[str, Any]] = []
    for candidate in candidates:
        best: Optional[Dict[str, Any]] = None
        notes: List[str] = []
        for axis in axes:
            try:
                parsed = parse_zone_axis(axis)
                projection = project_structure(
                    candidate.structure,
                    parsed,
                    pixel_size_angstrom=pixel_size_angstrom or 1.0,
                    shape=shape,
                    imaging_mode=imaging_mode,
                )
                projected_lattice = detect_lattice_2d(
                    projection["image"],
                    pixel_size_angstrom if image_lattice else None,
                )
            except Exception as exc:
                notes.append(f"{axis}: {exc}")
                continue
            use_relative = bool(
                image_lattice and image_lattice.get("unit") == "pixel")
            error = lattice_error(image_lattice, projected_lattice) \
                if (image_lattice and (pixel_size_angstrom or use_relative)) else None
            pattern = _pattern_similarity(
                observed_image, projection["image"]) \
                if observed_image is not None else None
            if error is not None:
                score = error + 0.5 * (1.0 - pattern if pattern is not None else 0.5)
            elif pattern is not None:
                score = 1.0 - pattern
            else:
                score = None
            row = {
                "candidate": candidate,
                "zone_axis": "".join(str(x) for x in parsed),
                "score": score,
                "lattice_error": error,
                "pattern_score": pattern,
                "lattice": projected_lattice,
                "notes": [],
            }
            if best is None:
                best = row
            elif error is not None and (best["score"] is None or error < best["score"]):
                best = row
            elif best["score"] is None and error is None:
                best = row
        if best is None:
            results.append({
                "candidate": candidate,
                "zone_axis": None,
                "score": None,
                "lattice": None,
                "notes": notes or ["no projection produced a 2D lattice"],
            })
        else:
            best["notes"] = notes
            results.append(best)
    results.sort(key=lambda row: (
        row["score"] is None,
        row["score"] if row["score"] is not None else 1e9,
        row["candidate"].id,
    ))
    return results
