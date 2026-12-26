"""Rank 3D candidate structures against image-derived 2D lattice evidence."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .candidates import Candidate
from .lattice2d import detect_lattice_2d, lattice_error
from .projection import DEFAULT_ZONE_AXES, parse_zone_axis, project_structure


def _as_axes(zone_axes: Sequence[str]) -> List[str]:
    if not zone_axes:
        return list(DEFAULT_ZONE_AXES)
    return [str(z) for z in zone_axes]


def rank_candidates(
        image_lattice: Optional[Dict[str, Any]],
        candidates: Sequence[Candidate],
        *,
        pixel_size_angstrom: Optional[float],
        image_shape: Tuple[int, int],
        zone_axes: Sequence[str] = (),
        imaging_mode: str = "HAADF",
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
                    pixel_size_angstrom=pixel_size_angstrom or 0.1,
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
            error = lattice_error(image_lattice, projected_lattice) \
                if (image_lattice and pixel_size_angstrom) else None
            row = {
                "candidate": candidate,
                "zone_axis": "".join(str(x) for x in parsed),
                "score": error,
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
