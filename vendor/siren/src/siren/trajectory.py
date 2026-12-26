"""Annotate every frame of a supported trajectory."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import progress
from .detector import StructuralAnomalyDetector
from .structure import iter_trajectory


def _rewrite_atom_rows(
        text: str,
        n_atoms: int,
        keep: Optional[Any],
) -> Tuple[str, int]:
    """Clear detector labels on atom rows selected by ``keep``.

    Ghost rows after the atom block are left untouched: they are ideal-site
    markers, not atoms with a trajectory identity.
    """
    if keep is None:
        return text, 0
    lines = text.splitlines()
    if len(lines) < 2:
        return text, 0
    suppressed = 0
    for index in range(2, min(2 + n_atoms, len(lines))):
        if bool(keep[index - 2]):
            continue
        fields = lines[index].split()
        if len(fields) < 8 or fields[7] == "0":
            continue
        fields[4] = "none"
        fields[5] = "-1"
        fields[6] = "none"
        fields[7] = "0"
        lines[index] = " ".join(fields)
        suppressed += 1
    if suppressed == 0:
        return text, 0
    return "\n".join(lines) + "\n", suppressed


def _persistent_mask(
        current: Dict[str, Any],
        previous: Optional[Dict[str, Any]],
        following: Optional[Dict[str, Any]],
) -> Optional[Any]:
    """Keep a flagged atom only if an adjacent frame also flags its ID."""
    codes = current.get("codes")
    ids = current.get("ids")
    if codes is None or ids is None or len(codes) != len(ids):
        return None
    if previous is None or following is None:
        return None
    if not current.get("stable_ids", False):
        if (int(previous.get("n_atoms", -1)) != int(current.get("n_atoms", -2))
                or int(following.get("n_atoms", -1))
                != int(current.get("n_atoms", -2))):
            return None
    previous_codes = previous.get("codes")
    previous_ids = previous.get("ids")
    following_codes = following.get("codes")
    following_ids = following.get("ids")
    if (previous_codes is None or previous_ids is None
            or following_codes is None or following_ids is None):
        return None
    prev_map = {
        int(atom_id): int(code)
        for atom_id, code in zip(previous_ids, previous_codes)
    }
    next_map = {
        int(atom_id): int(code)
        for atom_id, code in zip(following_ids, following_codes)
    }
    exact = current.get("exact")
    keep = np.ones(len(codes), dtype=bool)
    for index, (atom_id, code) in enumerate(zip(ids, codes)):
        if int(code) <= 0:
            continue
        if exact is not None and len(exact) == len(codes) and exact[index]:
            continue
        key = int(atom_id)
        if prev_map.get(key, 0) <= 0 and next_map.get(key, 0) <= 0:
            keep[index] = False
    return keep


def write_annotated_trajectory(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        *,
        format: Optional[str] = None,
        elements: Optional[Sequence[str]] = None,
        atom_style: Optional[str] = None,
        unwrap_images: bool = False,
        temporal: bool = True,
        **detector_options: Any,
) -> List[Dict[str, Any]]:
    """Run the detector on every frame and write one multi-frame extxyz.

    Frames are streamed from the input; only the current three-frame window
    is resident.  The lattice discovered on the first compatible frame is
    reused for later frames.  With ``temporal=True`` (default), an atom keeps
    its detector label in an interior frame only when the same atom ID is
    flagged in at least one adjacent frame.  The first and last frames are
    always kept unfiltered because they have no two-sided temporal context.
    This suppresses one-frame thermal transients without applying a physical
    distance or a fitted threshold.  Pass ``temporal=False`` to disable it.
    """
    source = Path(input_path)
    target = Path(output_path)
    if source.resolve() == target.resolve():
        raise ValueError("trajectory input and output must be different files")
    target.parent.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []
    reference_lattice = None
    with tempfile.TemporaryDirectory(
            prefix=".siren_frames_",
            dir=target.parent) as temporary:
        temporary_path = Path(temporary)
        with target.open("w") as output:

            def emit(record: Dict[str, Any],
                     previous: Optional[Dict[str, Any]] = None,
                     following: Optional[Dict[str, Any]] = None) -> None:
                keep = (
                    _persistent_mask(record, previous, following)
                    if temporal and previous is not None
                    and following is not None else None
                )
                text, suppressed = _rewrite_atom_rows(
                    record["text"], record["n_atoms"], keep)
                if suppressed:
                    summary = record["summary"]
                    codes_after = np.asarray(record["keep_codes"],
                                             dtype=np.int64)
                    summary["n_atom_flags_before_temporal"] = int(
                        summary.get("n_atom_flags_all", 0))
                    for key in ("n_atom_flags_all", "n_atom_flags"):
                        if key in summary:
                            summary[key] = int((codes_after > 0).sum())
                    for code, key in enumerate((
                            "n_flag_lattice", "n_flag_point",
                            "n_flag_line", "n_flag_plane",
                            "n_flag_volume")):
                        if key in summary:
                            summary[key] = int((codes_after == code).sum())
                    summary["temporal_suppressed"] = suppressed
                    summary["temporal_filter"] = "adjacent_frame"
                    summary["temporal_note"] = (
                        "n_flag_* and structure labels are post-filter; "
                        "defect_types counts are pre-filter")
                summaries.append(record["summary"])
                output.write(text if text.endswith("\n") else text + "\n")

            previous: Optional[Dict[str, Any]] = None
            current: Optional[Dict[str, Any]] = None
            frame_iter = progress.iter(
                enumerate(iter_trajectory(
                    source,
                    format=format,
                    elements=elements,
                    atom_style=atom_style,
                    unwrap_images=unwrap_images)),
                total=None,
                desc="frames",
                unit="frame",
            )
            for index, structure in frame_iter:
                frame_path = temporary_path / f"{index:06d}.xyz"
                detector = StructuralAnomalyDetector(
                    input_path=source,
                    output_path=frame_path,
                    format=format,
                    frame=structure.frame if structure.frame is not None else index,
                    structure=structure,
                    lattice_result=reference_lattice,
                    elements=elements,
                    atom_style=atom_style,
                    unwrap_images=unwrap_images,
                    **detector_options,
                )
                summary = detector.run()
                if reference_lattice is None:
                    result = detector.detection.get("res") if detector.detection else None
                    if result is not None:
                        reference_lattice = result["lattice"]
                n_detected_atoms = len(detector.positions)
                codes = (
                    np.asarray(detector.defect_code, dtype=np.int64)
                    if detector.defect_code is not None
                    else np.zeros(n_detected_atoms, dtype=np.int64)
                )
                ids = (
                    np.asarray(detector.ids, dtype=np.int64)
                    if detector.ids is not None
                    else np.arange(1, n_detected_atoms + 1)
                )
                frame_text = frame_path.read_text()
                frame_path.unlink()
                exact = np.zeros(len(codes), dtype=bool)
                channels = detector.channels or {}
                for channel_name in ("excess", "species"):
                    channel = channels.get(channel_name) or {}
                    flag = np.asarray(
                        channel.get("flag", []), dtype=bool)
                    if len(flag) == len(exact):
                        exact |= flag
                record = {
                    "text": frame_text,
                    "n_atoms": n_detected_atoms,
                    "ids": ids,
                    "stable_ids": (
                        structure.format == "lammps-dump-text"
                        and tuple(detector.supercell_repeats) == (1, 1, 1)),
                    "codes": codes,
                    "exact": exact,
                    "keep_codes": codes.copy(),
                    "summary": summary,
                }
                if not temporal:
                    emit(record)
                    continue
                if current is None:
                    current = record
                    continue
                if previous is None:
                    # The first frame has no past context; keep it cleanly.
                    emit(current)
                    previous = current
                    current = record
                    continue
                keep = _persistent_mask(current, previous, record)
                if keep is not None:
                    current["keep_codes"] = np.where(keep, current["codes"], 0)
                emit(current, previous, record)
                previous = current
                current = record
            if current is not None:
                emit(current)
    return summaries
