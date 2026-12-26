"""DefectScope vertical-slice pipeline."""
from __future__ import annotations

import base64
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from .candidates import Candidate, candidate_paths, load_candidates
from .generators import generate_auto_candidates
from .contracts import CandidateScore, RunRequest, RunResult, SirenResult
from .image import (
    decode_image_base64, image_metrics, load_image, preprocess_image, save_png,
)
from .lattice2d import detect_lattice_2d
from .materialsdb import has_multiple_elements, search_structures
from .observed import analyze_columns, build_observed_structure
from .ranking import rank_candidates
from .reference_match import match_reference_projection
from .run_store import create_run, write_json
from .siren_bridge import run_siren, run_siren_observed


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return value


def _save_bytes(path: Path, raw: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def _write_base64_candidate(run_input: Path, payload: str, filename: str) -> Path:
    if "," in payload and payload.lstrip().startswith("data:"):
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    name = Path(filename or "candidate.cif").name
    if not name:
        name = "candidate.cif"
    return _save_bytes(run_input / name, raw)


def run_pipeline(request: RunRequest, root: Optional[str | Path] = None) -> RunResult:
    paths = create_run(root or request.output_root, request)
    warnings: List[str] = []
    artifacts: Dict[str, str] = {}

    # 1. Ingest image.
    if request.image_base64:
        image = decode_image_base64(request.image_base64)
        input_image = paths.input / "image.png"
        save_png(input_image, image)
    else:
        assert request.image_path
        source = Path(request.image_path).expanduser()
        if not source.exists():
            raise FileNotFoundError(f"image not found: {source}")
        input_image = paths.input / source.name
        shutil.copy2(source, input_image)
        image = load_image(source)
    artifacts["input_image"] = str(input_image)

    # 2. Preprocess and 2D lattice evidence.
    prepared = preprocess_image(image)
    prepared_path = paths.preprocess / "prepared.png"
    save_png(prepared_path, prepared)
    artifacts["prepared_image"] = str(prepared_path)
    metrics = image_metrics(image)
    write_json(paths.preprocess / "metrics.json", metrics)
    image_lattice = detect_lattice_2d(prepared, request.pixel_size_angstrom)
    if image_lattice is not None:
        write_json(paths.image_lattice / "lattice.json", image_lattice)
        artifacts["image_lattice"] = str(paths.image_lattice / "lattice.json")
    else:
        warnings.append(
            "no 2D image lattice found; candidate ranking will be disabled")
    if request.pixel_size_angstrom is None:
        warnings.append(
            "pixel_size_angstrom not supplied; using arbitrary pixel units "
            "(relative lattice scale only)")

    # 2b. Image-derived full-field observed structure.
    observed_summary: Optional[Dict[str, Any]] = None
    observed_lattice_spec: Optional[Dict[str, Any]] = None
    observed_ok = False
    if image_lattice is not None:
        analysis = analyze_columns(
            prepared, image_lattice, request.pixel_size_angstrom)
        template: Optional[Dict[str, Any]] = None
        reference_meta: Optional[Dict[str, Any]] = None
        if (analysis.get("ok")
                and os.environ.get("DEFECTSCOPE_DISABLE_DB") != "1"
                and has_multiple_elements(
                    request.composition, request.elements)):
            try:
                database_rows = search_structures(
                    request.composition,
                    request.elements,
                    space_group=request.space_group,
                    max_candidates=8,
                    timeout=4.5,
                )
                if database_rows:
                    match = match_reference_projection(
                        analysis,
                        [row.structure for row in database_rows],
                        pixel_size_angstrom=request.pixel_size_angstrom,
                        zone_axes=request.zone_axes,
                    )
                    if match is not None:
                        template = match
                        reference_meta = dict(
                            match.get("reference_meta") or {})
                        # Internal run artifact only; not placed in the
                        # browser result or shown in the UI.
                        write_json(
                            paths.image_lattice / "reference_match.json",
                            reference_meta,
                        )
            except Exception:
                template = None
                reference_meta = None
        try:
            observed = build_observed_structure(
                prepared,
                image_lattice,
                request.pixel_size_angstrom,
                elements=request.elements,
                composition=request.composition,
                output_dir=paths.image_lattice,
                stem="observed_structure",
                template=template,
                analysis=analysis,
            )
        except Exception as exc:  # noqa: BLE001
            observed = {
                "ok": False,
                "reason": f"observed reconstruction failed: {exc}",
            }
        if observed.get("ok"):
            observed_ok = True
            observed_lattice_spec = observed.get("_lattice_spec")
            observed_summary = {
                key: _jsonable(value)
                for key, value in observed.items()
                if key not in {"_lattice_spec", "sites"}
            }
            for key, value in (observed.get("paths") or {}).items():
                artifacts[key] = str(value)
            write_json(
                paths.image_lattice / "observed_summary.json",
                observed_summary,
            )
            warnings.extend(str(item) for item in observed.get("warnings", []))
        elif observed.get("reason"):
            warnings.append(
                f"observed large structure not built: {observed['reason']}")

    # 3. Candidate ingestion.  Automatic ideal-crystal candidates are only a
    # fallback when the image-derived observed structure is unavailable.
    explicit = list(request.candidate_cifs)
    if request.candidate_cif_base64:
        candidate_file = _write_base64_candidate(
            paths.input, request.candidate_cif_base64,
            request.candidate_filename or "candidate.cif")
        explicit.append(str(candidate_file))
    candidate_files = candidate_paths(explicit, request.candidate_library)
    candidates: List[Candidate] = []
    if candidate_files:
        candidates = load_candidates(
            candidate_files,
            elements=request.elements,
            composition=request.composition,
        )
    if not candidates and request.composition and not observed_ok:
        try:
            candidates = generate_auto_candidates(
                request.composition,
                paths.candidates,
                space_group=request.space_group,
                image_lattice=image_lattice,
            )
            if candidates:
                warnings.append(
                    f"no user CIF was supplied; generated {len(candidates)} "
                    "automatic 3D candidates from the composition (PyXtal baseline)")
            else:
                warnings.append(
                    "automatic 3D candidate generation produced no structure")
        except Exception as exc:
            warnings.append(f"automatic 3D candidate generation failed: {exc}")
    if not candidates and not observed_ok:
        warnings.append(
            "no candidate 3D structure was supplied or generated; "
            "DefectScope v0.2 needs a composition and/or a 3D candidate library")
        for p in candidate_files:
            artifacts.setdefault("candidate_inputs", str(p))

    # 4. Projection ranking (reference comparison when candidates exist).
    ranked = rank_candidates(
        image_lattice,
        candidates,
        pixel_size_angstrom=request.pixel_size_angstrom,
        image_shape=tuple(prepared.shape),
        zone_axes=request.zone_axes,
        imaging_mode=request.imaging_mode,
        observed_image=prepared,
    ) if candidates else []
    candidate_rows: List[CandidateScore] = []
    for row in ranked:
        candidate: Candidate = row["candidate"]
        lattice = row.get("lattice") or {}
        candidate_rows.append(CandidateScore(
            id=candidate.id,
            source=str(candidate.path),
            composition=candidate.composition,
            zone_axis=row.get("zone_axis"),
            score=row.get("score"),
            lattice_error=row.get("lattice_error"),
            pattern_score=row.get("pattern_score"),
            lattice_lengths_angstrom=list(lattice.get("lengths", [])),
            lattice_angle_deg=lattice.get("angle_deg"),
            notes=list(row.get("notes", [])),
        ))
    write_json(paths.ranking / "ranking.json", [
        row.model_dump() for row in candidate_rows
    ])

    selected: Optional[str] = None
    if candidate_rows:
        selected = candidate_rows[0].id
        if len(candidate_rows) > 1:
            first, second = candidate_rows[0].score, candidate_rows[1].score
            if first is not None and second is not None and abs(first - second) < 0.02:
                warnings.append(
                    "top two candidates are nearly tied; the selected structure "
                    "should be reviewed as an ambiguous 3D reconstruction")

    # 5. SIREN bridge.  The observed large structure is the primary input;
    # an ideal candidate is only a fallback when no observed structure exists
    # or the observed run fails.
    siren_result: Optional[SirenResult] = None
    if request.run_siren:
        raw: Optional[Dict[str, Any]] = None
        observed_source = None
        if observed_ok and observed_summary and observed_lattice_spec is not None:
            observed_source = (
                (observed_summary.get("paths") or {}).get("observed_xyz"))
            if observed_source:
                raw = run_siren_observed(
                    observed_source,
                    paths.siren,
                    lattice_result=observed_lattice_spec,
                )
        if (raw is None or not raw.get("ok")) and selected and candidates:
            selected_candidate = next(c for c in candidates if c.id == selected)
            fallback = run_siren(
                selected_candidate.path,
                paths.siren,
                supercell=request.siren_supercell,
            )
            if raw is None or fallback.get("ok"):
                if raw is not None and not raw.get("ok"):
                    warnings.append(
                        "SIREN on the observed large structure failed; "
                        "fell back to the ideal candidate")
                raw = fallback
        if raw is not None:
            siren_result = SirenResult(
                ok=bool(raw.get("ok")),
                summary=_jsonable(raw.get("summary")),
                input_path=raw.get("input_path"),
                output_path=raw.get("output_path"),
                error=raw.get("error"),
            )
            write_json(
                paths.siren / "siren_result.json", siren_result.model_dump())
            if raw.get("output_path"):
                artifacts["siren_output"] = str(raw["output_path"])

    # 6. Result.
    safe_request = request.model_dump(
        exclude={"image_base64", "candidate_cif_base64"})
    result = RunResult(
        run_id=paths.run_id,
        status="ok",
        request=safe_request,
        warnings=warnings,
        image_metrics=_jsonable(metrics),
        image_lattice=_jsonable(image_lattice),
        observed=observed_summary,
        candidates=candidate_rows,
        selected_candidate=selected,
        siren=siren_result,
        artifacts=artifacts,
    )
    write_json(paths.root / "result.json", result.model_dump())
    return result
