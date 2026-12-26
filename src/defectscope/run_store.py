"""Run-directory management for reproducible DefectScope runs."""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .contracts import RunRequest


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    root: Path
    input: Path
    preprocess: Path
    image_lattice: Path
    candidates: Path
    ranking: Path
    siren: Path
    logs: Path

    def artifact(self, name: str) -> Path:
        return self.root / name


def default_runs_root() -> Path:
    env = os.environ.get("DEFECTSCOPE_RUNS")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "runs").resolve()


def create_run(root: Optional[str | Path], request: RunRequest) -> RunPaths:
    base = Path(root).expanduser().resolve() if root else default_runs_root()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
    run_root = base / run_id
    subdirs = {
        "input": run_root / "input",
        "preprocess": run_root / "01_preprocess",
        "image_lattice": run_root / "02_image_lattice",
        "candidates": run_root / "03_candidates",
        "ranking": run_root / "04_ranking",
        "siren": run_root / "05_siren",
        "logs": run_root / "logs",
    }
    for path in subdirs.values():
        path.mkdir(parents=True, exist_ok=True)
    paths = RunPaths(
        run_id=run_id, root=run_root, **subdirs,
    )
    # Base64 payloads are intentionally not written to the request log.
    safe_request = request.model_dump(
        exclude={"image_base64", "candidate_cif_base64"})
    write_json(paths.root / "request.json", safe_request)
    return paths


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
