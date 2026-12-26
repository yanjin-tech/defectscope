"""Minimal FastAPI service for DefectScope."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from .contracts import RunRequest
from .pipeline import run_pipeline
from .run_store import default_runs_root

app = FastAPI(title="DefectScope", version="0.1.0")
ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend" / "index.html"
EXAMPLES = ROOT / "examples"


@app.get("/health")
def health():
    return {"ok": True, "service": "defectscope", "version": "0.1.0"}


@app.get("/api/demo")
def demo():
    """Return the bundled synthetic bulk example for one-click browser testing."""
    image = EXAMPLES / "simple_cubic_projection.png"
    candidate = EXAMPLES / "simple_cubic.cif"
    if not image.exists() or not candidate.exists():
        raise HTTPException(status_code=404, detail="demo files not found")
    return {
        "image_base64": base64.b64encode(image.read_bytes()).decode("ascii"),
        "image_filename": image.name,
        "candidate_cif_base64": base64.b64encode(candidate.read_bytes()).decode("ascii"),
        "candidate_filename": candidate.name,
        "pixel_size_angstrom": 0.2,
        "elements": ["Cu"],
        "composition": "Cu",
        "imaging_mode": "HAADF",
        "run_siren": True,
    }


@app.get("/")
def index():
    if not FRONTEND.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(FRONTEND)


@app.post("/api/runs")
def create_run_api(request: RunRequest):
    try:
        result = run_pipeline(request)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result.model_dump())


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    path = default_runs_root() / run_id / "result.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="run not found")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))
