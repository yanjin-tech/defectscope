from __future__ import annotations

from fastapi.testclient import TestClient

from defectscope.service import app


def test_service_health_and_frontend():
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["ok"] is True
    assert client.get("/").status_code == 200


def test_service_api_accepts_base64_files(tmp_path):
    import base64
    from pathlib import Path

    image = base64.b64encode(Path("examples/simple_cubic_projection.png").read_bytes()).decode()
    candidate = base64.b64encode(Path("examples/simple_cubic.cif").read_bytes()).decode()
    client = TestClient(app)
    payload = {
        "image_base64": image,
        "candidate_cif_base64": candidate,
        "candidate_filename": "simple_cubic.cif",
        "pixel_size_angstrom": 0.2,
        "elements": ["Cu"],
        "run_siren": False,
        "output_root": str(tmp_path),
    }
    response = client.post("/api/runs", json=payload)
    assert response.status_code == 200
    assert response.json()["selected_candidate"] == "simple_cubic"
