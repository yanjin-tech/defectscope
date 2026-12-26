# DefectScope v1 Vertical Slice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for inline execution.

**Goal:** Build a CPU-first DefectScope backend that accepts a bulk STEM image plus a candidate CIF/prior, extracts 2D lattice evidence, ranks candidate 3D structures by projected geometry, and runs SIREN on the selected supercell.

**Architecture:** `src/defectscope` is a standalone Python package; `siren` is imported as an external analyzer via `SIREN_PATH`. Each run writes an immutable `runs/<id>/` artifact tree. The CLI and the FastAPI service call the same `run_pipeline` function.

**Tech Stack:** Python 3.10+, NumPy, SciPy, scikit-image, pymatgen, Pillow, FastAPI/uvicorn, SIREN.

---

## Task 1: Package, contracts, run store

**Files:** `pyproject.toml`, `src/defectscope/__init__.py`, `contracts.py`, `run_store.py`, `tests/test_contracts.py`

- Create minimal installable package.
- Test that a `RunRequest` serializes and a run directory has `input/`, `01_preprocess/`, `02_image_lattice/`, `03_candidates/`, `04_ranking/`, `05_siren/`, `logs/`.

## Task 2: Image loading and 2D lattice detection

**Files:** `src/defectscope/image.py`, `src/defectscope/lattice2d.py`, `tests/test_lattice2d.py`

- `image.load_image` supports PNG/TIFF/JPEG, grayscale, float normalization.
- `lattice2d.detect_lattice_2d` uses FFT peaks -> shortest independent reciprocal pair -> reduced 2D real lattice.
- Test with a synthetic Gaussian-column image with known square lattice; assert lengths/angle.

## Task 3: Candidate loader and projection ranking

**Files:** `src/defectscope/candidates.py`, `src/defectscope/projection.py`, `tests/test_projection.py`

- Load candidate CIF/POSCAR/VASP with pymatgen; filter by elements/composition.
- Generate projection along low-index zone axes; detect projected 2D lattice with the same detector.
- Rank candidates by 2D lattice signature (lengths/angle error).
- Test a synthetic projection of a simple cubic/FCC candidate ranks first.

## Task 4: SIREN bridge

**Files:** `src/defectscope/siren_bridge.py`, `tests/test_siren_bridge.py`

- Locate SIREN via `SIREN_PATH` or default sibling path.
- Make candidate supercell, write CIF, run `StructuralAnomalyDetector`, return summary and extxyz path.
- Test with a small known crystal; skip if SIREN unavailable.

## Task 5: Pipeline and CLI

**Files:** `src/defectscope/pipeline.py`, `src/defectscope/cli.py`, `tests/test_pipeline.py`

- `run_pipeline(request, root)` performs image -> candidates -> ranking -> SIREN.
- CLI `python -m defectscope run --image ... --pixel-size ... --elements ... --candidate ...`.
- Smoke test with generated image + candidate; assert output files and result JSON.

## Task 6: Minimal browser/API

**Files:** `src/defectscope/service.py`, `frontend/index.html`, `README.md`

- FastAPI `POST /api/runs` accepts base64 image + optional base64 candidate CIF, calls `run_pipeline`; `GET /` serves a single-page upload form.
- Return candidate scores and SIREN summary; no authentication, no production deployment claim.

## Task 7: Verification

- Run `pytest` for DefectScope tests.
- Run CLI smoke test with synthetic bulk projection.
- Verify SIREN import if available.
