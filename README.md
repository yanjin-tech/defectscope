# DefectScope

DefectScope is the bulk-STEM front-end for SIREN:

```text
STEM image + candidate 3D CIF / library
        -> 2D image-lattice evidence
        -> projected candidate ranking
        -> SIREN-ready supercell
        -> SIREN defect analysis
```

This is the first vertical slice (`v0.1`). It is deliberately CPU-first and
requires a **3D candidate structure or candidate library**; a single STEM
projection does not uniquely determine an arbitrary 3D bulk crystal.

## Quick start

```bash
cd /home/yanjin/workspace/heat_graph/beta-Ga2O3/defectscope
PYTHONPATH=src python3 -m defectscope run \
  --image examples/simple_cubic_projection.png \
  --pixel-size 0.2 \
  --elements Cu \
  --composition Cu \
  --space-group 221 \
  --no-siren
```

The run is written under `runs/<run-id>/` with request, image, lattice,
candidate/ranking artifacts, and `result.json`.

To use SIREN, leave out `--no-siren`; SIREN is located through `SIREN_PATH`
(default sibling `../siren/src`).

## Browser/API

```bash
PYTHONPATH=src python3 -m defectscope serve --port 8765
# open http://127.0.0.1:8765
```

The first page accepts a STEM image and one candidate CIF; the same pipeline
is used by CLI and API. `POST /api/runs` accepts either file paths or base64
file payloads.

## Current scope and limitations

- v0.2 adds an automatic PyXtal candidate-generation baseline from
  composition (optional space group); manual CIF input remains available to
  the API but is no longer required in the browser.
- Projection ranking is a geometric/atomic-column baseline, not a full
  multislice STEM simulation.
- A single projection leaves depth/stacking ambiguity; tied candidates are
  reported as warnings.
- `pixel_size_angstrom` is required for quantitative 2D lattice matching.
- The automatic PyXtal baseline is a geometric candidate generator, not a
  learned bulk structure predictor; image pattern ranking is still approximate.
- SIREN receives an ideal candidate structure in this slice; producing an
  image-derived **observed** 3D structure for SIREN remains the next major
  reconstruction step.
- `abtem`, AutoMat, and STEM2Crystal model adapters are not integrated in this
  first slice.

Design: `docs/superpowers/specs/2026-12-26-defectscope-v1-design.md`.

## Free public deployment

For a zero-cost public demo without a VPS or custom domain, deploy the
Streamlit entry point on Streamlit Community Cloud:

- Repository: public GitHub repo containing this project
- Main file: `app.py`
- Requirements: `requirements.txt`
- URL: a free `*.streamlit.app` address

Google/GitHub login at https://share.streamlit.io is required; no credit card
is required for public apps. The app runs the same `defectscope.pipeline`
backend and includes the bundled synthetic bulk example.
