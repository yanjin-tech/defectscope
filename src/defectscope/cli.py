"""Command-line entry point for DefectScope."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import RunRequest
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="defectscope",
        description="Bulk STEM image reconstruction front-end for SIREN")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the image -> candidate -> SIREN pipeline")
    run.add_argument("--image", required=True)
    run.add_argument("--pixel-size", type=float, default=None,
                     help="STEM pixel size in Angstrom/pixel")
    run.add_argument("--elements", nargs="+", default=[])
    run.add_argument("--composition", default=None)
    run.add_argument("--imaging-mode", default="HAADF")
    run.add_argument("--candidate", action="append", default=[],
                     help="candidate CIF/POSCAR/VASP path (repeatable)")
    run.add_argument("--library", default=None,
                     help="directory with candidate CIF/POSCAR/VASP files")
    run.add_argument("--zone-axes", nargs="*", default=[])
    run.add_argument("--no-siren", action="store_true")
    run.add_argument("--supercell", nargs=3, type=int, default=[2, 2, 2])
    run.add_argument("--output-root", default=None)
    run.set_defaults(handler=_command_run)

    serve = sub.add_parser("serve", help="run the minimal FastAPI browser/API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(handler=_command_serve)
    return parser


def _command_run(args: argparse.Namespace) -> int:
    request = RunRequest(
        image_path=args.image,
        pixel_size_angstrom=args.pixel_size,
        elements=args.elements,
        composition=args.composition,
        imaging_mode=args.imaging_mode,
        candidate_cifs=args.candidate,
        candidate_library=args.library,
        zone_axes=args.zone_axes,
        run_siren=not args.no_siren,
        siren_supercell=args.supercell,
        output_root=args.output_root,
    )
    result = run_pipeline(request, args.output_root)
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2, default=str))
    print(f"run_dir: {Path(result.artifacts.get('input_image', '')).parent.parent}")
    return 0


def _command_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("defectscope.service:app", host=args.host, port=args.port,
                reload=False)
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))
