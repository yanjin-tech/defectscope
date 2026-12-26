"""Command-line interface.

This is the only module that prints.  Every other module is silent and
returns dictionaries.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import lattice as lattice_module
from . import resources
from . import sites
from .detector import StructuralAnomalyDetector
from .structure import read_structure, supercell_repeats
from .trajectory import write_annotated_trajectory
from .tools import ReferenceEvaluator, ThermalNullControl


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="structure file")
    parser.add_argument(
        "--format", default=None,
        help="format override: vasp, cif, xyz, lammps-data, lammps-dump-text")
    parser.add_argument(
        "--frame", type=int, default=-1,
        help="frame index for multi-frame inputs (default: last)")
    parser.add_argument(
        "--elements", nargs="+", default=None,
        help="optional override for a LAMMPS data/dump file without masses "
             "or symbols, in sorted atom-type order, e.g. Ga O; the file's "
             "own symbols/masses are used when this list is omitted or its "
             "length does not match the atom types")
    parser.add_argument(
        "--atom-style", default=None,
        help="LAMMPS data atom style override")
    parser.add_argument(
        "--uniform-weights", action="store_true",
        help="use uniform structure-factor weights (purely geometric)")
    parser.add_argument(
        "--unwrap-images", action="store_true",
        help="apply LAMMPS image flags when reading data")
    parser.add_argument(
        "-v", "--verbose", action="count", default=0,
        help="increase logging verbosity (-v info is the default, "
             "-vv debug)")


def _add_supercell_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--auto-supercell", action="store_true",
        help=(
            "expand the snapshot to at least --min-atoms before analysis; "
            "the output then describes the expanded snapshot"))
    parser.add_argument(
        "--min-atoms", type=int, default=6000,
        help=(
            "atom-count target for --auto-supercell (default: 6000, above "
            "the 5000-point bulk used by the tail fit)"))
    parser.add_argument(
        "--min-repeats", type=int, default=1,
        help=(
            "minimum repeats along every axis for --auto-supercell "
            "(default: 1; 2 guarantees a resolvable superlattice)"))
    parser.add_argument(
        "--supercell", nargs=3, type=int, metavar=("NA", "NB", "NC"),
        default=None,
        help="explicit repeat factors; overrides --auto-supercell")


def _configure_logging(verbose: int) -> None:
    level = logging.WARNING
    if verbose >= 1:
        level = logging.INFO
    if verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level, format="%(levelname)s %(name)s: %(message)s")


def _print_reference_report(results: dict, site_tolerance: float) -> None:
    print(f"input     : {results['input']}")
    print(f"reference : {results['reference']}")
    print(
        f"atoms={results['n_atoms']} sites={results['n_sites']} "
        f"X={results['n_X']} GT sites={results['n_gt_sites']} "
        f"code-2 atoms={results['n_code2']}")
    if results["max_X_to_site_A"] > site_tolerance:
        print(
            f"WARNING: max X marker -> inferred site = "
            f"{results['max_X_to_site_A']:.3f} A > {site_tolerance} A; "
            f"reference alignment is poor")
    print("\n=== site level (GT = X vacancy markers) ===")
    print(
        f"{'channel':10s} {'sites':>6s} {'TP':>5s} {'FP':>4s} {'FN':>4s} "
        f"{'precision':>9s} {'recall':>7s}")
    for name, metrics in results["site"].items():
        print(
            f"{name:10s} {metrics['flags']:6d} {metrics['tp']:5d} "
            f"{metrics['fp']:4d} {metrics['fn']:4d} "
            f"{metrics['precision']:9.3f} {metrics['recall']:7.3f}")
    print("\n=== atom level (GT = defect_code 2) ===")
    print(
        f"{'channel':10s} {'flags':>6s} {'TP':>5s} {'FP':>4s} {'FN':>4s} "
        f"{'precision':>9s} {'recall':>7s}")
    for name, metrics in results["atom"].items():
        print(
            f"{name:10s} {metrics['flags']:6d} {metrics['tp']:5d} "
            f"{metrics['fp']:4d} {metrics['fn']:4d} "
            f"{metrics['precision']:9.3f} {metrics['recall']:7.3f}")
    context = results["fp_context"]
    if context:
        print("\n=== flagged non-GT atoms (union) ===")
        if "nearest_code2_A" in context:
            quantiles = context["nearest_code2_A"]
            print(
                f"nearest code-2 atom (A) p0/p50/p90/max: "
                f"{quantiles[0]:.3f}/{quantiles[1]:.3f}/"
                f"{quantiles[2]:.3f}/{quantiles[3]:.3f}")
        if "reference_distance_A" in context:
            quantiles = context["reference_distance_A"]
            print(
                f"reference |u| (A) p0/p50/p90/max: "
                f"{quantiles[0]:.3f}/{quantiles[1]:.3f}/"
                f"{quantiles[2]:.3f}/{quantiles[3]:.3f}")
            quantiles = context["reference_distance_percentile"]
            print(
                f"|u| percentile p0/p50/p90/max: "
                f"{quantiles[0]:.2f}/{quantiles[1]:.2f}/"
                f"{quantiles[2]:.2f}/{quantiles[3]:.2f}")


def _command_detect(arguments: argparse.Namespace) -> int:
    if arguments.all_frames:
        output = arguments.output
        if output is None:
            output = str(Path(arguments.input).with_name(
                Path(arguments.input).stem + "_anomaly.xyz"))
        summaries = write_annotated_trajectory(
            arguments.input,
            output,
            format=arguments.format,
            elements=arguments.elements,
            atom_style=arguments.atom_style,
            unwrap_images=arguments.unwrap_images,
            temporal=not arguments.no_temporal,
            write_ghosts=not arguments.no_ghosts,
            write_regions=not arguments.no_regions,
            weight_by_element=not arguments.uniform_weights,
            auto_supercell=arguments.auto_supercell,
            supercell=arguments.supercell,
            min_atoms=arguments.min_atoms,
            min_repeats=arguments.min_repeats,
        )
        print(f"frames: {len(summaries)}")
        for index, summary in enumerate(summaries):
            temporal = summary.get("temporal_suppressed")
            extra = (
                f" temporal_suppressed={temporal:,}"
                if temporal else "")
            print(
                f"  {index}: atoms={summary['n_atoms']:,} "
                f"anomalous={summary['n_atom_flags_all']:,} "
                f"ghosts={summary['n_ghosts']:,}{extra}")
        print(f"output: {output}")
        if arguments.json is not None:
            path = Path(arguments.json)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as handle:
                json.dump(
                    {"input": arguments.input, "output": output,
                     "frames": summaries},
                    handle, indent=2, ensure_ascii=False)
            print(f"Saved: {path}")
        return 0
    detector = StructuralAnomalyDetector(
        input_path=arguments.input,
        output_path=arguments.output,
        format=arguments.format,
        frame=arguments.frame,
        elements=arguments.elements,
        atom_style=arguments.atom_style,
        write_ghosts=not arguments.no_ghosts,
        write_regions=not arguments.no_regions,
        weight_by_element=not arguments.uniform_weights,
        unwrap_images=arguments.unwrap_images,
        auto_supercell=arguments.auto_supercell,
        supercell=arguments.supercell,
        min_atoms=arguments.min_atoms,
        min_repeats=arguments.min_repeats,
    )
    summary = detector.run()
    detector.write_summary(
        report_path=arguments.report,
        json_path=arguments.json,
        summary=summary,
    )
    print(detector.report_text(summary))
    return 0


def _command_null(arguments: argparse.Namespace) -> int:
    control = ThermalNullControl(
        input_path=arguments.input,
        elements=arguments.elements,
        format=arguments.format,
        frame=arguments.frame,
        atom_style=arguments.atom_style,
        weight_by_element=not arguments.uniform_weights,
    )
    result = control.run()
    print(control.detector.report_text(result["summary"]))
    print(
        f"\nnull control: total channel flags = "
        f"{result['total_channel_flags']}, "
        f"atom flags = {result['summary']['n_atom_flags']}, "
        f"ghosts = {result['summary']['n_ghosts']}")
    if result["passed"]:
        print("NULL CONTROL PASSED: no channel flagged anything")
        status = 0
    else:
        print("NULL CONTROL FAILED: at least one channel flagged something")
        status = 1
    if arguments.json is not None:
        path = Path(arguments.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        print(f"Saved: {path}")
    return status


def _command_score(arguments: argparse.Namespace) -> int:
    evaluator = ReferenceEvaluator(
        input_path=arguments.input,
        reference_path=arguments.reference,
        elements=arguments.elements,
        site_tolerance=arguments.site_tolerance,
        format=arguments.format,
        frame=arguments.frame,
        atom_style=arguments.atom_style,
        weight_by_element=not arguments.uniform_weights,
    )
    results = evaluator.run()
    _print_reference_report(results, arguments.site_tolerance)
    if arguments.json is not None:
        path = Path(arguments.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
        print(f"\nSaved: {path}")
    return 0


def _command_lattice(arguments: argparse.Namespace) -> int:
    structure = read_structure(
        arguments.input,
        format=arguments.format,
        frame=arguments.frame,
        elements=arguments.elements,
        atom_style=arguments.atom_style,
        unwrap_images=arguments.unwrap_images,
    )
    repeats = (1, 1, 1)
    if arguments.supercell is not None:
        repeats = tuple(int(value) for value in arguments.supercell)
    elif arguments.auto_supercell:
        repeats = supercell_repeats(
            structure.cell_lengths, structure.n_atoms,
            min_atoms=arguments.min_atoms,
            min_repeats=arguments.min_repeats)
    n_atoms_input = structure.n_atoms
    if repeats != (1, 1, 1):
        structure = structure.expanded(repeats)
    weights = None
    if not arguments.uniform_weights and np.all(structure.numbers > 0):
        weights = structure.numbers.astype(float)
    result = sites.discover(
        structure.positions, structure.types, structure.box,
        weights=weights)
    parameters = lattice_module.lattice_params(result["cell_matrix"])
    cell = structure.box.cell
    frame_label = "-" if structure.frame is None else structure.frame
    print(f"input    : {structure.source}")
    print(f"format   : {structure.format}  frame {frame_label}")
    print(f"atoms    : {structure.n_atoms}")
    if repeats != (1, 1, 1):
        print(
            f"supercell: {repeats[0]} x {repeats[1]} x {repeats[2]}   "
            f"({n_atoms_input} -> {structure.n_atoms} atoms)")
    print(
        "cell     : "
        + " ".join(f"{value:.6f}" for value in cell.ravel()))
    print(
        f"a b c    : {parameters[0]:.6f} {parameters[1]:.6f} "
        f"{parameters[2]:.6f} A")
    print(
        f"alpha beta gamma : {parameters[3]:.4f} {parameters[4]:.4f} "
        f"{parameters[5]:.4f} deg")
    print(
        f"basis modes: {result['n_modes']}   "
        f"cells in box: {result['ncell']}   fit: {result['fit']:.4f}")
    for index, mode in enumerate(result["modes"]):
        print(
            f"  mode {index}: {mode[0]:.5f} {mode[1]:.5f} "
            f"{mode[2]:.5f}")

    site_data = sites.build_sites(
        structure.positions, structure.types, result, structure.box)
    print(f"ideal sites: {len(site_data['sites'])}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="siren",
        description=(
            "Reference-free crystal structural-anomaly detector. "
            "Reads VASP/CIF/XYZ/LAMMPS data/dump, including triclinic cells."))
    subparsers = parser.add_subparsers(dest="command", required=True)

    detect = subparsers.add_parser(
        "detect", help="detect anomalies and write an extxyz file")
    _add_input_arguments(detect)
    _add_supercell_arguments(detect)
    detect.add_argument("-o", "--output", default=None)
    detect.add_argument(
        "--all-frames", action="store_true",
        help="process every frame of a multi-frame XYZ/dump input and "
             "write one annotated multi-frame extxyz")
    detect.add_argument(
        "--no-temporal", action="store_true",
        help="in --all-frames mode, keep one-frame labels instead of "
             "suppressing atoms not flagged in an adjacent frame")
    detect.add_argument(
        "--no-ghosts", action="store_true",
        help="do not write Va markers at empty ideal sites")
    detect.add_argument(
        "--no-regions", action="store_true",
        help="do not write extended-defect codes; keep only defect_code 0/1 "
             "(lattice/point)")
    detect.add_argument("--report", default=None)
    detect.add_argument("--json", default=None)
    detect.set_defaults(handler=_command_detect)

    null = subparsers.add_parser(
        "null", help="thermal null control: expect zero flags")
    _add_input_arguments(null)
    null.add_argument("--json", default=None)
    null.set_defaults(handler=_command_null)

    score = subparsers.add_parser(
        "score", help="score against a labeled reference XYZ")
    _add_input_arguments(score)
    score.add_argument("reference", help="reference XYZ with X markers")
    score.add_argument("--site-tolerance", type=float, default=0.15)
    score.add_argument("--json", default=None)
    score.set_defaults(handler=_command_score)

    lattice_parser = subparsers.add_parser(
        "lattice", help="print the discovered lattice and basis modes")
    _add_input_arguments(lattice_parser)
    _add_supercell_arguments(lattice_parser)
    lattice_parser.set_defaults(handler=_command_lattice)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    _configure_logging(arguments.verbose)
    resources.apply()
    try:
        return int(arguments.handler(arguments))
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
