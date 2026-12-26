"""Validation tools: thermal null control and reference-based scoring.

Both are ordinary library classes returning dictionaries.  The CLI is the
only place that prints; this module never does.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .detector import StructuralAnomalyDetector

reference_columns = [
    "species", "x", "y", "z", "id", "reference_id", "site_index",
    "site_id", "orbit", "host_site_id", "host_orbit", "defect_code",
    "site_occupancy", "site_has_host", "distance_A",
    "boundary_reassigned", "antisite_candidate", "cross_sublattice_host",
    "reciprocal_exchange",
]


class ThermalNullControl:
    """Run the detector on a pristine/thermal snapshot; expect zero flags."""

    def __init__(
            self,
            input_path: Union[str, Path],
            elements: Optional[List[str]] = None,
            tag: str = "thermal-null",
            grid: int = 256,
            modes_grid: int = 96,
            format: Optional[str] = None,
            frame: int = -1,
            atom_style: Optional[str] = None,
            weight_by_element: bool = True,
    ) -> None:
        self.input_path = Path(input_path)
        self.detector = StructuralAnomalyDetector(
            input_path=self.input_path,
            elements=elements,
            tag=tag,
            grid=grid,
            modes_grid=modes_grid,
            format=format,
            frame=frame,
            atom_style=atom_style,
            weight_by_element=weight_by_element,
        )
        self.summary: Optional[Dict[str, Any]] = None
        self.total_flags: int = 0

    def run(self) -> Dict[str, Any]:
        self.detector.load_snapshot()
        self.detector.detect_anomalies()
        self.summary = self.detector.build_summary()
        self.summary["output"] = None
        self.total_flags = int(sum(
            channel["flags"] for channel in self.summary["channels"]))
        return dict(
            summary=self.summary,
            total_channel_flags=self.total_flags,
            passed=self.total_flags == 0,
        )


class ReferenceEvaluator:
    """Score the detector against a labeled reference XYZ.

    The reference uses ``X`` markers for vacancy sites and ``defect_code``
    column 12 for displaced atoms.  It is used only for scoring, never by
    the detector.
    """

    def __init__(
            self,
            input_path: Union[str, Path],
            reference_path: Union[str, Path],
            elements: Optional[List[str]] = None,
            site_tolerance: float = 0.15,
            format: Optional[str] = None,
            frame: int = -1,
            atom_style: Optional[str] = None,
            weight_by_element: bool = True,
    ) -> None:
        self.input_path = Path(input_path)
        self.reference_path = Path(reference_path)
        self.site_tolerance = site_tolerance
        self.detector = StructuralAnomalyDetector(
            input_path=self.input_path,
            elements=elements,
            tag=self.input_path.stem,
            format=format,
            frame=frame,
            atom_style=atom_style,
            weight_by_element=weight_by_element,
        )
        self.reference: Optional[pd.DataFrame] = None
        self.x_positions: Optional[np.ndarray] = None
        self.reference_ids: Optional[np.ndarray] = None
        self.reference_codes: Optional[np.ndarray] = None
        self.results: Optional[Dict[str, Any]] = None

    @staticmethod
    def _precision_recall(
            flag: np.ndarray,
            truth: np.ndarray,
    ) -> Dict[str, float]:
        flag = np.asarray(flag, dtype=bool)
        truth = np.asarray(truth, dtype=bool)
        true_positive = int((flag & truth).sum())
        false_positive = int((flag & ~truth).sum())
        false_negative = int((~flag & truth).sum())
        return {
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "flags": int(flag.sum()),
            "precision": true_positive / max(1, true_positive + false_positive),
            "recall": true_positive / max(1, true_positive + false_negative),
        }

    def load_reference(self) -> pd.DataFrame:
        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"reference file not found: {self.reference_path}")
        self.reference = pd.read_csv(
            self.reference_path, sep=r"\s+", skiprows=2,
            names=reference_columns)
        self.x_positions = self.reference[
            self.reference.species == "X"
        ][["x", "y", "z"]].to_numpy(float)
        self.reference_ids, self.reference_codes = read_ref_atoms(
            self.reference_path)
        return self.reference

    def run_detection(self) -> Dict[str, Any]:
        self.detector.load_snapshot()
        return self.detector.detect_anomalies()

    def score(self) -> Dict[str, Any]:
        if self.detector.detection is None:
            self.run_detection()
        if self.reference is None:
            self.load_reference()
        result = self.detector.detection
        channels = self.detector.channels
        ids = self.detector.ids
        positions = self.detector.positions
        box = self.detector.structure.box
        sites = result["res"]["sites"]["sites"]
        occupancy = result["g"]["occ"]

        distances, site_indices = box.query_against(
            sites, self.x_positions, k=1)
        site_truth = np.zeros(len(sites), dtype=bool)
        site_truth[np.unique(site_indices)] = True
        atom_truth = np.isin(ids, self.reference_ids[self.reference_codes == 2])

        site_rows = {
            "d_site": self._precision_recall(
                channels["d_site"]["flag"], site_truth),
            "occupancy": self._precision_recall(
                occupancy["counts"] == 0, site_truth),
        }
        site_rows["union"] = self._precision_recall(
            np.asarray(channels["d_site"]["flag"], bool)
            | (occupancy["counts"] == 0),
            site_truth,
        )

        atom_rows: Dict[str, Dict[str, float]] = {}
        core = np.zeros(len(positions), dtype=bool)
        for name in StructuralAnomalyDetector.atom_channels:
            flag = np.asarray(channels[name]["flag"], bool)
            atom_rows[name] = self._precision_recall(flag, atom_truth)
            core |= flag
        atom_rows["union"] = self._precision_recall(core, atom_truth)
        region_flag = self.detector.region_flag
        if region_flag is not None:
            for name in StructuralAnomalyDetector.region_channels:
                atom_rows[name] = self._precision_recall(
                    channels[name]["flag"], atom_truth)
            atom_rows["region"] = self._precision_recall(
                region_flag, atom_truth)
            atom_rows["all"] = self._precision_recall(
                core | region_flag, atom_truth)

        false_positive = core & ~atom_truth
        fp_context: Dict[str, List[float]] = {}
        if false_positive.any() and atom_truth.any():
            nearest, _ = box.query_against(
                positions[atom_truth], positions[false_positive], k=1)
            fp_context["nearest_code2_A"] = np.quantile(
                nearest, [0, 0.5, 0.9, 1]).tolist()

        labels = self.reference[
            self.reference.species != "X"
        ].set_index("id")
        if false_positive.any():
            distance = labels.reindex(
                ids[false_positive])["distance_A"].to_numpy(float)
            distance = distance[np.isfinite(distance)]
            all_distance = labels["distance_A"].to_numpy(float)
            if len(distance):
                percentile = (
                    np.searchsorted(np.sort(all_distance), distance)
                    / len(all_distance)
                )
                fp_context["reference_distance_A"] = np.quantile(
                    distance, [0, 0.5, 0.9, 1]).tolist()
                fp_context["reference_distance_percentile"] = np.quantile(
                    percentile * 100, [0, 0.5, 0.9, 1]).tolist()

        self.results = {
            "input": str(self.input_path),
            "reference": str(self.reference_path),
            "n_atoms": int(len(positions)),
            "n_sites": int(len(sites)),
            "n_X": int(len(self.x_positions)),
            "n_gt_sites": int(site_truth.sum()),
            "n_code2": int(atom_truth.sum()),
            "max_X_to_site_A": float(distances.max()),
            "site_tolerance_A": float(self.site_tolerance),
            "site": site_rows,
            "atom": atom_rows,
            "fp_context": fp_context,
        }
        return self.results

    def run(self) -> Dict[str, Any]:
        self.load_reference()
        self.run_detection()
        return self.score()


def read_ref_atoms(
        path: Union[str, Path],
) -> tuple[np.ndarray, np.ndarray]:
    """Read ids and defect codes from the reference XYZ."""
    ids: List[int] = []
    codes: List[int] = []
    with open(path, "r", errors="replace") as handle:
        handle.readline()
        handle.readline()
        for line in handle:
            fields = line.split()
            if len(fields) >= 12 and fields[0] != "X":
                ids.append(int(fields[4]))
                codes.append(int(fields[11]))
    return np.array(ids, dtype=np.int64), np.array(codes, dtype=np.int64)
