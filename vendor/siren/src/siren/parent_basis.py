"""Parent-basis diagnostics for under-replicated lattice models.

This module is deliberately a model-selection layer, not a defect labeler.
It enumerates commensurate parent cells, fits the same ideal-site model, and
reports whether a smaller parent basis leaves a coherent unexplained
population.  No external reference, material descriptor or trained model is
used.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from . import fields, lattice, progress, sites, symmetry


def _mdl_bits(
        *,
        n_atoms: int,
        n_modes: int,
        n_defect_atoms: int,
        n_defect_objects: int,
        residual: np.ndarray,
        spacing: float,
) -> float:
    """Description length for a parent-basis + defect model.

    Positions are quantized on the snapshot's own first-shell scale.  No
    external scale or material parameter enters this score.
    """
    if n_atoms <= 0:
        return float("inf")
    position_bits = 3.0 * np.log2(n_atoms + 1.0) * (
        n_modes + n_defect_objects)
    residual_bits = n_atoms * np.log2(
        1.0 + float(np.median(residual)) / max(float(spacing), 1e-12))
    return float(position_bits + residual_bits)


def _fit_cell(
        pos: np.ndarray,
        types: np.ndarray,
        box,
        cell_matrix: np.ndarray,
        ncell: int,
        modes_grid: int = 32,
) -> Optional[Dict[str, Any]]:
    """Fit one parent candidate and return its residual population."""
    n_atoms = len(pos)
    n_modes = int(round(n_atoms / float(ncell)))
    if n_modes < 1 or n_modes >= n_atoms:
        return None
    try:
        mode_fractional = (np.linalg.solve(cell_matrix, pos.T).T) % 1.0
        raw, weights = lattice.find_modes(
            pos, cell_matrix, n_grid=modes_grid)
        raw, weights = sites._bulk_components(
            raw, weights, n_modes, n_atoms / float(n_modes))
        if len(raw) > n_modes:
            modes_array = sites._merge_to(
                raw, weights, cell_matrix, n_modes)
        elif len(raw) == n_modes:
            modes_array = raw
        else:
            return None
        mode_types, _ = lattice.mode_species(
            mode_fractional, types, modes_array, cell_matrix)
        result = dict(
            cell_matrix=cell_matrix,
            modes=modes_array,
            mtypes=mode_types,
            n_modes=n_modes,
            ncell=ncell,
            fit=0.0,
        )
        site_data = sites.build_sites(pos, types, result, box)
        site_data = sites.repair_assignment(
            pos, site_data, n_modes, box, k=8)
        residual = np.linalg.norm(site_data["u"], axis=1)
        floor = 1e-3 * float(fields.nn_scale(pos, box))
        bulk = residual <= floor
        defect_atoms = np.flatnonzero(~bulk)
        defect_objects = 0
        if len(defect_atoms) >= 2:
            found = fields.objects(
                (~bulk).astype(float), pos, box,
                fields.object_cutoff(pos, box), 0.5, min_size=1)
            defect_objects = len(found)
        spacing = max(float(fields.nn_scale(pos, box)), 1e-12)
        n_atoms = len(pos)
        mdl = _mdl_bits(
            n_atoms=n_atoms,
            n_modes=n_modes,
            n_defect_atoms=int((~bulk).sum()),
            n_defect_objects=defect_objects,
            residual=residual,
            spacing=spacing,
        )
        return dict(
            ncell=ncell,
            n_modes=n_modes,
            residual=residual,
            median=float(np.median(residual)),
            q90=float(np.quantile(residual, 0.9)),
            coverage=float(np.mean(bulk)),
            bulk_fraction=float(np.mean(bulk)),
            defect_atoms=int((~bulk).sum()),
            defect_objects=int(defect_objects),
            mdl=float(mdl),
        )
    except Exception:
        return None


def search(
        pos: np.ndarray,
        types: np.ndarray,
        box,
        selected_ncell: int,
        *,
        ncell_max: int = 8,
        max_atoms: int = 2000,
) -> Dict[str, Any]:
    """Report smaller-cell candidates for an under-replicated model.

    A parent candidate is retained only when its residual population has a
    bulk/defect split; a candidate with uniformly large residuals is not a
    parent.  The returned object is diagnostic and does not create defect
    codes.
    """
    if len(pos) > int(max_atoms):
        return {"status": "skipped", "reason": "atom-count guard"}
    cells = lattice.commensurate_cells(box, ncell_max=ncell_max)
    candidates: List[Dict[str, Any]] = []
    unique_cells: List[np.ndarray] = []
    cell_iter = progress.iter(
        cells, total=len(cells), desc="parent cells", unit="cell")
    for cell in cell_iter:
        ncell = int(cell["ncell"])
        if ncell <= int(selected_ncell):
            continue
        matrix = np.asarray(cell["cell_matrix"], dtype=float)
        if any(symmetry.equivalent_cells(matrix, other)
               for other in unique_cells):
            continue
        unique_cells.append(matrix)
        fit = _fit_cell(
            pos, types, box, matrix, ncell)
        if fit is None:
            continue
        # A useful parent leaves a bulk near zero.  The numerical floor is
        # the same local scale used by the detector; no material threshold.
        floor = 1e-3 * float(fields.nn_scale(pos, box))
        bulk = fit["residual"] <= floor
        if int(bulk.sum()) < max(3, len(pos) // 4):
            continue
        unexplained = fit["residual"] > floor
        candidates.append({
            "ncell": fit["ncell"],
            "n_modes": fit["n_modes"],
            "bulk_fraction": fit["bulk_fraction"],
            "unexplained": fit["defect_atoms"],
            "defect_objects": fit["defect_objects"],
            "mdl": fit["mdl"],
            "median_residual": fit["median"],
            "q90_residual": fit["q90"],
        })
    if not candidates:
        return {"status": "no_parent_candidate", "candidates": []}
    candidates.sort(key=lambda item: (
        item["mdl"], -item["bulk_fraction"], item["n_modes"]))
    return {
        "status": "parent_candidate",
        "candidates": candidates[:8],
    }
