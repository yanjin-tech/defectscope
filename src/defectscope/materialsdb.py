"""Public OPTIMADE materials-database lookup by chemical formula.

The lookup is an internal reconstruction aid: it returns reference crystal
structures (not shown in the browser UI) used only to supply a species-aware
crystallographic basis for the image-derived observed structure.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Composition, Element, Lattice, Structure

OPTIMADE_ENDPOINTS: Tuple[Tuple[str, str], ...] = (
    ("materialsproject", "https://optimade.materialsproject.org/v1/structures"),
    ("oqmd", "https://oqmd.org/optimade/v1/structures"),
    ("nomad", "https://nomad-lab.eu/prod/v1/optimade/v1/structures"),
)

_RESPONSE_FIELDS = ",".join((
    "chemical_formula_reduced",
    "chemical_formula_descriptive",
    "elements",
    "nsites",
    "lattice_vectors",
    "cartesian_site_positions",
    "species_at_sites",
    "space_group_it_number",
    "space_group_symbol_hermann_mauguin",
))

_CACHE: Dict[Tuple[str, Optional[int]], Tuple[float, List["DatabaseStructure"]]] = {}
_CACHE_SECONDS = 600.0


@dataclass
class DatabaseStructure:
    id: str
    source: str
    structure: Structure
    formula: str
    space_group: Optional[int] = None
    raw_id: Optional[str] = None


def has_multiple_elements(
        composition: Optional[str],
        elements: Sequence[str],
) -> bool:
    if composition:
        try:
            return len(Composition(composition).elements) > 1
        except Exception:
            pass
    clean = {str(e).strip() for e in elements if str(e).strip()}
    return len(clean) > 1


def reduced_formula_alpha(composition: Optional[str],
                          elements: Sequence[str]) -> Optional[str]:
    """Return the alphabetically ordered reduced formula used by OPTIMADE."""
    comp = None
    if composition:
        try:
            comp = Composition(composition)
        except Exception:
            comp = None
    if comp is None:
        clean = [str(e).strip() for e in elements if str(e).strip()]
        if not clean:
            return None
        try:
            comp = Composition({Element(e): 1.0 for e in clean})
        except Exception:
            return None
    reduced_comp, _ = comp.get_reduced_composition_and_factor()
    reduced = reduced_comp.get_el_amt_dict()
    parts: List[str] = []
    for symbol in sorted(reduced.keys()):
        element = Element(symbol)
        amount = float(reduced[symbol])
        if abs(amount - round(amount)) < 1e-6:
            count = int(round(amount))
            if count == 1:
                parts.append(str(element.symbol))
            else:
                parts.append(f"{element.symbol}{count}")
        else:
            parts.append(f"{element.symbol}{amount:g}")
    return "".join(parts)


def _clean_species(value: Any) -> Optional[str]:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z]", "", text)
    if not text:
        return None
    if len(text) == 1:
        text = text.upper()
    else:
        text = text[0].upper() + text[1:].lower()
    try:
        return str(Element(text).symbol)
    except Exception:
        return None


def _structures_from_payload(
        payload: Dict[str, Any],
        source: str,
        target: Optional[Composition],
        space_group: Optional[int],
) -> List[DatabaseStructure]:
    rows: List[DatabaseStructure] = []
    data = payload.get("data")
    if not isinstance(data, list):
        return rows
    for item in data:
        if not isinstance(item, dict):
            continue
        attrs = item.get("attributes")
        if not isinstance(attrs, dict):
            continue
        try:
            lattice_vectors = attrs.get("lattice_vectors")
            positions = attrs.get("cartesian_site_positions")
            species_raw = attrs.get("species_at_sites")
            if not lattice_vectors or not positions or not species_raw:
                continue
            if len(positions) != len(species_raw):
                continue
            species = [_clean_species(s) for s in species_raw]
            if any(s is None for s in species):
                continue
            structure = Structure(
                Lattice(np.asarray(lattice_vectors, dtype=float)),
                species,
                np.asarray(positions, dtype=float),
                coords_are_cartesian=True,
            )
            if target is not None:
                try:
                    if structure.composition.reduced_composition != (
                            target.reduced_composition):
                        continue
                except Exception:
                    pass
            sg = attrs.get("space_group_it_number")
            try:
                sg_number = int(sg) if sg is not None else None
            except Exception:
                sg_number = None
            if (space_group is not None and sg_number is not None
                    and sg_number != int(space_group)):
                continue
            rows.append(DatabaseStructure(
                id=str(item.get("id", "")),
                source=source,
                structure=structure,
                formula=structure.composition.reduced_formula,
                space_group=sg_number,
                raw_id=str(item.get("id", "")),
            ))
        except Exception:
            continue
    return rows


def _fetch_endpoint(
        source: str,
        url: str,
        formula: str,
        page_limit: int,
        timeout: float,
) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode({
        "filter": f'chemical_formula_reduced="{formula}"',
        "page_limit": str(int(page_limit)),
        "response_fields": _RESPONSE_FIELDS,
    })
    request = urllib.request.Request(
        f"{url}?{params}",
        headers={
            "User-Agent": "DefectScope/0.3 (materials lookup)",
            "Accept": "application/json",
            "Cache-Control": "no-cache",
        },
    )
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        payload = json.loads(response.read().decode("utf-8", "ignore"))
    payload["_source"] = source
    return [payload]


def _dedupe_key(item: DatabaseStructure) -> Tuple:
    lat = np.round(np.asarray(item.structure.lattice.matrix, float), 2)
    frac = sorted(
        (str(site.specie.symbol), round(float(site.frac_coords[0]), 2),
         round(float(site.frac_coords[1]), 2),
         round(float(site.frac_coords[2]), 2))
        for site in item.structure
    )
    return (
        item.structure.composition.reduced_formula,
        int(len(item.structure)),
        lat.tobytes(),
        tuple(frac),
    )


def _query_all(
        formula: str,
        target: Optional[Composition],
        space_group: Optional[int],
        page_limit: int,
        timeout: float,
) -> List[DatabaseStructure]:
    collected: List[DatabaseStructure] = []
    with ThreadPoolExecutor(max_workers=len(OPTIMADE_ENDPOINTS)) as pool:
        futures = {
            pool.submit(_fetch_endpoint, source, url, formula, page_limit, timeout):
            source
            for source, url in OPTIMADE_ENDPOINTS
        }
        for future in as_completed(futures):
            source = futures[future]
            try:
                payloads = future.result()
            except Exception:
                continue
            for payload in payloads:
                collected.extend(_structures_from_payload(
                    payload, source, target, space_group))
    return collected


def search_structures(
        composition: Optional[str] = None,
        elements: Sequence[str] = (),
        *,
        space_group: Optional[int] = None,
        max_candidates: int = 12,
        page_limit: int = 8,
        timeout: float = 6.0,
) -> List[DatabaseStructure]:
    """Find reference crystal structures matching a chemical formula."""
    formula = reduced_formula_alpha(composition, elements)
    if not formula:
        return []
    key = (formula, int(space_group) if space_group else None)
    now = time.time()
    cached = _CACHE.get(key)
    if cached is not None and now - cached[0] < _CACHE_SECONDS:
        return list(cached[1])
    target: Optional[Composition] = None
    try:
        if composition:
            target = Composition(composition)
        elif elements:
            target = Composition(
                {Element(str(e).strip()): 1.0 for e in elements
                 if str(e).strip()})
    except Exception:
        target = None
    rows = _query_all(formula, target, space_group, page_limit, timeout)
    if not rows and space_group is not None:
        rows = _query_all(formula, target, None, page_limit, timeout)
    unique: List[DatabaseStructure] = []
    seen = set()
    # Prefer the curated Materials Project entries first, then OQMD/NOMAD.
    order = {name: index for index, (name, _) in enumerate(OPTIMADE_ENDPOINTS)}
    rows.sort(key=lambda item: (order.get(item.source, 99), len(item.structure)))
    for item in rows:
        key2 = _dedupe_key(item)
        if key2 in seen:
            continue
        seen.add(key2)
        unique.append(item)
        if len(unique) >= int(max_candidates):
            break
    _CACHE[key] = (now, unique)
    return list(unique)
