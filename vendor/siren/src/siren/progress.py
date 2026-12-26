"""Small, quiet progress-bar adapter for long-running stages.

Progress is shown only on an interactive stderr; redirected logs, CI and test
captures stay clean.  Set ``SIREN_NO_PROGRESS=1`` to disable it explicitly.
"""
from __future__ import annotations

import os
import sys
from typing import Iterable, Optional, TypeVar

T = TypeVar("T")

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional UI dependency
    tqdm = None


def enabled() -> bool:
    if os.environ.get("SIREN_NO_PROGRESS", "").lower() in (
            "1", "true", "yes"):
        return False
    return tqdm is not None and bool(getattr(sys.stderr, "isatty", lambda: False)())


def iter(
        iterable: Iterable[T],
        *,
        total: Optional[int] = None,
        desc: Optional[str] = None,
        unit: str = "it",
        leave: bool = False,
):
    """Wrap an iterable with a professional tqdm bar when interactive."""
    if not enabled():
        return iterable
    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        dynamic_ncols=True,
        mininterval=0.15,
        file=sys.stderr,
        disable=False,
    )
