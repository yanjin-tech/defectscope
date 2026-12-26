"""Image IO, normalisation and light preprocessing for STEM frames."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _as_gray(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 3:
        # Use the first three channels if present; otherwise first channel.
        arr = arr[..., :3].mean(axis=2) if arr.shape[2] >= 3 else arr[..., 0]
    return arr.astype(np.float32)


def normalize_image(array: np.ndarray) -> np.ndarray:
    arr = _as_gray(array)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(arr[finite], [1.0, 99.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.nanmin(arr[finite]))
        hi = float(np.nanmax(arr[finite]))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def load_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        arr = np.asarray(image)
    return normalize_image(arr)


def decode_image_base64(payload: str) -> np.ndarray:
    if "," in payload and payload.lstrip().startswith("data:"):
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as image:
        arr = np.asarray(image)
    return normalize_image(arr)


def save_png(path: str | Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = normalize_image(array)
    Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255.0)).save(path)


def preprocess_image(array: np.ndarray) -> np.ndarray:
    """Subtract broad background and denoise lightly, preserving columns."""
    arr = normalize_image(array)
    if arr.size == 0:
        return arr
    sigma_bg = max(3.0, min(arr.shape) / 20.0)
    background = gaussian_filter(arr, sigma=sigma_bg, mode="nearest")
    flat = arr - background
    flat = gaussian_filter(flat, sigma=0.6, mode="nearest")
    return normalize_image(flat)


def image_metrics(array: np.ndarray) -> Dict[str, Any]:
    arr = _as_gray(array)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
