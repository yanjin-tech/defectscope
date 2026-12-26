"""Periodic geometry for arbitrary triclinic cells.

The detector needs three primitive operations on a periodic cell:

* wrap Cartesian points into the cell,
* find the k nearest neighbours of every point (minimum image),
* find all pairs closer than a cutoff (minimum image).

For an orthorhombic cell these are delegated to
``scipy.spatial.cKDTree(..., boxsize=lengths)``, which is exact and fast.
For a triclinic cell the same tree is built on the primary points plus a thin
shell of periodic images; only atoms within the search radius of a cell face
are copied, so the number of images scales with the surface, not the volume.
No ASE neighbour list is used: on a dense 737k-atom snapshot ASE's list
materialises every pair and exhausts memory.
"""
from __future__ import annotations

import itertools
import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# A ghost-augmented tree larger than this is refused rather than silently
# consuming several GB.  The detector requires a periodic supercell; a cell
# this small relative to the search radius is not a meaningful input.
_max_augmented_points = 5_000_000


class PeriodicBox:
    """A 3D periodic cell with an origin and triclinic-aware queries."""

    def __init__(
            self,
            cell: np.ndarray,
            origin: Optional[np.ndarray] = None,
            pbc: Sequence[bool] = (True, True, True),
    ) -> None:
        cell = np.asarray(cell, dtype=float)
        if cell.shape != (3, 3):
            raise ValueError(f"cell must have shape (3, 3), got {cell.shape}")
        volume = float(np.linalg.det(cell))
        if abs(volume) < 1e-12:
            raise ValueError("cell is singular (zero volume)")
        self.cell = cell
        self.origin = (
            np.zeros(3, dtype=float)
            if origin is None else np.asarray(origin, dtype=float)
        )
        self.pbc = np.asarray(pbc, dtype=bool)
        if self.pbc.shape != (3,):
            raise ValueError("pbc must have three entries")
        self.inv_cell = np.linalg.inv(cell)
        self.lengths = np.linalg.norm(cell, axis=1)
        self.volume = abs(volume)
        # Perpendicular distance between the faces normal to each lattice
        # vector: h_i = 1 / |row i of inv(cell)|.
        self.heights = 1.0 / np.linalg.norm(self.inv_cell, axis=1)
        self.orthorhombic = bool(np.allclose(
            cell, np.diag(np.diag(cell)), atol=1e-10, rtol=0.0))

    # ------------------------------------------------------------------
    # coordinate transforms
    # ------------------------------------------------------------------
    def frac(self, x: np.ndarray) -> np.ndarray:
        """Cartesian -> fractional."""
        return (np.asarray(x, dtype=float) - self.origin) @ self.inv_cell

    def cart(self, f: np.ndarray) -> np.ndarray:
        """Fractional -> Cartesian."""
        return np.asarray(f, dtype=float) @ self.cell + self.origin

    def wrap_frac(self, f: np.ndarray) -> np.ndarray:
        """Wrap fractional coordinates into [0, 1), never returning exactly 1."""
        w = np.mod(np.asarray(f, dtype=float), 1.0)
        return np.minimum(w, np.nextafter(1.0, 0.0))

    def wrap(self, x: np.ndarray) -> np.ndarray:
        """Wrap Cartesian points into the cell."""
        x = np.asarray(x, dtype=float)
        if self.orthorhombic:
            w = (x - self.origin) % self.lengths
            # A tiny negative coordinate can round to exactly the box
            # length under ``%``; cKDTree(boxsize=...) rejects that value.
            w = np.where(w >= self.lengths, 0.0, w)
            return w + self.origin
        return self.cart(self.wrap_frac(self.frac(x)))

    def minimum_image(self, d: np.ndarray) -> np.ndarray:
        """Minimum-image Cartesian displacement.

        For a triclinic cell, rounding fractional coordinates componentwise
        is not enough: a skewed cell can have a closer image one lattice
        step away.  The 27 shifts around the rounded fractional vector are
        checked explicitly.  Physical cells (angles roughly 60-120 degrees)
        need no more than that; orthorhombic cells keep the exact one-step
        formula used by the original detector.
        """
        d = np.asarray(d, dtype=float)
        if self.orthorhombic:
            return d - np.rint(d / self.lengths) * self.lengths
        df = d @ self.inv_cell
        base = np.rint(df)
        best = None
        best_norm = None
        for shift in itertools.product((-1, 0, 1), repeat=3):
            candidate = (df - base - np.asarray(shift, dtype=float)) @ self.cell
            norm = np.einsum("...i,...i->...", candidate, candidate)
            if best is None:
                best = candidate
                best_norm = norm
            else:
                closer = norm < best_norm
                best = np.where(closer[..., None], candidate, best)
                best_norm = np.where(closer, norm, best_norm)
        return best

    def distance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Minimum-image distance between two Cartesian point sets."""
        return np.linalg.norm(self.minimum_image(np.asarray(a) - np.asarray(b)),
                              axis=-1)

    # ------------------------------------------------------------------
    # neighbour trees
    # ------------------------------------------------------------------
    def tree(
            self,
            points: np.ndarray,
            reach: Optional[float] = None,
            k: int = 1,
    ) -> "_PeriodicTree":
        if reach is None and not self.orthorhombic:
            reach = _default_reach(self, len(points), k)
        return _PeriodicTree(self, points, reach)

    def knn(self, points: np.ndarray, k: int,
            reach: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """k nearest *other* points, minimum image.

        Returns distances and indices with shape (N, k).  The point itself is
        excluded, matching the old ``cKDTree(boxsize=...)`` call sites that
        queried k+1 and sliced off the first column.
        """
        points = np.asarray(points, dtype=float)
        n = len(points)
        if n == 0:
            return np.zeros((0, k)), np.zeros((0, k), dtype=np.int64)
        return self.tree(points, reach=reach, k=k).knn(
            np.arange(n, dtype=np.int64), k)

    def knn_subset(
            self,
            points: np.ndarray,
            indices: np.ndarray,
            k: int,
            reach: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """k nearest *other* points for a subset of a fixed point set."""
        points = np.asarray(points, dtype=float)
        indices = np.asarray(indices, dtype=np.int64)
        if len(points) == 0:
            return np.zeros((len(indices), k)), np.zeros(
                (len(indices), k), dtype=np.int64)
        return self.tree(points, reach=reach, k=k).knn(indices, k)

    def query_against(
            self,
            tree_points: np.ndarray,
            query_points: np.ndarray,
            k: int = 1,
            reach: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """k nearest points of ``tree_points`` for every query point."""
        tree_points = np.asarray(tree_points, dtype=float)
        query_points = np.asarray(query_points, dtype=float)
        if len(tree_points) == 0:
            raise ValueError("cannot query an empty point set")
        if self.orthorhombic:
            tree = cKDTree(
                self.wrap(tree_points) - self.origin, boxsize=self.lengths)
            d, idx = tree.query(
                self.wrap(query_points) - self.origin, k=k)
            if k == 1:
                return d.reshape(-1), idx.reshape(-1)
            return d, idx
        if reach is None:
            reach = _default_reach(self, len(tree_points), max(1, k))
        for _ in range(3):
            tree = _PeriodicTree(self, tree_points, reach=reach)
            d, idx = tree.query(query_points, k=k)
            if not np.any(idx < 0):
                if k == 1:
                    return d.reshape(-1), idx.reshape(-1)
                return d, idx
            reach *= 1.6
            logger.debug("triclinic query_against: increasing reach to %.3f",
                         reach)
        raise ValueError(
            "could not find neighbours in the triclinic periodic cell"
        )

    def pairs(self, points: np.ndarray, cutoff: float) -> np.ndarray:
        """All pairs closer than ``cutoff`` (N, 2) integer array."""
        points = np.asarray(points, dtype=float)
        if len(points) < 2:
            return np.zeros((0, 2), dtype=np.int64)
        tree = _PeriodicTree(self, points, reach=cutoff)
        return tree.query_pairs(cutoff)


class _PeriodicTree:
    """A KDTree over primary points plus periodic surface images."""

    def __init__(
            self,
            box: PeriodicBox,
            points: np.ndarray,
            reach: Optional[float] = None,
    ) -> None:
        self.box = box
        self.points = np.asarray(points, dtype=float)
        self.n = len(self.points)
        self.triclinic = not box.orthorhombic
        if not self.triclinic:
            # cKDTree(boxsize=...) expects coordinates in [0, L); shift the
            # cell origin away so a nonzero/negative origin cannot corrupt
            # the periodic image arithmetic.
            self.tree = cKDTree(
                box.wrap(self.points) - box.origin, boxsize=box.lengths)
            self.owner = np.arange(self.n, dtype=np.int64)
        else:
            if reach is None:
                reach = _default_reach(box, self.n, 1)
            augmented, owner = _augment(box, self.points, reach)
            self.tree = cKDTree(augmented)
            self.owner = owner

    def query(
            self,
            query_points: np.ndarray,
            k: int,
            exclude_self: bool = False,
            self_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        query_points = np.asarray(query_points, dtype=float)
        if not self.triclinic:
            kq = min(k + (1 if exclude_self else 0), self.n)
            d, idx = self.tree.query(
                self.box.wrap(query_points) - self.box.origin, k=kq)
            if d.ndim == 1:
                d = d[:, None]
                idx = idx[:, None]
            if not exclude_self:
                return d, idx
            if self_indices is None:
                self_indices = np.arange(len(query_points), dtype=np.int64)
            self_indices = np.asarray(self_indices, dtype=np.int64)
            out_d = np.full((len(query_points), k), np.inf)
            out_i = np.full((len(query_points), k), -1, dtype=np.int64)
            for row in range(len(query_points)):
                keep = idx[row] != self_indices[row]
                kept_d = d[row][keep][:k]
                kept_i = idx[row][keep][:k]
                out_d[row, :len(kept_i)] = kept_d
                out_i[row, :len(kept_i)] = kept_i
            return out_d, out_i
        kq = min(k + 8, len(self.owner))
        d, idx = self.tree.query(self.box.wrap(query_points), k=kq)
        if kq == 1:
            d = d[:, None]
            idx = idx[:, None]
        own = self.owner[idx]
        if exclude_self:
            if self_indices is None:
                self_index = np.arange(len(query_points), dtype=np.int64)
            else:
                self_index = np.asarray(self_indices, dtype=np.int64)
            valid = own != self_index[:, None]
        else:
            self_index = None
            valid = np.ones_like(own, dtype=bool)
        out_d = np.full((len(query_points), k), np.inf)
        out_i = np.full((len(query_points), k), -1, dtype=np.int64)
        cumulative = np.cumsum(valid, axis=1)
        take = valid & (cumulative <= k)
        rows, cols = np.nonzero(take)
        if len(rows):
            columns = cumulative[rows, cols] - 1
            out_d[rows, columns] = d[rows, cols]
            out_i[rows, columns] = own[rows, cols]
        # A primary point and its own periodic image can both appear.  Keep
        # the first occurrence of every owner.  Most rows have no duplicates;
        # only the few surface rows need a Python fallback.
        ordered = np.sort(out_i, axis=1)
        duplicate = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
        for row in np.flatnonzero(duplicate.any(axis=1)):
            seen = set()
            distances: List[float] = []
            indices: List[int] = []
            for col in range(kq):
                if not valid[row, col]:
                    continue
                owner = int(own[row, col])
                if owner in seen:
                    continue
                seen.add(owner)
                distances.append(float(d[row, col]))
                indices.append(owner)
                if len(indices) == k:
                    break
            out_d[row] = np.inf
            out_i[row] = -1
            if indices:
                out_d[row, :len(indices)] = distances
                out_i[row, :len(indices)] = indices
        # Periodic images of one owner can crowd the first kq candidates in
        # a thin cell (for example a 2D sheet with a short out-of-plane
        # period).  Retry only the rows that still lack neighbours with a
        # wider candidate window.
        missing_rows = np.flatnonzero((out_i < 0).any(axis=1))
        while len(missing_rows) and kq < len(self.owner):
            kq = min(len(self.owner), max(kq + 1, 2 * kq))
            d2, idx2 = self.tree.query(
                self.box.wrap(query_points[missing_rows]), k=kq)
            if kq == 1:
                d2 = d2[:, None]
                idx2 = idx2[:, None]
            own2 = self.owner[idx2]
            for local_row, row in enumerate(missing_rows):
                if exclude_self:
                    ok = own2[local_row] != self_index[int(row)]
                else:
                    ok = np.ones(len(own2[local_row]), dtype=bool)
                seen = set()
                distances = []
                indices = []
                for col in np.flatnonzero(ok):
                    owner = int(own2[local_row, col])
                    if owner in seen:
                        continue
                    seen.add(owner)
                    distances.append(float(d2[local_row, col]))
                    indices.append(owner)
                    if len(indices) == k:
                        break
                out_d[row] = np.inf
                out_i[row] = -1
                if indices:
                    out_d[row, :len(indices)] = distances
                    out_i[row, :len(indices)] = indices
            missing_rows = missing_rows[(out_i[missing_rows] < 0).any(axis=1)]
        return out_d, out_i

    def knn(
            self,
            indices: np.ndarray,
            k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """k nearest other points for the given primary-point indices."""
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return np.zeros((0, k)), np.zeros((0, k), dtype=np.int64)
        if not self.triclinic:
            d, idx = self.tree.query(
                self.box.wrap(self.points[indices]) - self.box.origin,
                k=min(k + 1, self.n))
            return d[:, 1:], idx[:, 1:]
        return self.query(
            self.points[indices], k, exclude_self=True, self_indices=indices)

    def query_pairs(self, cutoff: float) -> np.ndarray:
        pairs = self.tree.query_pairs(cutoff, output_type="ndarray")
        if not self.triclinic:
            return pairs.astype(np.int64, copy=False)
        if len(pairs) == 0:
            return np.zeros((0, 2), dtype=np.int64)
        a = self.owner[pairs[:, 0]]
        b = self.owner[pairs[:, 1]]
        keep = a != b
        a, b = a[keep], b[keep]
        low = np.minimum(a, b)
        high = np.maximum(a, b)
        return np.unique(np.stack([low, high], axis=1), axis=0)

    def query_ball_point(
            self,
            query_points: np.ndarray,
            radius: float,
            exclude_self: bool = False,
    ) -> List[np.ndarray]:
        if not self.triclinic:
            hit = self.tree.query_ball_point(
                self.box.wrap(query_points) - self.box.origin, radius)
            if exclude_self:
                for i, ids in enumerate(hit):
                    hit[i] = np.asarray(
                        [j for j in ids if int(j) != i], dtype=np.int64)
            return hit
        hit = self.tree.query_ball_point(self.box.wrap(query_points), radius)
        out: List[np.ndarray] = []
        for i, ids in enumerate(hit):
            owner = np.unique(self.owner[np.asarray(ids, dtype=np.int64)])
            if exclude_self:
                owner = owner[owner != i]
            out.append(owner)
        return out


def _default_reach(box: PeriodicBox, n: int, k: int) -> float:
    """A generous search radius derived from the number density.

    This is a numerical search radius, not a detection threshold.  It is
    large enough for the k-th neighbour in a dense crystal and is widened
    automatically when the query comes up short.
    """
    spacing = (box.volume / max(n, 1)) ** (1.0 / 3.0)
    return float(max(3.0, 2.0 * max(k, 1) ** (1.0 / 3.0)) * spacing)


def _augment(
        box: PeriodicBox,
        points: np.ndarray,
        reach: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Primary points plus the periodic images that can be within ``reach``.

    For a normal supercell the thickness of the copied shell is small, so only
    atoms near a face are duplicated.  If the cell itself is comparable to the
    search radius, the whole cell is replicated over the required image range.
    """
    n = len(points)
    fractional = box.wrap_frac(box.frac(points))
    image_range = np.ceil(reach / box.heights).astype(int)
    if image_range.max() <= 1:
        thickness = np.minimum(reach / box.heights, 0.5)
        shifts = [
            shift for shift in itertools.product((-1, 0, 1), repeat=3)
            if any(shift)
        ]
        fractional_parts = [fractional]
        owner_parts = [np.arange(n, dtype=np.int64)]
        for shift in shifts:
            mask = np.ones(n, dtype=bool)
            for axis, step in enumerate(shift):
                if step == 1:
                    mask &= fractional[:, axis] < thickness[axis]
                elif step == -1:
                    mask &= fractional[:, axis] > 1.0 - thickness[axis]
            if mask.any():
                fractional_parts.append(
                    fractional[mask] + np.asarray(shift, dtype=float))
                owner_parts.append(np.flatnonzero(mask).astype(np.int64))
        augmented = box.cart(np.vstack(fractional_parts))
        owner = np.concatenate(owner_parts)
        if len(augmented) > _max_augmented_points:
            raise ValueError(
                f"triclinic periodic image shell has {len(augmented)} points "
                f"(limit {_max_augmented_points}); use a larger supercell"
            )
        return augmented, owner

    ranges = [range(-int(m), int(m) + 1) for m in image_range]
    shifts = list(itertools.product(*ranges))
    if n * len(shifts) > _max_augmented_points:
        raise ValueError(
            f"triclinic cell is too small for a {reach:.3f} A search radius: "
            f"{n} atoms x {len(shifts)} images exceeds the image limit; "
            "use a larger supercell"
        )
    augmented = np.concatenate([
        box.cart(fractional + np.asarray(shift, dtype=float))
        for shift in shifts
    ])
    owner = np.tile(np.arange(n, dtype=np.int64), len(shifts))
    return augmented, owner
