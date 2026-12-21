"""The particles of a run as it went, for the board to draw: the endpoints of the fit at the
steps kept of it, over the data and the endpoints of the truth, all in one plane.

The plane is that of the two principal directions of the data, fixed for the run; a point is
sent as its two coordinates there and, for an endpoint, its weight.  An endpoint is a path
from the origin, ``x ← x + s_l φ(x; θ)`` along the atoms it takes, made here in the space of
the data and projected after: right for the affine rule too.  Where a law has more endpoints
than ``MOST`` the heaviest are kept, level by level.

Nothing here uses JAX.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cascade.record.store import Store

__all__ = ["Motion", "View"]

type Reals = npt.NDArray[np.floating[Any]]

MOST = 1500
"""The endpoints sent of one law, the heaviest."""
DATA = 1000
"""The data sent, evenly taken from those fitted."""
FRAMES = 160
"""The steps sent of a run at most: every so many of those kept, and the last."""
LIGHT = 1e-4
"""An atom of less weight is left out of the endpoints."""


@dataclass(frozen=True)
class View:
    """The plane a run is drawn in."""

    centre: Reals
    """``(d,)``: the mean of the data."""
    basis: Reals
    """``(2, d)``: two orthonormal directions."""

    @classmethod
    def of(cls, data: Reals) -> View:
        """The two principal directions of ``data`` ``(N, d)``; in one dimension, it and
        nothing."""
        centre = data.mean(axis=0)
        turned = np.linalg.svd(data - centre, full_matrices=False)[2]
        basis = np.zeros((2, data.shape[1]))
        basis[: min(2, len(turned))] = turned[:2]
        return cls(centre, basis)

    def seen(self, points: Reals, weights: Reals | None = None) -> list[list[float]]:
        """``points`` ``(K, d)`` as their coordinates in the plane, each followed by its
        weight where they have weights."""
        flat = (points - self.centre) @ self.basis.T
        told = flat if weights is None else np.concatenate([flat, weights[:, None]], axis=1)
        return np.round(told, 4).tolist()


class Motion:
    """What the board draws of the runs of one store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.read: dict[Path, list[list[float]]] = {}
        """The endpoints of the fits kept, by file: a fit kept does not change."""

    @staticmethod
    def endpoints(arrays: Any, scales: Reals, d: int) -> tuple[Reals, Reals]:
        """The endpoints ``(K, d)`` of the law kept in ``arrays`` (``weights_l``, ``atoms_l``,
        an atom ``b`` or ``(b, vec A)``) and their weights, the heaviest ``MOST`` at most."""
        x, mass = np.zeros((1, d)), np.ones(1)
        for level, scale in enumerate(scales):
            if f"weights_{level}" not in arrays:
                break
            weights = np.asarray(arrays[f"weights_{level}"], float)
            atoms = np.asarray(arrays[f"atoms_{level}"], float)
            kept = weights > LIGHT
            offset = atoms[kept, :d][None]
            if atoms.shape[1] > d:
                maps = atoms[kept, d : d + d * d].reshape(-1, d, d)
                offset = offset + np.einsum("kij,pj->pki", maps, x)
            x = (x[:, None] + scale * offset).reshape(-1, d)
            mass = (mass[:, None] * weights[kept][None]).reshape(-1)
            if len(mass) > MOST:
                heaviest = np.argpartition(mass, -MOST)[-MOST:]
                x, mass = x[heaviest], mass[heaviest]
        return x, mass / mass.sum()

    def of(self, run_id: str) -> dict[str, Any] | None:
        """The data, the endpoints of the truth and those of the fit at the steps kept of the
        run, in its plane; ``None`` for a run with no scene kept."""
        folder = self.store.folder(run_id)
        if not (folder / "scene.npz").is_file():
            return None
        scene = np.load(folder / "scene.npz")
        data = np.asarray(scene["data"], float)
        scales, view = np.asarray(scene["scales"], float), View.of(data)
        fitted = np.asarray(self.store.fitted_scales(run_id) or scales, float)
        d = data.shape[1]
        kept = [row for row in self.store.snapshots(run_id) if row["seq"] >= 0]
        stride = max(1, -(-len(kept) // FRAMES))
        shown = kept[::stride] + (kept[-1:] if kept and (len(kept) - 1) % stride else [])
        frames: list[dict[str, Any]] = []
        for row in shown:
            path: Path = row["path"]
            if path not in self.read and path.is_file():
                self.read[path] = view.seen(*self.endpoints(np.load(path), fitted, d))
            if path in self.read:
                frames.append({"seq": row["seq"], "t": row["t"], "dots": self.read[path]})
        truth = view.seen(*self.endpoints(scene, scales, d)) if "weights_0" in scene else []
        return {
            "data": view.seen(data[:: max(1, len(data) // DATA)]),
            "truth": truth,
            "frames": frames,
        }
