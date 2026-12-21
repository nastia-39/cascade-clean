"""The atoms of every level that are apart, at the steps kept of a run: what the board plots
against the cooling.

Atoms that start together stay together until the kernel can tell their data apart, so the
atoms a fit has (``alive``) say little of it; those that are apart at ``t``
(``cascade.record.joined``, the rule a chain makes atoms one by) say how far it has
branched.

Nothing here uses JAX.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cascade.record.joined import Joined
from cascade.record.store import Store

__all__ = ["Distinct"]


class Distinct:
    """The atoms apart of the runs of one store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.read: dict[tuple[Path, float], list[int]] = {}
        """The atoms apart of the fits kept, by file and rule: a fit kept does not change."""

    @staticmethod
    def counted(arrays: Any, scales: Any, t: float, joined: Joined) -> list[int]:
        """The atoms apart of every level of the fit kept in ``arrays`` (``weights_l``,
        ``atoms_l``), at ``t``."""
        depth = sum(1 for name in arrays if name.startswith("weights_"))
        return [
            joined.count(
                arrays[f"atoms_{level}"], arrays[f"weights_{level}"], float(scales[level]), t
            )
            for level in range(depth)
        ]

    def of(self, run_id: str) -> dict[int, list[int]]:
        """For every step kept of the run with its fit, the atoms apart of every level;
        nothing for a run whose scales were not kept."""
        run, folder = self.store.run(run_id), self.store.folder(run_id)
        if run is None or not (folder / "scene.npz").is_file():
            return {}
        scene = np.load(folder / "scene.npz")
        if "scales" not in scene:
            return {}
        scales = np.asarray(self.store.fitted_scales(run_id) or scene["scales"], float)
        joined = Joined(float(run["params"].get("merge") or Joined().within))
        told: dict[int, list[int]] = {}
        for row in self.store.snapshots(run_id):
            path: Path = row["path"]
            key = (path, joined.within)
            if row["seq"] < 0 or row["t"] <= 0.0:
                continue
            if key not in self.read and path.is_file():
                self.read[key] = self.counted(np.load(path), scales, row["t"], joined)
            if self.read.get(key):
                told[row["seq"]] = self.read[key]
        return told
