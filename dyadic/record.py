"""What is kept of a fit: a row for every step that is kept, and the atoms it ended at.

A step is told as a ``Row`` of plain numbers, with the point after it: the particles of a fit
of one level, or the cascade of a fit of several.  ``Recorder`` is all a fit asks of whatever
keeps it, and there are two:

    Stored    in the store the board reads (``cascade.record.store``: ``runs/runs.db`` and a
              folder of arrays beside it): a fit of one level as a cascade of one level whose
              atoms are the particles, a fit of several with every level
    Lines     in a folder of its own: ``settings.json``, a line of ``rows.jsonl`` for every
              row, ``final.npz`` with the atoms it ended at, and ``ended.json``

**What is alive.**  The store is told the atoms of every level of a row, and the board calls
them alive: they are the atoms of some weight, not the slots.  The ``temperature`` of a run
is the kernel its last fit is under, where the run ends.

**A fit of several levels in the store** is kept the store's own way for a cascade of affine
rules, ``x → x + s_l (b + A x)`` from the origin, an atom as ``(b, vec A)``: a shift is the
atom ``(b, 0)`` of the scale 1, a map of the level ``l`` the atom ``(0, A)`` of the scale
``2⁻ˡ``, which is the cascade of this package exactly.  The board asks every row and the
truth for the same number of levels, so a level not yet opened, or one the truth or the fit
has not, is kept as the one atom ``(0, 0)`` of weight 1: it moves no state, and the law is
the same.  Every slot of a level is kept with every row, those of no weight too, so that an
atom keeps its place from row to row; the board draws those of some weight.  The maps are
also kept where the fit ends as ``maps_1``, ``map_weights_1`` and so on.

A recorder is opened for a fit and left when the fit is over (``with``): a fit that is left
by an error is kept as failed.  ``Stored`` is the one place of this package that imports
``cascade``.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import numpy as np
import numpy.typing as npt

from cascade.record.store import Store
from dyadic.given import Given
from dyadic.model.cascade import Cascade, scale
from dyadic.model.particles import Particles
from dyadic.scene.target import Scene
from dyadic.settings import Settings

__all__ = ["Lines", "Recorder", "Row", "Stored"]


@dataclass(frozen=True)
class Row:
    """One step of a fit, in plain numbers."""

    step: int
    """The steps taken, this one among them."""
    variance: float
    """``t``: the variance of the kernel the step was taken under."""
    nll: float
    """``−log q(y)`` a datum on the data of the fit, at the point the step was taken from."""
    potential: float
    """``F`` there, up to a constant of the fit."""
    held: float
    """``−log q(y)`` a held-out datum, after the step."""
    truth: float
    """``−log p(y)`` a held-out datum for the truth."""
    found: int
    """The means of the truth found after the step (``dyadic.scene.score.Recovery``)."""
    effective: float
    """How many particles the weights are spread over after the step."""
    level: int = 0
    """The last level of the fit the step is of."""
    maps: float = 0.0
    """How many maps the weights of that level are spread over after the step; nothing
    for the level 0."""

    @property
    def divergence(self) -> float:
        """``KL(truth ‖ fit)`` on the held-out data, nats a datum."""
        return self.held - self.truth

    @property
    def told(self) -> dict[str, Any]:
        """The row under the names of its numbers."""
        return {**dataclasses.asdict(self), "divergence": self.divergence}


class Recorder(Protocol):
    """What keeps a fit."""

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None: ...

    def row(self, row: Row, particles: Particles | Cascade) -> None:
        """A step and the point after it, kept."""
        ...

    def finished(self, last: Row, particles: Particles | Cascade, settled: bool) -> None:
        """The fit ended at ``particles`` after the step ``last``; ``settled`` where it did
        not run out of steps."""
        ...


def first(point: Particles | Cascade) -> Particles:
    """The level 0 of ``point``."""
    return point.shifts if isinstance(point, Cascade) else point


def beside(point: Particles | Cascade) -> dict[str, npt.NDArray[Any]]:
    """The maps of ``point`` and their weights; nothing for a fit of one level."""
    if not isinstance(point, Cascade):
        return {}
    kept: dict[str, npt.NDArray[Any]] = {}
    for place, maps in enumerate(point.maps, start=1):
        kept[f"maps_{place}"] = np.asarray(maps.matrices, np.float32)
        kept[f"map_weights_{place}"] = np.asarray(maps.weights, np.float64)
    return kept


# ------------------------------------------------------------------------------ in the store
def level(point: Particles | Cascade) -> dict[str, npt.NDArray[Any]]:
    """The level 0 of ``point`` as the store keeps a level of a cascade: its weights and
    its atoms."""
    particles = first(point)
    return {
        "weights_0": np.asarray(particles.weights, np.float64),
        "atoms_0": np.asarray(particles.positions, np.float64),
    }


def deep(point: Particles | Cascade) -> Cascade:
    """``point`` as a cascade: particles are one of no maps."""
    return point if isinstance(point, Cascade) else Cascade(point)


def affine(point: Particles | Cascade, levels: int) -> dict[str, npt.NDArray[Any]]:
    """``point`` as the store keeps a cascade of ``levels`` levels of affine rules (the top
    of this file): every atom ``(b, vec A)``, and a level it has not as the one atom that
    moves nothing."""
    cascade = deep(point)
    places = np.asarray(cascade.shifts.positions, np.float32)
    count, wide = places.shape
    kept: dict[str, npt.NDArray[Any]] = {
        "weights_0": np.asarray(cascade.shifts.weights, np.float64),
        "atoms_0": np.concatenate([places, np.zeros((count, wide * wide), np.float32)], axis=1),
    }
    for place in range(1, levels):
        if place > cascade.depth:
            kept[f"weights_{place}"] = np.ones(1, np.float64)
            kept[f"atoms_{place}"] = np.zeros((1, wide * (1 + wide)), np.float32)
            continue
        maps = cascade.maps[place - 1]
        matrices = np.asarray(maps.matrices, np.float32)
        still = np.zeros((maps.count, wide), np.float32)
        kept[f"weights_{place}"] = np.asarray(maps.weights, np.float64)
        kept[f"atoms_{place}"] = np.concatenate(
            [still, matrices.reshape(maps.count, wide * wide)], axis=1
        )
    return kept


def counts(point: Particles | Cascade, levels: int) -> list[int]:
    """The atoms of some weight of every level of ``point`` kept with ``levels`` levels: the
    slots of no weight are not of its law.  A level it has not is its one atom."""
    cascade = deep(point)
    weights = [cascade.shifts.weights, *(maps.weights for maps in cascade.maps)]
    opened = [int(np.count_nonzero(np.asarray(held) > 0.0)) for held in weights]
    return opened + [1] * (levels - len(opened))


def shown(settings: Settings, scene: Scene) -> int:
    """The levels a fit of ``scene`` with ``settings`` is kept with: those of the fit, or of
    the truth where they are more; 1 for a fit of one level, whatever its truth."""
    if settings.stages == 1:
        return 1
    return max(settings.stages, settings.levels)


def params(settings: Settings, given: Given, levels: int) -> dict[str, Any]:
    """The settings under the names the labels of the store read
    (``cascade.record.labels``), and those of this fit alone beside them; the fit is kept
    with ``levels`` levels."""
    usual = Settings()
    shown = {
        "levels": settings.stages,
        "all_paths": True,
        "noise": 0.0,
        "prior": float(given.of_shifts.precision),
        "dirichlet": settings.a,
        "caution": settings.pace,
        "every": settings.every,
    }
    defaults = {
        **shown,
        "levels": usual.stages,
        "prior": usual.gamma,
        "dirichlet": usual.a,
        "caution": usual.pace,
        "every": usual.every,
    }
    return {
        "seed": settings.seed,
        "ks": [settings.k] * settings.levels,
        "equal_weights": True,
        "affine": settings.levels > 1,
        "d": settings.d,
        "n": settings.n,
        "observation": "gaussian",
        "sigma": settings.sigma,
        "atoms": settings.count,
        "stages": settings.stages,
        "prefixes": settings.prefixes,
        "theta2": settings.theta2,
        "kernels": given.variances,
        "prior_of_maps": float(given.of_maps.precision),
        **shown,
        "construction": "dyadic: a mixture of Q weighted particles under N(y; x, t I), each "
        "step the part c of the way to the M-step; kept as one level of shifts.  With "
        "several stages: then Q maps A_k of the level l are opened for l = 1, 2, …, a state "
        "x going to x + 2⁻ˡ A_k x, every atom of every level the part c of the way to its "
        "own best with the others held, a datum's paths through P prefixes; kept with every "
        "level, a shift as the affine rule (b, 0) and a map as (0, A), a level not yet "
        "opened as the one atom (0, 0)",
        "start": settings.start,
        "start_seed": settings.start_seed,
        "kernel_width": given.variances[0] ** 0.5 / settings.sigma,
        "window": settings.window,
        "fall": settings.fall,
        "most_steps": settings.most,
        "L": levels,
        "scales": [scale(place) for place in range(levels)],
        "eval_n": settings.held,
        "temperature": given.variances[-1],
        "defaults": defaults,
    }


@dataclass(frozen=True)
class Stored:
    """A fit kept in the store (the top of this file)."""

    store: Store
    run_id: str
    began: float
    """When the fit was begun, in seconds."""
    means: tuple[int, ...]
    """The atoms of every level the truth is kept with."""

    @property
    def levels(self) -> int:
        """The levels the fit is kept with."""
        return len(self.means)

    def kept(self, point: Particles | Cascade) -> dict[str, npt.NDArray[Any]]:
        """``point`` as the store keeps the levels of this fit."""
        return level(point) if self.levels == 1 else affine(point, self.levels)

    @classmethod
    def opened(cls, store: Store, settings: Settings, scene: Scene, given: Given) -> Stored:
        """A fit of ``scene`` begun in ``store``: its settings, and the scene with its
        truth.  For a fit of one level the truth is a cascade of one level of the scale 1,
        whose atoms are what the data are drawn about; for a fit of several, the levels of
        the truth as affine rules (the top of this file)."""
        target, levels = scene.target, shown(settings, scene)
        if levels == 1:
            truth: Particles | Cascade = target.particles
            arrays = {"scales": np.asarray([1.0]), "group": np.asarray("translation")}
            arrays |= level(truth)
        else:
            truth = target.levels or Cascade(target.particles)
            scales = np.asarray([scale(place) for place in range(levels)])
            arrays = {"scales": scales, "group": np.asarray("affine")}
            arrays |= affine(truth, levels) | beside(truth)
        arrays |= {"data": np.asarray(scene.data), "eval_data": np.asarray(scene.held)}
        run_id = store.begin(
            settings.name,
            params(settings, given, levels),
            arrays,
            settings.experiment or None,
            settings.label,
        )
        print(f"kept in {store.folder(run_id)} as the run {run_id}", flush=True)
        return cls(store, run_id, time.time(), tuple(counts(truth, levels)))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """A fit left by an error is kept as failed, and the error goes on."""
        if error is not None:
            self.store.failed(self.run_id, time.time() - self.began, repr(error))

    def row(self, row: Row, particles: Particles | Cascade) -> None:
        self.store.step(
            self.run_id,
            row.step,
            row.variance,
            row.nll,
            counts(particles, self.levels),
            row.held,
            row.truth,
            self.kept(particles),
        )

    def finished(self, last: Row, particles: Particles | Cascade, settled: bool) -> None:
        """The divergence is kept with no standard error: none is computed."""
        self.store.finish(
            self.run_id,
            time.time() - self.began,
            list(zip(counts(particles, self.levels), self.means, strict=True)),
            last.divergence,
            float("nan"),
            None,
            {**self.kept(particles), **beside(particles)},
        )


# ---------------------------------------------------------------------- in a folder of its own
@dataclass(frozen=True)
class Lines:
    """A fit kept in a folder (the top of this file)."""

    folder: Path
    began: float
    """When the fit was begun, in seconds."""

    @classmethod
    def opened(cls, folder: Path, settings: dict[str, Any]) -> Lines:
        """A fit begun in ``folder``, which is made, with what it is run with."""
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
        print(f"kept in {folder}", flush=True)
        return cls(folder, time.time())

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """A fit left by an error is kept as failed, and the error goes on."""
        if error is not None:
            self._ended({"status": "failed", "error": repr(error)})

    def _ended(self, how: dict[str, Any]) -> None:
        told = {**how, "seconds": round(time.time() - self.began, 2)}
        (self.folder / "ended.json").write_text(json.dumps(told, indent=1) + "\n")

    def row(self, row: Row, particles: Particles | Cascade) -> None:
        with (self.folder / "rows.jsonl").open("a") as rows:
            rows.write(json.dumps(row.told) + "\n")

    def finished(self, last: Row, particles: Particles | Cascade, settled: bool) -> None:
        saved: Any = np.savez  # typed with ``allow_pickle`` among the arrays
        saved(
            self.folder / "final.npz",
            positions=np.asarray(first(particles).positions),
            weights=np.asarray(first(particles).weights),
            **beside(particles),
        )
        self._ended({"status": "done", "settled": settled, **last.told})
