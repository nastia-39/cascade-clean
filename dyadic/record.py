"""What is kept of a fit: a row for every step that is kept, and the atoms it ended at.

A step is told as a ``Row`` of plain numbers, with the cascade after it.  ``Recorder`` is all
a fit asks of whatever keeps it, and there are two:

    Stored    in the store the board reads (``cascade.record.store``: ``runs/runs.db`` and a
              folder of arrays beside it), every level with every row
    Lines     in a folder of its own: ``settings.json``, a line of ``rows.jsonl`` for every
              row, ``final.npz`` with the coefficients it ended at, and ``ended.json``

**An atom in the store** is its coordinates one after the other: the coefficients of the
field of its logit, then those of the field of its move, ``(0, a_j, vec b_j)``,
``1 + G + F D`` numbers, a coefficient ``(f, d)`` of the move at the place
``1 + G + f D + d``.  The first is the coefficient of the feature of the degree 0 of the
logit, which the field has not (``dyadic.model.level``): the mass of the atom stands for it
and is kept as the weight of the atom, ``π_j``.  The
scene is kept with the truth in the same coordinates, the scales ``2⁻ⁱ``, the group
``fields``, and what the features are: ``length``, ``orders`` and ``logit_orders``.

The board asks every row and the truth for the same number of levels, so a level not yet
opened, or one the truth or the fit has not, is kept as the one atom of no coefficient and
of weight 1: it moves no state, and the law is the same.  Every atom of a level is kept with
every row, at its own place.  The ``temperature`` of a run is the kernel its last fit is
under, where the run ends.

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
    """``ℓ`` there, up to a constant of the fit."""
    held: float
    """``−log q(y)`` a held-out datum, after the step."""
    truth: float
    """``−log p(y)`` a held-out datum for the truth."""
    found: int
    """The endpoints of the truth found after the step (``dyadic.scene.score.Arrived``)."""
    level: int = 0
    """The last level of the fit the step is of."""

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

    def row(self, row: Row, at: Cascade) -> None:
        """A step and the cascade after it, kept."""
        ...

    def finished(self, last: Row, at: Cascade, settled: bool) -> None:
        """The fit ended at ``at`` after the step ``last``; ``settled`` where it did not run
        out of steps."""
        ...


def beside(at: Cascade) -> dict[str, npt.NDArray[Any]]:
    """The coefficients of every level of ``at`` as they are held: ``logits_i`` and
    ``moves_i``."""
    kept: dict[str, npt.NDArray[Any]] = {}
    for place, level in enumerate(at.levels):
        kept[f"logits_{place}"] = np.asarray(level.logits, np.float32)
        kept[f"masses_{place}"] = np.asarray(level.masses, np.float32)
        kept[f"moves_{place}"] = np.asarray(level.moves, np.float32)
    return kept


# ------------------------------------------------------------------------------ in the store
def fields(at: Cascade, levels: int) -> dict[str, npt.NDArray[Any]]:
    """``at`` as the store keeps a cascade of ``levels`` levels (the top of this file):
    every atom ``(0, a_j, vec b_j)`` of the weight ``π_j``, and a level it has not as the
    one atom of no coefficient."""
    spare = at.of_logits.least
    wide = spare + at.of_logits.count + at.of_moves.count * at.dimension
    kept: dict[str, npt.NDArray[Any]] = {}
    for place in range(levels):
        if place >= at.depth:
            kept[f"weights_{place}"] = np.ones(1, np.float64)
            kept[f"atoms_{place}"] = np.zeros((1, wide), np.float32)
            continue
        level = at.levels[place]
        moves = np.asarray(level.moves, np.float32).reshape(level.count, -1)
        masses = np.exp(np.asarray(level.log_masses, np.float64))
        kept[f"weights_{place}"] = masses / masses.sum()
        logits = np.asarray(level.logits, np.float32)
        first = np.zeros((level.count, spare), np.float32)
        kept[f"atoms_{place}"] = np.concatenate([first, logits, moves], 1)
    return kept


def counts(at: Cascade, levels: int) -> list[int]:
    """The atoms of every level of ``at`` kept with ``levels`` levels.  A level it has not
    is its one atom."""
    return [level.count for level in at.levels] + [1] * (levels - at.depth)


def shown(settings: Settings) -> int:
    """The levels a fit with ``settings`` is kept with: those of the fit, or of the truth
    where they are more."""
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
        "prior": 1.0,
        "caution": settings.pace,
        "every": settings.every,
    }
    defaults = {
        **shown,
        "levels": usual.stages,
        "caution": usual.pace,
        "every": usual.every,
    }
    return {
        "seed": settings.seed,
        "ks": [settings.k] * settings.levels,
        "equal_weights": False,
        "affine": False,
        "fields": True,
        "d": settings.d,
        "n": settings.n,
        "observation": "gaussian",
        "sigma": settings.sigma,
        "atoms": settings.count,
        "stages": settings.stages,
        "after": settings.after,
        "prefixes": settings.prefixes,
        "kernels": given.variances,
        "below": list(given.spreads),
        "concentration": settings.concentration,
        "orders": settings.orders,
        "logit_orders": settings.logit_orders or settings.orders,
        "length": settings.reach,
        **shown,
        "construction": "dyadic: a cascade from the origin, R atoms a level, each a mass π_j, "
        "the field of its logit and the field of its move on the features exp(−|x|²/2λ²) x^α "
        "/ (λ^|α| √α!) cut at a few orders, the logit without the degree 0; a state x read "
        "by the level i goes to x + 2⁻ⁱ v_j(x) with the weight softmax_j (log π_j + g_j(x)).  "
        "Levels are opened one after the other with atoms of one mass, every coefficient "
        "N(0, 1); a fit goes down −Σ log q̃ + ½ Σ |θ_j|² − (a − 1) Σ log π_j, every atom of "
        "every level the part c of a step by its own blocks, its logit, its move and the "
        "logit of its mass, a datum's paths through P prefixes; kept with every level, an "
        "atom as (0, a_j, vec b_j) of the weight π_j, a level not yet opened as the one atom "
        "of no coefficient",
        "start_seed": settings.start_seed,
        "kernel_width": given.variances[0] ** 0.5 / settings.sigma,
        "window": settings.window,
        "fall": settings.fall,
        "still": settings.still,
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

    def kept(self, at: Cascade) -> dict[str, npt.NDArray[Any]]:
        """``at`` as the store keeps the levels of this fit."""
        return fields(at, self.levels)

    @classmethod
    def opened(cls, store: Store, settings: Settings, scene: Scene, given: Given) -> Stored:
        """A fit of ``scene`` begun in ``store``: its settings, and the scene with its
        truth, a cascade on the features of the fit (the top of this file)."""
        truth, levels = scene.target.levels, shown(settings)
        if truth is None:
            raise ValueError("the truth of a fit that is kept is a cascade")
        arrays: dict[str, npt.NDArray[Any]] = {
            "scales": np.asarray([scale(place) for place in range(levels)]),
            "group": np.asarray("fields"),
            "length": np.asarray(settings.reach),
            "orders": np.asarray(settings.orders),
            "logit_orders": np.asarray(settings.logit_orders or settings.orders),
            "data": np.asarray(scene.data),
            "eval_data": np.asarray(scene.held),
        }
        arrays |= fields(truth, levels) | beside(truth)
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

    def row(self, row: Row, at: Cascade) -> None:
        self.store.step(
            self.run_id,
            row.step,
            row.variance,
            row.nll,
            counts(at, self.levels),
            row.held,
            row.truth,
            self.kept(at),
        )

    def finished(self, last: Row, at: Cascade, settled: bool) -> None:
        """The divergence is kept with no standard error: none is computed."""
        self.store.finish(
            self.run_id,
            time.time() - self.began,
            list(zip(counts(at, self.levels), self.means, strict=True)),
            last.divergence,
            float("nan"),
            None,
            {**self.kept(at), **beside(at)},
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

    def row(self, row: Row, at: Cascade) -> None:
        with (self.folder / "rows.jsonl").open("a") as rows:
            rows.write(json.dumps(row.told) + "\n")

    def finished(self, last: Row, at: Cascade, settled: bool) -> None:
        saved: Any = np.savez  # typed with ``allow_pickle`` among the arrays
        saved(self.folder / "final.npz", **beside(at))
        self._ended({"status": "done", "settled": settled, **last.told})
