"""What is kept of a fit: its scene when it begins, a row every so many steps as it is made,
and how far it came from the truth when it ends, in the store (``cascade.record.store``).

A step is told as a ``StepInfo``: the annealing it was taken at, the point after it, what the
step did and how the point scored.  It is data and nothing else.  ``to_numpy`` makes of it a
``StepRow`` of plain numbers and arrays of NumPy, and that is all the store is given: no
array of JAX leaves this file.  ``Log.record`` keeps the step it is told; which steps are
told to it is ``StepInfo.due``, asked by the loop (``cascade.loop``).

A ``Log`` is opened for a fit and left when the fit is over (``with Log.opened(...)``): a fit
that is left by an error does not stay ``running`` in the store.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import zip_longest
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.jx import Flag
from cascade.density.euclidean import (
    LEAST_LOGIT,
    AffineMaps,
    Coordinates,
    Level,
    Logits,
    Shifts,
)
from cascade.density.evaluation import EvalInfo, Evaluation
from cascade.density.model import Model
from cascade.dynamics.annealing import Annealing
from cascade.dynamics.em_step import EMStepInfo
from cascade.laws.gaussian import Gaussian
from cascade.record.store import Store
from cascade.scene import Scene
from cascade.settings import Settings
from cascade.transport import score as transport

if TYPE_CHECKING:
    from cascade.trace import Traced

__all__ = ["Kept", "Log", "StepInfo", "StepRow"]

type Numbers = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Kept:
    """A point as the store keeps it, in arrays of NumPy."""

    weights: tuple[Numbers, ...]
    """``w`` of every level, ``(Q,)`` each."""
    atoms: tuple[Numbers, ...]
    """The atoms of every level row by row, ``(Q, ·)`` each: ``b``, or under the affine rule
    ``(b, vec A)``, a level of shifts among them with ``A = 0``."""

    @classmethod
    def of(cls, point: Point[Coordinates]) -> Kept:
        """``point``, kept."""
        flat = tuple(
            np.concatenate(
                [
                    np.asarray(leaf, np.float64).reshape(leaf.shape[0], -1)
                    for leaf in jx.tree_leaves(level.atoms)
                ],
                axis=1,
            )
            for level in point.value.levels
        )
        wide = max(atoms.shape[1] for atoms in flat)
        return cls(
            tuple(np.exp(np.asarray(logged, np.float64)) for logged in point.value.log_weights()),
            tuple(np.pad(atoms, ((0, 0), (0, wide - atoms.shape[1]))) for atoms in flat),
        )

    @classmethod
    def read(cls, arrays: Mapping[str, npt.NDArray[Any]]) -> Kept:
        """What ``arrays`` keep, under the names of ``Kept.arrays``."""
        depth = sum(1 for name in arrays if name.startswith("weights_"))
        return cls(
            tuple(np.asarray(arrays[f"weights_{level}"], np.float64) for level in range(depth)),
            tuple(np.asarray(arrays[f"atoms_{level}"], np.float64) for level in range(depth)),
        )

    def point(self, d: int, affine: bool) -> Point[Coordinates]:
        """The point kept, in float32: its atoms shifts of ``R^d``, or under the affine rule
        maps of it.  A weight of nothing is given the least logit."""
        levels = list[Level]()
        for weights, atoms in self.levels:
            logits = np.log(np.maximum(weights, np.exp(LEAST_LOGIT)))
            b = jx.asarray(atoms[:, :d], jnp.float32)
            turned = jx.asarray(atoms[:, d:].reshape(-1, d, d), jnp.float32) if affine else None
            levels.append(
                Level(
                    Shifts(b) if turned is None else AffineMaps(b, turned),
                    Logits(jx.asarray(logits, jnp.float32)),
                )
            )
        return Point(Coordinates(tuple(levels)))

    @property
    def arrays(self) -> dict[str, npt.NDArray[Any]]:
        """The arrays under the names the store keeps them by."""
        return {
            **{f"weights_{level}": weights for level, weights in enumerate(self.weights)},
            **{f"atoms_{level}": atoms for level, atoms in enumerate(self.atoms)},
        }

    @property
    def levels(self) -> list[tuple[Numbers, Numbers]]:
        """The weights and the atoms of every level."""
        return list(zip(self.weights, self.atoms, strict=True))


@dataclass(frozen=True)
class StepRow:
    """One step of a fit, in plain numbers: what the store keeps of it."""

    step: int
    """The steps taken, this one among them."""
    t: float
    nll: float
    """``−log p_t`` a datum on the data the step was taken on, at the point it left."""
    potential: float
    unrest: float
    """``Sway.unrest`` of the steps at ``t``, this one among them."""
    score: float | None
    """``−log p_t`` a held-out datum at the point after the step; ``None``: not scored."""
    reference: float | None
    """The same for the reference of the evaluation; ``None``: not scored, or there is none."""
    resolved: float | None
    """``D_t`` of the point after the step; ``None``: not scored, or it was not asked."""
    fit: Kept
    """The point after the step."""


class StepInfo(Frozen):
    """One step of a fit."""

    annealing: Annealing
    """Where the fit was when the step was taken."""
    point: Point[Coordinates]
    """The point after the step."""
    em: EMStepInfo
    evaluated: EvalInfo

    def due(self, every: int) -> Flag:
        """Whether the step is to be kept: one in ``every``, and every one that was scored."""
        return ((self.annealing.taken + 1) % every == 0) | self.evaluated.made

    def to_numpy(self) -> StepRow:
        """The step in plain numbers.  Raises ``FloatingPointError`` for a step that is no
        number (``EMStepInfo.checked``)."""
        em = self.em.checked()
        return StepRow(
            step=int(self.annealing.taken) + 1,
            t=float(self.annealing.t),
            nll=-float(em.log_likelihood),
            potential=float(em.potential),
            unrest=float(self.annealing.stay.after(em).sway.unrest),
            score=float(self.evaluated.score) if bool(self.evaluated.made) else None,
            reference=(
                float(self.evaluated.reference)
                if bool(jnp.isfinite(self.evaluated.reference))
                else None
            ),
            resolved=(
                float(self.evaluated.resolved)
                if bool(jnp.isfinite(self.evaluated.resolved))
                else None
            ),
            fit=Kept.of(self.point),
        )


@dataclass(frozen=True)
class Log:
    """What is kept of one fit in a store."""

    store: Store
    run_id: str
    began: float
    """When the fit was begun, in seconds."""

    @classmethod
    def opened(cls, store: Store, settings: Settings, scene: Scene) -> Log:
        """A fit of ``scene`` begun in ``store``: its settings, and the scene with its truth."""
        told = dataclasses.asdict(settings)
        shown = {key: told[key] for key in told if key not in ("name", "experiment", "label")}
        params = {
            **shown,
            "ks": list(settings.ks),
            "noised": not settings.bare,
            "L": settings.depth,
            "scales": [float(scale) for scale in scene.cascade.scales],
            "eval_n": int(scene.eval_data.values.shape[0]),
            "temperature": settings.cold,
            "defaults": {
                setting.name: setting.default
                for setting in dataclasses.fields(settings)
                if setting.name in shown
            },
        }
        arrays: dict[str, npt.NDArray[Any]] = {
            "data": np.asarray(scene.data.values),
            "eval_data": np.asarray(scene.eval_data.values),
            "scales": np.asarray([float(scale) for scale in scene.cascade.scales]),
            "group": np.asarray("affine" if settings.affine else "translation"),
            **Kept.of(scene.truth).arrays,
        }
        run_id = store.begin(
            settings.name, params, arrays, settings.experiment or None, settings.label
        )
        print(f"kept in {store.folder(run_id)} as the run {run_id}", flush=True)
        return cls(store, run_id, time.time())

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """A fit left by an error is kept as failed, one interrupted by whoever ran it as
        stopped, and the error goes on."""
        if isinstance(error, KeyboardInterrupt):
            self.store.stopped(self.run_id, time.time() - self.began)
        elif error is not None:
            self.store.failed(
                self.run_id, time.time() - self.began, repr(error) or type(error).__name__
            )

    def record(self, info: StepInfo) -> None:
        """The step of ``info``, kept."""
        row = info.to_numpy()
        alive = [int(weights.shape[0]) for weights in row.fit.weights]
        self.store.step(
            self.run_id,
            row.step,
            row.t,
            row.nll,
            alive,
            row.score,
            row.reference,
            row.fit.arrays,
            row.resolved,
        )

    def traced(self, passes: Traced) -> None:
        """Every pass since the last row, kept in one batch."""
        self.store.traced(self.run_id, passes.step, passes.t, passes.nll, passes.potential)

    def finished(
        self,
        point: Point[Coordinates],
        model: Model,
        scene: Scene,
        evaluate: Evaluation,
        annealing: Annealing,
    ) -> None:
        """The fit ended at ``point`` of ``model``: how far its endpoint law is from the true
        one on the held-out data (``Evaluation.divergence``), the transport distance between
        the two where the law is Gaussian and the endpoints few enough, and the fit, kept."""
        divergence, error = evaluate.divergence(point, model, scene.eval_data)
        fit, truth, seconds = Kept.of(point), Kept.of(scene.truth), time.time() - self.began
        scales = np.asarray([float(scale) for scale in scene.cascade.scales])
        moved = None
        if isinstance(scene.cascade.law, Gaussian):
            try:
                data = np.asarray(scene.data.values)
                own = np.asarray([float(scale) for scale in model.scales])
                moved = transport(fit.levels, truth.levels, scales, data.shape[1], data, own)
            except RuntimeError as err:  # a score that cannot be had must not lose the fit
                print(f"transport distance not scored: {err!r}", flush=True)
        sizes = [  # a level one of the two has not is one atom there, which moves nothing
            (1 if own is None else int(own.shape[0]), 1 if true is None else int(true.shape[0]))
            for own, true in zip_longest(fit.weights, truth.weights)
        ]
        self.store.finish(
            self.run_id, seconds, sizes, float(divergence), float(error), moved, fit.arrays
        )
        summary = {
            "kl": float(divergence),
            "kl_se": float(error),
            "transport": None if moved is None else moved[0],
            "transport_floor": None if moved is None else moved[1],
            "scored_at": float(model.law.judged(model.temperature)),
            "steps": int(annealing.taken),
            "seconds": round(seconds, 1),
        }
        print(json.dumps(summary, indent=1), flush=True)
