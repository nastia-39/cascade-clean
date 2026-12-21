"""One fit: a point cooled from a temperature to that of the data, and kept in the store.

``cascade.fit`` makes one from every atom at the origin at the hottest temperature;
``cascade.chain`` makes one after another, each from a point of the one before.  The fit has
as many levels as the point it starts from; the truth is scored with its own.

The passes are those of ``cascade.loop``, taken on the device until one is due to be kept;
that one is kept (``cascade.log``), and so on until the annealing says the fit is over
(``cascade.dynamics.annealing``).  The points the fit was scored at, one at the end of every
temperature, are given back (``Stable``): a fit made after this one starts from one of them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp

from cascade.base import jx
from cascade.base.geometry import Point
from cascade.density.ahead import Ahead
from cascade.density.current import Current
from cascade.density.drawn import Drawn
from cascade.density.euclidean import Coordinates
from cascade.density.evaluation import Evaluation
from cascade.density.factorized import Factorized
from cascade.density.model import Model
from cascade.density.objective import Objective, PriorTerms
from cascade.density.opened import Opened
from cascade.density.paired import Paired
from cascade.density.resolved import Resolved
from cascade.density.search import Beam, Fan, PathSearch, Whole
from cascade.dynamics.annealing import Annealing, Cooling, Rest
from cascade.dynamics.budgeted_step import BudgetedStep
from cascade.dynamics.current_step import CurrentStep
from cascade.dynamics.drawn_step import DrawnStep
from cascade.dynamics.em_step import EMStep, Pace
from cascade.dynamics.factorized_step import FactorizedStep
from cascade.dynamics.held import Held
from cascade.dynamics.metric import Blocks, Diagonal, Fisher
from cascade.dynamics.paired_step import PairedStep
from cascade.dynamics.tangled import Tangled
from cascade.log import Log
from cascade.loop import Loop
from cascade.record.store import Store
from cascade.scene import Scene
from cascade.settings import Settings

__all__ = ["Annealed", "Ended", "Stable"]


@dataclass(frozen=True)
class Stable:
    """A point a fit was scored at: where it was at the end of a temperature."""

    step: int
    """The steps taken to it."""
    t: float
    held_out: float
    """``−log p_t`` a datum of the held-out data there."""
    resolved: float | None
    """``D_t`` of the point (``cascade.density.resolved``); ``None``: it was not told."""
    point: Point[Coordinates]


@dataclass(frozen=True)
class Ended:
    """A fit that is over."""

    run_id: str
    """What the store keeps it as."""
    stable: tuple[Stable, ...]
    """The points it was scored at, the hottest first."""


@dataclass(frozen=True)
class Annealed:
    """The fits of one scene with one set of settings, kept in one store."""

    settings: Settings
    scene: Scene
    store: Store

    @property
    def hottest(self) -> float:
        """The temperature a fit from the origin starts at: ``--hot`` times the largest
        eigenvalue of the covariance of the data."""
        return self.settings.hot * float(self.scene.cascade.law.wide(self.scene.data.values))

    @property
    def metric(self) -> Fisher:
        """The metric the steps are taken in.  That of the data held takes the coordinates
        of a row of an affine map together (``cascade.dynamics.tangled``)."""
        if self.settings.blocks:
            return Blocks()
        if self.settings.held:
            return Tangled() if self.settings.affine else Held()
        return Diagonal()

    @property
    def search(self) -> PathSearch:
        """The paths the E-step weighs for a datum: every one (``--all-paths``), ``--fan``
        prefixes each with every atom of the last level, or the ``--paths`` heaviest."""
        settings = self.settings
        if settings.all_paths:
            return Whole()
        if settings.fan:
            return Fan(settings.fan)
        return Beam(settings.paths, settings.width or 2 * settings.paths)

    def __call__(
        self,
        start: Point[Coordinates],
        hot: float,
        name: str = "",
        begun: Callable[[str], None] | None = None,
        enough: Callable[[tuple[Stable, ...]], bool] | None = None,
    ) -> Ended:
        """The fit from ``start`` at the temperature ``hot``, cooled to that of the data and
        kept as ``name`` (that of the settings where none is given).  ``begun`` is told the
        run the store keeps it as, before its first step.  The fit is over before the
        temperature of the data where ``enough`` says so of the points it was scored at."""
        settings, scene, keys = self.settings, self.scene, self.settings.keys
        cascade, data, held = scene.cascade, scene.data, scene.eval_data
        depth = start.value.depth
        fitted = (
            Model.unscaled(depth, cascade.law, jnp.float32)
            if settings.no_scales
            else Model.geometric(depth, cascade.law, dtype=jnp.float32)
        )

        def real(value: float) -> jx.Scalar:
            return jx.asarray(value, jnp.float32)

        objective = Objective(
            PriorTerms(prior=real(settings.prior), dirichlet=real(settings.dirichlet))
        )
        pace = Pace(caution=real(settings.caution), noise=real(settings.noise))
        listed = EMStep(objective, self.metric, self.search, pace)
        opened = Opened(settings.apart)
        whole = EMStep(objective, self.metric, Whole(), pace)
        plain = (
            CurrentStep(PairedStep(objective, Paired(Ahead(settings.fan)), pace, whole), opened)
            if settings.open
            else FactorizedStep(objective, Factorized(settings.sweeps), pace)
            if settings.sweeps
            else DrawnStep(listed, Drawn(settings.paths))
            if settings.drawn
            else CurrentStep(listed)
            if settings.current
            else listed
        )
        em_step = BudgetedStep(plain) if settings.budget else plain
        scored = (
            Ahead(4 * settings.fan)
            if settings.open
            else Fan(4 * settings.fan)
            if settings.fan
            else Beam(settings.paths, 4 * settings.paths)
        )
        resolved = (
            Resolved.of(scored, data.values, held.values, jx.fold_key(keys.noise, 1))
            if settings.gaussian
            else None
        )
        evaluate = Evaluation(
            scored,
            (scene.truth, cascade),
            resolved,
            opened if settings.open else Current() if settings.current else None,
        )
        annealing = Annealing.begun(
            start,
            keys.walk,
            Cooling(hot, settings.cold, settings.step),
            Rest(settings.settle, settings.rest, settings.steps, settings.most),
            settings.patience,
        )
        loop = Loop(
            fitted, data, held, em_step, evaluate, keys.noise, settings.every, settings.bare
        )
        told = dataclasses.replace(settings, levels=depth, name=name or settings.name)
        theta, stable = start, ()
        with Log.opened(self.store, told, scene) as log:
            if begun is not None:
                begun(log.run_id)
            while annealing.unfinished and not (enough is not None and enough(stable)):
                annealing, theta, info, trace = loop.until_due(annealing, theta)
                log.record(info)
                log.traced(trace.to_numpy())
                if bool(info.evaluated.made):
                    found = float(info.evaluated.resolved)
                    stable = (
                        *stable,
                        Stable(
                            int(info.annealing.taken) + 1,
                            float(info.annealing.t),
                            float(info.evaluated.score),
                            found if found == found and abs(found) != float("inf") else None,
                            info.point,
                        ),
                    )
            log.finished(theta, fitted.at(annealing.t), scene, evaluate, annealing)
        return Ended(log.run_id, stable)
