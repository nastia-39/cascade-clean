"""The loop of a fit: one pass of it, and passes taken on the device until one is to be kept.

One pass, at the temperature ``t`` of the annealing (``Loop.passed``):

    the model and the data at ``t``            ``cascade.at(t)``, ``Model.noised``
                                               (``Loop.bare``: the data as they are)
    one step on them                           ``EMStep``
    the score of the point, where it is asked  ``Evaluation``, where ``Annealing.evaluates``
    the annealing moved on                     ``Annealing.next``

``Loop.until_due`` takes passes until one is due to be kept (``StepInfo.due``) or the fit is
over, in one compiled loop: the script is entered once a row, not once a step.  What every
pass was is written as it goes (``cascade.trace``) and handed over with the row.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.density.euclidean import Coordinates
from cascade.density.evaluation import EvalInfo, Evaluation
from cascade.density.model import Model
from cascade.dynamics.annealing import Annealing
from cascade.dynamics.budgeted_step import BudgetedStep
from cascade.dynamics.current_step import CurrentStep
from cascade.dynamics.drawn_step import DrawnStep
from cascade.dynamics.em_step import EMStep
from cascade.dynamics.factorized_step import FactorizedStep
from cascade.laws.data import ObservedData
from cascade.log import StepInfo
from cascade.trace import Trace

__all__ = ["Loop"]

type Due = tuple[Annealing, Point[Coordinates], StepInfo, Trace]
"""``Passed`` after the last of some passes, and all of them."""

type Passed = tuple[Annealing, Point[Coordinates], StepInfo]
"""The annealing and the point after a pass, and what the pass was."""


class Loop[D: ObservedData = Any](Frozen):
    """What every pass of a fit is taken with."""

    cascade: Model[D]
    """The scales and the law of the data, at the temperature of the data."""
    data: D
    eval_data: D
    """Held out: the point is scored on them, as they are."""
    em_step: EMStep | FactorizedStep | DrawnStep | CurrentStep | BudgetedStep
    evaluate: Evaluation[D]
    noise: PRNGKeyArray
    """Of the draw the data of every temperature are made from."""
    every: int = eqx.field(static=True)
    """A pass in this many is due to be kept; and every pass that was scored."""
    bare: bool = eqx.field(static=True, default=False)
    """Whether the data are not noised: a pass then sees them as they are at every
    temperature, and the kernel alone is at ``t``."""

    def passed(self, annealing: Annealing, theta: Point[Coordinates]) -> Passed:
        """One pass from ``theta`` (the top of this file)."""
        model = self.cascade.at(annealing.t)
        data_noised = self.data.values if self.bare else model.noised(self.data, self.noise)
        after, em_info = self.em_step(theta, model, data_noised, annealing.key)
        eval_info = jx.cond(
            annealing.evaluates(em_info),
            lambda: self.evaluate(after, model, self.eval_data),
            lambda: EvalInfo.none(annealing.scored.best.dtype),
        )
        info = StepInfo(annealing, after, em_info, eval_info)
        return annealing.next(em_info, eval_info), after, info

    @jx.compiled
    def until_due(self, annealing: Annealing, theta: Point[Coordinates]) -> Due:
        """Passes from ``theta``, one at least, until one is due to be kept or the fit is
        over: the annealing and the point after the last, that pass, and what every one of
        them was (``Trace``)."""

        def unkept(carried: Due) -> jx.Flag:
            after, _, info, _ = carried
            return after.unfinished & ~info.due(self.every)

        def traced(passed: Passed, trace: Trace) -> Due:
            return (*passed, trace.after(passed[2]))

        def again(carried: Due) -> Due:
            return traced(self.passed(carried[0], carried[1]), carried[3])

        none = Trace.none(self.every, annealing.scored.best.dtype)
        return jx.while_loop(unkept, again, traced(self.passed(annealing, theta), none))
