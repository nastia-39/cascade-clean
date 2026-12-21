"""A step that keeps every level within its budget (``cascade.density.budget``): the step it
is made with, and the point after it held to the budgets.

What the step tells (``EMStepInfo``) is of the step it is made with, taken from a point that
was within the budgets.
"""

from __future__ import annotations

import equinox as eqx
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.density.budget import Budget
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model
from cascade.dynamics.current_step import CurrentStep
from cascade.dynamics.drawn_step import DrawnStep
from cascade.dynamics.em_step import EMStep, EMStepInfo
from cascade.dynamics.factorized_step import FactorizedStep

__all__ = ["BudgetedStep"]


class BudgetedStep(Frozen):
    """The step of the top of this file."""

    step: EMStep | FactorizedStep | DrawnStep | CurrentStep
    budget: Budget = eqx.field(default_factory=Budget)

    @jx.compiled
    def __call__(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The point after one step from ``x`` on ``batch``, within the budgets, and what
        the step did."""
        after, info = self.step(x, model, batch, key)
        return self.budget.held(after), info
