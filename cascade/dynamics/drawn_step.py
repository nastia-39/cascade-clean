"""One step on the atoms and the weights with the paths of the E-step drawn
(``cascade.density.drawn``): the step of ``cascade.dynamics.em_step`` taken with them.

The draws of the paths and the noise of the step are of one key, told apart.
"""

from __future__ import annotations

from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.density.drawn import Drawn
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model
from cascade.dynamics.em_step import EMStep, EMStepInfo

__all__ = ["DrawnStep"]


class DrawnStep(Frozen):
    """The step of the top of this file."""

    step: EMStep
    """The step taken with the paths drawn; the paths of its own search are not used."""
    drawn: Drawn

    @jx.compiled
    def __call__(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The point after one step from ``x`` on ``batch``, and what the step did."""
        found = self.drawn.expected(x, model, batch, jx.fold_key(key, 1))
        return self.step.moved(x, model, found, batch, key)
