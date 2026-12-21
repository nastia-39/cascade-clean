"""One step on the level that is fitted at the temperature (``cascade.density.current``).

The step is that of ``cascade.dynamics.em_step`` on the cascade up to that level, whose last
level it is.  With a fan for its search (``cascade.density.search.Fan``) the paths of a datum
are the heaviest prefixes of the coarse levels, each with every atom of the level fitted; the
fine levels are in no path, and are left as they were.
"""

from __future__ import annotations

import equinox as eqx
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point, Tangent
from cascade.density.current import Current
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model
from cascade.dynamics.em_step import EMStep, EMStepInfo
from cascade.dynamics.paired_step import PairedStep

__all__ = ["CurrentStep"]


class CurrentStep(Frozen):
    """The step of the top of this file."""

    step: EMStep | PairedStep
    """The step taken on the cascade up to the level fitted."""
    current: Current = eqx.field(default_factory=Current)

    def told(self, x: Point[Coordinates], info: EMStepInfo) -> EMStepInfo:
        """``info`` of a step on the first levels of ``x``, as that of a step on all of them:
        the fine levels did not drift, and no noise was added to them (their variance is
        told as one, the drift being none)."""
        fine = tuple(x.value.levels)[info.drift.value.depth :]
        still = tuple(level.zeros() for level in fine)
        whole = tuple(
            jx.tree_map(lambda held: jx.ones(held.shape, held.dtype), level) for level in fine
        )
        return EMStepInfo(
            info.potential,
            info.log_likelihood,
            Tangent(Coordinates((*info.drift.value.levels, *still))),
            Coordinates((*info.variance.levels, *whole)),
        )

    @jx.compiled
    def __call__(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The point after one step from ``x`` on ``batch``, and what the step did."""

        def of(point: Point[Coordinates], its: Model) -> tuple[Point[Coordinates], EMStepInfo]:
            after, info = self.step(point, its, batch, key)
            return self.current.within(x, after), self.told(x, info)

        return self.current.each(x, model, of)
