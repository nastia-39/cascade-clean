"""One step with every pair of atoms of the last two levels in the E-step.

The step is that of ``cascade.dynamics.em_step`` in the metric of the data held
(``cascade.dynamics.held``), with the differential and the data an atom holds taken from the
whole sum over the pairs (``cascade.density.paired``) in place of a list of paths:

    dF = −d Σ_n log p_t(y_n) − d log prior,
    G^b = γ d + s_l² n / t,        G^z = α (1 + Q w) + N w,        n = ∂ Σ log p / ∂z + N w.

A cascade of one level has no pair: its step is the one it is given for that.

Shifts alone, seen through a Gaussian.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import PerLevel
from cascade.base.riemannian import DiagonalForm, DiagonalMetric, differential
from cascade.density.euclidean import Coordinates, Level, Logits, Shifts
from cascade.density.model import Model
from cascade.density.objective import Objective
from cascade.density.paired import Paired, Summed
from cascade.dynamics.em_step import EMStep, EMStepInfo, Pace

__all__ = ["PairedStep"]


class PairedStep(Frozen):
    """The step of the top of this file."""

    objective: Objective
    paired: Paired
    pace: Pace
    alone: EMStep
    """The step of a cascade of one level."""

    def metric(
        self, x: Point[Coordinates], model: Model, found: Summed, count: int
    ) -> DiagonalMetric[Coordinates]:
        """The metric of the data held at ``x``, with ``found`` the sum there over ``count``
        data."""

        def of_level(numbered: tuple[Level, Level, Array]) -> DiagonalForm[Level]:
            level, slope, scale = numbered
            weights = jnp.exp(level.logits.log_weights())
            held = jnp.maximum(slope.logits.value + count * weights, 0.0)
            shifts = self.paired.ahead.shifts(level)
            firm = (
                jx.zeros(shifts.shape, shifts.dtype)
                + (scale**2 * held / model.temperature)[:, None]
            )
            return DiagonalForm(
                Level(Shifts(firm), Logits(count * weights)),
                Level(
                    Shifts(jx.zeros(shifts.shape, shifts.dtype)),
                    Logits(count * weights * (1.0 - weights)),
                ),
            )

        told = zip(x.value.levels, found.slope.value.levels, model.scales, strict=True)
        forms = PerLevel(tuple(of_level(numbered) for numbered in told))
        return DiagonalMetric[Coordinates].of(
            self.objective.priors.form(x) + Coordinates.form(forms)
        )

    @jx.compiled
    def __call__(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The point after one step from ``x`` on ``batch``, and what the step did."""
        if x.value.depth == 1:
            return self.alone(x, model, batch, key)
        found = self.paired.summed(x, model, batch)
        priced, of_priors = differential(lambda held: -self.objective.log_priors(held), x)
        metric = self.metric(x, model, found, batch.shape[0])
        after, drift, variance = self.pace.stepped(x, of_priors - found.slope, metric, key)
        info = EMStepInfo(
            priced - found.log_likelihood, found.log_likelihood / batch.shape[0], drift, variance
        )
        return after, info
