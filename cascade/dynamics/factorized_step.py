"""One step on the atoms and the weights with the levels taken apart in the E-step
(``cascade.density.factorized``): the step of ``cascade.dynamics.em_step`` with the shares
of the atoms in place of those of the paths.

    the E-step        ``q_l`` of every level for every datum        ``Factorized.found``
    the differential  of the bound with the shares held             ``Factorized.potential``
    the metric        that of the data an atom holds (``cascade.dynamics.held``):

        G^b = γ d + s_l² n_{l,i} / t,    n_{l,i} = Σ_n q_{n,l}(i),    G^z = α (1 + Q w) + N w,

    the second partial of the bound in a coordinate of ``b_{l,i}`` with the shares held.

What a step tells as its likelihood (``EMStepInfo.log_likelihood``) is the bound.

Shifts alone.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import LevelIdx, PerLevel
from cascade.base.jx import Scalar
from cascade.base.riemannian import DiagonalForm, DiagonalMetric, differential
from cascade.density.euclidean import Coordinates, Level, Logits, Shifts
from cascade.density.factorized import Factored, Factorized
from cascade.density.model import Model
from cascade.density.objective import Objective
from cascade.dynamics.em_step import EMStepInfo, Pace, retracted

__all__ = ["FactorizedStep"]


class FactorizedStep(Frozen):
    """The step of the top of this file."""

    objective: Objective
    """For the priors: the paths of its ``F`` are not used."""
    factorized: Factorized
    pace: Pace = eqx.field(default_factory=Pace)

    def metric(
        self, x: Point[Coordinates], model: Model, found: Factored
    ) -> DiagonalMetric[Coordinates]:
        """The metric at ``x`` with the shares of ``found``."""

        def of_level(level: LevelIdx, its: Level) -> DiagonalForm[Level]:
            own = found.shares[level]
            held = model.scales[level] ** 2 * jnp.sum(own, axis=0) / model.temperature
            weights = jnp.exp(its.logits.log_weights())
            stiff = jnp.broadcast_to(held[:, None], (its.atoms.count, its.atoms.dimension))
            return DiagonalForm(
                Level(Shifts(stiff), Logits(own.shape[0] * weights)),
                Level(its.atoms.zeros(), Logits(own.shape[0] * weights * (1.0 - weights))),
            )

        forms = tuple(of_level(level, its) for level, its in x.value.levels.items())
        return DiagonalMetric[Coordinates].of(
            self.objective.priors.form(x) + Coordinates.form(PerLevel(forms))
        )

    @jx.compiled
    def __call__(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The point after one step from ``x`` on ``batch``, and what the step did."""
        c, epsilon = self.pace.caution, self.pace.noise
        found = self.factorized.found(x, model, batch)

        def held(coordinates: Coordinates) -> Scalar:
            return self.factorized.potential(
                coordinates, model, found, batch
            ) - self.objective.log_priors(coordinates)

        xi = differential(held, x)[1]
        metric = self.metric(x, model, found)
        drift = (-c) * metric.sharp(xi) + (epsilon * c) * metric.divergence()
        noise = jnp.sqrt(2.0 * epsilon * c) * metric.noise(key)
        info = EMStepInfo(
            -jnp.sum(found.bound) - self.objective.log_priors(x.value),
            jnp.mean(found.bound),
            drift,
            (2.0 * epsilon * c) * metric.cometric(),
        )
        return retracted(x + (drift + noise)), info
