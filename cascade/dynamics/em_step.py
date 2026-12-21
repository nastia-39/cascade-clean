"""One step on the atoms and the weights of a cascade, whole: the E-step at the point, then a
noisy step down the potential in the metric there.

With ``c`` and ``ε`` of ``Pace``, at the point ``x`` on the data ``batch`` under ``model``:

    the E-step        the shares of every path for every datum       ``expected``
    the differential  ``dF`` of the objective with the shares held   ``Objective``
    the metric        ``G`` at ``x``, from the same shares           ``Fisher.at``

    drift   = −c G⁻¹ dF + ε c div G⁻¹
    noise   = √(2 ε c) G^{−1/2} ξ,          ξ ~ N(0, I)
    x       ← R(x + drift + noise)

an Euler step of the diffusion that keeps ``exp(−F / ε)``; ``R`` (``retracted``) shifts the
logits of a level so that ``z = log w``.  A step knows nothing of temperatures or of when to
stop: the model it is given is at a temperature, and what it did is told in ``EMStepInfo``
for whoever decides those (``cascade.dynamics.annealing``).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Cotangent, Frozen, Point, Tangent
from cascade.base.jx import Scalar
from cascade.base.riemannian import differential
from cascade.density.euclidean import LEAST_LOGIT, Coordinates, Level, Logits
from cascade.density.expectation import Expected, expected
from cascade.density.model import Model
from cascade.density.objective import Objective
from cascade.density.search import PathSearch
from cascade.dynamics.metric import Fisher, Metric

__all__ = ["EMStep", "EMStepInfo", "Pace", "retracted"]


class Pace(Frozen):
    """How a step is taken."""

    caution: float | Scalar = 0.1
    """``c``: the time of a step.  Chosen, not derived: the result must not change when it is
    halved."""
    noise: float | Scalar = 1.0
    """``ε``: the law the dynamics keep is ``exp(−F / ε)``.  At 1 the posterior."""

    def stepped(
        self, x: Point[Coordinates], xi: Cotangent[Coordinates], metric: Metric, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], Tangent[Coordinates], Coordinates]:
        """The point after the step from ``x`` down ``xi``, the differential of the potential
        there, in ``metric``; how far the drift moved every coordinate; and the variance of
        the noise added to each."""
        c, epsilon = self.caution, self.noise
        drift = (-c) * metric.sharp(xi) + (epsilon * c) * metric.divergence()
        noise = jnp.sqrt(2.0 * epsilon * c) * metric.noise(key)
        return retracted(x + (drift + noise)), drift, (2.0 * epsilon * c) * metric.cometric()


class EMStepInfo(Frozen):
    """What one step did."""

    potential: Scalar
    """``F`` at the point the step was taken from, with the shares of its E-step."""
    log_likelihood: Scalar
    """``log p_t`` a datum there, the mean over the data of the step."""
    drift: Tangent[Coordinates]
    """How far the drift moved every coordinate."""
    variance: Coordinates
    """The variance of the noise added to every coordinate, ``2 ε c / G``."""

    def checked(self) -> EMStepInfo:
        """Itself, where the step was a sound one.  Raises ``FloatingPointError`` where its
        potential or its drift is no number: the point after it is then none either, and no
        further step can mend it.  For the loop that takes the steps, not for compiled
        code: it reads the numbers."""
        drifts = jx.tree_leaves(self.drift)
        sound = jnp.isfinite(self.potential) & jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in drifts])
        )
        if not bool(sound):
            raise FloatingPointError(
                f"a step from a potential of {float(self.potential):.6g} is not finite"
            )
        return self


def retracted(x: Point[Coordinates]) -> Point[Coordinates]:
    """The point with the logits of every level shifted so that ``z = log w``, and none left
    below ``LEAST_LOGIT``.  The weights of the point are as they were, but for those so
    held."""

    def shifted(given: Array) -> Array:
        return jnp.maximum(given - jx.logsumexp(given), LEAST_LOGIT)

    levels = tuple(
        Level(level.atoms, Logits(shifted(level.logits.value))) for level in x.value.levels
    )
    return Point(Coordinates(levels))


class EMStep(Frozen):
    """The step of the top of this file."""

    objective: Objective
    fisher: Fisher
    search: PathSearch
    """The paths the E-step is taken over."""
    pace: Pace

    @jx.compiled
    def __call__(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The point after one step from ``x`` on ``batch``, and what the step did."""
        return self.moved(x, model, expected(x, model, batch, self.search), batch, key)

    def moved(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, key: PRNGKeyArray
    ) -> tuple[Point[Coordinates], EMStepInfo]:
        """The step with the E-step ``found`` at ``x`` given."""

        def held(coordinates: Coordinates) -> Scalar:
            return self.objective(coordinates, model, found, batch)

        xi = differential(held, x)[1]
        metric = self.fisher.at(x, model, found, batch, self.objective.priors)
        after, drift, variance = self.pace.stepped(x, xi, metric, key)
        info = EMStepInfo(
            self.objective.potential(x, model, found),
            jnp.mean(found.log_likelihood),
            drift,
            variance,
        )
        return after, info
