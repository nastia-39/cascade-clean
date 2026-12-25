"""The E-step: the moments of the particles at a point (``dyadic.em.moments``).

``Expectation`` is all a step asks of the data.  ``Direct`` is the E-step of a mixture seen
as it is, every datum against every particle; a fit whose particles are seen through
something else gives its own.
"""

from __future__ import annotations

from typing import Protocol

import equinox as eqx
import jax
from jaxtyping import Array, Float

from dyadic.data import Batches
from dyadic.em.moments import Moments
from dyadic.model.kernel import Gaussian
from dyadic.model.particles import Particles

__all__ = ["Direct", "Expectation"]


class Expectation(Protocol):
    """What gives the moments of the particles at a point."""

    def __call__(self, at: Particles) -> Moments:
        """The moments at ``at``."""
        ...


class Direct(eqx.Module):
    """The E-step of ``q(y) = Σ_j w_j k_t(y − x_j)`` on data: for every datum the shares of
    all the particles, a batch of the data at a time."""

    data: Batches
    kernel: Gaussian

    @eqx.filter_jit
    def __call__(self, at: Particles) -> Moments:
        """The moments at ``at``."""
        log_weights = at.log_weights

        def of(batch: Float[Array, "B D"]) -> Moments:
            scores = log_weights + self.kernel.excess(batch, at.positions)
            total = jax.nn.logsumexp(scores, axis=1)
            return Moments.of(scores - total[:, None], batch, total)

        return self.data.summed(of, Moments.none(at.count, at.dimension))
