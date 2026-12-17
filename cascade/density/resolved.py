"""How far a point is from the data at the resolution of the model, ``D_t``:

    D_t = KL(q ∗ k_t ‖ ν ∗ k_t),

with ``q`` the law of the data, ``ν`` the endpoint law of the point and ``k_t`` the Gaussian of
the variance ``t``, the temperature the model is at.  It is nothing where the point tells all
that can be seen of the data at ``t``, and it does not fall for a narrower kernel alone, as
``−log p_t`` does (``cascade.density.evaluation``): the two laws are blurred alike.

It is told from data the point was not fitted to.  With ``y'_m`` the ``M`` held-out data,
``y_n`` the ``N`` fitted and ``ξ_m`` one standard normal draw a held-out datum, the same at
every ``t``,

    z_m = y'_m + √t ξ_m,
    D_t ≈ (1/M) Σ_m [ log (1/N) Σ_n k_t(z_m − y_n) − log p_t(z_m | ν) ]:

the first term is ``q ∗ k_t`` told by the fitted data as ``N`` atoms of equal weight, the
second the point under the model at ``t``.  The first is a one-level cascade of scale 1 whose
atoms are the fitted data, scored as any point is.

Two things the estimate does: it may come out a little below nothing, the ``N`` data being
themselves an estimate of ``q``; and at a ``t`` so low that a ball of the kernel holds few of
the ``N`` data it grows for every point, the truth too.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.jx import Scalar
from cascade.density.euclidean import Coordinates, Level, Logits, Shifts
from cascade.density.expectation import expected
from cascade.density.model import Model
from cascade.density.search import PathSearch, Whole

__all__ = ["Resolved"]


class Resolved(Frozen):
    """``D_t`` of a point (the top of this file), for data of a Gaussian law."""

    search: PathSearch
    """The paths a blurred datum is scored over for the point."""
    particles: Point[Coordinates]
    """The fitted data as a cascade of one level: an atom a datum, of equal weights."""
    draw: Array
    """``(M, d)``: ``ξ``, a standard normal draw for every held-out datum."""

    @classmethod
    def of(cls, search: PathSearch, fitted: Array, held: Array, key: PRNGKeyArray) -> Resolved:
        """For the fitted data ``fitted`` ``(N, d)`` and the held-out ``held`` ``(M, d)``,
        the draws made with ``key``."""
        count = fitted.shape[0]
        even = Logits(jx.zeros((count,), fitted.dtype) - jnp.log(jx.asarray(count, fitted.dtype)))
        particles = Point(Coordinates((Level(Shifts(fitted), even),)))
        return cls(search, particles, jx.normal(key, held.shape, held.dtype))

    def __call__(self, x: Point[Coordinates], model: Model, held: Array) -> Scalar:
        """``D_t`` of ``x`` under ``model``, at the temperature of ``model``, on ``held``."""
        blurred = held + jnp.sqrt(model.temperature) * self.draw
        unit = Model(jx.ones((1,), held.dtype), model.law, model.temperature)
        told = expected(self.particles, unit, blurred, Whole()).log_likelihood
        own = expected(x, model, blurred, self.search).log_likelihood
        return jnp.mean(told - own)
