"""The sum over every pair of atoms of the last two levels, for shifts seen through a Gaussian.

A path of a datum ``y`` that takes the prefix ``p`` of the levels before, with the state
``x_p`` and the mass ``π_p``, then the atom ``b_i`` of the level before the last and ``c_j`` of
the last (each with its scale in it) has

    log π_p + log w_i + log w_j − |y − x_p − b_i − c_j|² / 2t − (d/2) log 2πt,

and with ``m = y − x_p`` the square is ``|m − b_i|² + |m − c_j|² − |m|² + 2 b_i·c_j``: a number
for ``i``, one for ``j``, one for the prefix, and an entry of a table of the atoms alone.  So
every pair is in the sum, ``P Q²`` of them for a datum, with no endpoint made.  The prefixes
are the heaviest of the datum (``cascade.density.ahead``).

``summed`` gives the sum of ``log p_t`` over the data and its differential in the
coordinates, the data taken a part at a time.  The differential is that of the E-step with
every pair in it: in the logit of an atom it is ``n − N w``, ``n`` the data the atom holds.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Cotangent, Frozen, Point
from cascade.base.jx import Scalar
from cascade.density.ahead import Ahead
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model

__all__ = ["Paired", "Summed"]


class Summed(Frozen):
    """What the sum is over a batch of data at a point."""

    log_likelihood: Scalar
    """``Σ_n log p_t(y_n)``."""
    slope: Cotangent[Coordinates]
    """Its differential in the coordinates of the point."""


class Paired(Frozen):
    """The sum of the top of this file."""

    ahead: Ahead
    """How the prefixes of a datum are found."""
    part: int = eqx.field(static=True, default=100)
    """The data taken at once."""

    def of_datum(self, coordinates: Coordinates, model: Model, point: Array) -> Scalar:
        """``log p_t`` of the datum ``point`` ``(d,)``: over its prefixes, each with every pair
        of atoms of the last two levels.  The cascade has two levels at least."""
        if coordinates.depth < 2:
            raise ValueError("a pair of levels is summed over: the cascade has two at least")
        t, odds = model.temperature, coordinates.log_weights()
        levels = list(coordinates.levels.items())
        taken = self.ahead.prefixes(coordinates, model, point, len(levels) - 2)
        states = model.origin(coordinates, (taken.shape[0],))
        masses = jx.zeros((taken.shape[0],), model.dtype)
        for level, its in levels[:-2]:
            states = states + model.scales[level] * self.ahead.shifts(its)[taken[:, level]]
            masses = masses + odds[level][taken[:, level]]
        (first, one), (second, two) = levels[-2:]
        left = point - states
        near = model.scales[first] * self.ahead.shifts(one)
        far = model.scales[second] * self.ahead.shifts(two)

        def about(moves: Array, logged: Array) -> Array:
            apart = jnp.sum((left[:, None, :] - moves[None]) ** 2, axis=-1)
            return logged[None, :] - 0.5 * apart / t

        constant = 0.5 * point.shape[0] * jnp.log(2.0 * jnp.pi * t)
        alone = masses + 0.5 * jnp.sum(left**2, axis=-1) / t - constant
        table = -(near @ far.T) / t
        return jx.logsumexp(
            alone[:, None, None]
            + about(near, odds[first])[:, :, None]
            + about(far, odds[second])[:, None, :]
            + table[None]
        )

    def summed(self, x: Point[Coordinates], model: Model, batch: Array) -> Summed:
        """The sum over ``batch`` ``(B, d)`` at ``x`` and its differential there."""
        count, dimension = batch.shape
        spare = (-count) % self.part
        data = jnp.concatenate([batch, jx.zeros((spare, dimension), batch.dtype)])
        real = jnp.concatenate([jx.ones((count,), batch.dtype), jx.zeros((spare,), batch.dtype)])

        def one(so_far: Coordinates, given: tuple[Array, Array]) -> tuple[Coordinates, Scalar]:
            some, kept = given

            def total(coordinates: Coordinates) -> Scalar:
                def of(point: Array) -> Scalar:
                    return self.of_datum(coordinates, model, point)

                return jnp.sum(kept * jx.vmap(of)(some))

            value, slope = jx.value_and_grad(total)(x.value)
            return so_far + slope, value

        parts = (data.reshape(-1, self.part, dimension), real.reshape(-1, self.part))
        slope, values = jx.scan(one, x.value.zeros(), parts)
        return Summed(jnp.sum(values), Cotangent(slope))
