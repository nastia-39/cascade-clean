"""The E-step with the paths of a datum drawn, not ranked.

The heaviest paths of a datum (``cascade.density.search``) are not of the measures of the
levels: atoms that are one weigh the same on every path, the list is filled with the paths of
the heavier of them, and the lighter are left with no share.  Here ``S`` paths are drawn from
the law of the paths given the datum, so that a path has, in the mean, the share the whole sum
gives it: atoms that are one are drawn as their weights are, and every level has its own atoms
in the paths, whatever their number.

The paths are drawn from the coarsest level down.  With ``g_l(y | x)`` the law of the datum
about a state ``x`` reached after the level ``l``, everything finer spreading the endpoint as
the prior would (the guess of ``Beam.found``; after the last level it is the law of the datum
itself), a prefix that reached ``x`` and takes the atom ``i`` of the level ``l`` to ``x'``
weighs

    w_{l,i} g_l(y | x') / g_{l−1}(y | x),

and of the ``S · Q_l`` prefixes so made of the ``S`` before them, ``S`` are drawn as they
weigh, one from each of ``S`` equal parts of the whole, each with a draw of its own: with one
draw for all of them, prefixes that weigh the same would all take the same atom.  What a
datum weighs is told by the
product over the levels of the means of those weights, whose mean over the draws is
``p_t(y)``.  The shares of the paths drawn are equal, ``1 / S``: a path drawn twice is twice
in the list.

Nothing here is of the rule of the atoms: a state is moved by ``Atoms.fans``.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import Paths
from cascade.base.jx import Scalar
from cascade.density.euclidean import Coordinates
from cascade.density.expectation import Expected
from cascade.density.model import Model

__all__ = ["Drawn"]


class Drawn(Frozen):
    """The E-step of the top of this file."""

    size: int = eqx.field(static=True)
    """``S``: the paths drawn for a datum."""

    def __check_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("a datum has a path drawn at least")

    def taken(self, weighed: Array, key: PRNGKeyArray) -> Array:
        """``(S,)``: which of the entries of ``weighed`` ``(M,)``, logarithms of weights, are
        drawn: each as often, in the mean, as ``S`` times its part of the whole; one from
        each of ``S`` equal parts of the whole."""
        chance = jnp.exp(weighed - jx.logsumexp(weighed))
        rungs = (jx.uniform(key, (self.size,), weighed.dtype) + jx.arange(self.size)) / self.size
        return jnp.clip(jnp.searchsorted(jnp.cumsum(chance), rungs), 0, weighed.shape[0] - 1)

    def of_datum(
        self, coordinates: Coordinates, model: Model, point: Array, key: PRNGKeyArray
    ) -> tuple[Array, Scalar]:
        """The paths ``(S, L)`` drawn for the datum ``point`` ``(d,)``, and what is told of
        ``log p_t`` of it."""
        odds, finer = coordinates.log_weights(), model.finer()
        keys = jx.split_key(key, coordinates.depth)
        states = model.origin(coordinates, (1,))
        before = jx.zeros((1,), model.dtype)
        paths = jx.zeros((1, coordinates.depth), int)
        nothing = jx.zeros((), model.dtype)
        # ``around`` leaves out what is the same about every state
        total = model.seen.log_density(point, point) - model.seen.around(point, point, nothing)
        for index, (level, its) in enumerate(coordinates.levels.items()):
            room, held = its.atoms.count, states.shape[0]
            placed = states[:, None, :] + model.scales[level] * its.atoms.fans(states)
            later = coordinates.levels.after(level)
            spread = (
                jx.zeros((held, room), model.dtype)
                if later is None
                else finer[level] * later.atoms.spread(placed)
            )
            seen = model.seen.around(point, placed, spread)  # (S, Q), as ``placed`` (S, Q, d)
            weighed = (odds[level][None, :] + seen - before[:, None]).reshape(-1)
            total = total + jx.logsumexp(weighed) - jnp.log(jx.asarray(held, model.dtype))
            drawn = self.taken(weighed, keys[index])
            behind, taken = drawn // room, drawn % room
            states, before = placed[behind, taken], seen[behind, taken]
            paths = paths[behind].at[:, level].set(taken)
        return paths, total

    def expected(
        self, x: Point[Coordinates], model: Model, batch: Array, key: PRNGKeyArray
    ) -> Expected:
        """The E-step at ``x`` for ``batch`` ``(B, d)``, with the draws of ``key``."""
        keys = jx.split_key(key, batch.shape[0])

        def one(point: Array, own: PRNGKeyArray) -> tuple[Array, Scalar]:
            return self.of_datum(x.value, model, point, own)

        paths, totals = jx.vmap(one)(batch, keys)
        shares = jx.full((batch.shape[0], self.size), 1.0 / self.size, model.dtype)
        return Expected(Paths(paths), shares, totals)
