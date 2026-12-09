"""How the paths of a datum are found at a point (``PathSearch``).

A path takes one atom of every level (CLAUDE.md §1).  A datum has ``Π_l Q_l`` of them; the
E-step weighs ``Whole``, every one, or ``Beam``, the heaviest few.  Either gives paths only:
``found`` is the ``Paths`` (``cascade.base.index``) of the data, ``(B, S, L)`` integers: the atom
each of the ``S`` paths of each of the ``B`` data takes on every level; ``S`` is known from the
sizes of the levels alone.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen
from cascade.base.index import Paths
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model

__all__ = ["Beam", "PathSearch", "Whole"]


class Beam(Frozen):
    """The heaviest paths of a datum, found from the coarsest level down."""

    size: int = eqx.field(static=True)
    """``S``: the paths kept for a datum."""
    width: int = eqx.field(static=True)
    """``W ≥ S``: the prefixes kept for a datum at every level."""

    def __check_init__(self) -> None:
        if not 0 < self.size <= self.width:
            raise ValueError("a beam keeps 0 < size <= width")

    def found(self, coordinates: Coordinates, model: Model, batch: Array) -> Paths:
        """``min(S, Π_l Q_l)`` paths for each datum of ``batch`` ``(B, d)``, heaviest first.

        After level ``l`` there are ``Q_0 ⋯ Q_l`` prefixes, and the ``min(W, Q_0 ⋯ Q_l)`` best
        are kept: every one kept is a prefix, at every level.  A prefix that has reached the
        state ``x`` after level ``l`` with mass ``π`` is scored as if everything finer spread
        the endpoint about ``x`` as the prior would, every coordinate with the variance

            ρ = v(x) Σ_{m>l} s_m²,

        ``v`` the variance the prior gives one coordinate of the next level's ``φ`` at ``x``
        (``spread`` of its atoms): ``log π`` and the law of the datum about ``x``
        (``Observation.around``), for a Gaussian ``−|y − x|² / 2(t + ρ) − (d/2) log(t + ρ)``.
        After the last level ``ρ = 0`` and the score is the path's own, up to what is the same
        for every path.  The guess is chosen, not derived."""
        depth = coordinates.depth
        odds, finer = coordinates.log_weights(), model.finer()

        def one(point: Array) -> Array:
            states = model.origin(coordinates, (1,))
            masses = jx.zeros((1,), model.dtype)
            paths = jx.zeros((1, depth), int)
            for level, its in coordinates.levels.items():
                room = its.atoms.count
                placed = states[:, None, :] + model.scales[level] * its.atoms.fans(states)
                mass = masses[:, None] + odds[level][None, :]  # (W, Q), as ``placed`` (W, Q, d)
                later = coordinates.levels.after(level)
                nothing = jx.zeros(mass.shape, model.dtype)
                spread = nothing if later is None else finer[level] * later.atoms.spread(placed)
                mark = mass + model.seen.around(point, placed, spread)
                kept = min(self.width, states.shape[0] * room)
                best = jx.top_k(mark.reshape(-1), kept)[1]
                before, taken = best // room, best % room
                states, masses = placed[before, taken], mass[before, taken]
                paths = paths[before].at[:, level].set(taken)
            return paths[: self.size]

        return Paths(jx.vmap(one)(batch))


class Whole(Frozen):
    """Every path, ``Π_l Q_l`` of them: the sum over paths is the whole one."""

    def found(self, coordinates: Coordinates, model: Model, batch: Array) -> Paths:
        """Every path for each datum of ``batch`` ``(B, d)``."""
        counts = [level.atoms.count for level in coordinates.levels]
        grid = jnp.meshgrid(*[jx.arange(count) for count in counts], indexing="ij")
        paths = jnp.stack([axis.reshape(-1) for axis in grid], axis=-1)
        every = (batch.shape[0], math.prod(counts), len(counts))
        return Paths(jnp.broadcast_to(paths[None], every))


type PathSearch = Beam | Whole
"""Which paths the E-step weighs for a datum."""
