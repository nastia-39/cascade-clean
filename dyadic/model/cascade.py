"""The point of a fit: a cascade from the origin (Definition 3 of the paper).

    level i = 0 … L − 1    ``R`` atoms, each a mass, the field of its logit and the field
                           of its move (``dyadic.model.level``); it reads a state ``x``, takes the
                           atom ``j`` with the weight ``w_j(x)`` and gives
                           ``x + s_i v_j(x)``, ``s_i = 2⁻ⁱ``

A path takes one atom of every level from ``x_0 = 0``.  The state the level ``i`` reads on it
is its input state ``x_i``, and the atom is taken by the weights there: the weight of the path
is ``Π_i w_{j_i}(x_i)``, and the state after the last level, ``x_L``, is its endpoint.  The
law of the endpoints, seen through the kernel, is what the data are fitted by:

    q(y) = Σ_paths w_path N(y; e_path, t I).

The scale of a level is not fitted.  A cascade of no level is the origin alone.

The level 0 reads the origin and no other state, where every feature but that of the degree
0 is nothing: its atoms are shifts ``b_j`` of the weights ``π_j``, ``b_j`` the coefficients
of that feature of the moves, and its other coefficients are read by nothing.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from dyadic.model.basis import Basis
from dyadic.model.level import Level
from dyadic.model.particles import Particles
from dyadic.numbers import zeros

__all__ = ["Cascade", "scale"]


def scale(level: int) -> float:
    """``s_i = 2⁻ⁱ``: the scale of the level ``level``."""
    return 0.5**level


class Cascade(eqx.Module):
    """The levels of the top of this file."""

    levels: tuple[Level, ...]
    """The level ``i`` at the place ``i``."""
    of_logits: Basis
    """The features the logits of every level are sums of."""
    of_moves: Basis
    """Those of the moves."""

    @classmethod
    def none(cls, of_logits: Basis, of_moves: Basis) -> Cascade:
        """The cascade of no level, on the features ``of_logits`` and ``of_moves``."""
        return cls((), of_logits, of_moves)

    @property
    def depth(self) -> int:
        """``L``: the levels; the last is the level ``depth − 1``."""
        return len(self.levels)

    @property
    def dimension(self) -> int:
        """``D``."""
        return self.of_moves.dimension

    def opened(self, level: Level) -> Cascade:
        """This cascade with one level more, of the atoms ``level``."""
        return Cascade((*self.levels, level), self.of_logits, self.of_moves)

    def read(
        self, level: int, states: Float[Array, "*S D"]
    ) -> tuple[Float[Array, "*S R"], Float[Array, "*S R D"]]:
        """What the level ``level`` makes of ``states`` read as its input states: for every
        atom ``log w_j(x)`` and the state after it, ``x + s v_j(x)``."""
        atoms = self.levels[level]
        logs = atoms.log_weights(self.of_logits.features(states))
        moves = atoms.displacements(self.of_moves.features(states))
        return logs, states[..., None, :] + scale(level) * moves

    @property
    def endpoints(self) -> Particles:
        """The endpoints of all the paths with the weights of the paths; the path
        ``(j_0, …, j_{L−1})`` at the place ``((j_0 R_1 + j_1) R_2 + j_2) …``.  As many as
        the product of the atoms of the levels: for cascades small enough to be written
        out."""
        places, logs = zeros(1, self.dimension), zeros(1)
        for level in range(self.depth):
            taken, after = self.read(level, places)
            places = after.reshape(-1, self.dimension)
            logs = (logs[:, None] + taken).reshape(-1)
        return Particles(places, logs)

    def drawn(self, key: PRNGKeyArray, count: int) -> Float[Array, "N D"]:
        """The endpoints of ``count`` paths, each drawn a level at a time from the origin:
        the atom of a level by the weights at the state the path has reached."""
        states = zeros(count, self.dimension)
        for level in range(self.depth):
            taken, after = self.read(level, states)
            atom = jax.random.categorical(jax.random.fold_in(key, level), taken, axis=-1)
            states = jnp.take_along_axis(after, atom[:, None, None], axis=1)[:, 0, :]
        return states

    @property
    def energy(self) -> Float[Array, ""]:
        """``½ Σ_j |θ_j|²`` of every level, summed (``Level.energy``)."""
        total = zeros()
        for level in self.levels:
            total = total + level.energy
        return total

    def toward(self, to: Cascade, part: float | Float[Array, ""]) -> Cascade:
        """The cascade the part ``part``, from 0 to 1, of the way from this one to ``to``
        along the straight line in the coefficients of every atom."""
        levels = tuple(
            here.toward(there, part) for here, there in zip(self.levels, to.levels, strict=True)
        )
        return Cascade(levels, self.of_logits, self.of_moves)
