"""The atoms of a level: ``R`` of them, each a mass, the field of its logit and the field of
its move (Definition 3 of the paper), the fields held as the coefficients of their features
(``dyadic.model.basis``):

    π_j = exp(u_j) / Σ_i exp(u_i)    u_j ∈ R              the mass of the atom
    g_j(x) = a_j · φ(x)              a_j ∈ R^G            how its logit changes with the state
    v_j(x) = b_jᵀ ψ(x)               b_j ∈ R^{F × D}      its move there

``φ`` the features of the logits and ``ψ`` those of the moves, which may be cut at orders of
their own.  At an input state ``x`` the atom ``j`` is taken with the weight

    w_j(x) = π_j exp g_j(x) / Σ_i π_i exp g_i(x),

and the level ``i`` then takes the state to ``x + 2⁻ⁱ v_j(x)``.

**The mass apart from the field.**  ``φ`` has no feature of the degree 0, so ``g_j`` is
nothing at the origin and ``π_j`` is the weight of the atom there: the Gaussian field of a
logit is its value at the origin and, independent of it, the field held at nothing there;
the second is ``g_j`` and the mass stands for the first, the same at every state.  The mass
is held as its logit ``u_j``, a Euclidean coordinate (``dyadic.model.logits``); an atom of no
mass, ``u_j = −inf``, is taken at no state.

With the moves cut at two orders an atom is an affine map under the envelope
``e(x) = exp(−|x|² / 2λ²)``: ``v_j(x) = e(x) (b + B x/λ)``, ``b`` the coefficients of the
feature of the degree 0 and the row ``c`` of ``Bᵀ`` those of the feature ``x_c / λ``.

**The priors** (``dyadic.em.blocks``): every coefficient of every atom ``N(0, 1)``, whatever
its mass, and a Dirichlet of the masses.  A truth is drawn with every coefficient ``N(0, 1)``
and its atoms of one mass.

The coefficients are Euclidean coordinates: a fit moves along straight lines in them
(``Level.toward``).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from dyadic.model import logits as weighing
from dyadic.model.basis import Basis
from dyadic.numbers import product

__all__ = ["Level"]


class Level(eqx.Module):
    """``R`` atoms of one level (the top of this file)."""

    logits: Float[Array, "R G"]
    """``a``: the coefficients of the field of the logit of every atom."""
    moves: Float[Array, "R F D"]
    """``b``: the coefficients of the move of every atom, a row for every feature."""
    masses: Float[Array, " R"]
    """``u``: the logit of the mass of every atom; ``−inf`` for an atom of no mass."""

    @classmethod
    def drawn(cls, key: PRNGKeyArray, count: int, of_logits: Basis, of_moves: Basis) -> Level:
        """``count`` atoms of one mass, every coefficient ``N(0, 1)``: logits on the
        features ``of_logits``, moves on ``of_moves``."""
        scalar, vector = jax.random.split(key)
        logits = jax.random.normal(scalar, (count, of_logits.count), jnp.float32)
        moves = jax.random.normal(vector, (count, of_moves.count, of_moves.dimension), jnp.float32)
        return cls(logits, moves, weighing.even(count))

    @property
    def count(self) -> int:
        """``R``."""
        return self.moves.shape[0]

    @property
    def dimension(self) -> int:
        """``D``."""
        return self.moves.shape[2]

    @property
    def log_masses(self) -> Float[Array, " R"]:
        """``log π``."""
        return weighing.held(self.masses)

    def log_weights(self, features: Float[Array, "*S G"]) -> Float[Array, "*S R"]:
        """``log w_j(x)`` of every atom at the states whose features of the logits are
        ``features``."""
        fields = self.log_masses + features @ self.logits.T
        return fields - jax.nn.logsumexp(fields, axis=-1, keepdims=True)

    def displacements(self, features: Float[Array, "*S F"]) -> Float[Array, "*S R D"]:
        """``v_j(x)`` of every atom at the states whose features of the moves are
        ``features``."""
        return product("...f,jfd->...jd", features, self.moves)

    @property
    def squares(self) -> Float[Array, " R"]:
        """``|a_j|² + |b_j|²`` of every atom."""
        return jnp.sum(self.logits**2, axis=1) + jnp.sum(self.moves**2, axis=(1, 2))

    @property
    def energy(self) -> Float[Array, ""]:
        """``½ Σ_j (|a_j|² + |b_j|²)`` over the atoms that have mass: ``−log`` of the prior
        of their coefficients, up to a constant."""
        return 0.5 * jnp.sum(jnp.where(jnp.exp(self.log_masses) > 0.0, self.squares, 0.0))

    def toward(self, to: Level, part: float | Float[Array, ""]) -> Level:
        """The level the part ``part``, from 0 to 1, of the way from this one to ``to`` along
        the straight line in the coefficients and in the logits of the masses: an atom of
        no mass at either end has none on the way between them."""
        logits = self.logits + part * (to.logits - self.logits)
        moves = self.moves + part * (to.moves - self.moves)
        return Level(logits, moves, weighing.between(self.masses, to.masses, part))
