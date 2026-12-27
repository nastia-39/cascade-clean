"""What a fit of a cascade goes down, and where a whole step takes every atom.

    ℓ = −Σ_n log q̃(y_n) + Σ_levels [ ½ Σ_j |θ_j|² − (a − 1) Σ_j log π_j ]

for a cascade (``dyadic.model.cascade``): ``q̃`` its density through the prefixes taken for
every datum (``dyadic.em.paths``), ``θ_j`` the coefficients of the logit and of the move of an
atom and ``π_j`` its mass (``dyadic.model.level``).  It is ``−log`` of the data and of the
priors of the model together:

    ½ Σ_j |θ_j|²             every coefficient of every atom ``N(0, 1)``, whatever its mass.
                             Summed over the atoms that have mass: the coefficients of one
                             without are read by nothing.
    −(a − 1) Σ_j log π_j     a Dirichlet of the masses, its density taken on the simplex.
                             Below ``a = 1`` it is the less the fewer atoms hold the mass:
                             of copies of an atom it keeps one.  ``a`` is a setting, and
                             that the density is taken on the simplex and not in the logits
                             of the masses is chosen: neither is derived.

**A step.**  Every coordinate of the fit is Euclidean: the coefficients of the atoms and the
logits ``u`` of their masses.  With ``G`` a metric at the point, positive,

    (θ, u)  ←  (θ, u) − c G⁻¹ ∇ℓ,

the part ``c`` of the way to what ``best`` gives; a step is down the slope of ``ℓ`` for ``c``
small.  The slope and the metric are sums over the data and what the priors add, so they are
had a batch at a time.  ``G`` is made of one block for the logit of every atom, one for its
move and one number for its mass, with nothing between two atoms nor between the three of
one.

**The coefficients of an atom.**  A block is the sum of the E-step (``PathMoments``, where
the sums are written out) and the identity, the second differential of ``½ |θ|²``:

    the logit of an atom           Σ r w_j φ φᵀ + I                        G × G
    its move, the last level       (s²/t) Σ r ψ ψᵀ + I                     F × F
    its move, a level before       (s²/t) Σ r (ψ ψᵀ) ⊗ (Qᵀ Q) + I          F D × F D

With the shares of the data held as they are at the point, the function of the complete data
``C`` is ``ℓ`` there up to a constant, nowhere below it, and of the same slope.  For a move
of the last level ``C`` is quadratic and the block is its second differential; for a move
before the last the endpoint is taken as linear in the move and the weights of the later
levels as held; for a logit the block is no less than the second differential of ``C``.

**The mass of an atom.**  With ``N_j`` what the atom holds, ``Ñ_j`` what it is due by its
weights as they are, and ``R`` the atoms of the level,

    −∂ℓ/∂u_j = N_j − Ñ_j + (a − 1)(1 − R π_j),        the block  Ñ_j.

In the logits of the masses the second differential of ``C`` is ``Σ r (diag w − w wᵀ)``, no
more than ``diag Ñ``, the block; below ``a = 1`` that of the Dirichlet is not positive, and
nothing is added for it.  So a whole step is

    u*_j = u_j + (N_j − Ñ_j + (a − 1)(1 − R π_j)) / Ñ_j.

With no field ``Ñ_j = N π_j``, and the masses rest where ``π_j ∝ N_j + a − 1``.  The step is
the slope over the block and no threshold on what an atom holds: an atom that holds less
than it is due goes down, the faster the less it has, and one that is due nothing at all,
whose block is nothing, goes to no mass at once where its slope is down.  An atom of no mass
is read by nothing and stays as it is.

**What is left out.**  Every atom is moved at once, each by its own block: ``θ*`` is not
where ``C`` is least, and that ``ℓ`` does not rise at a given ``c`` is not shown.  The step
of a mass is linear in its slope where the way to where the masses rest is not: an atom that
holds many times what it is due goes past it.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from dyadic.em.paths import LevelMoments, PathMoments
from dyadic.model.cascade import Cascade
from dyadic.model.level import Level
from dyadic.numbers import identity, real, solved, zeros

__all__ = ["Blocks"]


class Blocks(eqx.Module):
    """``ℓ`` of the top of this file, and the step of every atom."""

    concentration: Float[Array, ""] = eqx.field(default_factory=lambda: real(0.0))
    """``a``: of the Dirichlet of the masses; at 1 it is uniform on the simplex."""

    def potential(self, at: Cascade, moments: PathMoments) -> Float[Array, ""]:
        """``ℓ`` at ``at`` less ``N H``, ``H`` the entropy of the kernel: a constant of the
        fit (``dyadic.model.kernel``).  Of the Dirichlet, the atoms that have mass: for one
        without it is infinite, as the density is."""
        total = -moments.excess + at.energy
        for level in at.levels:
            logs = level.log_masses
            total = total - (self.concentration - 1.0) * jnp.sum(
                jnp.where(jnp.exp(logs) > 0.0, logs, 0.0)
            )
        return total

    def level(self, here: Level, sums: LevelMoments) -> Level:
        """Every atom of the level ``here`` a whole step on: its logit and its move, each
        by its own block, and its mass."""
        count, marks, wide = here.moves.shape
        logs = here.log_masses
        masses = jnp.exp(logs)
        alive = masses > 0.0
        signs = here.logits.shape[1]
        logits = here.logits
        if signs > 0:
            of_logits = sums.logit_block + identity(signs)
            down = jnp.where(alive[:, None], sums.logit_slope - logits, 0.0)
            logits = logits + solved(of_logits, down[:, :, None])[:, :, 0]
        size = sums.move_block.shape[1]
        of_moves = sums.move_block + identity(size)
        fall = jnp.where(alive[:, None, None], sums.move_slope - here.moves, 0.0)
        way = solved(of_moves, fall.reshape(count, size, -1))
        slope = sums.held - sums.due + (self.concentration - 1.0) * (1.0 - count * masses)
        due = sums.due > 0.0
        gone = jnp.where(slope < 0.0, -jnp.inf, logs)
        after = jnp.where(due, logs + slope / jnp.where(due, sums.due, 1.0), gone)
        held = jnp.where(alive, after, here.masses)
        return Level(logits, here.moves + way.reshape(count, marks, wide), held)

    def best(self, at: Cascade, moments: PathMoments) -> Cascade:
        """``θ*`` and ``u*``: every atom of every level a whole step from ``at``."""
        levels = tuple(
            self.level(here, sums) for here, sums in zip(at.levels, moments.levels, strict=True)
        )
        return Cascade(levels, at.of_logits, at.of_moves)

    def moved(self, at: Cascade, after: Cascade, moments: PathMoments) -> Float[Array, ""]:
        """The mass that went from an atom to another between ``at`` and ``after``, in data:
        ``(N/2) Σ_j |π'_j − π_j|`` of every level, summed."""
        total = zeros()
        for here, there in zip(at.levels, after.levels, strict=True):
            gone = jnp.abs(jnp.exp(there.log_masses) - jnp.exp(here.log_masses))
            total = total + 0.5 * jnp.sum(gone)
        return moments.count * total
