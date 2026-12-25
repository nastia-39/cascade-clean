"""The potential of a fit of several levels, and for every atom where it is best with the
others held.

    F = −Σ_n log q̃(y_n) + (γ/2) Σ_j |x_j|² + (λ/2) Σ_maps |A_k|² − (a − 1) Σ_atoms log w

for a cascade (``dyadic.model.cascade``), ``q̃`` its density through the prefixes taken for
every datum (``dyadic.em.paths``), the sums over the atoms of every level.

**The function of the complete data.**  With the shares of the data held as they are at a
point,

    C = (1/2t) Σ_n Σ_π r_nπ |y_n − e_π|² + the priors − Σ_atoms (N + a − 1) log w,

``N`` what an atom holds of the data, is ``F`` at that point up to a constant, nowhere below
it, and of the same slope there.

**One block an atom.**  The endpoint of a path is linear in any one of its atoms with the
others held, so ``C`` is quadratic in one atom, and its second differential there is the
block of the atom.  With ``Q`` the product of the maps of a path between the atom and the
last level, ``M_k = I + s A_k`` the maps of the last level and ``x`` the input state of the
atom's level on the path (the sums are ``PathMoments``):

    a shift x_j                G = (1/t) Σ r Qᵀ M_kᵀ M_k Q + γ I                     D × D
    a map of the last level    H = (s²/t) Σ r x xᵀ + λ I, on every row of the map    D × D
    a map before the last      B = (s²/t) Σ r (Qᵀ M_kᵀ M_k Q) ⊗ (x xᵀ) + λ I         D² × D²

The rows of a map of the last level do not meet: row ``a`` moves coordinate ``a`` of the
endpoint alone.  After a map before the last come the later maps, which mix the rows, and
the block of the whole map does not come apart.  The slope of ``F`` over the block of an
atom is the way to where ``C`` is least in it, which ``best`` gives for every atom; and the
weights of each level have their M-step as in a fit of one level (``Prior.wanted``).

**What is left out.**  ``C`` is not quadratic in the atoms of two levels together, the
endpoint is their product, and not convex.  The metric here is the blocks alone, with
nothing between two atoms: ``best`` is the least of ``C`` in every atom apart, not the least
of ``C``.  A step that takes every atom the part ``c`` toward its own is down the slope of
``F`` for ``c`` small; that ``F`` does not rise at a given ``c`` is not shown.

Both priors are to be there, ``γ > 0`` and ``λ > 0``: the block of an atom that holds no
datum is its prior alone, and the atom goes to nothing.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from dyadic.em.paths import PathMoments
from dyadic.model import logits as weighing
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian
from dyadic.model.maps import Maps
from dyadic.model.particles import Particles
from dyadic.model.prior import Prior
from dyadic.numbers import identity, solved

__all__ = ["Blocks"]


class Blocks(eqx.Module):
    """``F`` of the top of this file, made with its kernel and the prior of each level."""

    kernel: Gaussian
    of_shifts: Prior
    """``γ`` and ``a``."""
    of_maps: Prior
    """``λ`` and ``a``."""

    def potential(self, at: Cascade, moments: PathMoments) -> Float[Array, ""]:
        """``F`` at ``at`` less ``N H``, ``H`` the entropy of the kernel: a constant of the
        fit (``dyadic.model.kernel``)."""
        value = -moments.excess - self.of_shifts.log_density(at.shifts)
        for maps in at.maps:
            value = value - self.of_maps.log_density_of(maps.matrices, maps.log_weights)
        return value

    def shifts(self, at: Cascade, moments: PathMoments) -> Float[Array, "Q D"]:
        """Every shift where ``C`` is least in it."""
        variance, wide = self.kernel.variance, at.shifts.dimension
        block = moments.block / variance + self.of_shifts.precision * identity(wide)
        return solved(block, (moments.drawn / variance)[:, :, None])[:, :, 0]

    def maps(self, at: Cascade, moments: PathMoments, level: int) -> Float[Array, "R D D"]:
        """Every map of the level ``level`` where ``C`` is least in it."""
        sums, step, variance = moments.maps[level - 1], scale(level), self.kernel.variance
        count, wide = sums.drawn.shape[0], sums.drawn.shape[1]
        block = (step**2 / variance) * sums.block
        block = block + self.of_maps.precision * identity(block.shape[1])
        drawn = (step / variance) * sums.drawn
        if level == at.depth:
            return jnp.swapaxes(solved(block, jnp.swapaxes(drawn, 1, 2)), 1, 2)
        return solved(block, drawn.reshape(count, wide * wide, 1)).reshape(count, wide, wide)

    def best(self, at: Cascade, moments: PathMoments) -> Cascade:
        """Every atom where ``C`` is least in it with the others held, and the M-step of the
        weights of each level."""
        of_shifts = self.of_shifts.wanted(jnp.log(moments.held))
        maps = tuple(
            Maps(
                self.maps(at, moments, level),
                weighing.held(self.of_maps.wanted(jnp.log(sums.held))),
            )
            for level, sums in enumerate(moments.maps, start=1)
        )
        return Cascade(Particles(self.shifts(at, moments), weighing.held(of_shifts)), maps)
