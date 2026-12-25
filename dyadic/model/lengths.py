"""The length of every level, and what a level is given by it.

A move of the level ``i`` is to have the length ``ℓ_i = 2⁻ⁱ ℓ_0``, and ``ℓ_0`` is that of the
data: ``ℓ_0²`` is the mean square of how far a datum is from the mean of the data, the trace
of their covariance.  Of that follow, for a truth of ``K`` atoms a level:

    the prior of a shift     every coordinate ``N(0, ℓ_0²/D)``: a draw is about ``ℓ_0`` long
    the prior of a map       every entry ``N(0, 1/D)`` under the scale ``2⁻ⁱ`` of its level
                             (``dyadic.model.cascade``): a state is moved by about ``2⁻ⁱ`` of
                             its own length
    where a level begins     at a draw of its prior
    the kernel               ``t_i = θ² ℓ_i² / (2 ln K)`` for the fit of the levels ``0 … i``

**The kernel.**  ``K`` moves of the length ``ℓ`` that weigh the same cost ``ln K`` a datum
where a fit has an atom on each, and ``ℓ² / 2t`` where it has one atom at their mean: under
the kernel ``t`` the level is hidden where ``ℓ² < 2 t ln K``.  That is for atoms far apart,
and it compares two fits that are over: it does not say a fit from a draw reaches the better.
The fit of the levels ``0 … i`` is to see the level ``i`` and not the level ``i + 1``, a
quarter of it in ``ℓ²``:

    ℓ_i² / (8 ln K)  <  t_i  <  ℓ_i² / (2 ln K),        that is   ¼ < θ² < 1,

and the windows of two levels that follow meet, so with one ``θ²`` the kernel of a level is
a quarter of that of the level before.

**What is chosen, not derived.**  ``θ²``, where in its window the kernel stands.  And
``ℓ_0²`` is read off all the data, which hold the finer levels and the noise as well: it is
above the square of the length of the level 0 alone, by a third at the most for lengths that
halve, and by the noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = ["Lengths"]


@dataclass(frozen=True)
class Lengths:
    """The lengths of the levels of a fit (the top of this file)."""

    square: float
    """``ℓ_0²``."""
    dimension: int
    """``D``."""
    branching: int
    """``K``: the atoms of a level of the truth, the same at every level."""
    part: float
    """``θ²``."""

    @classmethod
    def of(cls, data: Float[Array, "N D"], branching: int, part: float) -> Lengths:
        """Those of ``data``, for ``branching`` atoms a level and ``θ² = part``."""
        apart = data - jnp.mean(data, axis=0)
        square = float(jnp.mean(jnp.sum(apart**2, axis=1)))
        return cls(square, data.shape[1], branching, part)

    def variance(self, level: int) -> float:
        """``t_i``: the variance of the kernel of the fit of the levels ``0 … level``."""
        return self.part * self.square / (4.0**level * 2.0 * math.log(self.branching))

    @property
    def spread(self) -> float:
        """``ℓ_0 / √D``: the width of a coordinate of a shift under its prior."""
        return math.sqrt(self.square / self.dimension)

    @property
    def of_shifts(self) -> float:
        """``D / ℓ_0²``: the precision of the prior of a coordinate of a shift."""
        return self.dimension / self.square

    @property
    def of_maps(self) -> float:
        """``D``: the precision of the prior of an entry of a map."""
        return float(self.dimension)
