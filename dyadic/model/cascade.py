"""The point of a fit of several levels: a cascade from the origin.

    level 0        shifts ``x_j``, weights ``w_j``     the state after it is ``x_j``
    level l ≥ 1    maps ``A_k``, weights ``v_k``       it reads the state ``x`` and gives
                                                       ``x + s_l A_k x``, ``s_l = 2⁻ˡ``

A path takes one atom of every level, independently.  The state the level ``l`` reads is its
input state; the state after the last level is the endpoint of the path, and the weight of
the path is the product of the weights of its atoms.  The law of the endpoints, seen through
the kernel, is what the data are fitted by:

    q(y) = Σ_paths w_path N(y; e_path, t I).

The scale of a level is not fitted.  A cascade of no maps is a fit of one level.
"""

from __future__ import annotations

import equinox as eqx
from jaxtyping import Array, Float

from dyadic.model.maps import Maps
from dyadic.model.particles import Particles
from dyadic.numbers import product

__all__ = ["Cascade", "scale"]


def scale(level: int) -> float:
    """``s_l = 2⁻ˡ``: the scale of the level ``level``."""
    return 0.5**level


class Cascade(eqx.Module):
    """The levels of the top of this file."""

    shifts: Particles
    """The level 0."""
    maps: tuple[Maps, ...] = ()
    """The levels after it: the level ``l`` at the place ``l − 1``."""

    @property
    def depth(self) -> int:
        """The levels of maps: the last level is the level ``depth``."""
        return len(self.maps)

    def opened(self, maps: Maps) -> Cascade:
        """This cascade with one level more, of the maps ``maps``."""
        return Cascade(self.shifts, (*self.maps, maps))

    @property
    def endpoints(self) -> Particles:
        """The endpoints of all the paths with the weights of the paths; the path
        ``(j, k_1, …, k_L)`` at the place ``((j R_1 + k_1) R_2 + k_2) …``.  As many as the
        product of the atoms of the levels: for cascades small enough to be written out."""
        places, logs = self.shifts.positions, self.shifts.log_weights
        for level, maps in enumerate(self.maps, start=1):
            moves = scale(level) * product("kab,pb->pka", maps.matrices, places)
            places = (places[:, None, :] + moves).reshape(-1, places.shape[-1])
            logs = (logs[:, None] + maps.log_weights[None, :]).reshape(-1)
        return Particles(places, logs)

    def toward(self, to: Cascade, part: float | Float[Array, ""]) -> Cascade:
        """The cascade the part ``part``, from 0 to 1, of the way from this one to ``to``
        along the straight line in the coordinates of every atom."""
        maps = tuple(
            here.toward(there, part) for here, there in zip(self.maps, to.maps, strict=True)
        )
        return Cascade(self.shifts.toward(to.shifts, part), maps)
