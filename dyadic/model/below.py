"""What lies below a level under the prior: how far the levels after it move a state.

**One move.**  A coefficient of a move is ``N(0, 1)``, so the move of an atom of the level
``j`` at the state ``x`` has, in every coordinate, the variance

    4⁻ʲ κ(μ),        κ(μ) = Σ_{k < orders} e^{−μ} μ^k / k!,        μ = |x|² / λ²,

``κ`` what the cut keeps of a field there (``dyadic.model.basis``).

**Where the states are.**  The moves of two levels do not go together, so with
``r_j = E |x_j|² / D`` of the input states of the level ``j``,

    r_0 = 0,        r_{j+1} = r_j + 4⁻ʲ κ(μ_j),        μ_j = D r_j / λ²,

``κ`` read at the mean square of the states: right for ``D`` large, where the square of a
state is near its mean.

**The atom taken.**  A level takes one of ``K`` atoms of one mass by the weights ``w``.  The mean of
their moves is one move of the state, which a fit of the levels before holds in its own; what
is left is the spread about that mean, the part ``1 − p_j`` of the variance of a move,

    p_j = E Σ_k w_k²,

the chance that two draws take the same atom.  The logits of the atoms are ``K`` independent
``N(0, κ(μ_j) − e^{−μ_j})``, ``κ`` that of the logits, whose field is nothing at the origin
(``dyadic.model.level``); ``p`` has no closed form and is the mean over a fixed draw of them
(``same``).

**What lies below the level i** has then, in every coordinate, the variance

    t*_i = Σ_{j > i} 4⁻ʲ κ(μ_j) (1 − p_j),

over every level after, as many as there may be: a truth of a few levels has less below its
last, and the noise of the data is no part of it.  For the first level below the part
``1 − p`` is exact; for the levels after it the mean of the moves is not the same at every
state, and some of it is spread again: their terms are between this and ``4⁻ʲ κ``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["Below", "kept", "same"]

AFTER = 40
"""The levels after the last that are summed: what is left of ``Σ 4⁻ʲ`` is below 4⁻⁴⁰."""
DRAWS = 1 << 16
"""The draws of the logits ``p`` is the mean over."""


def kept(orders: int, ratio: float) -> float:
    """``κ(μ)`` at ``μ = ratio``: what a field cut at ``orders`` orders keeps of its
    variance."""
    return math.exp(-ratio) * sum(ratio**k / math.factorial(k) for k in range(orders))


@functools.cache
def _logits(atoms: int) -> npt.NDArray[np.float64]:
    """``DRAWS`` draws of ``atoms`` independent ``N(0, 1)``: the same at every call."""
    return np.random.default_rng(0).standard_normal((DRAWS, atoms))


def same(atoms: int, variance: float) -> float:
    """``p = E Σ_k w_k²`` for the weights of ``atoms`` logits, independent ``N(0,
    variance)``."""
    fields = math.sqrt(variance) * _logits(atoms)
    weights = np.exp(fields - fields.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return float(np.mean(np.sum(weights**2, axis=1)))


@dataclass(frozen=True)
class Below:
    """The moves of the levels of a cascade under the prior (the top of this file)."""

    moves: tuple[float, ...]
    """``4⁻ʲ κ(μ_j)``: the variance, a coordinate, of a move of the level ``j``."""
    spreads: tuple[float, ...]
    """``t*_i``: the variance, a coordinate, of what lies below the level ``i``."""

    @classmethod
    def of(
        cls, levels: int, dimension: int, length: float, orders: int, logit_orders: int, atoms: int
    ) -> Below:
        """For ``levels`` levels of ``atoms`` atoms in ``dimension`` dimensions, the moves
        cut at ``orders`` orders and the logits at ``logit_orders``, of the length
        ``length``."""
        square, moves, left = 0.0, list[float](), list[float]()
        for level in range(levels + AFTER):
            ratio = dimension * square / length**2
            move = 4.0**-level * kept(orders, ratio)
            moves.append(move)
            field = max(kept(logit_orders, ratio) - math.exp(-ratio), 0.0)
            left.append(move * (1.0 - same(atoms, field)))
            square += move
        spreads = tuple(sum(left[level + 1 :]) for level in range(levels))
        return cls(tuple(moves[:levels]), spreads)
