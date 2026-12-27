"""What the levels of a fit are given before a step is taken: the kernel of every fit.

**The kernel of the model.**  The fit of the levels ``0 … i`` takes the levels after for what
they are before they are fitted, a spread about the state of the variance ``t*_i`` of what
lies below the level ``i`` (``dyadic.model.below``).

**The kernel of the fit.**  The level ``i`` is to be seen and the level after it not.  With
``u = D 4⁻ⁱ κ`` the mean square of a move of the level and ``K`` atoms a level, a datum is
better held by one atom of the level than by all of them as one where ``t < u / (2 ln K)``,
and no better held by an atom of the level after as well where ``t > u / (8 ln K)``.  The
kernel is the middle of the two in logarithms, and never below that of the model:

    t_i = max(t*_i, D 4⁻ⁱ κ(μ_i) / (4 ln K)).

The two ends are of the model; the middle is chosen, not derived.  ``K`` is that of the
truth, taken as known: the kernel is within the two ends for any ``K`` from its root to its
square.

The wider kernel is held through the fit of a level, and nothing else of the fit is changed
by it: what the fit goes down is in ``dyadic.em.blocks``.

A fit may go on after its last level (``--after``): its kernels are then those of as many
levels more, by the same rule, and no level is opened for them.

A level begins with atoms of one mass, every coefficient a draw of ``N(0, 1)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from dyadic.model.below import Below
from dyadic.model.kernel import Gaussian
from dyadic.settings import Settings

__all__ = ["Given"]


@dataclass(frozen=True)
class Given:
    """What the levels of a fit are given (the top of this file)."""

    kernels: tuple[Gaussian, ...]
    """Of the fit of the levels ``0 … i``, at the place ``i``; then of the fits after the
    last level, where there are any."""
    spreads: tuple[float, ...]
    """``t*_i``: of what lies below the level ``i``."""

    @classmethod
    def of(cls, settings: Settings) -> Given:
        """For a fit with ``settings``."""
        below = Below.of(
            settings.stages + settings.after,
            settings.d,
            settings.reach,
            settings.orders,
            settings.logit_orders or settings.orders,
            settings.k,
        )
        seen = [settings.d * move / (4.0 * math.log(settings.k)) for move in below.moves]
        kernels = tuple(
            Gaussian.of(max(spread, middle))
            for spread, middle in zip(below.spreads, seen, strict=True)
        )
        return cls(kernels, below.spreads)

    @property
    def variances(self) -> list[float]:
        """``t_i`` of every kernel."""
        return [float(kernel.variance) for kernel in self.kernels]

    @property
    def told(self) -> dict[str, Any]:
        """What is given, in plain numbers."""
        return {"t": self.variances, "below": list(self.spreads)}
