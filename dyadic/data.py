"""The data of a fit, cut into batches.

A pass over the data compares every datum with every particle: a table of ``N × Q`` numbers,
which at ``K = 20,000`` is hundreds of gigabytes.  So the data are held in batches and a sum
over the data is taken a batch at a time (``Batches.summed``): what a pass holds at once is
the table of one batch.

No datum is made up to fill a batch: the data that do not fill one are a last batch of their
own (``rest``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, Self

import equinox as eqx
import jax
from jaxtyping import Array, Float

__all__ = ["TABLES", "Additive", "Batches"]

TABLES = 3
"""The tables of ``B × Q`` numbers a pass is counted as holding at its peak.  Measured, not
derived: the peak was 2.0 tables with all the data in one batch (54.2 GB at ``N = 300,000``,
``Q = 24,020``), and 2.2 and 2.8 tables with the data in 20 and in 7 batches."""


class Additive(Protocol):
    """What can be summed over batches."""

    def __add__(self, other: Self, /) -> Self: ...


class Batches(eqx.Module):
    """``N`` data of ``D`` coordinates, in batches of ``B``."""

    full: Float[Array, "M B D"]
    """The batches that are full."""
    rest: Float[Array, "R D"]
    """The data left over, fewer than ``B``; none where ``B`` divides ``N``."""

    @classmethod
    def cut(cls, values: Float[Array, "N D"], size: int) -> Batches:
        """``values`` in batches of ``size`` data, or of all of them where they are fewer."""
        count, dimension = values.shape
        size = max(1, min(size, count))
        whole = count // size
        return cls(values[: whole * size].reshape(whole, size, dimension), values[whole * size :])

    @classmethod
    def within(cls, values: Float[Array, "N D"], columns: int, budget: float) -> Batches:
        """``values`` in batches whose tables against ``columns`` particles stay within
        ``budget`` bytes (``TABLES``)."""
        rows = int(budget // (TABLES * values.dtype.itemsize * columns))
        return cls.cut(values, rows)

    @property
    def count(self) -> int:
        """``N``."""
        return self.full.shape[0] * self.full.shape[1] + self.rest.shape[0]

    @property
    def dimension(self) -> int:
        """``D``."""
        return self.rest.shape[1]

    def summed[T: Additive](self, of: Callable[[Float[Array, "B D"]], T], zero: T) -> T:
        """``Σ of(batch)`` over the batches, begun from ``zero``."""

        def more(so_far: T, batch: Float[Array, "B D"]) -> tuple[T, None]:
            return so_far + of(batch), None

        total = jax.lax.scan(more, zero, self.full)[0] if self.full.shape[0] > 0 else zero
        return total + of(self.rest) if self.rest.shape[0] > 0 else total
