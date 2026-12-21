"""Every pass of a fit, in three numbers: what is kept of the passes between two rows.

A row of a fit is kept once in many passes (``Loop.every``), with the point; of the passes
between, taken on the device without leaving it, the temperature, ``−log p_t`` a datum and
the potential are written here as they are made, and the whole is handed over with the row
(``Loop.until_due``), to be kept in one batch (``Store.traced``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from jaxtyping import Array, DTypeLike

from cascade.base import jx
from cascade.base.geometry import Frozen
from cascade.base.jx import Count
from cascade.log import StepInfo

__all__ = ["Trace", "Traced"]


@dataclass(frozen=True)
class Traced:
    """The passes of a ``Trace`` in plain numbers, one a row."""

    step: npt.NDArray[np.integer[Any]]
    """The steps taken, that of the row among them."""
    t: npt.NDArray[np.floating[Any]]
    nll: npt.NDArray[np.floating[Any]]
    potential: npt.NDArray[np.floating[Any]]


class Trace(Frozen):
    """The passes taken since the last row, the first ``count`` places of each array."""

    step: Array
    """``(size,)`` whole numbers."""
    t: Array
    nll: Array
    potential: Array
    count: Count

    @classmethod
    def none(cls, size: int, dtype: DTypeLike) -> Trace:
        """Of no pass, with room for ``size``."""
        empty = jx.zeros((size,), dtype)
        return cls(jx.zeros((size,), int), empty, empty, empty, jx.zeros((), int))

    def after(self, info: StepInfo) -> Trace:
        """With the pass of ``info`` too.  There is room: a row is due within ``size``
        passes."""
        place = self.count
        return Trace(
            self.step.at[place].set(info.annealing.taken + 1),
            self.t.at[place].set(info.annealing.t.astype(self.t.dtype)),
            self.nll.at[place].set(-info.em.log_likelihood.astype(self.nll.dtype)),
            self.potential.at[place].set(info.em.potential.astype(self.potential.dtype)),
            place + 1,
        )

    def to_numpy(self) -> Traced:
        count = int(self.count)
        return Traced(
            np.asarray(self.step)[:count],
            np.asarray(self.t, np.float64)[:count],
            np.asarray(self.nll, np.float64)[:count],
            np.asarray(self.potential, np.float64)[:count],
        )
