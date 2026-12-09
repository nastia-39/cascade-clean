"""The data as they were observed, by what a datum is.

A law is the law of one kind of datum (``Observation[D]``, ``cascade.laws.observation``): a
Gaussian of real coordinates, the laws of ``cascade.laws.counts`` of counts, a Gamma of positive
ones.  The data here are only the values: they hold no temperature and no noise.  What they
look like at a temperature is said by the model (``Model.noised``, ``cascade.density.model``).
"""

from __future__ import annotations

from jax import Array

from cascade.base.geometry import Frozen

__all__ = ["CountData", "ObservedData", "PositiveData", "RealData"]


class ObservedData(Frozen):
    """``N`` data of ``d`` coordinates, as they were observed."""

    values: Array
    """``(N, d)``."""


class RealData(ObservedData):
    """Data whose coordinates are real numbers."""


class CountData(ObservedData):
    """Data whose coordinates are counts: whole numbers, none below 0."""


class PositiveData(ObservedData):
    """Data whose coordinates are above 0."""
