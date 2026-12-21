"""How a point scores on data it was not fitted to: ``−log p_t`` a datum, the less the better.

The score is taken over the paths a search finds for every datum, as the E-step is
(``cascade.density.expectation``), with the model at whatever temperature it is given at.  It
moves nothing: a fit is stepped by ``cascade.dynamics.em_step`` and scored here, and the two
know nothing of each other.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.jx import Flag, Scalar
from cascade.density.current import Current
from cascade.density.euclidean import Coordinates
from cascade.density.expectation import expected
from cascade.density.model import Model
from cascade.density.resolved import Resolved
from cascade.density.search import PathSearch
from cascade.laws.data import ObservedData

__all__ = ["EvalInfo", "Evaluation"]


class EvalInfo(Frozen):
    """What an evaluation found."""

    score: Scalar
    """``−log p_t`` a datum, the mean over the data; infinite where none was made."""
    reference: Scalar
    """The same for the reference point, on the same data at the same temperature; infinite
    where there is none.  ``score`` less this is how far the point is from the reference,
    in nats a datum: with the truth for a reference, the divergence of the fit from it."""
    resolved: Scalar
    """``D_t``, how far the point is from the data at the resolution of the model
    (``cascade.density.resolved``); infinite where it was not asked."""

    @classmethod
    def none(cls, dtype: jx.DTypeLike = None) -> EvalInfo:
        """Of no evaluation."""
        endless = jx.zeros((), dtype) + jnp.inf
        return cls(endless, endless, endless)

    @property
    def made(self) -> Flag:
        """Whether an evaluation was made."""
        return jnp.isfinite(self.score)


class Evaluation[D: ObservedData = Any](Frozen):
    """The score of a point on data."""

    search: PathSearch
    """The paths a datum is scored over."""
    reference: tuple[Point[Coordinates], Model[D]] | None
    """A point to score beside every point scored, and its model, whose scales and depth
    may be others: the truth, where it is known.  Its model is taken at the temperature of
    the model of the point."""
    resolved: Resolved | None = None
    """What tells ``D_t`` of every point scored; none: it is not told."""
    current: Current | None = None
    """Where the fit is of one level at a temperature (``cascade.density.current``): the
    point is scored as the cascade up to that level, as it is stepped.  The reference is
    scored whole."""

    def listed(self, x: Point[Coordinates], model: Model[D], data: D) -> Array:
        """``(N,)``: ``−log p`` of every datum of ``data`` as they are, for the point ``x`` of
        ``model``, at the temperature a fit made at that of ``model`` is scored at
        (``Observation.judged``)."""
        judged = model.at(model.law.judged(model.temperature))
        return -expected(x, judged, data.values, self.search).log_likelihood

    def own(self, x: Point[Coordinates], model: Model[D], data: D) -> Array:
        """``listed`` for the point that is fitted: as the cascade up to the level fitted at
        the temperature of ``model``, where the fit is of one level at a temperature."""
        if self.current is None:
            return self.listed(x, model, data)
        return self.current.each(x, model, lambda point, its: self.listed(point, its, data))

    @jx.compiled
    def __call__(self, x: Point[Coordinates], model: Model[D], data: D) -> EvalInfo:
        """The score of ``x``, that of the reference at the temperature of ``model``, and
        ``D_t`` of ``x`` where it is asked."""
        score = jnp.mean(self.own(x, model, data))
        endless = jx.zeros((), score.dtype) + jnp.inf
        resolved = endless if self.resolved is None else self.resolved(x, model, data.values)
        if self.reference is None:
            return EvalInfo(score, endless, resolved)
        point, its = self.reference
        reference = jnp.mean(self.listed(point, its.at(model.temperature), data))
        return EvalInfo(score, reference, resolved)

    def divergence(self, x: Point[Coordinates], model: Model[D], data: D) -> tuple[Scalar, Scalar]:
        """How far ``x`` is from the reference on ``data``, in nats a datum: the mean over the
        data of ``−log p`` for ``x`` less that for the reference, and its standard error.
        With the truth for a reference, the divergence of the endpoint law of the fit from
        the true one (CLAUDE.md §1)."""
        if self.reference is None:
            raise ValueError("an evaluation without a reference has no divergence")
        point, its = self.reference
        apart = self.own(x, model, data) - self.listed(point, its.at(model.temperature), data)
        count = apart.shape[0]
        return jnp.mean(apart), jnp.std(apart, ddof=1) / jnp.sqrt(count)
