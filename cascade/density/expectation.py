"""The E-step: which paths a datum has at a point, and their shares.

It is a function of the point and the data alone: for every datum it finds its paths
(``PathSearch`` of ``cascade.density.search``: a beam from the coarsest level down, or every
path) and
their shares.  Nothing is carried from one step to the next but the point, so a step can be
taken on any batch of the data.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import Paths
from cascade.density.euclidean import Coordinates
from cascade.density.model import Model
from cascade.density.search import PathSearch

__all__ = ["Expected", "expected"]


class Expected(Frozen):
    """What the E-step finds for a batch of ``B`` data at a point."""

    paths: Paths
    """``(B, S, L)``: for every datum, the atom its paths take on every level."""
    shares: Array
    """``(B, S)``: ``r_{n,κ}``, summing to one over a datum's paths."""
    log_likelihood: Array
    """``(B,)``: ``log Σ_κ π_κ k_t(y_n − e_κ)`` over a datum's paths."""


def expected(x: Point[Coordinates], model: Model, batch: Array, search: PathSearch) -> Expected:
    """The E-step at ``x`` for ``batch`` ``(B, d)``: the paths of every datum, found anew, and
    their shares.  A function of the point and the data, of nothing before them."""
    paths = search.found(x.value, model, batch)
    scores = model.log_joint(x.value, paths, batch)
    total = jx.logsumexp_last(scores)
    return Expected(paths, jnp.exp(scores - total[:, None]), total)
