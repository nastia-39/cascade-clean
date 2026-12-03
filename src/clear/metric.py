"""A Riemannian metric on parameters held in plain coordinates.

Autodiff gives the partials of a function in the pytree shape of its argument.  Those partials
are a **covector** (``differential``), not a direction: which direction is steepest depends on
how length is measured, and that is the metric.  A ``Metric`` is the inner product ``g_x`` of
two tangents at a point, with the two maps it defines between tangents and covectors,

    flat:   u ↦ g_x(u, ·)                      a tangent as a covector
    sharp:  ξ ↦ ξ^#,  g_x(ξ^#, v) = ⟨ξ, v⟩     a covector as a tangent

and the gradient is ``∇f = (df)^#``.  ``sharp`` is the only way from a covector to a tangent,
and the types say so: ``differential`` returns a ``Cotangent``, ``moved`` takes a ``Tangent``.

The parameters of this package are translated in their coordinates (CLAUDE.md §5), so a tangent
has the pytree shape ``P`` of its point and ``moved(x, u)`` is ``x + u``.

``Flat`` is ``g(u, v) = ⟨u, v⟩``, where the partials are the gradient.  ``c * metric`` is the
metric scaled.  The metrics that come from the model are in ``clear.information``.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable

import equinox as eqx
from jax import Array

from . import jx
from .geometry import Cotangent, Point, Tangent
from .jx import Scalar
from .linear import conjugate_solved

__all__ = [
    "Flat",
    "Metric",
    "Scaled",
    "conjugate_sharp",
    "differential",
    "directional",
    "moved",
    "pair",
    "solved_sharp",
]


# ------------------------------------------------------------------------ without a metric
def differential[P](f: Callable[[P], Scalar], x: Point[P]) -> tuple[Scalar, Cotangent[P]]:
    """``(f(x), df_x)``: the value and the covector of partials.  The one place where what
    autodiff returns is declared a covector."""
    value, partials = jx.value_and_grad(f)(x.value)
    return value, Cotangent(partials)


def pair[P](xi: Cotangent[P], u: Tangent[P]) -> Scalar:
    """``⟨ξ, u⟩``: a covector applied to a tangent."""
    return jx.tree_vdot(xi.value, u.value)


def directional[P](f: Callable[[P], Scalar], x: Point[P], u: Tangent[P]) -> Scalar:
    """``df_x(u) = d/dε f(x + ε u)`` at ``ε = 0``, by forward mode.  It needs no metric, and is
    what every ``Metric.gradient`` is tested against."""
    return jx.jvp(f, x.value, u.value)[1]


def moved[P](x: Point[P], u: Tangent[P]) -> Point[P]:
    """``x + u``."""
    return Point(jx.tree_add(x.value, u.value))


# ------------------------------------------------------------------------------ the metric
class Metric[P](eqx.Module):
    """An inner product on the tangents at each point ``x`` of parameters of type ``P``.
    Subclasses implement ``inner`` and ``sharp``."""

    @abstractmethod
    def inner(self, x: Point[P], u: Tangent[P], v: Tangent[P]) -> Scalar:
        """``g_x(u, v)``."""
        ...

    @abstractmethod
    def sharp(self, x: Point[P], xi: Cotangent[P]) -> Tangent[P]:
        """The tangent ``ξ^#`` with ``g_x(ξ^#, v) = ⟨ξ, v⟩`` for every tangent ``v``."""
        ...

    def flat(self, x: Point[P], u: Tangent[P]) -> Cotangent[P]:
        """The covector ``g_x(u, ·)``.  ``inner`` is linear in its last argument, so this is
        its differential there, taken at zero."""

        def along(v: P) -> Scalar:
            return self.inner(x, u, Tangent(v))

        return differential(along, Point(jx.tree_zeros_like(u.value)))[1]

    def norm2(self, x: Point[P], u: Tangent[P]) -> Scalar:
        """``g_x(u, u)``."""
        return self.inner(x, u, u)

    def gradient(self, f: Callable[[P], Scalar], x: Point[P]) -> tuple[Scalar, Tangent[P]]:
        """``(f(x), ∇f(x))`` with ``∇f = (df)^#``.  For every tangent ``v``,
        ``inner(x, ∇f, v) == directional(f, x, v)``."""
        value, xi = differential(f, x)
        return value, self.sharp(x, xi)

    def __rmul__(self, factor: float | Scalar) -> Metric[P]:
        """``c g``."""
        return Scaled(factor, self)


def solved_sharp[P](metric: Metric[P], x: Point[P], xi: Cotangent[P]) -> Tangent[P]:
    """``ξ^#`` for a metric given by ``inner`` alone: the matrix of ``flat`` in the coordinates
    is formed, one column per coordinate, and ``G b = ξ`` is solved for the ``b`` of smallest
    norm (so a metric that does not see some direction leaves it unmoved).

    As many evaluations of ``flat`` as there are coordinates: a reference to test closed forms
    against, not what a fit runs on."""
    coordinates, tangent = jx.ravel(xi.value)

    def column(basis_vector: Array) -> Array:
        return jx.ravel(metric.flat(x, Tangent(tangent(basis_vector))).value)[0]

    matrix = jx.vmap(column)(jx.eye(coordinates.shape[0], coordinates.dtype))
    return Tangent(tangent(jx.lstsq(matrix, coordinates)))


def conjugate_sharp[P](
    metric: Metric[P], x: Point[P], xi: Cotangent[P], tolerance: float, most: int
) -> tuple[Tangent[P], Array, Array]:
    """``ξ^#`` by conjugate gradients on ``flat``: the system ``G b = ξ`` is solved without
    ``G`` ever being formed, from products ``G v`` alone.  The iteration starts at zero and
    stops when the residual ``|ξ − G b|`` is below ``tolerance · |ξ|``, or after ``most``
    products.  Returns the tangent, the products taken, and the residual it stopped at as a
    fraction of ``|ξ|``.

    Every iterate lowers ``½ bᵀ G b − ξᵀ b``, so a step along an early stop is still a step
    uphill of the function whose differential ``ξ`` is, by less than the whole step."""
    target, tangent = jx.ravel(xi.value)

    def applied(vector: Array) -> Array:
        return jx.ravel(metric.flat(x, Tangent(tangent(vector))).value)[0]

    solution, products, residual = conjugate_solved(applied, target, tolerance, most)
    return Tangent(tangent(solution)), products, residual


# ------------------------------------------------------------------------- simple metrics
class Flat[P](Metric[P]):
    """``g(u, v) = ⟨u, v⟩``, the sum of the products of the coordinates: the metric in which
    the partials of a function are its gradient."""

    def inner(self, x: Point[P], u: Tangent[P], v: Tangent[P]) -> Scalar:
        return jx.tree_vdot(u.value, v.value)

    def sharp(self, x: Point[P], xi: Cotangent[P]) -> Tangent[P]:
        return Tangent(xi.value)

    def flat(self, x: Point[P], u: Tangent[P]) -> Cotangent[P]:
        return Cotangent(u.value)


class Scaled[P](Metric[P]):
    """``c g`` for a constant ``c > 0``; built by ``c * metric``."""

    factor: float | Scalar
    """``c``."""
    metric: Metric[P]
    """``g``."""

    def inner(self, x: Point[P], u: Tangent[P], v: Tangent[P]) -> Scalar:
        return self.factor * self.metric.inner(x, u, v)

    def sharp(self, x: Point[P], xi: Cotangent[P]) -> Tangent[P]:
        return Tangent(jx.tree_scale(1.0 / self.factor, self.metric.sharp(x, xi).value))

    def flat(self, x: Point[P], u: Tangent[P]) -> Cotangent[P]:
        return Cotangent(jx.tree_scale(self.factor, self.metric.flat(x, u).value))
