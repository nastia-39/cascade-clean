"""How large a step the walk can take at a point.

A step in the metric ``G`` of a function with the Hessian ``H`` is stable for ``c < 2 / λ``,
``λ`` the largest number with ``H v = λ G v`` for a tangent ``v``: the direction in which the
function is curved the most for its length in the metric.  With noise every direction is moved
at every step, so it is this ``λ`` that bounds ``c``, and not how the function is curved along
the drift of one step.

``H`` here is that of ``F`` on the paths of an E-step with the shares their own
(``Objective.potential``): the function the walk samples for as long as the paths stay.

**How it is found** (``stiffest``).  ``H G⁻¹`` is a map of covectors, symmetric in the product
``⟨ξ, η⟩ = ξ · G⁻¹ η``.  Lanczos in that product needs ``G⁻¹`` of a covector (``sharp``) and
``H`` of a tangent (a derivative of ``dF`` along it), one of each a step; the largest
eigenvalue of its tridiagonal table is below ``λ`` and close to it after a few steps.  Every
vector is kept and the new one made orthogonal to all of them, twice.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Cotangent, Point
from cascade.base.jx import Scalar
from cascade.density.euclidean import Coordinates
from cascade.density.expectation import Expected
from cascade.density.model import Model
from cascade.density.objective import Objective
from cascade.dynamics.metric import Fisher

__all__ = ["stiffest"]


def stiffest(
    x: Point[Coordinates],
    model: Model,
    found: Expected,
    batch: Array,
    objective: Objective,
    fisher: Fisher,
    key: PRNGKeyArray,
    products: int,
) -> Scalar:
    """The largest ``λ`` with ``H v = λ G v`` at ``x``, ``found`` the E-step there, by
    ``products`` steps of Lanczos from a covector drawn with ``key`` (the top of this file)."""
    flat, shaped = jx.ravel(x.value)
    metric = fisher.at(x, model, found, batch, objective.priors)

    def potential(vector: Array) -> Scalar:
        held = shaped(vector)
        likelihood = jnp.sum(jx.logsumexp_last(model.log_joint(held, found.paths, batch)))
        return -likelihood - objective.log_priors(held)

    def slope(vector: Array) -> Array:
        return jx.value_and_grad(potential)(vector)[1]

    def curved(along: Array) -> Array:
        return jx.jvp(slope, flat, along)[1]

    def risen(xi: Array) -> Array:
        return jx.ravel(metric.sharp(Cotangent(shaped(xi))).value)[0]

    def normed(xi: Array) -> tuple[Array, Array, Scalar]:
        """``xi`` and ``G⁻¹ xi`` over the length of ``xi``, and that length."""
        up = risen(xi)
        length = jnp.sqrt(jnp.maximum(jnp.sum(xi * up), jx.tiny(flat.dtype)))
        return xi / length, up / length, length

    first, first_up, _ = normed(jx.normal(key, flat.shape, flat.dtype))
    kept = jx.zeros((products + 1, flat.shape[0]), flat.dtype)

    def one_more(
        so_far: tuple[Array, Array, Array], place: Array
    ) -> tuple[tuple[Array, Array, Array], tuple[Scalar, Scalar]]:
        covectors, tangents, tangent = so_far
        new = curved(tangent)
        on_itself = jnp.sum(new * tangent)
        for _ in range(2):
            new = new - (tangents @ new) @ covectors
        xi, up, length = normed(new)
        held = (covectors.at[place + 1].set(xi), tangents.at[place + 1].set(up), up)
        return held, (on_itself, length)

    begun = (kept.at[0].set(first), kept.at[0].set(first_up), first_up)
    on_itself, beside = jx.scan(one_more, begun, jx.arange(products))[1]
    table = jnp.diag(on_itself) + jnp.diag(beside[:-1], 1) + jnp.diag(beside[:-1], -1)
    return jx.eigh(table)[0][-1]
