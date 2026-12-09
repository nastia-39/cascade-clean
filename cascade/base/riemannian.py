"""A Riemannian metric on parameters held in plain coordinates.

Autodiff gives the partials of a function in the pytree shape of its argument.  Those partials
are a **covector** (``differential``), not a direction: which direction is steepest depends on
how length is measured, and that is the metric: the inner product ``g_x`` of two tangents at a
point, with the map it defines from covectors to tangents,

    sharp:  ξ ↦ ξ^#,  g_x(ξ^#, v) = ⟨ξ, v⟩     a covector as a tangent

and the gradient is ``∇f = (df)^#``.  ``sharp`` is the only way from a covector to a tangent,
and the types say so: ``differential`` returns a ``Cotangent``.

The parameters of this package are translated in their coordinates (CLAUDE.md §5), so a tangent
has the pytree shape ``P`` of its point.  The metrics that come from the model are in
``cascade.dynamics.metric``.

**At one point, diagonal.**  A ``DiagonalForm`` is a symmetric bilinear form on the tangents
at one point that is diagonal in the coordinates, ``g(u, v) = Σ_i G_i u_i v_i``, held with the
partial of every ``G_i`` in its own coordinate; two of them add.  A ``DiagonalMetric`` is one
that is positive, which is what lets it be inverted: ``sharp``, the inverse ``cometric``, the
``divergence`` of the inverse and ``noise`` of that covariance.  ``Derivatives`` holds the
first and second partials of a function in every coordinate.

**At one point, in blocks.**  A ``BlockMetric`` is a metric on coordinates that come in rows
of ``P``, with a positive definite ``(P, P)`` block for every row and no product between rows:
the same four maps, each a product by a matrix where the diagonal one divides.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from . import jx
from .geometry import Cotangent, Frozen, Point, Tangent
from .jx import Scalar

__all__ = [
    "BlockMetric",
    "Derivatives",
    "DiagonalForm",
    "DiagonalMetric",
    "differential",
    "pair",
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


# ------------------------------------------------------------------------------ the metric
# ------------------------------------------------------------------------- simple metrics
# ------------------------------------------------------------- at one point, diagonal
class Derivatives(Frozen):
    """The first and second partials of a function in every one of some coordinates."""

    first: Array
    """``∂f / ∂θ_i``."""
    second: Array
    """``∂²f / ∂θ_i²``, in the same coordinate twice."""


class DiagonalForm[P](Frozen):
    """A symmetric bilinear form on the tangents at one point, diagonal in the coordinates:
    ``g(u, v) = Σ_i G_i u_i v_i`` with ``G_i ≥ 0``, and how it changes at the point."""

    weight: P
    """``G_i`` for every coordinate."""
    derivative: P
    """``∂G_i / ∂θ_i`` for every coordinate: the partial of its ``G`` in itself."""

    def __add__(self, other: DiagonalForm[P]) -> DiagonalForm[P]:
        """The sum of the two forms, ``(g + g')(u, v) = g(u, v) + g'(u, v)``."""
        if not isinstance(other, DiagonalForm):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return DiagonalForm(
            jx.tree_add(self.weight, other.weight), jx.tree_add(self.derivative, other.derivative)
        )


class DiagonalMetric[P](DiagonalForm[P]):
    """A diagonal form with every ``G_i > 0``: a metric at the point, which has an inverse."""

    @classmethod
    def of(cls, form: DiagonalForm[P]) -> DiagonalMetric[P]:
        """``form`` as a metric; it is to be positive in every coordinate."""
        return cls(form.weight, form.derivative)

    def flat(self, u: Tangent[P]) -> Cotangent[P]:
        """``g(u, ·)``: ``G u``."""
        return Cotangent(jx.tree_pair(lambda held, value: held * value, self.weight, u.value))

    def sharp(self, xi: Cotangent[P]) -> Tangent[P]:
        """``ξ^#`` with ``g(ξ^#, v) = ⟨ξ, v⟩``: ``ξ / G``."""
        return Tangent(jx.tree_pair(lambda held, value: value / held, self.weight, xi.value))

    def cometric(self) -> P:
        """The diagonal of ``G⁻¹``: the form the metric gives the covectors, and the variance
        ``noise`` gives every coordinate."""
        return jx.tree_map(lambda held: 1.0 / held, self.weight)

    def divergence(self) -> Tangent[P]:
        """``div G⁻¹``: for every coordinate the partial of ``1 / G`` in itself,
        ``−∂G / G²``.  What the drift of a diffusion with the covariance ``G⁻¹`` needs beside
        ``−(dF)^#`` to keep ``exp(−F)``."""
        return Tangent(
            jx.tree_pair(lambda held, turned: -turned / held**2, self.weight, self.derivative)
        )

    def noise(self, key: PRNGKeyArray) -> Tangent[P]:
        """A tangent drawn with the covariance ``G⁻¹``: ``ξ / √G``, ``ξ`` standard normal."""
        flat, shaped = jx.ravel(self.weight)
        standard = shaped(jx.normal(key, flat.shape, flat.dtype))
        return Tangent(
            jx.tree_pair(lambda held, drawn: drawn / jnp.sqrt(held), self.weight, standard)
        )


# --------------------------------------------------------------- at one point, in blocks
RESOLVED = 16.0
"""An eigenvalue of a block ``(P, P)`` is taken as resolved when it is above ``RESOLVED · P · ε``
of the largest of the block, ``ε`` the rounding of the precision.  The eigenvalues of a block
are found to about ``P · ε`` of the largest (measured in single precision at ``P = 8``:
``1.3 · 10⁻⁶``); 16 is a margin over that, chosen and not derived."""


class BlockMetric(Frozen):
    """A metric at one point on coordinates held in rows, ``(…, P)``, with no product between
    two rows: ``g(u, v) = Σ_rows uᵀ G v``, a positive definite ``G`` ``(P, P)`` for every row.
    It is held by a root of its inverse, ``R Rᵀ = G⁻¹``, and ``G⁻¹`` of a covector is
    ``R (Rᵀ ξ)``: where ``G⁻¹`` is ``1 / least`` along one direction and ``10⁻¹⁰`` along the
    others, its entries in single precision are those of the first alone, and a product by
    the matrix loses the others; the columns of ``R`` each have one size."""

    root: Array
    """``R`` ``(…, P, P)`` with ``R Rᵀ = G⁻¹``."""
    turn: Array
    """``div G⁻¹`` ``(…, P)``: for the coordinate ``i`` of a row, ``Σ_j ∂(G⁻¹)_{ij} / ∂θ_j``
    over the coordinates ``j`` of that row."""

    @classmethod
    def of(
        cls, scores: Array, least: float | Scalar, divergence: Callable[[Array], Array]
    ) -> BlockMetric:
        """The metric of the blocks ``G = least · I + S``, ``S = Σ_n a_n a_nᵀ`` of ``scores``
        ``(N, …, P)``.

        ``S`` may be ``10¹⁰`` times ``least`` in some directions of a block and nothing in
        others, which single precision does not hold in one matrix: the eigenvectors of
        ``S`` are found to the rounding of its largest eigenvalue, so the one of a direction
        in which ``S`` is nothing is not quite that direction, and ``1 / least`` along it is
        a step too long.  So ``G`` is inverted in three moves, each within the precision:

        1. the eigenvectors ``V`` of ``S``, which nearly separate the sizes;
        2. ``T = Σ_n (Vᵀ a_n)(Vᵀ a_n)ᵀ``, ``S`` in that basis from the scores themselves:
           every entry is right to the rounding of its own size, also what is left between
           two directions ``V`` does not quite separate;
        3. ``least · I + T = D^½ C D^½`` with ``D`` its diagonal: ``C`` has ones on its
           diagonal and little beside, and is inverted by its own eigenvalues.

        How ``G`` changes at the point is not in ``scores``: ``divergence`` gives
        ``div G⁻¹`` ``(…, P)`` from ``G⁻¹``.  It is given ``G⁻¹`` on the directions of ``V``
        that ``S`` resolves alone (``RESOLVED``), and nothing on the others: a matrix with
        entries of the size of ``1 / S`` only, which single precision holds.  ``div G⁻¹`` is
        made of ``G⁻¹`` of vectors of the span of ``S``, where it is of the size of
        ``1 / S``; what rounding leaves of such a vector outside the span would be multiplied
        by ``1 / least`` instead, and where ``S`` is ``10⁹`` times ``least`` that is all of
        the result.  Along a direction in which ``S`` is nothing, ``div G⁻¹`` is nothing."""
        vectors = jx.eigh(jx.einsum("n...p,n...q->...pq", scores, scores))[1]
        turned = jx.einsum("n...p,...pk->n...k", scores, vectors)
        within = jx.einsum("n...j,n...k->...jk", turned, turned)
        sizes = jx.einsum("...kk->...k", within)
        width = sizes.shape[-1]
        scale = 1.0 / jnp.sqrt(least + sizes)
        balanced = (
            scale[..., :, None]
            * (within + least * jx.eye(width, sizes.dtype))
            * scale[..., None, :]
        )
        values, mixed = jx.eigh(balanced)
        values = jnp.maximum(values, width * jx.epsilon(sizes.dtype))
        root = jx.einsum("...pj,...jk->...pk", vectors, scale[..., :, None] * mixed)
        root = root / jnp.sqrt(values)[..., None, :]
        floor = RESOLVED * width * jx.epsilon(sizes.dtype)
        seen = sizes > floor * jnp.max(sizes, axis=-1, keepdims=True)
        kept = jx.einsum("...pk,...qk->...pq", jnp.where(seen[..., None, :], vectors, 0.0), vectors)
        within_resolved = jx.einsum("...pq,...qk->...pk", kept, root)
        resolved = jx.einsum("...pk,...qk->...pq", within_resolved, within_resolved)
        return cls(root, divergence(resolved))

    def sharp(self, xi: Cotangent[Array]) -> Tangent[Array]:
        """``ξ^#``: ``G⁻¹ ξ = R (Rᵀ ξ)`` for every row."""
        return Tangent(
            jx.einsum(
                "...pk,...k->...p", self.root, jx.einsum("...qk,...q->...k", self.root, xi.value)
            )
        )

    def cometric(self) -> Array:
        """The diagonal of ``G⁻¹`` ``(…, P)``: the variance ``noise`` gives every coordinate."""
        return jnp.sum(self.root**2, axis=-1)

    def divergence(self) -> Tangent[Array]:
        """``div G⁻¹``: what the drift of a diffusion with the covariance ``G⁻¹`` needs beside
        ``−(dF)^#`` to keep ``exp(−F)``."""
        return Tangent(self.turn)

    def noise(self, key: PRNGKeyArray) -> Tangent[Array]:
        """A tangent drawn with the covariance ``G⁻¹``: ``R ξ``, ``ξ`` standard normal."""
        standard = jx.normal(key, self.turn.shape, self.turn.dtype)
        return Tangent(jx.einsum("...pq,...q->...p", self.root, standard))
