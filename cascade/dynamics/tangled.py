"""The metric of the data an atom holds, with the coordinates of a row of an atom taken
together: the curvature of the complete data of the E-step, as a Newton step has it.

``cascade.dynamics.held`` keeps, for every coordinate of an atom alone,
``G = γ d − Σ_n Σ_{κ ∋ k} r_κ h_κ``.  The coordinates of a row of an affine map are not apart:
``φ_i = b_i + Σ_j A_{ij} x_j`` is one number, and the ``d + 1`` coordinates
``θ_i = (b_i, A_{i1}, …, A_{id})`` that make it all answer the one residual of the datum in
``i``.  With ``f = (1, x)`` the factors of the row at the input state of a path, the second
partials of ``log p_t(y | e_κ)`` in the coordinates of the row are ``h_{κ,i} f_κ f_κᵀ``,
``h_{κ,i}`` that in ``b_i``, and the metric of the row is the whole of

    G_i = γ d I − Σ_n Σ_{κ ∋ k} r_κ h_{κ,i} f_κ f_κᵀ                    (d + 1 wide),

of which the other keeps the diagonal.  A step in the diagonal one is as long in every
coordinate as if it were the only one that moved, up to ``d + 1`` times too long together:
with ``c (d + 1) > 2`` the linear parts swing from side to side and grow.  In ``G_i`` a step
of time ``c`` goes the part ``c`` of the way to where the row is best for the shares held.

Rows are apart, and so are atoms and levels: what the finer levels do to a move of the state
is kept by its squares alone (``Pulled.bends``), as in the diagonal metric.  For a shift a row
is ``b_i`` and this metric is that of ``cascade.dynamics.held``.  The logits keep theirs.

**Inverted within the precision.**  ``G_i = D^½ C D^½`` with ``D`` its diagonal; ``C`` has
ones on its diagonal and is inverted by its eigenvalues, none taken below ``LEAST``.  Along
a direction the data of the atom do not tell (an atom whose input states are fewer than
``d + 1``, or in one plane) the eigenvalue is that of the prior alone, next to nothing, and a
step would be as long as rounding makes the differential there; with the floor it is at most
``1 / LEAST`` times that of the diagonal metric.

``div G⁻¹`` is taken as none, the shares being held, as in ``cascade.dynamics.held``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import LevelIdx, PerLevel
from cascade.base.riemannian import BlockMetric, DiagonalForm, DiagonalMetric
from cascade.density.euclidean import Coordinates, Level, Logits
from cascade.density.expectation import Expected
from cascade.density.model import Model
from cascade.density.objective import PriorTerms
from cascade.dynamics.metric import BlockedMetric, LevelMetric, Seen, seen_by_levels

__all__ = ["LEAST", "Tangled"]

LEAST = 1e-3
"""No eigenvalue of a row's ``C`` is taken below this: a step is at most a thousand times
that of the diagonal metric in any direction.  Chosen, not derived."""


class Tangled(Frozen):
    """The metric of the top of this file."""

    def of_rows(self, seen: Seen, factors: Array) -> Array:
        """``−Σ_n Σ_{κ ∋ k} r_κ h_{κ,i} f_κ f_κᵀ`` ``(Q, d, P, P)`` for the rows of every atom
        of a level, ``factors`` ``(B, S, P)`` those of the row along every path."""
        through = seen.through

        def of_datum(share: Array, passed: Array, curve: Array, factor: Array) -> Array:
            held = (-share[:, None] * curve)[:, :, None, None]
            outer = factor[:, None, :, None] * factor[:, None, None, :]
            return jx.segment_sum(held * outer, passed, through.room)

        blocks = jx.vmap(of_datum)(through.shares, through.slots.value, seen.along.second, factors)
        return jnp.sum(blocks, axis=0)

    def inverted(self, blocks: Array) -> BlockMetric:
        """The metric of the rows with the blocks ``blocks``, the prior among them."""
        scale = 1.0 / jnp.sqrt(jx.einsum("...pp->...p", blocks))
        values, vectors = jx.eigh(scale[..., :, None] * blocks * scale[..., None, :])
        root = scale[..., :, None] * vectors / jnp.sqrt(jnp.maximum(values, LEAST))[..., None, :]
        return BlockMetric(root, jx.zeros(blocks.shape[:-1], blocks.dtype))

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> BlockedMetric:
        """The metric at ``x``, with ``found`` the E-step there."""
        seen = seen_by_levels(x, model, found, batch)
        prior = priors.form(x)
        firm = priors.prior * x.value.dimension

        def of_level(level: LevelIdx, its: Level) -> LevelMetric:
            factors = its.atoms.factors(seen[level].inputs)
            width = factors.shape[-1]
            blocks = self.of_rows(seen[level], factors) + firm * jx.eye(width, factors.dtype)
            weights = jnp.exp(its.logits.log_weights())
            count = seen[level].through.shares.shape[0]
            held = DiagonalForm(Logits(count * weights), Logits(count * weights * (1.0 - weights)))
            of_prior = DiagonalForm(
                prior.weight.levels[level].logits, prior.derivative.levels[level].logits
            )
            return LevelMetric(
                its.atoms, self.inverted(blocks), DiagonalMetric[Logits].of(of_prior + held)
            )

        return BlockedMetric(
            PerLevel(tuple(of_level(level, its) for level, its in x.value.levels.items()))
        )
