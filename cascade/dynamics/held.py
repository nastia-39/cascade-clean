"""The metric of the data an atom holds: that of the complete data of the E-step, in place of
the sum of the squares of the partials of ``log p(y_n)`` (``cascade.dynamics.metric``),

    G^θ = γ d − Σ_n Σ_{κ ∋ k} r_{n,κ} h_κ,        G^z = α (1 + Q w) + N w,

with ``h_κ`` the second partial of ``log p_t(y_n | e_κ)`` in the coordinate, the shares held.
For a Gaussian and the shift of the only level, ``−Σ r h = s² n_k / t`` with ``n_k`` the data the
atom holds, so that with no prior a step of time ``c`` moves the atom the part ``c`` of the way
to the mean of its data, however many atoms share them, and its weight toward ``n_k / N``.

The sum of the squares is ``r`` times smaller where many atoms share every datum with the
share ``r``, and a step in it goes ``1 / r`` times too far: atoms that start together are
thrown apart.  This one does not depend on how the data are shared.

The partial of ``G^θ`` in its own coordinate is taken as none, the shares being held; that
of ``N w`` in the logit is ``N w (1 − w)``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from cascade.base import jx
from cascade.base.geometry import Frozen, Point
from cascade.base.index import PerLevel
from cascade.base.riemannian import Derivatives, DiagonalForm, DiagonalMetric
from cascade.density.euclidean import Coordinates, Level, Logits
from cascade.density.expectation import Expected
from cascade.density.model import Model
from cascade.density.objective import PriorTerms
from cascade.dynamics.metric import Seen, Through, seen_by_levels

__all__ = ["Held"]


class Held(Frozen):
    """The metric of the top of this file: for every coordinate ``G`` of the priors and of
    the data the atom holds."""

    def of_atoms(self, through: Through, along: Derivatives) -> DiagonalForm[Array]:
        """``−Σ_n Σ_{κ ∋ k} r_κ h_κ`` for every coordinate ``(Q, …)`` of the atoms, from the
        second partials ``(B, S, …)`` of every path; its own partial none."""

        def of_datum(share: Array, passed: Array, curve: Array) -> Array:
            wide = share.reshape(share.shape + (1,) * (curve.ndim - 1))
            return jx.segment_sum(-wide * curve, passed, through.room)

        held = jnp.sum(jx.vmap(of_datum)(through.shares, through.slots.value, along.second), axis=0)
        return DiagonalForm(held, jx.zeros(held.shape, held.dtype))

    def of_level(self, level: Level, seen: Seen) -> DiagonalForm[Level]:
        """The form of the data for the level: its atoms, and ``N w`` for its logits."""
        weights = jnp.exp(level.logits.log_weights())
        count = seen.through.shares.shape[0]
        of_atoms = level.atoms.gathered(
            seen.along, seen.inputs, lambda along: self.of_atoms(seen.through, along)
        )
        return DiagonalForm(
            Level(of_atoms.weight, Logits(count * weights)),
            Level(of_atoms.derivative, Logits(count * weights * (1.0 - weights))),
        )

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> DiagonalMetric[Coordinates]:
        """The metric at ``x``, with ``found`` the E-step there."""
        seen = seen_by_levels(x, model, found, batch)
        forms = tuple(self.of_level(its, seen[level]) for level, its in x.value.levels.items())
        return DiagonalMetric[Coordinates].of(priors.form(x) + Coordinates.form(PerLevel(forms)))
