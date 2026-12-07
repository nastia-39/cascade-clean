"""The metric of the walk at a point: diagonal (``DiagonalMetric`` of ``clear.metric``), the
sum of two forms, that of the priors (``PriorTerms.form``) and that of the data
(``empirical_fisher``): for every coordinate the sum over the data of the squares of the
partials of ``log p(y_n)`` in it,

    G^θ = γ d + Σ_n a_n²,        G^z = α (1 + Q w) + Σ_n (r_n − w)².

A form is held with the partial of every ``G`` in its own coordinate, which ``div G⁻¹`` needs.

**The form of the data.**  Along a path the endpoint is affine in the atom of level ``l`` with
the others held: ``∂e/∂b_i = s_l M[:, i]`` and ``∂e/∂A_{ij} = s_l M[:, i] x_j``, with ``x`` the
input state of the level and ``M = Π_{m > l} (I + s_m A_m)`` what the later levels do to a move
of the state.  So for a path ``κ`` through the atom, with ``φ_j`` one of ``1`` (for ``b``) and
``x_j`` (for ``A``), ``g_κ = (s_l / t) (Mᵀ(y − e_κ))_i φ_j`` and
``h_κ = −(s_l² / t) ‖M[:, i]‖² φ_j²`` are the first and second derivatives of
``log k_t(y − e_κ)``, and

    a = Σ_{κ ∋ k} r_κ g_κ,        ∂a/∂θ = Σ_{κ ∋ k} r_κ (g_κ² + h_κ) − a².

The levels are gone through from the finest to the coarsest, with ``Mᵀ(y − e)`` and ``M``
carried back (``Pulled``); at a level the paths and the shares of the E-step are those of
``Through``.  Which coordinates an atom has, and what its level does to ``M``,
are asked of the atoms (``gathered``, ``backed`` of ``langevin.euclidean``).
"""

from __future__ import annotations

from functools import reduce

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from clear import jx
from clear.geometry import Frozen, Point
from clear.jx import Scalar
from clear.metric import Derivatives, DiagonalForm
from langevin.euclidean import Atoms, Coordinates, Level, Logits
from langevin.expectation import Expected
from langevin.index import AtomIdx, LevelIdx, PerLevel
from langevin.model import Model

__all__ = ["Pulled", "Through", "empirical_fisher"]


class Pulled(Frozen):
    """What the levels finer than one do to the residual of every path, ``(B, S)`` of them."""

    residual: Array
    """``Mᵀ(y − e)`` ``(B, S, d)``."""
    carried: Array | None
    """``M`` ``(B, S, d, d)``; none: the identity."""

    def lengths(self) -> Array:
        """``‖M[:, i]‖²`` ``(B, S, d)``."""
        if self.carried is None:
            return jx.ones(self.residual.shape, self.residual.dtype)
        return jnp.sum(self.carried**2, axis=-2)

    def derivatives(self, scale: Array, variance: float | Scalar) -> Derivatives:
        """``g`` and ``h`` of every path in the ``b`` of the atom it takes on a level of the
        scale ``scale`` (the top of this file)."""
        return Derivatives(
            (scale / variance) * self.residual, -(scale**2 / variance) * self.lengths()
        )

    def back(self, atoms: Atoms, slots: AtomIdx, scale: Array) -> Pulled:
        """The same one level back, through the atoms ``slots`` of that level."""
        return Pulled(*atoms.backed(slots, scale, self.residual, self.carried))


class Through(Frozen):
    """The E-step as one level sees it: for each of the ``S`` paths of each of the ``B`` data,
    the atom of the level it takes and its share."""

    shares: Array
    """``(B, S)``: ``r_{n,κ}``."""
    slots: AtomIdx
    """``(B, S)``: the atom of the level the path takes."""
    room: int = eqx.field(static=True)
    """``Q``: the atoms of the level."""

    def of_atoms(self, along: Derivatives) -> DiagonalForm[Array]:
        """``Σ_n a_n²`` and its partial for every coordinate ``(Q, …)`` of the atoms, from the
        partials ``(B, S, …)`` of every path: for a datum ``a = Σ_{κ ∋ k} r_κ g_κ`` and
        ``∂a = Σ_{κ ∋ k} r_κ (g_κ² + h_κ) − a²``."""

        def of_datum(share: Array, passed: Array, own: Array, curve: Array) -> tuple[Array, Array]:
            wide = share.reshape(share.shape + (1,) * (own.ndim - 1))
            mean = jx.segment_sum(wide * own, passed, self.room)
            curved = jx.segment_sum(wide * (own**2 + curve), passed, self.room) - mean**2
            return mean**2, 2.0 * mean * curved

        square, slope = jx.vmap(of_datum)(self.shares, self.slots.value, along.first, along.second)
        return DiagonalForm(jnp.sum(square, axis=0), jnp.sum(slope, axis=0))

    def of_logits(self, logits: Logits) -> DiagonalForm[Logits]:
        """``Σ_n (r_n − w)²`` and its partial for the logit of every atom, ``w`` the weights
        of ``logits`` and ``r_n`` the shares of the paths of a datum through the atom."""
        weights = jnp.exp(logits.log_weights())

        def of_datum(share: Array, passed: Array) -> tuple[Array, Array]:
            held = jx.segment_sum(share, passed, self.room)
            off = held - weights
            turn = held * (1.0 - held) - weights * (1.0 - weights)
            return off**2, 2.0 * off * turn

        square, slope = jx.vmap(of_datum)(self.shares, self.slots.value)
        return DiagonalForm(Logits(jnp.sum(square, axis=0)), Logits(jnp.sum(slope, axis=0)))

    def of_level(self, level: Level, along: Derivatives, inputs: Array) -> DiagonalForm[Level]:
        """The form of the data for the level: its atoms, with ``along`` the partials of
        every path in the ``b`` of the atom it takes and ``inputs`` its input state, and its
        logits."""
        of_atoms = level.atoms.gathered(along, inputs, self.of_atoms)
        of_logits = self.of_logits(level.logits)
        return DiagonalForm(
            Level(of_atoms.weight, of_logits.weight),
            Level(of_atoms.derivative, of_logits.derivative),
        )


def empirical_fisher(
    x: Point[Coordinates], model: Model, found: Expected, batch: Array
) -> DiagonalForm[Coordinates]:
    """What the data give the metric at ``x``, with ``found`` the E-step there: for every
    coordinate of every atom ``Σ_n a_n²``, and for every logit ``Σ_n (r_n − w)²`` (the top of
    this file)."""
    levels = x.value.levels
    states = model.reached(x.value, found.paths)

    def one_back(
        so_far: tuple[Pulled, tuple[DiagonalForm[Level], ...]], numbered: tuple[LevelIdx, Level]
    ) -> tuple[Pulled, tuple[DiagonalForm[Level], ...]]:
        pulled, finer = so_far
        level, its = numbered
        through = Through(found.shares, found.paths[level], its.atoms.count)
        along = pulled.derivatives(model.scales[level], model.variance)
        form = through.of_level(its, along, states.into(level))
        earlier = (
            pulled
            if levels.is_first(level)
            else pulled.back(its.atoms, through.slots, model.scales[level])
        )
        return earlier, (form, *finer)

    last = Pulled(batch[:, None, :] - states.endpoint, None)
    nothing: tuple[DiagonalForm[Level], ...] = ()
    forms = reduce(one_back, levels.reversed_items(), (last, nothing))[1]
    return Coordinates.form(PerLevel(forms))
