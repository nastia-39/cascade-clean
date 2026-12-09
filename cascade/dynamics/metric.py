"""The metric of the walk at a point: diagonal (``DiagonalMetric`` of
``cascade.base.riemannian``), the
sum of two forms, that of the priors (``PriorTerms.form``) and that of the data
(``empirical_fisher``): for every coordinate the sum over the data of the squares of the
partials of ``log p(y_n)`` in it,

    G^θ = γ d + Σ_n a_n²,        G^z = α (1 + Q w) + Σ_n (r_n − w)².

A form is held with the partial of every ``G`` in its own coordinate, which ``div G⁻¹`` needs.

**The form of the data.**  Along a path the endpoint is affine in the atom of level ``l`` with
the others held: ``∂e/∂b_i = s_l M[:, i]`` and ``∂e/∂A_{ij} = s_l M[:, i] x_j``, with ``x`` the
input state of the level and ``M = Π_{m > l} (I + s_m A_m)`` what the later levels do to a move
of the state.  A datum is seen coordinate by coordinate (``cascade.laws.observation``); with ``u``
and ``v`` the first and second partials of ``log p_t(y | e_κ)`` in the coordinates of the
endpoint, ``(y − e_κ) / t`` and ``−1 / t`` for a Gaussian, and ``φ_j`` one of ``1`` (for ``b``)
and ``x_j`` (for ``A``), ``g_κ = s_l (Mᵀ u)_i φ_j`` and ``h_κ = s_l² Σ_m v_m M[m, i]² φ_j²``
are the first and second derivatives of ``log p_t(y | e_κ)`` for a path ``κ`` through the atom, and

    a = Σ_{κ ∋ k} r_κ g_κ,        ∂a/∂θ = Σ_{κ ∋ k} r_κ (g_κ² + h_κ) − a².

The levels are gone through from the finest to the coarsest, with ``Mᵀ u`` and ``M``
carried back (``Pulled``); at a level the paths and the shares of the E-step are those of
``Through``.  Which coordinates an atom has, and what its level does to ``M``,
are asked of the atoms (``gathered``, ``backed`` of ``cascade.density.euclidean``).

**In blocks** (``Blocks``).  The coordinates of an atom come in rows: those that make the
coordinate ``i`` of ``φ``, ``θ_i = b_i`` for a shift and ``(b_i, A_{i1}, …, A_{id})`` for an
affine map, with ``φ_i = θ_i · f`` for the factors ``f`` of the input state, ``1`` and
``(1, x)``.  The diagonal metric keeps ``Σ_n a_n²`` of every coordinate; the block one keeps,
for every row, the whole of

    G = γ d I + Σ_n a_n a_nᵀ,        a_n = Σ_{κ ∋ k} r_κ g_κ f_κ        (P = 1 or d + 1 wide),

so the coordinates of a row are not treated as if they did not share their inputs.  Rows are
still apart, and so are atoms and levels.  With ``c_κ = g_κ² + h_κ`` and ``u_n = G⁻¹ a_n``,

    ∂a_n / ∂θ_j = Σ_{κ ∋ k} r_κ c_κ f_κ f_{κ,j} − a_n a_{n,j},

    div G⁻¹ = −Σ_n [ G⁻¹ Σ_κ r_κ c_κ (f_κ·u_n) f_κ + u_n ( Σ_κ r_κ c_κ f_κᵀG⁻¹f_κ − 2 a_n·u_n ) ],

which for ``P = 1`` is ``−∂G / G²`` of the diagonal metric.  The logits keep the diagonal one.
"""

from __future__ import annotations

from functools import reduce
from typing import Protocol

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Cotangent, Frozen, Point, Tangent
from cascade.base.index import AtomIdx, LevelIdx, PerLevel
from cascade.base.riemannian import BlockMetric, Derivatives, DiagonalForm, DiagonalMetric
from cascade.density.euclidean import Atoms, Coordinates, Level, Logits
from cascade.density.expectation import Expected
from cascade.density.model import Model
from cascade.density.objective import PriorTerms

__all__ = [
    "BlockedMetric",
    "Blocks",
    "Diagonal",
    "Fisher",
    "LevelMetric",
    "Metric",
    "Pulled",
    "Seen",
    "Through",
    "empirical_fisher",
    "seen_by_levels",
]


class Pulled(Frozen):
    """What the levels finer than one do to what every path's datum says of its endpoint,
    ``(B, S)`` of them: ``u`` and ``v`` are the first and second partials of ``log p_t(y | e)``
    in every coordinate of the endpoint (``Observation.derivatives``)."""

    slope: Array
    """``Mᵀ u`` ``(B, S, d)``."""
    curve: Array
    """``v`` ``(B, S, d)``, at the endpoint."""
    carried: Array | None
    """``M`` ``(B, S, d, d)``; none: the identity."""

    def bends(self) -> Array:
        """``Σ_j v_j M[j, i]²`` ``(B, S, d)``."""
        if self.carried is None:
            return self.curve
        return jnp.sum(self.curve[..., :, None] * self.carried**2, axis=-2)

    def derivatives(self, scale: Array) -> Derivatives:
        """``g`` and ``h`` of every path in the ``b`` of the atom it takes on a level of the
        scale ``scale`` (the top of this file)."""
        return Derivatives(scale * self.slope, scale**2 * self.bends())

    def back(self, atoms: Atoms, slots: AtomIdx, scale: Array) -> Pulled:
        """The same one level back, through the atoms ``slots`` of that level."""
        slope, carried = atoms.backed(slots, scale, self.slope, self.carried)
        return Pulled(slope, self.curve, carried)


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

    def scores(self, along: Derivatives, factors: Array) -> Array:
        """``a_n`` ``(B, Q, d, P)``: for each datum the partials of ``log p(y_n)`` in the rows
        of every atom, ``Σ_{κ ∋ k} r_κ g_κ f_κ``, with ``along`` ``(B, S, d)`` the partials of
        every path in ``b`` and ``factors`` ``(B, S, P)`` those of its row."""

        def of_datum(share: Array, passed: Array, own: Array, factor: Array) -> Array:
            held = (share[:, None] * own)[:, :, None] * factor[:, None, :]
            return jx.segment_sum(held, passed, self.room)

        return jx.vmap(of_datum)(self.shares, self.slots.value, along.first, factors)

    def of_rows(self, along: Derivatives, factors: Array) -> Array:
        """``Σ_n a_n a_nᵀ`` ``(Q, d, P, P)``: the block of the data for every row of every
        atom."""
        scores = self.scores(along, factors)
        return jx.einsum("nqip,nqir->qipr", scores, scores)

    def turn_of_rows(self, along: Derivatives, factors: Array, inverse: Array) -> Array:
        """``div G⁻¹`` ``(Q, d, P)`` for the rows of every atom, with ``inverse``
        ``(Q, d, P, P)`` the inverse of their blocks (the top of this file)."""
        scores = self.scores(along, factors)
        risen = jx.einsum("qipr,nqir->nqip", inverse, scores)  # u_n
        curved = self.shares[..., None] * (along.first**2 + along.second)  # r c  (B, S, d)

        def of_datum(
            weight: Array, passed: Array, factor: Array, own: Array
        ) -> tuple[Array, Array]:
            met = jx.einsum("sp,sip->si", factor, own[passed])  # f·u
            size = jx.einsum("sp,sipr,sr->si", factor, inverse[passed], factor)  # fᵀG⁻¹f
            first = jx.segment_sum(
                (weight * met)[:, :, None] * factor[:, None, :], passed, self.room
            )
            return first, jx.segment_sum(weight * size, passed, self.room)

        first, traces = jx.vmap(of_datum)(curved, self.slots.value, factors, risen)
        within = traces - 2.0 * jnp.sum(scores * risen, axis=-1)
        second = jnp.sum(risen * within[..., None], axis=0)
        return -(jx.einsum("qipr,qir->qip", inverse, jnp.sum(first, axis=0)) + second)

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


class Seen(Frozen):
    """What the form of the data is made of at one level."""

    through: Through
    along: Derivatives
    """``g`` and ``h`` of every path in the ``b`` of the atom it takes, each ``(B, S, d)``."""
    inputs: Array
    """The input state of the level along every path ``(B, S, d)``."""


def seen_by_levels(
    x: Point[Coordinates], model: Model, found: Expected, batch: Array
) -> PerLevel[Seen]:
    """What every level is seen through at ``x``, with ``found`` the E-step there.  The
    levels are gone through from the finest to the coarsest (the top of this file)."""
    levels = x.value.levels
    states = model.reached(x.value, found.paths)

    def one_back(
        so_far: tuple[Pulled, tuple[Seen, ...]], numbered: tuple[LevelIdx, Level]
    ) -> tuple[Pulled, tuple[Seen, ...]]:
        pulled, finer = so_far
        level, its = numbered
        through = Through(found.shares, found.paths[level], its.atoms.count)
        along = pulled.derivatives(model.scales[level])
        earlier = (
            pulled
            if levels.is_first(level)
            else pulled.back(its.atoms, through.slots, model.scales[level])
        )
        return earlier, (Seen(through, along, states.into(level)), *finer)

    said = model.seen.derivatives(batch[:, None, :], states.endpoint)
    last = Pulled(said.first, said.second, None)
    nothing: tuple[Seen, ...] = ()
    return PerLevel(reduce(one_back, levels.reversed_items(), (last, nothing))[1])


def empirical_fisher(
    x: Point[Coordinates], model: Model, found: Expected, batch: Array
) -> DiagonalForm[Coordinates]:
    """What the data give the metric at ``x``, with ``found`` the E-step there: for every
    coordinate of every atom ``Σ_n a_n²``, and for every logit ``Σ_n (r_n − w)²`` (the top of
    this file)."""
    seen = seen_by_levels(x, model, found, batch)
    forms = tuple(
        seen[level].through.of_level(its, seen[level].along, seen[level].inputs)
        for level, its in x.value.levels.items()
    )
    return Coordinates.form(PerLevel(forms))


# ------------------------------------------------------------------------------ in blocks
class LevelMetric(Frozen):
    """The metric of one level: in blocks on the rows of its atoms, diagonal on its logits."""

    atoms: Atoms
    """The atoms of the level at the point: their kind says what their rows are."""
    rows: BlockMetric
    logits: DiagonalMetric[Logits]

    def sharp(self, xi: Level) -> Level:
        return Level(
            self.atoms.of_rows(self.rows.sharp(Cotangent(xi.atoms.rows())).value),
            self.logits.sharp(Cotangent(xi.logits)).value,
        )

    def cometric(self) -> Level:
        return Level(self.atoms.of_rows(self.rows.cometric()), self.logits.cometric())

    def divergence(self) -> Level:
        return Level(
            self.atoms.of_rows(self.rows.divergence().value), self.logits.divergence().value
        )

    def noise(self, key: PRNGKeyArray) -> Level:
        of_atoms, of_logits = jx.split_key(key, 2)
        return Level(
            self.atoms.of_rows(self.rows.noise(of_atoms).value),
            self.logits.noise(of_logits).value,
        )


class BlockedMetric(Frozen):
    """A metric at a point of the walk with no product between two levels: that of every
    level (``LevelMetric``).  The same four maps as ``DiagonalMetric``."""

    levels: PerLevel[LevelMetric]

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        """``ξ^#``."""
        parts = xi.value.levels
        return Tangent(
            Coordinates(tuple(its.sharp(parts[level]) for level, its in self.levels.items()))
        )

    def cometric(self) -> Coordinates:
        """The diagonal of ``G⁻¹``: the variance ``noise`` gives every coordinate."""
        return Coordinates(self.levels.map(lambda its: its.cometric()))

    def divergence(self) -> Tangent[Coordinates]:
        """``div G⁻¹``."""
        return Tangent(Coordinates(self.levels.map(lambda its: its.divergence())))

    def noise(self, key: PRNGKeyArray) -> Tangent[Coordinates]:
        """A tangent drawn with the covariance ``G⁻¹``."""
        keys = jx.split_key(key, len(self.levels))
        return Tangent(
            Coordinates(tuple(its.noise(keys[level]) for level, its in self.levels.items()))
        )


# ----------------------------------------------------------------- which metric a step has
class Diagonal(Frozen):
    """The diagonal metric: for every coordinate ``G`` of the priors and of the data."""

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> DiagonalMetric[Coordinates]:
        """The metric at ``x``, with ``found`` the E-step there."""
        fisher = empirical_fisher(x, model, found, batch)
        return DiagonalMetric[Coordinates].of(priors.form(x) + fisher)


class Blocks(Frozen):
    """The metric in blocks over the rows of the atoms (the top of this file); diagonal on
    the logits, as ``Diagonal``."""

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> BlockedMetric:
        """The metric at ``x``, with ``found`` the E-step there."""
        seen = seen_by_levels(x, model, found, batch)
        prior = priors.form(x)
        firm = priors.prior * x.value.dimension

        def of_level(level: LevelIdx, its: Level) -> LevelMetric:
            through, along = seen[level].through, seen[level].along
            factors = its.atoms.factors(seen[level].inputs)
            rows = BlockMetric.of(
                through.scores(along, factors),
                firm,
                lambda inverse: through.turn_of_rows(along, factors, inverse),
            )
            of_prior = DiagonalForm(
                prior.weight.levels[level].logits, prior.derivative.levels[level].logits
            )
            logits = DiagonalMetric[Logits].of(of_prior + through.of_logits(its.logits))
            return LevelMetric(its.atoms, rows, logits)

        return BlockedMetric(
            PerLevel(tuple(of_level(level, its) for level, its in x.value.levels.items()))
        )


class Metric(Protocol):
    """A metric at a point of the walk, by the four maps a step needs of it."""

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        """``ξ^#``."""
        ...

    def cometric(self) -> Coordinates:
        """The diagonal of ``G⁻¹``."""
        ...

    def divergence(self) -> Tangent[Coordinates]:
        """``div G⁻¹``."""
        ...

    def noise(self, key: PRNGKeyArray) -> Tangent[Coordinates]:
        """A tangent drawn with the covariance ``G⁻¹``."""
        ...


class Fisher(Protocol):
    """Which metric a step is taken in: whatever gives one at a point.  ``Diagonal`` and
    ``Blocks`` are the two of the walk."""

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> Metric:
        """The metric at ``x``, with ``found`` the E-step there."""
        ...
