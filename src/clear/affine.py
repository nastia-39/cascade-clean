"""The affine rule in closed form (ALGORITHM.md §3, last paragraph, and §4.0): the endpoints as
a function of the atoms of one level, and the Fisher metric there.

With the atoms of the other levels held, the endpoint of a path ``κ`` through the atom ``k`` of
level ``l`` is affine in that atom ``Θ = [b A]``:

    e_κ = anchor_κ + s_l D_κ Θ ũ_κ,      ũ_κ = (1, x_{l,κ}),      D_κ = Π_{j>l} (I + s_j A_j),

with ``x_l`` the input state of the level on the path and ``D_κ`` how a move of the state after
the level reaches the endpoint.  ``AffineGeometry`` holds ``x_l`` and ``D`` for every path.

**Working coordinates.**  All of this file works on ``Φ = Θ Q`` and ``f = Qᵀ ũ`` with ``Q``
orthonormal, so that ``Θ ũ = Φ f``:

- level 0: ``Q`` is the first column of the identity, because the input state is the origin
  and only ``b`` acts;
- other levels: ``Q`` holds the eigenvectors of the Gram matrix of the input states' ``ũ``.
  This is a rotation and changes no quantity of the algorithm; the prior ``N(0, I/d)`` and the
  metric ``λ ⟨u, v⟩`` it gives are the same in ``Φ`` as in ``Θ``.  It is numerical only: in
  float32 it keeps the coordinates the data do not see apart from those they see.  The
  components of ``f`` along eigenvectors of eigenvalue zero (to float resolution) are set to
  zero exactly: they are zero in exact arithmetic, and float noise there, divided by a small
  ``t``, otherwise swamps the prior's ``λ`` in those coordinates.

So the parameter of ``AffineEndpoints`` and of ``AffineFisher`` is ``Φ`` ``(slots, d, r)``, and
a step is taken there: ``Φ = coordinates.of(Θ)``, ``Φ + ∇Q``, ``Θ = coordinates.atoms(Φ)``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .endpoints import Endpoints
from .geometry import Cotangent, Point, Tangent
from .information import Fisher
from .jx import Scalar
from .linear import solved_by_eigenvalues, solved_by_factor
from .metric import Metric
from .observation import Gaussian
from .paths import Grouping, PathTable
from .rule import Affine

__all__ = [
    "AffineEndpoints",
    "AffineFisher",
    "AffineGeometry",
    "WorkingCoordinates",
    "affine_information",
]


# ------------------------------------------------------------------------------- geometry
class AffineGeometry(eqx.Module):
    """What the affine rule needs of every path of a table (§4.0)."""

    inputs: tuple[Array, ...]
    """Per level ``(rows, d)``: ``x_l``, the input state of the level."""
    endpoints: Array
    """``(rows, d)``: ``e_κ``."""
    downstream: tuple[Array, ...]
    """Per level ``(rows, d, d)``: ``D_κ = Π_{j>l} (I + s_j A_j)``."""

    @classmethod
    def along[Y](cls, cascade: Cascade[Array, Y], table: PathTable) -> Self:
        """For the paths of ``table``, which go through atoms of ``cascade``
        (``PathTable.lies_in``); its rule is affine."""
        if not isinstance(cascade.rule, Affine):
            raise TypeError("the closed form is that of the affine rule")
        slots, dimension = table.slots, cascade.rule.dimension
        states = jx.vmap(cascade.states)(slots)
        identity = jx.eye(dimension, cascade.scales.dtype)

        def moved(level: int) -> Array:
            """``(rows, d, d)``: ``I + s_l A_l`` of the atom of each path."""
            matrices = Affine.matrix(cascade.levels[level].atoms)[slots[:, level]]
            return identity + cascade.scales[level] * matrices

        def further(downstream: Array, level: int) -> Array:
            """``D`` of the level before, from that of ``level``."""
            return downstream @ moved(level)

        last = jnp.broadcast_to(identity, (table.rows, dimension, dimension))
        backwards = itertools.accumulate(range(cascade.depth - 1, 0, -1), further, initial=last)
        return cls(
            tuple(state.value for state in states[:-1]),
            states[-1].value,
            tuple(reversed(list(backwards))),
        )


class WorkingCoordinates(eqx.Module):
    """The coordinates ``Φ = Θ Q``, ``f = Qᵀ ũ`` of one level (the top of this file)."""

    rotation: Array
    """``(d + 1, r)``: ``Q``, with orthonormal columns."""
    seen: Array
    """``(r,)`` booleans: the coordinates the input states span."""

    @classmethod
    def first(cls, dimension: int, dtype: jx.DTypeLike) -> Self:
        """Level 0: the input state is the origin, and only ``b`` acts."""
        return cls(jx.eye(dimension + 1, dtype)[:, :1], jx.ones((1,), bool))

    @classmethod
    def spanned(cls, inputs: Array) -> Self:
        """Another level, from its input states ``(rows, d)`` on the paths of the table."""
        extended = cls.extended(inputs)
        gram = extended.T @ extended
        values, vectors = jx.eigh(gram)
        resolution = values[-1] * extended.shape[1] * 8 * jx.epsilon(inputs.dtype)
        return cls(vectors, values > resolution)

    @classmethod
    def of_level(cls, geometry: AffineGeometry, level: int) -> Self:
        """Those of a level of a geometry."""
        inputs = geometry.inputs[level]
        if level == 0:
            return cls.first(inputs.shape[1], inputs.dtype)
        return cls.spanned(inputs)

    @staticmethod
    def extended(inputs: Array) -> Array:
        """``ũ = (1, x)``, ``(rows, d + 1)``."""
        return jnp.concatenate([jx.ones((inputs.shape[0], 1), inputs.dtype), inputs], axis=1)

    def states(self, inputs: Array) -> Array:
        """``f = Qᵀ ũ`` ``(rows, r)``, exactly zero where the input states span nothing."""
        return (self.extended(inputs) @ self.rotation) * self.seen[None, :]

    def of(self, atoms: Array) -> Array:
        """``Φ = Θ Q``."""
        return atoms @ self.rotation

    def atoms(self, coordinates: Array) -> Array:
        """``Θ = Φ Qᵀ``."""
        return coordinates @ self.rotation.T


# ------------------------------------------------------------------------------ endpoints
class AffineEndpoints(Endpoints[Array]):
    """The endpoints as a function of the atoms of one level in working coordinates, in closed
    form: ``e_κ = anchor_κ + s D_κ Φ_k f_κ`` for the atom ``k`` of the path ``κ``.  ``J`` and
    ``Jᵀ`` are written out: ``J u = s D U_k f`` and ``(Jᵀ ξ)_k = s Σ_{κ ∋ k} Dᵀ ξ_κ f_κᵀ``."""

    slot: Array
    """``(rows,)``: the atom of the level on every path."""
    slots: int = eqx.field(static=True)
    """The room for atoms on the level."""
    scale: Scalar
    """``s_l``."""
    states: Array
    """``(rows, r)``: ``f_κ``."""
    downstream: Array
    """``(rows, d, d)``: ``D_κ``."""
    anchor: Array
    """``(rows, d)``: the endpoint without the atom's part."""

    @classmethod
    def along[Y](
        cls,
        cascade: Cascade[Array, Y],
        table: PathTable,
        level: int,
        geometry: AffineGeometry,
        coordinates: WorkingCoordinates,
    ) -> Self:
        """For the atoms of ``level``, with what is already known of the paths."""
        slot, scale = table.slots[:, level], cascade.scales[level]
        states, downstream = coordinates.states(geometry.inputs[level]), geometry.downstream[level]
        present = coordinates.of(cascade.levels[level].atoms)[slot]
        own = scale * jx.einsum("pij,pjr,pr->pi", downstream, present, states)
        measure = cascade.levels[level]
        return cls(slot, measure.slots, scale, states, downstream, geometry.endpoints - own)

    def moved(self, coordinates: Array) -> Array:
        """``s D_κ Φ_k f_κ`` ``(rows, d)``: the part of the endpoints that is linear in ``Φ``."""
        products = jx.einsum("pij,pjr,pr->pi", self.downstream, coordinates[self.slot], self.states)
        return self.scale * products

    def at(self, parameters: Array) -> Array:
        return self.anchor + self.moved(parameters)

    def push(self, x: Point[Array], u: Tangent[Array]) -> Tangent[Array]:
        return Tangent(self.moved(u.value))

    def pull(self, x: Point[Array], xi: Cotangent[Array]) -> Cotangent[Array]:
        upstream = jx.einsum("pij,pi->pj", self.downstream, xi.value)
        outer = upstream[:, :, None] * self.states[:, None, :]
        return Cotangent(self.scale * jx.segment_sum(outer, self.slot, self.slots))


# --------------------------------------------------------------------------------- metric
def summed_by_group(
    group: Array, groups: int, term: Callable[[Array, Array], Array], factors: tuple[Array, Array]
) -> Array:
    """``(groups, …)``: ``Σ`` over rows of ``term(the row's two factors)``, each row into its
    ``group``.  The rows are taken a chunk at a time, because one row's term is a whole
    ``(d r) × (d r)`` block and a table can hold very many rows (§9)."""
    rows = group.shape[0]
    chunk = math.gcd(rows, 64)

    def chunked(a: Array) -> Array:
        return a.reshape((rows // chunk, chunk) + a.shape[1:])

    left, right = chunked(factors[0]), chunked(factors[1])
    first = term(left[0], right[0])

    def added(total: Array, part: tuple[Array, Array, Array]) -> tuple[Array, None]:
        return total + jx.segment_sum(term(part[1], part[2]), part[0], groups), None

    start = jx.zeros((groups, *first.shape[1:]), first.dtype)
    return jx.scan(added, start, (chunked(group), left, right))[0]


class AffineFisher(Fisher[Array]):
    """``Fisher`` for the atoms of one level of the affine rule in working coordinates, seen
    through Gaussian noise of variance ``t``, with ``sharp`` in closed form (§3).

    The metric does not couple the atoms of the level, and for the atom ``k`` it is the matrix

        (s² / t) Σ_{κ ∋ k} N_κ D_κᵀ D_κ ⊗ f_κ f_κᵀ + λ I

    on the ``d r`` coordinates of ``Φ_k``.  ``sharp`` solves one such system per atom.  On the
    last level ``D = I``, and it is one ``r × r`` system per atom, the same for every row of
    the atom.  Elsewhere the sum over paths is taken over groups of rows that share ``f`` or
    share ``D`` (``PathTable``), whichever are fewer."""

    affine: AffineEndpoints
    """``endpoints``, with its type visible."""
    variance: float | Scalar
    """``t``."""
    before: Grouping
    """The rows that share ``f`` and the atom of the level."""
    after: Grouping
    """The rows that share ``D`` and the atom of the level."""
    last: bool = eqx.field(static=True)
    """The level is the last one: ``D = I``."""
    factored: bool = eqx.field(static=True)
    """The systems are solved by Cholesky factors (``linear.solved_by_factor``); if not, by
    eigenvalues, which never fails."""

    def __init__(
        self,
        endpoints: AffineEndpoints,
        masses: Array,
        observed: Metric[Array],
        precision: float | Scalar,
        variance: float | Scalar,
        before: Grouping,
        after: Grouping,
        last: bool,
        factored: bool,
    ) -> None:
        self.endpoints = endpoints
        self.masses = masses
        self.observed = observed
        self.precision = precision
        self.affine = endpoints
        self.variance = variance
        self.before = before
        self.after = after
        self.last = last
        self.factored = factored

    def solved(self, matrix: Array, right: Array) -> Array:
        """``(G / t + λ I)⁻¹ b`` as ``(G + t λ I)⁻¹ (t b)``."""
        solve = solved_by_factor if self.factored else solved_by_eigenvalues
        return solve(matrix, self.variance * self.precision, self.variance * right)

    def state_moments(self) -> Array:
        """``(slots, r, r)``: ``s² Σ_{κ ∋ k} N_κ f_κ f_κᵀ``, the system of the last level."""
        states = self.affine.states
        outer = (self.masses[:, None] * states)[:, :, None] * states[:, None, :]
        summed = jx.segment_sum(outer, self.affine.slot, self.affine.slots)
        return self.affine.scale**2 * summed

    def blocks(self) -> Array:
        """``(slots, d r, d r)``: ``s² Σ_{κ ∋ k} N_κ D_κᵀ D_κ ⊗ f_κ f_κᵀ``, summed over groups of
        rows with one factor summed inside each group first."""
        endpoints, masses = self.affine, self.masses
        squares = jx.einsum("pij,pik->pjk", endpoints.downstream, endpoints.downstream)
        states, slot = endpoints.states, endpoints.slot

        def with_states(square: Array, state: Array) -> Array:
            return jx.einsum("pjJ,pb,pc->pjbJc", square, state, state)

        def with_moments(square: Array, moment: Array) -> Array:
            return jx.einsum("pjJ,pbc->pjbJc", square, moment)

        def by_states() -> Array:
            """``Σ N DᵀD`` inside the groups that share ``f``."""
            first = self.before.first
            weighted = masses[:, None, None] * squares
            inside = jx.segment_sum(weighted, self.before.group, first.shape[0])
            factors = (inside, states[first])
            return summed_by_group(slot[first], endpoints.slots, with_states, factors)

        def by_downstream() -> Array:
            """``Σ N f fᵀ`` inside the groups that share ``D``."""
            first = self.after.first
            outer = (masses[:, None] * states)[:, :, None] * states[:, None, :]
            inside = jx.segment_sum(outer, self.after.group, first.shape[0])
            factors = (squares[first], inside)
            return summed_by_group(slot[first], endpoints.slots, with_moments, factors)

        blocks = by_downstream() if self.after.size < self.before.size else by_states()
        size = squares.shape[1] * states.shape[1]
        return endpoints.scale**2 * blocks.reshape(endpoints.slots, size, size)

    def sharp(self, x: Point[Array], xi: Cotangent[Array]) -> Tangent[Array]:
        covector = xi.value
        if self.last:
            rows = self.solved(self.state_moments(), jnp.swapaxes(covector, 1, 2))
            return Tangent(jnp.swapaxes(rows, 1, 2))
        column = covector.reshape(covector.shape[0], -1, 1)
        return Tangent(self.solved(self.blocks(), column).reshape(covector.shape))


def affine_information[Y](
    cascade: Cascade[Array, Y],
    table: PathTable,
    level: int,
    masses: Array,
    geometry: AffineGeometry,
    coordinates: WorkingCoordinates,
    factored: bool = False,
) -> AffineFisher:
    """``AffineFisher`` for the atoms of one level of a cascade of the affine rule seen through
    Gaussian noise: what a fit runs on.  ``masses`` ``(rows,)`` are the data on the paths of
    ``table``; ``geometry`` and ``coordinates`` are those of the cascade as it is."""
    observation = cascade.observation
    if not isinstance(observation, Gaussian):
        raise TypeError("the closed form is that of Gaussian noise")
    return AffineFisher(
        AffineEndpoints.along(cascade, table, level, geometry, coordinates),
        masses,
        observation.information(),
        cascade.prior.precision,
        observation.variance,
        table.before[level],
        table.after[level],
        level == cascade.depth - 1,
        factored,
    )
