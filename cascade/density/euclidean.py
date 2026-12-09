"""Euclidean spaces in plain coordinates, and those of a cascade.

An element of a Euclidean space is an ``Euclidean``: arrays, with the sums and the products by
a number those of the coordinates.  The spaces of a cascade are

    Shifts        Q atoms ``b`` of the translation rule, ``R^{Q×d}``
    AffineMaps    Q atoms ``(b, A)`` of the affine rule, ``R^{Q×d} × R^{Q×d×d}``
    Logits        ``R^Q``

and their products, a ``Level`` (the atoms of a level and their logits) and the ``Coordinates``
(every level, a ``PerLevel`` of ``cascade.base.index``).  The atoms of a level are read with an
``AtomIdx``.  The sizes of a space are static fields of its elements.

These name spaces, not what a value means at a point: the same coordinates are those of a
point, of a tangent and of a covector, which are told apart by ``cascade.base.geometry``.

The atoms are also the rule: ``φ(x; b) = b`` for a shift and ``φ(x; b, A) = b + A x`` for an
affine map (``moves``), in ``x_{l+1} = x_l + s_l φ(x_l; θ)`` (CLAUDE.md §1).  Whatever
else depends on the rule is asked of the atoms too: what the prior gives ``φ`` at a state
(``spread``), and the two places where the sums of the metric (``cascade.dynamics.metric``) differ,
which coordinates an atom has (``gathered``) and what its level does to a move of the state
(``backed``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from cascade.base import jx
from cascade.base.geometry import Frozen
from cascade.base.index import AtomIdx, PerLevel
from cascade.base.jx import Scalar
from cascade.base.riemannian import Derivatives, DiagonalForm

__all__ = [
    "LEAST_LOGIT",
    "AffineMaps",
    "Atoms",
    "Coordinates",
    "Euclidean",
    "Level",
    "Logits",
    "Shifts",
]

LEAST_LOGIT = -80.0
"""No logit is left below this: ``exp(−80) ≈ 2·10⁻³⁵`` is a float32 that is not subnormal, so a
weight is never zero and its logarithm never ``−inf``."""

type Gather = Callable[[Derivatives], DiagonalForm[Array]]
"""From the partials of every path ``(B, S, …)`` in the coordinates ``…`` of the atom the path
takes, the form of those coordinates for every atom of the level, ``(Q, …)``."""


class Euclidean(Frozen):
    """An element of a Euclidean space, in plain coordinates: the arrays the subclass holds.
    The sums and the products by a number are those of the coordinates, one by one.

    The sizes of the space are static fields of the subclass, so they are part of what the
    element is: two elements of spaces of different sizes do not add.

    An element cannot be changed once made: its fields are frozen and its arrays are those of
    JAX, which have no assignment (an array of NumPy given to it is copied into one)."""

    def __add__(self, other: Self) -> Self:
        return jx.tree_add(self, other)

    def __sub__(self, other: Self) -> Self:
        return jx.tree_pair(lambda a, b: a - b, self, other)

    def __rmul__(self, factor: float | Array) -> Self:
        return jx.tree_scale(factor, self)

    def __neg__(self) -> Self:
        return jx.tree_scale(-1.0, self)

    def dot(self, other: Self) -> Scalar:
        """``⟨a, b⟩``: the sum of the products of the coordinates."""
        return jx.tree_vdot(self, other)

    def norm2(self) -> Scalar:
        """``⟨a, a⟩``."""
        return jx.tree_vdot(self, self)

    def zeros(self) -> Self:
        """The origin of the space."""
        return jx.tree_zeros_like(self)

    def normal(self, key: PRNGKeyArray) -> Self:
        """An element of the space of ``self`` with every coordinate a standard normal."""
        flat, shaped = jx.ravel(self)
        return shaped(jx.normal(key, flat.shape, flat.dtype))


class Shifts(Euclidean):
    """``R^{Q×d}``: ``Q`` atoms of the translation rule, ``φ(x; b) = b``."""

    value: Array = eqx.field(converter=jx.asarray)
    """``(Q, d)``: ``b``."""
    count: int = eqx.field(static=True)
    """``Q``."""
    dimension: int = eqx.field(static=True)
    """``d``."""

    def __init__(self, value: Array) -> None:
        if value.ndim != 2:
            raise ValueError(f"shifts have the shape (Q, d), got {value.shape}")
        self.value = value
        self.count, self.dimension = value.shape

    def moves(self, slots: AtomIdx, states: Array) -> Array:
        """``φ`` of the atoms at ``slots`` ``(…,)`` for the input states ``(…, d)``."""
        return slots.take(self.value)

    def fans(self, states: Array) -> Array:
        """``(W, Q, d)``: ``φ`` of every atom for each of the input states ``(W, d)``."""
        return jnp.broadcast_to(self.value[None], (states.shape[0], *self.value.shape))

    def spread(self, states: Array) -> Array:
        """``(…,)``: the variance the prior gives one coordinate of ``φ`` at each of the
        states ``(…, d)``: that of ``b``, ``1/d``."""
        return jx.ones(states.shape[:-1], states.dtype) / self.dimension

    def rows(self) -> Array:
        """``(Q, d, 1)``: for every coordinate ``i`` of ``φ``, the coordinates of the atom that
        make it: ``b_i`` alone."""
        return self.value[..., None]

    @classmethod
    def of_rows(cls, rows: Array) -> Shifts:
        """The shifts whose ``rows`` are these."""
        return cls(rows[..., 0])

    def factors(self, states: Array) -> Array:
        """``(…, 1)``: what the coordinates of a row are multiplied by in ``φ`` at the input
        states ``(…, d)``: ``φ_i = b_i · 1``."""
        return jx.ones((*states.shape[:-1], 1), states.dtype)

    def gathered(self, along: Derivatives, inputs: Array, gather: Gather) -> DiagonalForm[Shifts]:
        """``gather`` of every coordinate of the atoms.  ``along``, ``(B, S, d)``, holds the
        partials of every path in the ``b`` of the atom it takes."""
        form = gather(along)
        return DiagonalForm(Shifts(form.weight), Shifts(form.derivative))

    def backed(
        self, slots: AtomIdx, scale: Array, pulled: Array, carried: Array | None
    ) -> tuple[Array, Array | None]:
        """``Mᵀ(y − e)`` and ``M`` one level back.  A shift does nothing to a move of the
        state: they are as they were."""
        return pulled, carried


class AffineMaps(Euclidean):
    """``R^{Q×d} × R^{Q×d×d}``: ``Q`` atoms of the affine rule, ``φ(x; b, A) = b + A x``."""

    offset: Array = eqx.field(converter=jx.asarray)
    """``(Q, d)``: ``b``."""
    matrix: Array = eqx.field(converter=jx.asarray)
    """``(Q, d, d)``: ``A``."""
    count: int = eqx.field(static=True)
    """``Q``."""
    dimension: int = eqx.field(static=True)
    """``d``."""

    def __init__(self, offset: Array, matrix: Array) -> None:
        if offset.ndim != 2 or matrix.shape != (*offset.shape, offset.shape[1]):
            raise ValueError(
                f"affine maps have the shapes (Q, d) and (Q, d, d), got {offset.shape} and "
                f"{matrix.shape}"
            )
        self.offset, self.matrix = offset, matrix
        self.count, self.dimension = offset.shape

    def moves(self, slots: AtomIdx, states: Array) -> Array:
        """``φ`` of the atoms at ``slots`` ``(…,)`` for the input states ``(…, d)``."""
        return slots.take(self.offset) + (slots.take(self.matrix) @ states[..., None])[..., 0]

    def fans(self, states: Array) -> Array:
        """``(W, Q, d)``: ``φ`` of every atom for each of the input states ``(W, d)``."""
        return self.offset[None] + jx.einsum("qij,wj->wqi", self.matrix, states)

    def spread(self, states: Array) -> Array:
        """``(…,)``: the variance the prior gives one coordinate of ``φ`` at each of the
        states ``x`` ``(…, d)``: that of ``b + A x``, ``(1 + |x|²) / d``."""
        return (1.0 + jnp.sum(states**2, axis=-1)) / self.dimension

    def rows(self) -> Array:
        """``(Q, d, d + 1)``: for every coordinate ``i`` of ``φ``, the coordinates of the atom
        that make it: ``(b_i, A_{i1}, …, A_{id})``."""
        return jnp.concatenate([self.offset[..., None], self.matrix], axis=-1)

    @classmethod
    def of_rows(cls, rows: Array) -> AffineMaps:
        """The affine maps whose ``rows`` are these."""
        return cls(rows[..., 0], rows[..., 1:])

    def factors(self, states: Array) -> Array:
        """``(…, d + 1)``: what the coordinates of a row are multiplied by in ``φ`` at the
        input states ``x`` ``(…, d)``: ``φ_i = b_i · 1 + Σ_j A_{ij} x_j``, so ``(1, x)``."""
        return jnp.concatenate([jx.ones((*states.shape[:-1], 1), states.dtype), states], axis=-1)

    def gathered(
        self, along: Derivatives, inputs: Array, gather: Gather
    ) -> DiagonalForm[AffineMaps]:
        """``gather`` of every coordinate of the atoms.  ``along``, ``(B, S, d)``, holds the
        partials of every path in the ``b`` of the atom it takes; in its ``A_{ij}`` they are
        those times ``x_j`` and ``x_j²``, ``x`` the input state ``inputs`` ``(B, S, d)``."""
        of_offset = gather(along)
        of_matrix = gather(
            Derivatives(
                along.first[..., :, None] * inputs[..., None, :],
                along.second[..., :, None] * inputs[..., None, :] ** 2,
            )
        )
        return DiagonalForm(
            AffineMaps(of_offset.weight, of_matrix.weight),
            AffineMaps(of_offset.derivative, of_matrix.derivative),
        )

    def backed(
        self, slots: AtomIdx, scale: Array, pulled: Array, carried: Array | None
    ) -> tuple[Array, Array | None]:
        """``Mᵀ(y − e)`` ``(…, d)`` and ``M`` ``(…, d, d)`` (none: the identity) one level
        back, through the atoms at ``slots`` ``(…,)``: ``M ← M (I + s A)``."""
        turned = scale * slots.take(self.matrix)
        if carried is None:
            size = self.dimension
            carried = jnp.broadcast_to(jx.eye(size, pulled.dtype), (*slots.shape, size, size))
        return pulled + (pulled[..., None, :] @ turned)[..., 0, :], carried + carried @ turned


class Logits(Euclidean):
    """``R^Q``."""

    value: Array = eqx.field(converter=jx.asarray)
    """``(Q,)``: ``z``."""
    count: int = eqx.field(static=True)
    """``Q``."""

    def __init__(self, value: Array) -> None:
        if value.ndim != 1:
            raise ValueError(f"logits have the shape (Q,), got {value.shape}")
        self.value = value
        self.count = value.shape[0]

    def log_weights(self) -> Array:
        """``(Q,)``: ``log w``, the weights of the logits, ``z − log Σ exp z``."""
        return self.value - jx.logsumexp(self.value)


type Atoms = Shifts | AffineMaps
"""The atoms of one level; which of the two is the rule of the level."""


class Level(Euclidean):
    """The product of the space of the atoms of a level and that of their logits."""

    atoms: Atoms
    logits: Logits

    def __check_init__(self) -> None:
        if self.atoms.count != self.logits.count:
            raise ValueError(f"{self.atoms.count} atoms have {self.logits.count} logits")


def _per_level(levels: Iterable[Level]) -> PerLevel[Level]:
    return PerLevel[Level].of(levels)


class Coordinates(Euclidean):
    """The product over the levels."""

    levels: PerLevel[Level] = eqx.field(converter=_per_level)

    def __check_init__(self) -> None:
        if len(self.levels) == 0:
            raise ValueError("a cascade has a level")
        if len({level.atoms.dimension for level in self.levels}) != 1:
            raise ValueError("the atoms of every level move states of one dimension")

    @classmethod
    def centred(
        cls,
        depth: int,
        atoms: int,
        dimension: int,
        dtype: jx.DTypeLike = None,
        affine: bool = False,
    ) -> Coordinates:
        """Where a walk starts: ``atoms`` atoms on each of ``depth`` levels, every one at 0,
        with equal weights.  ``affine``: affine maps past level 0."""
        shifts = Shifts(jx.zeros((atoms, dimension), dtype))
        maps = AffineMaps(shifts.value, jx.zeros((atoms, dimension, dimension), dtype))
        even = Logits(jx.zeros((atoms,), dtype) - jnp.log(jx.asarray(atoms, dtype)))
        return cls(
            tuple(Level(maps if affine and index > 0 else shifts, even) for index in range(depth))
        )

    @staticmethod
    def form(forms: PerLevel[DiagonalForm[Level]]) -> DiagonalForm[Coordinates]:
        """The form of the coordinates whose part in every level is that of ``forms``."""
        return DiagonalForm(
            Coordinates(forms.map(lambda form: form.weight)),
            Coordinates(forms.map(lambda form: form.derivative)),
        )

    def log_weights(self) -> PerLevel[Array]:
        """``log w`` of every level."""
        return self.levels.map(lambda level: level.logits.log_weights())

    @property
    def depth(self) -> int:
        """``L``."""
        return len(self.levels)

    @property
    def dimension(self) -> int:
        """``d``: the dimension of a state."""
        return self.levels.first.atoms.dimension
