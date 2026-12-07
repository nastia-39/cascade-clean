"""Euclidean spaces in plain coordinates, and those of a cascade.

An element of a Euclidean space is an ``Euclidean``: arrays, with the sums and the products by
a number those of the coordinates.  The spaces of a cascade are

    Shifts        Q atoms ``b`` of the translation rule, ``R^{Q×d}``
    AffineMaps    Q atoms ``(b, A)`` of the affine rule, ``R^{Q×d} × R^{Q×d×d}``
    Logits        ``R^Q``

and their products, a ``Level`` (the atoms of a level and their logits) and the ``Coordinates``
(every level, a ``PerLevel`` of ``langevin.index``).  The atoms of a level are read with an
``AtomIdx``.  The sizes of a space are static fields of its elements.

These name spaces, not what a value means at a point: the same coordinates are those of a
point, of a tangent and of a covector, which are told apart by ``clear.geometry``.

The atoms are also the rule: ``φ(x; b) = b`` for a shift and ``φ(x; b, A) = b + A x`` for an
affine map (``moves``), in ``x_{l+1} = x_l + s_l φ(x_l; θ)`` (CLAUDE.md §1).  Whatever
else depends on the rule is asked of the atoms too: what the prior gives ``φ`` at a state
(``spread``), and the two places where the sums of the metric (``langevin.refactor``) differ,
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

from clear import jx
from clear.geometry import Frozen
from clear.jx import Scalar
from langevin.index import AtomIdx, PerLevel

__all__ = ["AffineMaps", "Atoms", "Coordinates", "Euclidean", "Level", "Logits", "Shifts"]

type Gather = Callable[[Array, Array], tuple[Array, Array]]
"""From ``g`` and ``h`` of every path ``(B, S, …)`` for the coordinates ``…`` of the atom the
path takes, a sum over the data and its partial, each ``(Q, …)``."""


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

    def gathered(
        self, first: Array, second: Array, inputs: Array, gather: Gather
    ) -> tuple[Shifts, Shifts]:
        """``gather`` of every coordinate of the atoms.  ``first`` and ``second``,
        ``(B, S, d)``, are ``g`` and ``h`` of every path in the ``b`` of the atom it takes."""
        square, slope = gather(first, second)
        return Shifts(square), Shifts(slope)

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

    def gathered(
        self, first: Array, second: Array, inputs: Array, gather: Gather
    ) -> tuple[AffineMaps, AffineMaps]:
        """``gather`` of every coordinate of the atoms.  ``first`` and ``second``,
        ``(B, S, d)``, are ``g`` and ``h`` of every path in the ``b`` of the atom it takes;
        in its ``A_{ij}`` they are those times ``x_j`` and ``x_j²``, ``x`` the input state
        ``inputs`` ``(B, S, d)``."""
        of_offset = gather(first, second)
        of_matrix = gather(
            first[..., :, None] * inputs[..., None, :],
            second[..., :, None] * inputs[..., None, :] ** 2,
        )
        return AffineMaps(of_offset[0], of_matrix[0]), AffineMaps(of_offset[1], of_matrix[1])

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

    @property
    def translated(self) -> bool:
        """Every level is of shifts: the translation rule."""
        return all(isinstance(level.atoms, Shifts) for level in self.levels)
