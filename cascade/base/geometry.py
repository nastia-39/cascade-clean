"""The three kinds of geometric object, as three types.

A point, a tangent vector and a covector are different objects.  Each is a wrapper around a
bare pytree of arrays: ``Point[P]``, ``Tangent[T]``, ``Cotangent[P]``.  The wrappers are pytrees
with the same leaves and cost nothing under ``jit``/``vmap``/``grad``; they exist so that a
signature says what a function takes and returns, and the type checker refuses a covector
where a tangent is meant.

In this package the states of a cascade are points of ``R^d`` (CLAUDE.md §1: ``x_0`` is the
origin and a state is translated, ``x_l = x_{l−1} + s_l φ``), and what a rule returns is a
tangent there.

Everything here is in plain coordinates (CLAUDE.md §5), so the sums are those of the leaves:
a point and a tangent make a point, tangents make a vector space and so do covectors.  No
other sum is written: two points do not add, nor a tangent and a covector.

None of them can be changed once made (``Frozen``): a sum is a new object.
"""

from __future__ import annotations

import dataclasses
from typing import Self

import equinox as eqx
from jax import Array

from . import jx

__all__ = ["Cotangent", "Frozen", "Point", "Tangent"]


class Frozen(eqx.Module):
    """A module none of whose fields can be set, added or deleted once it is made.  Equinox
    refuses the first two; this refuses the third."""

    def __delattr__(self, name: str) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot delete field {name!r}")


class Point[P](Frozen):
    """A point, in coordinates ``value``."""

    value: P

    def __add__(self, u: Tangent[P]) -> Self:
        """``x + u``: the point moved along a tangent."""
        if not isinstance(u, Tangent):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return type(self)(jx.tree_add(self.value, u.value))


class Tangent[T](Frozen):
    """A tangent vector at a point, in the representation ``value``."""

    value: T

    def __add__(self, other: Self) -> Self:
        if type(other) is not type(self):
            return NotImplemented
        return type(self)(jx.tree_add(self.value, other.value))

    def __sub__(self, other: Self) -> Self:
        if type(other) is not type(self):
            return NotImplemented
        return type(self)(jx.tree_add(self.value, jx.tree_scale(-1.0, other.value)))

    def __rmul__(self, factor: float | Array) -> Self:
        return type(self)(jx.tree_scale(factor, self.value))

    def __neg__(self) -> Self:
        return type(self)(jx.tree_scale(-1.0, self.value))


class Cotangent[P](Frozen):
    """A covector at a point: the partials of a function, in the pytree shape of the point."""

    value: P

    def __add__(self, other: Self) -> Self:
        if type(other) is not type(self):
            return NotImplemented
        return type(self)(jx.tree_add(self.value, other.value))

    def __sub__(self, other: Self) -> Self:
        if type(other) is not type(self):
            return NotImplemented
        return type(self)(jx.tree_add(self.value, jx.tree_scale(-1.0, other.value)))

    def __rmul__(self, factor: float | Array) -> Self:
        return type(self)(jx.tree_scale(factor, self.value))

    def __neg__(self) -> Self:
        return type(self)(jx.tree_scale(-1.0, self.value))
