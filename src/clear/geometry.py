"""The three kinds of geometric object, as three types.

A point, a tangent vector and a covector are different objects.  Each is a wrapper around a
bare pytree of arrays: ``Point[P]``, ``Tangent[T]``, ``Cotangent[P]``.  The wrappers are pytrees
with the same leaves and cost nothing under ``jit``/``vmap``/``grad``; they exist so that a
signature says what a function takes and returns, and the type checker refuses a covector
where a tangent is meant.

In this package the states of a cascade are points of ``R^d`` (CLAUDE.md §1: ``x_0`` is the
origin and a state is translated, ``x_l = x_{l−1} + s_l φ``), and what a rule returns is a
tangent there.
"""

from __future__ import annotations

import equinox as eqx

__all__ = ["Cotangent", "Point", "Tangent"]


class Point[P](eqx.Module):
    """A point, in coordinates ``value``."""

    value: P


class Tangent[T](eqx.Module):
    """A tangent vector at a point, in the representation ``value``."""

    value: T


class Cotangent[P](eqx.Module):
    """A covector at a point: the partials of a function, in the pytree shape of the point."""

    value: P
