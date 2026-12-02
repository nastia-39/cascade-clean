"""The measure of one level (CLAUDE.md §1): ``μ_l = Σ_k w_{l,k} δ_{θ_{l,k}}``."""

from __future__ import annotations

from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jaxtyping import PRNGKeyArray

from . import jx

__all__ = ["AtomicMeasure"]


class AtomicMeasure[A](eqx.Module):
    """A finite set of weighted atoms, in arrays with room for more atoms than are in use.

    ``A`` is the type of the atoms: a pytree of arrays, every leaf with a leading axis over the
    slots.  A slot outside ``support`` holds no atom: it has no weight and is never drawn."""

    atoms: A
    """Every leaf ``(slots, …)``: the atoms ``θ_{l,k}``."""
    weights: Array
    """``(slots,)``: the weights ``w_{l,k}``."""
    support: Array
    """``(slots,)`` booleans: the slots that hold an atom."""

    def __check_init__(self) -> None:
        if self.weights.ndim != 1:
            raise ValueError(f"weights have shape (slots,), got {self.weights.shape}")
        if self.support.shape != self.weights.shape or self.support.dtype != jnp.bool_:
            raise ValueError(f"the support is {self.weights.shape} booleans")
        if any(leaf.shape[:1] != self.weights.shape for leaf in jx.tree_leaves(self.atoms)):
            raise ValueError(f"every leaf of the atoms has {self.slots} slots on its first axis")

    @classmethod
    def full(cls, atoms: A, weights: Array) -> Self:
        """Every slot holds an atom; the weights are normalized."""
        return cls(atoms, weights / jnp.sum(weights), jx.ones(weights.shape, bool))

    def with_atoms(self, atoms: A) -> Self:
        """The same weights on other atoms."""
        return type(self)(atoms, self.weights, self.support)

    def with_weights(self, weights: Array) -> Self:
        """The same atoms with other weights."""
        return type(self)(self.atoms, weights, self.support)

    @property
    def slots(self) -> int:
        """The room for atoms."""
        return self.weights.shape[0]

    @property
    def size(self) -> Array:
        """``K_l``: the number of atoms."""
        return jnp.sum(self.support)

    @property
    def log_weights(self) -> Array:
        """``(slots,)``: ``log w_{l,k}``, and ``−inf`` where there is no atom or no weight."""
        positive = self.support & (self.weights > 0)
        return jnp.where(positive, jnp.log(jnp.where(positive, self.weights, 1.0)), -jnp.inf)

    def atom(self, slot: int | Array) -> A:
        """``θ_{l,k}``: the atom of one slot."""
        return jx.tree_index(self.atoms, slot)

    def sample(self, key: PRNGKeyArray) -> Array:
        """The slot of one atom drawn from the measure: slot ``k`` with probability
        proportional to ``w_{l,k}``."""
        return jx.categorical_logits(key, self.log_weights)
