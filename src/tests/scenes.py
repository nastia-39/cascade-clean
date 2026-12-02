"""Scenes for the tests: the state of the code as it was (``clean``) and the same model as a
``clear.cascade.Cascade``, for both rules, in double precision."""

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from clean import model, shift  # noqa: E402

from clear import jx  # noqa: E402
from clear.cascade import Cascade  # noqa: E402
from clear.measure import AtomicMeasure  # noqa: E402
from clear.observation import Gaussian  # noqa: E402
from clear.rule import Affine, Translation  # noqa: E402

DIMENSION, VARIANCE, SLOTS = 3, 0.05, 4


def drawn(sizes, shape, seed):
    """Atoms with every coordinate ``N(0, 1/d)`` and weights on the simplex, per level."""
    keys = jx.split_key(jx.key(seed), 2 * len(sizes))
    atoms = [
        jx.normal(keys[2 * level], (size, *shape)) / math.sqrt(DIMENSION)
        for level, size in enumerate(sizes)
    ]
    weights = [
        jax.random.dirichlet(keys[2 * level + 1], jnp.ones(size))
        for level, size in enumerate(sizes)
    ]
    return atoms, weights


def scales_of(sizes):
    return jnp.asarray([0.6**level for level in range(len(sizes))])


def affine_pair(sizes, seed=0):
    """The state of the code as it was, with room for more atoms, and the same cascade."""
    atoms, weights = drawn(sizes, (DIMENSION, DIMENSION + 1), seed)
    state = model.from_atoms(atoms, weights, cap=SLOTS)
    levels = tuple(
        AtomicMeasure(theta, weight, support)
        for theta, weight, support in zip(state.theta, state.w, state.on, strict=True)
    )
    cascade = Cascade(levels, Affine(DIMENSION), Gaussian(VARIANCE), scales_of(sizes))
    return state, cascade, model.geometry(state, cascade.scales)


def translation_pair(sizes, seed=0):
    atoms, weights = drawn(sizes, (DIMENSION,), seed)
    state = shift.from_atoms(atoms, weights, cap=SLOTS)
    levels = tuple(
        AtomicMeasure(theta[:, :, 0], weight, support)
        for theta, weight, support in zip(state.theta, state.w, state.on, strict=True)
    )
    cascade = Cascade(levels, Translation(DIMENSION), Gaussian(VARIANCE), scales_of(sizes))
    return state, cascade, shift.geometry(state, cascade.scales)
