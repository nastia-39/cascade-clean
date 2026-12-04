"""Split candidates (ALGORITHM.md §4.1, §4.4), for the affine rule under Gaussian noise on
lists of paths.

The model says the data on a path have variance ``t`` in every direction about its endpoint.
For the atom ``k`` of a level, on changes ``δΘ`` of it,

    𝓜_k = s² Σ_{κ ∋ k} (ũ_κ ũ_κᵀ) ⊗ D_κᵀ (N_κ Σ_κ − t N_κ I) D_κ

weighs the variance observed beyond that.  Over list entries ``N_κ Σ_κ − t N_κ I`` is
``Σ_e r_e (ε_e ε_eᵀ − t I) = −t² Σ_e r_e W_e``, with the ``W`` of ``clear.hessian``; so

    𝓜_k = −t² s² Σ_{g ∋ k} (ũ_g ũ_gᵀ) ⊗ Y_g

over the nodes of the level through the atom: the sums the Hessian is made of
(``hessian.Nodes``).  With ``μ`` its largest eigenvalue and ``V`` the eigenvector, the atom is
a candidate if ``μ > 2 λ t²``, and the proposal is ``Θ ± a V`` with half the weight each.

``𝓜_k`` is formed and diagonalised here, a matrix of the size of one atom's coordinates per
atom.  §4.1 needs only its products; that is for sizes where the matrix is too large.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from . import jx
from .cascade import Cascade
from .hessian import Nodes
from .lists import PathLists, onward_maps
from .observation import Gaussian
from .sweep import PrefixGroups

__all__ = ["Splits", "splits"]


class Splits(eqx.Module):
    """§4.1 for every atom of one level."""

    eigenvalue: Array
    """``(slots,)``: ``μ``, the largest eigenvalue of ``𝓜_k``."""
    direction: Array
    """``(slots, d, d + 1)``: its eigenvector ``V``, ``‖V‖_F = 1``."""
    size: Array
    """``(slots,)``: ``a``, the size of the split: the least-squares match of the second
    moment the pair adds on each path to the excess observed there."""
    excess: Array
    """``(slots,)``: ``μ − 2 λ t²``, less the resolution of ``μ`` in floating point; ``−inf``
    where there is no atom or no datum on it."""
    gain: Array
    """``(slots,)``: ``ΔF_t^split`` of §4.4, the change of ``F_t`` at the proposed split
    before any descent; ``+inf`` where the atom is not a candidate."""

    @property
    def candidate(self) -> Array:
        """``(slots,)`` booleans: ``μ > 2 λ t²`` by more than its resolution."""
        return self.excess > 0

    @property
    def change(self) -> Array:
        """``(slots, d, d + 1)``: ``a V``, the ``δ`` of ``support.split``."""
        return self.size[:, None, None] * self.direction


def log_cosh(x: Array) -> Array:
    """``log cosh x``, without overflow."""
    size = jnp.abs(x)
    return size + jnp.log1p(jnp.exp(-2.0 * size)) - jnp.log(2.0)


def splits(
    cascade: Cascade[Array, Array],
    lists: PathLists,
    groups: PrefixGroups,
    shares: Array,
    data: Array,
) -> tuple[Splits, ...]:
    """§4.1 and the ranking of §4.4 for every level.  ``shares`` ``(N, S)`` are the
    responsibilities of the data ``(N, d)`` for their listed paths and ``groups`` those of
    the lists, within their capacities."""
    observation = cascade.observation
    if not isinstance(observation, Gaussian):
        raise TypeError("the split test is that of Gaussian noise")
    variance, precision = observation.variance, cascade.prior.precision
    dimension = cascade.rule.dimension
    nodes = Nodes.of(cascade, lists, groups, shares, data)
    onward, _ = onward_maps(cascade, lists.slots)
    held = shares.reshape(-1)
    slots = lists.slots.reshape(-1, cascade.depth)
    log_shares = jnp.where(shares > 0, jnp.log(jnp.where(shares > 0, shares, 1.0)), -jnp.inf)

    def of_level(index: int) -> Splits:
        level, scale = cascade.levels[index], cascade.scales[index]
        own, inputs = slots[:, index], nodes.inputs[index]
        width = inputs.shape[1]
        matrices = -(variance**2) * scale**2 * nodes.own_curvature(index, level.slots)
        values, vectors = jx.eigh(0.5 * (matrices + jnp.swapaxes(matrices, 1, 2)))
        top = values[:, -1]
        widest = jnp.maximum(jnp.abs(values[:, 0]), jnp.abs(top))
        resolution = matrices.shape[1] * jx.epsilon(data.dtype) * widest
        seen = vectors[:, :, -1].reshape(level.slots, dimension, width)
        # ζ = D V ũ of every entry, for the V of its atom
        turn = onward[index].reshape(-1, dimension, dimension)
        moved = jx.einsum("ejx,ex->ej", seen[own], inputs)
        reach = jx.einsum("eij,ej->ei", turn, moved)
        lengths = jnp.sum(reach * reach, axis=1)
        fourth = scale**4 * jx.segment_sum(held * lengths**2, own, level.slots)
        size = jnp.sqrt(jnp.maximum(top, 0.0) / jnp.where(fourth > 0, fourth, 1.0))
        mass = jx.segment_sum(held, own, level.slots)
        excess = jnp.where(
            level.support & (mass > 0), top - resolution - 2.0 * precision * variance**2, -jnp.inf
        )
        # §4.4: a path through the atom becomes two of half its weight at e ± η, η = s a ζ:
        # p_new / p = Σ_κ r_κ exp(c_κ), c = −|η|²/2t + log cosh(ε·η/t) through the atom, else 0
        step = (scale * size[own])[:, None] * reach
        along = jnp.sum(nodes.residuals * step, axis=1) / variance
        factor = log_cosh(along) - jnp.sum(step * step, axis=1) / (2.0 * variance)
        through = lists.slots[:, :, index, None] == jx.arange(level.slots)[None, None, :]
        terms = log_shares[:, :, None] + jnp.where(
            through, factor.reshape(shares.shape)[:, :, None], 0.0
        )
        of_data = -jnp.sum(jx.logsumexp_last(jnp.swapaxes(terms, 1, 2)), axis=0)
        squares = jnp.sum(level.atoms * level.atoms, axis=(1, 2))
        of_prior = 0.5 * precision * squares + precision * size**2
        unseen = jx.zeros((level.slots, dimension, dimension + 1 - width), data.dtype)
        direction = jnp.concatenate([seen, unseen], axis=2)
        return Splits(
            top, direction, size, excess, jnp.where(excess > 0, of_data + of_prior, jnp.inf)
        )

    return tuple(of_level(index) for index in range(cascade.depth))
