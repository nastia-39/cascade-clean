"""Descent at fixed support and temperature: EM on ``F_t`` (ALGORITHM.md §3).

For the affine rule the position update is a least-squares problem per level (§3, last
paragraph): with the responsibilities frozen, levels are updated in turn, each to the exact
minimizer given the others.  Every such update lowers the frozen-responsibility bound, so every
step lowers ``F_t``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .model import Geometry, State, blocks, blocks_after, caps, geometry, path_moments, penalty, responsibilities


class Moments(NamedTuple):
    nll: Array
    """``(N,)``: ``−log p_t(y_n)`` without its constant."""
    n: Array
    """``(P,)``: ``N_κ = Σ_n r_{n,κ}`` (§4.1)."""
    m: Array
    """``(P, d)``: ``Σ_n r_{n,κ} (y_n − e_κ)``."""


def moments(state: State, y: Array, scales: Array, t: Array, geo: Geometry | None = None) -> Moments:
    """§3 step 1.  ``geo``: the geometry of the state, if it is already at hand."""
    geo = geometry(state, scales) if geo is None else geo
    nll, r, res = responsibilities(geo, y, t, state.paths.idx)
    return Moments(nll, *path_moments(r, res, state.paths))


def solve_shifted(g: Array, shift: Array, b: Array, fast: bool = False) -> Array:
    """``(g + shift · I)⁻¹ b`` for symmetric positive semi-definite ``g`` ``(…, n, n)`` and
    ``b`` ``(…, n, k)``.  Exact in exact arithmetic either way; the choice is numerical only.

    ``fast = False``: through the eigen-decomposition of ``g`` with its eigenvalues held at
    zero or above.  An atom seen on few input states has a ``g`` of low rank, and float32 noise
    in its null space can exceed a small ``shift = t d``, so a Cholesky factor of the sum need
    not exist.  ``fast = True``: through that Cholesky factor, many times cheaper; where it does
    not exist the result is not finite, and ``descend`` then takes the step again the other way."""
    g = 0.5 * (g + jnp.swapaxes(g, -1, -2))
    if fast:
        chol = jnp.linalg.cholesky(g + shift * jnp.eye(g.shape[-1], dtype=g.dtype))
        half = jax.lax.linalg.triangular_solve(chol, b, left_side=True, lower=True)
        return jax.lax.linalg.triangular_solve(chol, half, left_side=True, lower=True, transpose_a=True)
    lam, vec = jnp.linalg.eigh(g)
    coef = jnp.swapaxes(vec, -1, -2) @ b
    return vec @ (coef / (jnp.maximum(lam, 0.0) + shift)[..., :, None])


def weights(state: State, mom: Moments) -> State:
    """§3 step 2: ``w_{l,k} ← (1/N) Σ_n ρ_{n,l,k}``."""
    total = jnp.sum(mom.n)
    lab = state.paths.lab
    w = tuple(
        jnp.where(state.on[i], jax.ops.segment_sum(mom.n, lab[:, i], state.w[i].shape[0]) / total, 0.0)
        for i in range(len(state.w))
    )
    return state._replace(w=w)


def positions(
    state: State, mom: Moments, scales: Array, t: Array, fast: bool = False, geo: Geometry | None = None
) -> tuple[State, Geometry]:
    """§3 step 3 for the affine rule.  For the atom ``k`` of level ``l``, in the working
    coordinates of ``model`` and as an increment ``δΦ`` of the atom:

        s² Σ_κ N_κ DᵀD δΦ f fᵀ + t d δΦ = s Σ_κ Dᵀ m_κ fᵀ − t d Φ,     κ ∋ (l, k).

    This is the normal equation of the least-squares problem of §3 with the prior's ``t d``,
    written about the current atom so that it is solved to float32's relative precision.

    Returns the state and its geometry.  ``geo``: the geometry of ``state``, if at hand (its
    weights may be older: they are not read here)."""
    cap = caps(state)
    L = len(cap)
    d = state.theta[0].shape[1]
    n, m = mom.n, mom.m
    geo = geometry(state, scales) if geo is None else geo
    for i in range(L):
        at = state.paths.lab[:, i]
        f, dm, s, q = geo.f[i], geo.D[i], scales[i], geo.Q[i]
        r = f.shape[1]
        phi = state.theta[i] @ q
        c = jnp.einsum("pi,pij->pj", m, dm)
        rhs = s * jax.ops.segment_sum(c[:, :, None] * f[:, None, :], at, cap[i]) - t * d * phi
        if i == L - 1:  # D = I: the same (r × r) system for every row of the atom
            gram = s * s * jax.ops.segment_sum((n[:, None] * f)[:, :, None] * f[:, None, :], at, cap[i])
            delta = jnp.swapaxes(solve_shifted(gram, t * d, jnp.swapaxes(rhs, 1, 2), fast), 1, 2)
        else:
            dd = jnp.einsum("pij,pik->pjk", dm, dm)
            # Σ_κ N_κ DᵀD ⊗ f fᵀ, summed over groups of rows that share a factor (model.shared)
            paths = state.paths
            if paths.side:  # fixed sizes: both groupings have arrays, and which is used is data
                kron = jax.lax.cond(
                    paths.side[i],
                    lambda sf=paths.suf[i], at=at, i=i, f=f, dd=dd: blocks_after(sf, at, cap[i], n, f, dd),
                    lambda pr=paths.pre[i], at=at, i=i, f=f, dd=dd: blocks(pr, at, cap[i], f, n[:, None, None] * dd),
                )
            elif paths.suf[i] is not None:
                kron = blocks_after(paths.suf[i], at, cap[i], n, f, dd)
            else:
                kron = blocks(paths.pre[i], at, cap[i], f, n[:, None, None] * dd)
            kron = s * s * kron.reshape(cap[i], d * r, d * r)
            delta = solve_shifted(kron, t * d, rhs.reshape(cap[i], d * r, 1), fast).reshape(cap[i], d, r)
        new = jnp.where(state.on[i][:, None, None], (phi + delta) @ q.T, 0.0)
        theta = tuple(new if j == i else th for j, th in enumerate(state.theta))
        state = state._replace(theta=theta)
        # the next level's working coordinates are the only ones this update puts out of date
        # and the next to be read
        moved = geometry(state, scales, known=geo, fresh=i + 1)
        m = m - n[:, None] * (moved.e - geo.e)
        geo = moved
    return state, geo


def step(
    state: State, mom: Moments, scales: Array, t: Array, fast: bool = False, geo: Geometry | None = None
) -> tuple[State, Geometry]:
    """One EM step from the moments of ``state``: the new state and its geometry."""
    return positions(weights(state, mom), mom, scales, t, fast, geo)


@jax.jit
def descend(
    state: State, y: Array, scales: Array, t: Array, tol: Array, max_steps: Array
) -> tuple[State, Moments, Array, Array]:
    """§3 step 4: EM until a step lowers ``F_t`` by no more than ``tol`` (a step that fails to
    lower it at all has reached the resolution of float32).  The change of ``F_t`` is summed
    per datum (§2).  Returns the state, its moments, the steps taken and the last decrease.

    Numerical only: a step is first solved by Cholesky factors (``solve_shifted``).  If it does
    not lower ``F_t`` by more than ``tol`` (the factor did not exist, the solve was poor, or the
    descent is at its end), the step is taken again through the eigen-decomposition, as are all
    later steps: the step that ends a descent is always of that kind."""

    def cond(carry):
        _, _, _, drop, it, _ = carry
        return (drop > tol) & (it < max_steps)

    def body(carry):
        st, mom, geo, _, it, fast = carry

        def take(quick: bool):
            new, geo_new = step(st, mom, scales, t, quick, geo)
            mom_new = moments(new, y, scales, t, geo_new)
            return new, mom_new, geo_new, jnp.sum(mom.nll - mom_new.nll) + (penalty(st) - penalty(new))

        out = jax.lax.cond(fast, lambda: take(True), lambda: take(False))
        again = fast & ~(out[3] > tol)  # not finite counts
        out = jax.lax.cond(again, lambda: take(False), lambda: out)
        return *out, it + 1, fast & ~again

    geo = geometry(state, scales)
    mom = moments(state, y, scales, t, geo)
    start = (state, mom, geo, jnp.asarray(jnp.inf, y.dtype), jnp.asarray(0), jnp.asarray(True))
    state, mom, _, drop, it, _ = jax.lax.while_loop(cond, body, start)
    return state, mom, it, drop
