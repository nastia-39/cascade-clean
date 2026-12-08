"""The typed boundary to JAX.

JAX annotates some of its functions with partially unknown types, which pyright's strict mode
reports at every call.  This file is the one place that calls those functions: the checks for
unknown types are off here only, and every wrapper has a precise signature, so that they stay
on everywhere else.

Only what the package uses is wrapped.  A new JAX call that strict mode refuses is added here,
not silenced where it is used.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownLambdaType=false

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.flatten_util
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float, PRNGKeyArray

__all__ = [
    "DTypeLike",
    "Scalar",
    "arange",
    "beta_below",
    "binomial",
    "asarray",
    "categorical_logits",
    "cholesky",
    "compiled",
    "diagonal",
    "eigh",
    "einsum",
    "epsilon",
    "eye",
    "flatnonzero",
    "fold_key",
    "gamma",
    "grid",
    "inverse",
    "jacobian",
    "hessian",
    "jvp",
    "key",
    "log_factorial",
    "log_beta",
    "log_gamma",
    "log_sigmoid",
    "logsumexp",
    "logsumexp_last",
    "lower_triangle",
    "lstsq",
    "normal",
    "ones",
    "pad_rows",
    "poisson",
    "ravel",
    "scan",
    "segment_sum",
    "sigmoid",
    "singular",
    "solve",
    "solve_triangular",
    "sorted_places",
    "split_key",
    "stop_gradient",
    "top",
    "tiny",
    "tree_add",
    "tree_index",
    "tree_leaves",
    "tree_map",
    "tree_put",
    "tree_scale",
    "tree_vdot",
    "tree_where",
    "tree_zeros_like",
    "uniform",
    "unique_rows",
    "value_and_grad",
    "vjp",
    "vmap",
    "while_loop",
    "xlog1py",
    "xlogy",
    "zeros",
]

type Scalar = Float[Array, ""]
"""A 0-d floating-point array: a log density, a scale, a variance."""

type DTypeLike = Any
"""Anything ``jnp`` accepts as a dtype."""


# ------------------------------------------------------------------------- transforms
def vmap[**A, R](f: Callable[A, R], in_axes: Any = 0, out_axes: Any = 0) -> Callable[A, R]:
    """``jax.vmap``, typed as keeping the signature: the type of a pytree does not change when
    every leaf gains a leading axis."""
    return jax.vmap(f, in_axes=in_axes, out_axes=out_axes)


def value_and_grad[P](f: Callable[[P], Scalar]) -> Callable[[P], tuple[Scalar, P]]:
    """``x ↦ (f(x), df(x))`` in one reverse pass.  The partials have the pytree shape of ``x``:
    they are a covector, not yet a gradient."""
    return jax.value_and_grad(f)


def stop_gradient[P](x: P) -> P:
    """``x`` as a constant: no derivative is taken through it."""
    return jax.lax.stop_gradient(x)


def jvp[P, R](f: Callable[[P], R], x: P, dx: P) -> tuple[R, R]:
    """Forward mode: ``(f(x), df(x)[dx])`` for a velocity ``dx`` shaped like ``x``."""
    return jax.jvp(f, (x,), (dx,))


def jacobian(f: Callable[[Array], Array], x: Array) -> Array:
    """``∂f / ∂x`` at ``x`` for a map between arrays, by forward mode: ``f(x).shape + x.shape``."""
    return jax.jacfwd(f)(x)


def hessian(f: Callable[[Array], Scalar], x: Array) -> Array:
    """``∂²f / ∂x ∂x`` at a vector ``x``, forward mode over reverse: ``(n, n)``."""
    return jax.hessian(f)(x)


def vjp[P, R](f: Callable[[P], R], x: P) -> tuple[R, Callable[[R], P]]:
    """Reverse mode: ``(f(x), ξ ↦ df(x)ᵀ ξ)`` for a covector ``ξ`` shaped like ``f(x)``."""
    value, pullback = jax.vjp(f, x)
    return value, lambda xi: pullback(xi)[0]


def while_loop[C](proceed: Callable[[C], Array | bool], step: Callable[[C], C], init: C) -> C:
    """``jax.lax.while_loop``: ``step`` applied to the carry for as long as ``proceed`` holds."""
    return jax.lax.while_loop(proceed, step, init)


def scan[C, X, Y](f: Callable[[C, X], tuple[C, Y]], init: C, xs: X) -> tuple[C, Y]:
    """``jax.lax.scan``: ``f`` folded over the leading axis of ``xs``, carrying ``C``; the last
    carry and the outputs stacked."""
    return jax.lax.scan(f, init, xs)


# ---------------------------------------------------------------------------- pytrees
def tree_leaves(tree: object) -> list[Array]:
    """The array leaves of a pytree."""
    return jax.tree.leaves(tree)


def tree_index[T](batch: T, index: int | Array) -> T:
    """One element of a batched pytree: ``index`` on the leading axis of every leaf."""
    return jax.tree.map(lambda leaf: leaf[index], batch)


def tree_map[T](f: Callable[[Array], Array], tree: T) -> T:
    """``f`` applied to every leaf."""
    return jax.tree.map(f, tree)


def tree_pair[T](f: Callable[[Array, Array], Array], a: T, b: T) -> T:
    """``f`` applied to every pair of leaves of two pytrees of one structure."""
    return jax.tree.map(f, a, b)


def tree_put[T](batch: T, index: int | Array, element: T) -> T:
    """A batched pytree with one element replaced: ``element`` at ``index`` on the leading
    axis of every leaf."""
    return jax.tree.map(lambda leaf, new: leaf.at[index].set(new), batch, element)


def tree_zeros_like[T](tree: T) -> T:
    """A pytree of zeros with the structure and shapes of ``tree``."""
    return jax.tree.map(jnp.zeros_like, tree)


def tree_add[T](a: T, b: T) -> T:
    """Leaf-wise ``a + b``."""
    return jax.tree.map(jnp.add, a, b)


def tree_scale[T](c: float | Array, tree: T) -> T:
    """Leaf-wise ``c · tree``."""
    return jax.tree.map(lambda leaf: c * leaf, tree)


def tree_vdot(a: object, b: object) -> Scalar:
    """The sum of the leaf-wise inner products of two pytrees of the same structure."""
    return sum(tree_leaves(jax.tree.map(jnp.vdot, a, b)), start=jnp.zeros(()))


def tree_where[T](flag: Array | bool, a: T, b: T) -> T:
    """Leaf-wise: ``a`` where ``flag`` holds (one boolean), else ``b``."""
    return jax.tree.map(lambda x, y: jnp.where(flag, x, y), a, b)


def compiled[F: Callable[..., object]](function: F) -> F:
    """``jax.jit``: ``function`` compiled, once for every structure and shape of its
    arguments."""
    return jax.jit(function)  # pyright: ignore[reportReturnType]


def ravel[P](tree: P) -> tuple[Array, Callable[[Array], P]]:
    """A pytree of arrays as one vector, with the inverse map."""
    flat, unravel = jax.flatten_util.ravel_pytree(tree)
    return flat, unravel


# ----------------------------------------------------------------------------- arrays
def zeros(shape: Sequence[int], dtype: DTypeLike = None) -> Array:
    """``jnp.zeros``."""
    return jnp.zeros(tuple(shape), dtype=dtype)


def ones(shape: Sequence[int], dtype: DTypeLike = None) -> Array:
    """``jnp.ones``."""
    return jnp.ones(tuple(shape), dtype=dtype)


def asarray(values: object, dtype: DTypeLike = None) -> Array:
    """``jnp.asarray``."""
    return jnp.asarray(values, dtype=dtype)


def arange(n: int) -> Array:
    """``0, …, n − 1`` as integers."""
    return jnp.arange(n)


def top_k(a: Array, k: int) -> tuple[Array, Array]:
    """The ``k`` largest entries along the last axis, largest first, and where they are."""
    values, places = jax.lax.top_k(a, k)
    return values, places


def pad_rows(a: Array, rows: int) -> Array:
    """``a`` ``(m, n)`` with ``rows`` rows of zeros after its own."""
    return jnp.pad(a, ((0, rows), (0, 0)))


def eye(n: int, dtype: DTypeLike = None) -> Array:
    """``jnp.eye``."""
    return jnp.eye(n, dtype=dtype)


def lstsq(a: Array, b: Array) -> Array:
    """The least-squares solution of ``a x = b`` of smallest norm."""
    return jnp.linalg.lstsq(a, b)[0]


def singular(a: Array) -> tuple[Array, Array]:
    """The singular values (descending) and the right singular vectors (as rows) of ``a``
    ``(m, n)`` with ``m ≥ n``, by way of its triangular factor."""
    _, values, vectors = jnp.linalg.svd(jnp.linalg.qr(a, mode="r"), full_matrices=False)
    return values, vectors


def epsilon(dtype: DTypeLike) -> float:
    """The spacing of the floating-point numbers of ``dtype`` at one."""
    return float(jnp.finfo(dtype).eps)


def tiny(dtype: DTypeLike) -> float:
    """The smallest positive normal number of ``dtype``."""
    return float(jnp.finfo(dtype).tiny)


def sorted_places(keys: Array) -> Array:
    """The places of the entries of ``keys`` ``(n,)`` in rising order."""
    return jnp.argsort(keys)


def einsum(subscripts: str, *operands: Array) -> Array:
    """``jnp.einsum`` with its subscripts as a string."""
    return jnp.einsum(subscripts, *operands)


def segment_sum(data: Array, segments: Array, count: int) -> Array:
    """``(count, …)``: the rows of ``data`` summed by their entry of ``segments``."""
    return jax.ops.segment_sum(data, segments, count)


def grid(sizes: Sequence[int]) -> Array:
    """``(Π sizes, len(sizes))`` integers: every tuple ``(k_1, …, k_L)`` with ``k_l < sizes_l``,
    the last entry changing fastest."""
    return jnp.stack(jnp.meshgrid(*[jnp.arange(n) for n in sizes], indexing="ij"), -1).reshape(
        -1, len(sizes)
    )


def top(values: Array, count: int) -> tuple[Array, Array]:
    """Along the last axis: the ``count`` largest values, in falling order, and their places.
    Of equal values the one that comes first is taken first."""
    best, places = jax.lax.top_k(values, count)
    return best, places


def lower_triangle(n: int) -> Array:
    """``(n, n)`` booleans: entry ``(i, j)`` holds where ``j < i``."""
    return jnp.tril(jnp.ones((n, n), dtype=bool), k=-1)


def flatnonzero(flags: Array) -> Array:
    """The places where ``flags`` ``(n,)`` holds.  Their number is read from the values, so
    this is not for compiled code."""
    return jnp.flatnonzero(flags)


def unique_rows(rows: Array) -> tuple[Array, Array]:
    """For integers ``(n, k)``: the place of the first row of each kind ``(kinds,)``, and the
    kind of every row ``(n,)``.  The number of kinds is read from the values, so this is not
    for compiled code."""
    _, first, kind = jnp.unique(rows, axis=0, return_index=True, return_inverse=True)
    return first, kind.reshape(-1)


def eigh(a: Array) -> tuple[Array, Array]:
    """``jnp.linalg.eigh``: the eigenvalues, ascending, and the eigenvectors as columns."""
    values, vectors = jnp.linalg.eigh(a)
    return values, vectors


def diagonal(a: Array) -> Array:
    """The diagonal of a matrix."""
    return jnp.diagonal(a)


def solve(a: Array, b: Array) -> Array:
    """``a⁻¹ b`` for a square matrix ``a`` ``(n, n)`` and a vector ``b`` ``(n,)``."""
    return jnp.linalg.solve(a, b)


def inverse(a: Array) -> Array:
    """``jnp.linalg.inv``: the inverse of every square matrix ``(…, n, n)``."""
    return jnp.linalg.inv(a)


def cholesky(a: Array) -> Array:
    """``jnp.linalg.cholesky``: the lower-triangular factor."""
    return jnp.linalg.cholesky(a)


def solve_triangular(lower: Array, b: Array, transposed: bool = False) -> Array:
    """``lower⁻¹ b``, or ``lower⁻ᵀ b`` if ``transposed``, for a lower-triangular factor."""
    return jax.lax.linalg.triangular_solve(
        lower, b, left_side=True, lower=True, transpose_a=transposed
    )


def log_factorial(n: Array) -> Array:
    """``log n!`` for ``n ≥ 0``, given as floating-point numbers."""
    return jax.scipy.special.gammaln(n + 1.0)


def log_gamma(a: Array) -> Array:
    """``log Γ(a)`` for ``a > 0``."""
    return jax.scipy.special.gammaln(a)


def log_beta(a: Array, b: Array) -> Array:
    """``log B(a, b) = log Γ(a) + log Γ(b) − log Γ(a + b)`` for ``a, b > 0``."""
    return jax.scipy.special.betaln(a, b)


def beta_below(a: Array, b: Array, x: Array) -> Array:
    """``jax.scipy.special.betainc``: the chance that a Beta of the shapes ``a``, ``b`` is
    below ``x``."""
    return jax.scipy.special.betainc(a, b, x)


def xlogy(x: Array, y: Array | float) -> Array:
    """``x log y``, 0 where ``x`` is 0."""
    return jax.scipy.special.xlogy(x, y)


def xlog1py(x: Array, y: Array | float) -> Array:
    """``x log(1 + y)``, 0 where ``x`` is 0."""
    return jax.scipy.special.xlog1py(x, y)


def sigmoid(x: Array) -> Array:
    """``1 / (1 + e^{−x})``."""
    return jax.nn.sigmoid(x)


def log_sigmoid(x: Array) -> Array:
    """``−log(1 + e^{−x})``, computed stably."""
    return jax.nn.log_sigmoid(x)


def logsumexp(a: Array) -> Scalar:
    """``log Σ exp(a)`` over all entries, computed stably."""
    return jax.nn.logsumexp(a)


def logsumexp_last(a: Array) -> Array:
    """``log Σ exp(a)`` along the last axis, computed stably."""
    return jax.nn.logsumexp(a, axis=-1)


# ----------------------------------------------------------------------------- random
def key(seed: int) -> PRNGKeyArray:
    """``jax.random.key``: a PRNG key from an integer seed."""
    return jax.random.key(seed)


def split_key(key: PRNGKeyArray, n: int) -> PRNGKeyArray:
    """``jax.random.split``: ``n`` keys with a leading axis."""
    return jax.random.split(key, n)


def fold_key(key: PRNGKeyArray, number: int | Array) -> PRNGKeyArray:
    """``jax.random.fold_in``: the key of ``number`` among those of ``key``."""
    return jax.random.fold_in(key, number)


def normal(key: PRNGKeyArray, shape: Sequence[int], dtype: DTypeLike = None) -> Array:
    """``jax.random.normal``: standard normal samples of the given shape."""
    return jax.random.normal(key, tuple(shape), dtype=dtype or float)


def uniform(key: PRNGKeyArray, shape: Sequence[int], dtype: DTypeLike = None) -> Array:
    """``jax.random.uniform``: samples uniform on ``[0, 1)`` of the given shape."""
    return jax.random.uniform(key, tuple(shape), dtype=dtype or float)


def poisson(key: PRNGKeyArray, rate: Array) -> Array:
    """``jax.random.poisson``: a Poisson count for every rate of ``rate``, as numbers of its
    type."""
    return jax.random.poisson(key, rate).astype(rate.dtype)


def gamma(key: PRNGKeyArray, shape: Array) -> Array:
    """``jax.random.gamma``: a Gamma draw of the scale 1 for every shape of ``shape``."""
    return jax.random.gamma(key, shape, dtype=shape.dtype)


def binomial(key: PRNGKeyArray, trials: Array, chance: Array) -> Array:
    """``jax.random.binomial``: the successes of ``trials`` trials of the chance ``chance``,
    as numbers of the type of ``chance``."""
    return jax.random.binomial(key, trials, chance).astype(chance.dtype)


def categorical_logits(key: PRNGKeyArray, logits: Array) -> Array:
    """``jax.random.categorical``: one draw of ``k`` with probability ``softmax(logits)_k``.
    An entry of ``−inf`` is never drawn."""
    return jax.random.categorical(key, logits)
