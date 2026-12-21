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

import os
from collections.abc import Callable, Sequence
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # before JAX takes the GPU

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.flatten_util
import jax.numpy as jnp
from jax import Array
from jaxtyping import Bool, Float, Int, PRNGKeyArray

__all__ = [
    "eigenvalues",
    "device_name",
    "grad",
    "jacobian_reverse",
    "mapped",
    "ready",
    "DTypeLike",
    "Count",
    "Flag",
    "Scalar",
    "arange",
    "beta_below",
    "binomial",
    "asarray",
    "categorical_logits",
    "cholesky",
    "compiled",
    "diagonal",
    "double_precision",
    "eigh",
    "einsum",
    "epsilon",
    "eye",
    "fold_key",
    "full",
    "gamma",
    "inverse",
    "jacobian",
    "hessian",
    "jvp",
    "key",
    "linspace",
    "log_factorial",
    "log_beta",
    "log_gamma",
    "log_sigmoid",
    "logsumexp",
    "logsumexp_last",
    "normal",
    "ones",
    "poisson",
    "ravel",
    "scan",
    "segment_sum",
    "sigmoid",
    "solve_triangular",
    "split_key",
    "tiny",
    "tree_add",
    "tree_leaves",
    "tree_map",
    "tree_scale",
    "tree_vdot",
    "tree_zeros_like",
    "uniform",
    "value_and_grad",
    "vmap",
    "while_loop",
    "xlog1py",
    "xlogy",
    "zeros",
]

# Numerical only: by default the GPU multiplies float32 matrices with a 10-bit mantissa
# (TensorFloat-32, relative error 2e-4 measured here), coarser than the noise of the data.
# Full float32 everywhere.
jax.config.update("jax_default_matmul_precision", "highest")

type Scalar = Float[Array, ""]
"""A 0-d floating-point array: a log density, a scale, a variance."""
type Count = Int[Array, ""]
"""A 0-d array of a whole number: steps taken, an index."""
type Flag = Bool[Array, ""]
"""A 0-d array of a truth value."""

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


def jvp[P, R](f: Callable[[P], R], x: P, dx: P) -> tuple[R, R]:
    """Forward mode: ``(f(x), df(x)[dx])`` for a velocity ``dx`` shaped like ``x``."""
    return jax.jvp(f, (x,), (dx,))


def grad[**A](f: Callable[A, Scalar]) -> Callable[A, Array]:
    """``jax.grad``: the partials of ``f`` in its first argument, a vector."""
    return jax.grad(f)


def jacobian_reverse[**A](f: Callable[A, Array]) -> Callable[A, Array]:
    """``jax.jacrev``: the partials of every entry of ``f`` in its first argument, a vector,
    along a new last axis; reverse mode, one pass an entry."""
    return jax.jacrev(f)


def mapped(f: Callable[[Array], Array], xs: Array, batch: int) -> Array:
    """``jax.lax.map``: ``f`` of every row of ``xs``, ``batch`` of them at once."""
    return jax.lax.map(f, xs, batch_size=batch)


def ready[T](value: T) -> T:
    """``value`` once it is computed: what a clock is read after."""
    return jax.block_until_ready(value)


def device_name() -> str:
    """The device the arrays are on by default."""
    return str(jax.devices()[0])


def hessian(f: Callable[[Array], Scalar], x: Array) -> Array:
    """``∂²f / ∂x ∂x`` at a vector ``x``, forward mode over reverse: ``(n, n)``."""
    return jax.hessian(f)(x)


def jacobian(f: Callable[[Array], Array], x: Array) -> Array:
    """``∂f / ∂x`` at an array ``x``, forward mode: the shape of ``f(x)`` then that of ``x``."""
    return jax.jacfwd(f)(x)


def while_loop[C](proceed: Callable[[C], Array | bool], step: Callable[[C], C], init: C) -> C:
    """``jax.lax.while_loop``: ``step`` applied to the carry for as long as ``proceed`` holds."""
    return jax.lax.while_loop(proceed, step, init)


def cond[R](flag: Array | bool, yes: Callable[[], R], no: Callable[[], R]) -> R:
    """``jax.lax.cond``: ``yes()`` where ``flag``, else ``no()``; only the one is computed."""
    return jax.lax.cond(flag, yes, no)


def switch[R](index: Array | int, branches: Sequence[Callable[[], R]]) -> R:
    """``jax.lax.switch``: the branch numbered ``index`` called; only the one is computed."""
    return jax.lax.switch(index, branches)


def scan[C, X, Y](f: Callable[[C, X], tuple[C, Y]], init: C, xs: X) -> tuple[C, Y]:
    """``jax.lax.scan``: ``f`` folded over the leading axis of ``xs``, carrying ``C``; the last
    carry and the outputs stacked."""
    return jax.lax.scan(f, init, xs)


# ---------------------------------------------------------------------------- pytrees
def tree_leaves(tree: object) -> list[Array]:
    """The array leaves of a pytree."""
    return jax.tree.leaves(tree)


def tree_map[T](f: Callable[[Array], Array], tree: T) -> T:
    """``f`` applied to every leaf."""
    return jax.tree.map(f, tree)


def tree_pair[T](f: Callable[[Array, Array], Array], a: T, b: T) -> T:
    """``f`` applied to every pair of leaves of two pytrees of one structure."""
    return jax.tree.map(f, a, b)


def tree_where[T](flag: Array, a: T, b: T) -> T:
    """``a`` where ``flag``, else ``b``: two pytrees of one structure, leaf by leaf."""
    return jax.tree.map(lambda this, that: jnp.where(flag, this, that), a, b)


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


def compiled[F: Callable[..., object]](function: F) -> F:
    """``jax.jit``: ``function`` compiled, once for every structure and shape of its
    arguments.  A callable object that holds arrays (a module) is compiled with them as
    constants of the compiled code."""
    held: Any = function
    if isinstance(function, eqx.Module):
        return jax.jit(lambda *given: held(*given))  # pyright: ignore[reportReturnType]
    return jax.jit(held)  # pyright: ignore[reportReturnType]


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


def full(shape: Sequence[int], value: float | Array, dtype: DTypeLike = None) -> Array:
    """``jnp.full``: ``value`` at every place."""
    return jnp.full(tuple(shape), value, dtype=dtype)


def linspace(start: float, stop: float, count: int, dtype: DTypeLike = None) -> Array:
    """``count`` values evenly from ``start`` to ``stop``, both among them."""
    return jnp.linspace(start, stop, count, dtype=dtype)


def double_precision() -> None:
    """float64 from here on, for the checks against automatic differentiation only: the
    package itself is float32."""
    jax.config.update("jax_enable_x64", True)


def doubled(double: bool) -> bool:
    """float64 on or off from here on; whether it was on.  For the tests of a whole fit,
    which is float32, beside those that ask for float64."""
    before = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", double)
    return before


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


def eye(n: int, dtype: DTypeLike = None) -> Array:
    """``jnp.eye``."""
    return jnp.eye(n, dtype=dtype)


def epsilon(dtype: DTypeLike) -> float:
    """The spacing of the floating-point numbers of ``dtype`` at one."""
    return float(jnp.finfo(dtype).eps)


def tiny(dtype: DTypeLike) -> float:
    """The smallest positive normal number of ``dtype``."""
    return float(jnp.finfo(dtype).tiny)


def einsum(subscripts: str, *operands: Array) -> Array:
    """``jnp.einsum`` with its subscripts as a string."""
    return jnp.einsum(subscripts, *operands)


def segment_sum(data: Array, segments: Array, count: int) -> Array:
    """``(count, …)``: the rows of ``data`` summed by their entry of ``segments``."""
    return jax.ops.segment_sum(data, segments, count)


def eigh(a: Array) -> tuple[Array, Array]:
    """``jnp.linalg.eigh``: the eigenvalues, ascending, and the eigenvectors as columns."""
    values, vectors = jnp.linalg.eigh(a)
    return values, vectors


def eigenvalues(a: Array) -> Array:
    """``jnp.linalg.eigvalsh``: the eigenvalues of a symmetric matrix, ascending."""
    return jnp.linalg.eigvalsh(a)


def diagonal(a: Array) -> Array:
    """The diagonal of a matrix."""
    return jnp.diagonal(a)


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
