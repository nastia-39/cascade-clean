"""Truths drawn from the prior of CLAUDE.md §1, their samples, and the divergence of a fit
from the truth (ALGORITHM.md §8: held-out likelihood at ``σ²``)."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .model import State


def draw(seed: int, ks: tuple[int, ...], d: int, scales: np.ndarray, sigma: float, n: int, held: int):
    """Atoms with every coordinate ``N(0, 1/d)`` (level 0 by ``b`` alone: its ``A`` is not
    seen), weights uniform on the simplex, and ``n`` data plus ``held`` held-out data."""
    rng = np.random.default_rng(seed)
    thetas = [rng.normal(size=(k, d, d + 1)).astype(np.float32) / np.sqrt(d) for k in ks]
    thetas[0][:, :, 1:] = 0.0
    weights = [rng.dirichlet(np.ones(k)).astype(np.float32) for k in ks]

    def sample(m):
        x = np.zeros((m, d))
        for lv, k in enumerate(ks):
            th = thetas[lv][rng.choice(k, size=m, p=weights[lv] / weights[lv].sum())].astype(np.float64)
            x = x + scales[lv] * (th[:, :, 0] + np.einsum("nij,nj->ni", th[:, :, 1:], x))
        return (x + sigma * rng.normal(size=(m, d))).astype(np.float32)

    return thetas, weights, sample(n), sample(held)


def draw_shift(seed: int, ks: tuple[int, ...], d: int, scales: np.ndarray, sigma: float, n: int, held: int):
    """As ``draw`` for the translation rule (CLAUDE.md §1: ``φ(x; θ) = b``): atoms ``b`` alone,
    ``(K_l, d, 1)``, every coordinate ``N(0, 1/d)``."""
    rng = np.random.default_rng(seed)
    thetas = [rng.normal(size=(k, d, 1)).astype(np.float32) / np.sqrt(d) for k in ks]
    weights = [rng.dirichlet(np.ones(k)).astype(np.float32) for k in ks]

    def sample(m):
        x = np.zeros((m, d))
        for lv, k in enumerate(ks):
            x = x + scales[lv] * thetas[lv][rng.choice(k, size=m, p=weights[lv] / weights[lv].sum())][:, :, 0].astype(np.float64)
        return (x + sigma * rng.normal(size=(m, d))).astype(np.float32)

    return thetas, weights, sample(n), sample(held)


def load_earlier(path: str):
    """A scene file of the earlier project: data, held-out data, scales, and the truth with
    atoms stored as ``(b, vec A)`` row-major."""
    z = np.load(path)
    L = int(z["scales"].shape[0])
    d = int(z["data"].shape[1])
    thetas, weights = [], []
    for lv in range(L):
        a = z[f"atoms_{lv}"]
        th = np.zeros((a.shape[0], d, d + 1), np.float32)
        th[:, :, 0] = a[:, :d]
        if a.shape[1] > d and lv > 0:
            th[:, :, 1:] = a[:, d:].reshape(-1, d, d)
        thetas.append(th)
        weights.append(z[f"weights_{lv}"].astype(np.float32))
    return thetas, weights, z["data"], z["eval_data"], z["scales"].astype(np.float32)


class Model(NamedTuple):
    """Atoms and weights of a law, with no room to spare and no lists: for evaluation."""

    theta: list
    w: list


def _atoms(model) -> tuple[list, list]:
    if isinstance(model, Model):
        return [np.asarray(a) for a in model.theta], [np.asarray(a) for a in model.w]
    keep = [np.asarray(o) for o in model.on]
    return [np.asarray(a)[k] for a, k in zip(model.theta, keep, strict=True)], [np.asarray(a)[k] for a, k in zip(model.w, keep, strict=True)]


@jax.jit
def _block(x, logw, th, lw, s, y, t):
    """``log Σ`` over the paths that extend the given prefixes by the last level."""
    e = x[:, None, :] + s * (th[None, :, :, 0] + jnp.einsum("kij,pj->pki", th[:, :, 1:], x))
    gap = y[:, None, None, :] - e[None]
    logj = (logw[:, None] + lw[None, :])[None] - jnp.sum(gap * gap, axis=-1) / (2.0 * t)
    return jax.nn.logsumexp(logj.reshape(y.shape[0], -1), axis=1)


def nll(model, y: np.ndarray, scales: np.ndarray, t: float, budget: int = 2**28) -> np.ndarray:
    """``−log p_t(y_n)`` per datum, without the constant shared by every fit, by enumerating
    every path of the law in chunks (exact; it does not use a fit's lists of paths)."""
    thetas, weights = _atoms(model)
    y = jnp.asarray(y)
    dtype, d = y.dtype, y.shape[1]
    x, logw = jnp.zeros((1, d), dtype), jnp.zeros((1,), dtype)
    for th, w, s in zip(thetas[:-1], weights[:-1], scales[:-1], strict=True):
        th = jnp.asarray(th, dtype)
        x = (x[:, None, :] + float(s) * (th[None, :, :, 0] + jnp.einsum("kij,pj->pki", th[:, :, 1:], x))).reshape(-1, d)
        logw = (logw[:, None] + jnp.log(jnp.asarray(w, dtype) / np.sum(w))[None, :]).reshape(-1)
    th = jnp.asarray(thetas[-1], dtype)
    lw = jnp.log(jnp.asarray(weights[-1], dtype) / np.sum(weights[-1]))
    step = max(1, budget // (y.shape[0] * th.shape[0] * d))
    step = 1 << (step.bit_length() - 1)  # few distinct shapes
    acc = jnp.full((y.shape[0],), -jnp.inf, dtype)
    s, tt = jnp.asarray(scales[-1], dtype), jnp.asarray(t, dtype)
    for i in range(0, x.shape[0], step):
        xs, ls = x[i : i + step], logw[i : i + step]
        if xs.shape[0] < step and x.shape[0] > step:  # pad the last chunk to the compiled shape
            pad = step - xs.shape[0]
            xs = jnp.concatenate([xs, jnp.zeros((pad, d), dtype)])
            ls = jnp.concatenate([ls, jnp.full((pad,), -jnp.inf, dtype)])
        acc = jnp.logaddexp(acc, _block(xs, ls, th, lw, s, y, tt))
    return -np.asarray(acc, np.float64)


def divergence(truth, fit, held: np.ndarray, scales: np.ndarray, sigma2: float) -> tuple[float, float]:
    """``KL(truth ‖ fit)`` in nats per datum on held-out data, with its standard error."""
    diff = nll(fit, held, scales, sigma2) - nll(truth, held, scales, sigma2)
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(diff.shape[0]))


def truth_state(thetas, weights) -> Model:
    return Model([np.asarray(t) for t in thetas], [np.asarray(w) / np.sum(w) for w in weights])
