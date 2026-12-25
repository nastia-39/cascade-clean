"""The E-step of a cascade of several levels (``dyadic.model.cascade``), through a few
prefixes for every datum.

A path takes one atom of every level.  Its prefix is its atoms of the levels before the last;
the state the prefix ends at is the input state of the last level.  The share of the path
``π`` in the datum ``n`` is ``r_nπ = w_π k_t(y_n − e_π) / q(y_n)``.

**Not every path.**  All the paths of a datum are the product of the atoms of the levels.
For a datum only ``P`` prefixes are taken (``Chosen.prefixes``), with every atom of the last
level after each: ``P R`` paths.  The prefixes are found a level at a time (``reach``):

    level 0        the ``P`` atoms with the largest ``w_j k_0(y_n − x_j)``
    level l        of the ``P`` kept, each followed by every atom of the level ``l``, the ``P``
                   with the largest ``w k_l(y_n − x)``, ``x`` the state reached

each level under the kernel ``k_l`` it was fitted under when it was the last (``Chosen.kernels``):
the shares that fit had.  They are chosen anew at every step.  The other paths of the datum
are counted as holding nothing of it, so what is summed is

    q̃(y_n) = Σ_{π taken for n} w_π k_t(y_n − e_π)  ≤  q(y_n),

and the log-likelihood told is that of ``q̃``: no more than the cascade's own.  Which prefixes
are taken is a rule of this file, not a consequence of the model; with ``P`` no fewer than
the prefixes there are, nothing is left out.

**What is summed** (``PathMoments``) is what the M-step from the same point needs
(``dyadic.em.blocks``), for every atom the second differential and the slope of the function
of the complete data in it.  With ``M_k = I + s A_k`` for the maps of the last level, a
prefix ``p`` of the datum ``n`` leaves

    S_np = Σ_k r_npk M_kᵀ M_k        v_np = Σ_k r_npk M_kᵀ y_n        r_np = Σ_k r_npk

and an atom before the last level meets the endpoint through ``Q``, the product of the maps of
the prefix between it and the last level:

    the shift x_j              Σ Qᵀ S Q   (D × D)            and   Σ Qᵀ v
    a map before the last      Σ (Qᵀ S Q) ⊗ (x xᵀ)   (D² × D²)   and   Σ (Qᵀ v − Qᵀ S Q x) xᵀ
    a map of the last level    Σ r x xᵀ   (D × D)            and   Σ r (y − x) xᵀ

``x`` the input state of the map's level on the prefix.  These sums are of the data and of
the point they are made at: they are for the M-step from that point and no other.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from dyadic.data import Batches
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian
from dyadic.numbers import identity, largest, product, whole, zeros

__all__ = ["Beam", "Chosen", "LevelMoments", "PathMoments", "apart", "reach"]


class LevelMoments(eqx.Module):
    """The sums of the maps of one level (the top of this file)."""

    held: Float[Array, " R"]
    """The data every map holds."""
    block: Float[Array, "R E E"]
    """``E = D`` for the last level, ``D²`` for a level before it."""
    drawn: Float[Array, "R D D"]

    def __add__(self, other: LevelMoments) -> LevelMoments:
        """Of the data of both."""
        return LevelMoments(
            self.held + other.held, self.block + other.block, self.drawn + other.drawn
        )


class PathMoments(eqx.Module):
    """The sums of the top of this file, over some of the data."""

    held: Float[Array, " Q"]
    """The data every shift holds."""
    block: Float[Array, "Q D D"]
    drawn: Float[Array, "Q D"]
    maps: tuple[LevelMoments, ...]
    """Of every level of maps, the level ``l`` at the place ``l − 1``."""
    excess: Float[Array, ""]
    """``Σ_n (log q̃(y_n) + H)``: the log-likelihood in excess of the entropy of the kernel
    (``dyadic.model.kernel``)."""
    count: Int[Array, ""]
    """The data summed over."""

    @classmethod
    def none(cls, at: Cascade) -> PathMoments:
        """Of no datum, for the cascade ``at``."""
        size, wide = at.shifts.count, at.shifts.dimension
        maps = tuple(
            LevelMoments(
                zeros(one.count),
                zeros(one.count, *((wide, wide) if level == at.depth else (wide**2, wide**2))),
                zeros(one.count, wide, wide),
            )
            for level, one in enumerate(at.maps, start=1)
        )
        return cls(zeros(size), zeros(size, wide, wide), zeros(size, wide), maps, zeros(), whole(0))

    def __add__(self, other: PathMoments) -> PathMoments:
        """Of the data of both."""
        maps = tuple(here + there for here, there in zip(self.maps, other.maps, strict=True))
        return PathMoments(
            self.held + other.held,
            self.block + other.block,
            self.drawn + other.drawn,
            maps,
            self.excess + other.excess,
            self.count + other.count,
        )


class Beam(eqx.Module):
    """The prefixes taken for some data: ``P`` for every datum."""

    atoms: tuple[Int[Array, "B P"], ...]
    """The atom of the prefix at every level before the last, the level 0 first."""
    states: tuple[Float[Array, "B P D"], ...]
    """The input state of every level after the level 0, the level 1 first: the last is
    what the last level reads."""
    logs: Float[Array, "B P"]
    """``log w`` of the prefix."""


def apart(
    batch: Float[Array, "B D"],
    states: Float[Array, "B P D"],
    matrices: Float[Array, "R D D"],
    step: float,
) -> Float[Array, "B P R"]:
    """``|y_n − x − s A_k x|²`` for every datum of ``batch``, every one of its ``states``
    and every map of ``matrices``, ``s = step``: by two products of matrices,
    ``|y − x|² − 2 s (y − x)ᵀ A_k x + s² xᵀ A_kᵀ A_k x``."""
    (count, prefixes, wide), maps = states.shape, matrices.shape[0]
    left = batch[:, None, :] - states
    pairs = product("npa,npb->npab", left, states).reshape(count * prefixes, wide * wide)
    squares = product("npa,npb->npab", states, states).reshape(count * prefixes, wide * wide)
    gram = product("kca,kcb->kab", matrices, matrices).reshape(maps, wide * wide)
    across = pairs @ matrices.reshape(maps, wide * wide).T
    sizes = squares @ gram.T
    away = jnp.sum(left**2, axis=2).reshape(-1, 1) - 2.0 * step * across + step**2 * sizes
    return jnp.maximum(away, 0.0).reshape(count, prefixes, maps)


def picked[T: Array](values: T, places: Int[Array, "B P"]) -> T:
    """``values`` of every datum at the prefixes ``places`` of it."""
    index = places.reshape(*places.shape, *([1] * (values.ndim - 2)))
    return jnp.take_along_axis(values, index, axis=1)  # pyright: ignore[reportReturnType]


def reach(
    at: Cascade, kernels: tuple[Gaussian, ...], prefixes: int, batch: Float[Array, "B D"]
) -> Beam:
    """The prefixes of the data ``batch`` in the cascade ``at``: ``prefixes`` for a datum,
    or all there are where they are fewer (the top of this file)."""
    shifts, half = at.shifts, 0.5 * batch.shape[1]
    near = shifts.log_weights + kernels[0].excess(batch, shifts.positions)
    first = largest(near, min(prefixes, shifts.count))
    atoms: tuple[Int[Array, "B P"], ...] = (first,)
    states: tuple[Float[Array, "B P D"], ...] = (shifts.positions[first],)
    logs = shifts.log_weights[first]
    for level in range(1, at.depth):
        maps, read = at.maps[level - 1], states[-1]
        away = apart(batch, read, maps.matrices, scale(level))
        scores = logs[:, :, None] + maps.log_weights + half - away / (2.0 * kernels[level].variance)
        best = largest(
            scores.reshape(scores.shape[0], -1), min(prefixes, read.shape[1] * maps.count)
        )
        prefix, atom = best // maps.count, best % maps.count
        before = picked(read, prefix)
        moved = before + scale(level) * product("npab,npb->npa", maps.matrices[atom], before)
        atoms = (*(picked(one, prefix) for one in atoms), atom)
        states = (*(picked(one, prefix) for one in states), moved)
        logs = picked(logs, prefix) + maps.log_weights[atom]
    return Beam(atoms, states, logs)


class Chosen(eqx.Module):
    """The E-step of the top of this file on data."""

    data: Batches
    kernels: tuple[Gaussian, ...]
    """Of every level, the level 0 first: the last is the kernel of the fit, the others
    are those the prefixes are found under."""
    prefixes: int
    """``P``: the prefixes of a datum."""

    @classmethod
    def within(
        cls,
        values: Float[Array, "N D"],
        kernels: tuple[Gaussian, ...],
        prefixes: int,
        maps: int,
        budget: float,
    ) -> Chosen:
        """On ``values``, for cascades of ``maps`` maps a level, in batches whose tables
        stay within ``budget`` bytes: a prefix of a datum has a number for every map, a few
        matrices of ``D²``, and with more than two levels a block of ``D⁴``."""
        wide = values.shape[1]
        columns = prefixes * (maps + 8 * wide**2 + (wide**4 if len(kernels) > 2 else 0))
        return cls(Batches.within(values, columns, budget), kernels, prefixes)

    @eqx.filter_jit
    def __call__(self, at: Cascade) -> PathMoments:
        """The moments at ``at``, a cascade of as many levels as there are kernels."""
        shifts, last, depth = at.shifts, at.maps[-1], at.depth
        wide, step, variance = shifts.dimension, scale(depth), self.kernels[-1].variance
        through = identity(wide) + step * last.matrices
        squared = product("kca,kcb->kab", through, through)
        half = 0.5 * wide

        def of(batch: Float[Array, "B D"]) -> PathMoments:
            beam = reach(at, self.kernels, self.prefixes, batch)
            read = beam.states[-1]
            count, prefixes = read.shape[0], read.shape[1]
            left = batch[:, None, :] - read
            away = apart(batch, read, last.matrices, step)
            scores = beam.logs[:, :, None] + last.log_weights + half - away / (2.0 * variance)
            total = jax.nn.logsumexp(scores, axis=(1, 2))
            shares = jnp.exp(scores - total[:, None, None])
            flat = shares.reshape(count * prefixes, last.count)

            def about(first: Float[Array, "B P D"]) -> Float[Array, "R D D"]:
                pairs = product("npa,npb->npab", first, read).reshape(-1, wide * wide)
                return (flat.T @ pairs).reshape(last.count, wide, wide)

            of_last = LevelMoments(jnp.sum(flat, axis=0), about(read), about(left))

            own = jnp.sum(shares, axis=2)
            seen = (flat @ squared.reshape(last.count, -1)).reshape(count, prefixes, wide, wide)
            back = (flat @ through.reshape(last.count, -1)).reshape(count, prefixes, wide, wide)
            aimed = product("npba,nb->npa", back, batch)
            after = jnp.broadcast_to(identity(wide), (count, prefixes, wide, wide))
            before: list[LevelMoments] = []
            for level in range(depth - 1, 0, -1):
                maps, atom, state = at.maps[level - 1], beam.atoms[level], beam.states[level - 1]
                curve = product("npca,npcd,npdb->npab", after, seen, after)
                slope = product("npba,npb->npa", after, aimed) - product(
                    "npab,npb->npa", curve, state
                )
                block = product("npab,npc,npd->npacbd", curve, state, state)
                before.append(
                    LevelMoments(
                        zeros(maps.count).at[atom].add(own),
                        zeros(maps.count, wide**2, wide**2)
                        .at[atom.reshape(-1)]
                        .add(block.reshape(-1, wide**2, wide**2)),
                        zeros(maps.count, wide, wide)
                        .at[atom]
                        .add(product("npa,npb->npab", slope, state)),
                    )
                )
                along = identity(wide) + scale(level) * maps.matrices[atom]
                after = product("npab,npbc->npac", after, along)
            first = beam.atoms[0]
            return PathMoments(
                zeros(shifts.count).at[first].add(own),
                zeros(shifts.count, wide, wide)
                .at[first]
                .add(product("npca,npcd,npdb->npab", after, seen, after)),
                zeros(shifts.count, wide).at[first].add(product("npba,npb->npa", after, aimed)),
                (*reversed(before), of_last),
                jnp.sum(total),
                whole(count),
            )

        return self.data.summed(of, PathMoments.none(at))
