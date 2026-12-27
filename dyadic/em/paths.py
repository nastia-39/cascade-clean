"""The E-step of a cascade (``dyadic.model.cascade``), through a few prefixes for every
datum.

A path ``π`` takes one atom of every level.  Its prefix is its atoms of the levels before the
last; the state the prefix ends at is the input state of the last level.  The share of the
path in the datum ``n`` is ``r_nπ = w_π k_t(y_n − e_π) / q(y_n)``.

**Not every path.**  All the paths of a datum are the product of the atoms of the levels.
For a datum only ``P`` prefixes are taken (``Chosen.prefixes``), with every atom of the last
level after each: ``P R`` paths.  The prefixes are found a level at a time (``reach``): of
those kept, each followed by every atom of the level ``i``, the ``P`` with the largest

    w k_i(y_n − x),        ``w`` the weight of the prefix so far and ``x`` the state reached,

each level under the kernel ``k_i`` it was fitted under when it was the last
(``Chosen.kernels``).  They are chosen anew at every step.  The other paths of the datum are
counted as holding nothing of it, so what is summed is

    q̃(y_n) = Σ_{π taken for n} w_π k_t(y_n − e_π)  ≤  q(y_n),

and the log-likelihood told is that of ``q̃``: no more than the cascade's own.  Which prefixes
are taken is a rule of this file, not a consequence of the model; with ``P`` no fewer than the
prefixes there are, nothing is left out.

**What is summed** (``PathMoments``) is what a step from the same point needs
(``dyadic.em.blocks``): for every atom the slope of ``Λ = Σ_n log q̃(y_n)`` in its
coefficients, and its block.  At the level ``i`` a path reads its input state ``x``, where the
features of the logits are ``φ(x)`` and those of the moves ``ψ(x)``, takes an atom, and goes on
to ``x⁺ = x + s v(x)``, ``s = 2⁻ⁱ``.  With ``p = log (w_π k_t(y_n − e_π))`` of the path,

    g⁺ = ∂p/∂x⁺        (y_n − e_π) / t after the last level, and before it
    g  = (I + s ∂v/∂x)ᵀ g⁺ + ∂ log w(x)/∂x        through the atom taken at ``x``,

and with ``Q = ∂e_π/∂x⁺``, the product of ``I + s ∂v/∂x`` of the levels after, the sums are

    the logit of the atom j     slope   Σ r (1[j is taken] − w_j(x)) φ(x)
                                block   Σ r w_j(x) φ(x) φ(x)ᵀ                       G × G
    its move, the last level    slope   (s/t) Σ r ψ(x) (y − e)ᵀ
                                block   (s²/t) Σ r ψ(x) ψ(x)ᵀ                       F × F
    its move, a level before    slope   s Σ r ψ(x) g⁺ᵀ
                                block   (s²/t) Σ r (ψ(x) ψ(x)ᵀ) ⊗ (Qᵀ Q)             F D × F D

the sums of a logit over every path taken for every datum, those of a move over the paths that
take the atom.  The logit here is the field ``g_j`` of the atom (``dyadic.model.level``); of
its mass the E-step sums what it holds, ``N_j = Σ r 1[j is taken]``, and what it is due by
its weights as they are, ``Ñ_j = Σ r w_j(x)``, both over every path taken.

The slopes are those of ``Λ``, whole.  The block of a move is the second
differential, in the move, of ``(1/2t) Σ r |y − e|²`` with the shares held and the endpoint
taken as linear in the move: for the last level it is, and the block is one ``F × F`` matrix
for every coordinate of the move.  The block of a logit is no less than the second
differential of ``−Σ r log w`` in it, ``diag(w) − w wᵀ ⪯ diag(w)``.  The blocks leave out how
a move changes the weights of the levels after it; the slopes do not.

These sums are of the data and of the point they are made at.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from dyadic.data import Batches
from dyadic.model.basis import Basis
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian
from dyadic.numbers import identity, largest, product, whole, zeros

__all__ = [
    "Beam",
    "Chosen",
    "LevelMoments",
    "PathMoments",
    "Read",
    "apart",
    "followed",
    "reach",
    "read",
]


class LevelMoments(eqx.Module):
    """The sums of the atoms of one level (the top of this file)."""

    held: Float[Array, " R"]
    """``N_j``: the data every atom holds."""
    due: Float[Array, " R"]
    """``Ñ_j = Σ r w_j(x)``: the data every atom would hold by its weights at the states
    read, the shares of the prefixes as they are."""
    logit_slope: Float[Array, "R G"]
    """The slope of ``Λ`` in the coefficients of the logit of every atom."""
    logit_block: Float[Array, "R G G"]
    move_slope: Float[Array, "R F D"]
    """The slope of ``Λ`` in the coefficients of the move of every atom."""
    move_block: Float[Array, "R E E"]
    """``E = F`` for the last level, ``F D`` for a level before it, a coefficient
    ``(f, d)`` at the place ``f D + d``."""

    def __add__(self, other: LevelMoments) -> LevelMoments:
        """Of the data of both."""
        return LevelMoments(
            self.held + other.held,
            self.due + other.due,
            self.logit_slope + other.logit_slope,
            self.logit_block + other.logit_block,
            self.move_slope + other.move_slope,
            self.move_block + other.move_block,
        )


class PathMoments(eqx.Module):
    """The sums of the top of this file, over some of the data."""

    levels: tuple[LevelMoments, ...]
    """Of every level, the level 0 first."""
    excess: Float[Array, ""]
    """``Σ_n (log q̃(y_n) + H)``: the log-likelihood in excess of the entropy of the kernel
    (``dyadic.model.kernel``)."""
    count: Int[Array, ""]
    """The data summed over."""

    @classmethod
    def none(cls, at: Cascade) -> PathMoments:
        """Of no datum, for the cascade ``at``."""
        wide, signs, marks = at.dimension, at.of_logits.count, at.of_moves.count
        levels = tuple(
            LevelMoments(
                zeros(one.count),
                zeros(one.count),
                zeros(one.count, signs),
                zeros(one.count, signs, signs),
                zeros(one.count, marks, wide),
                zeros(one.count, *((marks,) * 2 if level == at.depth - 1 else (marks * wide,) * 2)),
            )
            for level, one in enumerate(at.levels)
        )
        return cls(levels, zeros(), whole(0))

    def __add__(self, other: PathMoments) -> PathMoments:
        """Of the data of both."""
        levels = tuple(here + there for here, there in zip(self.levels, other.levels, strict=True))
        return PathMoments(levels, self.excess + other.excess, self.count + other.count)


class Beam(eqx.Module):
    """The prefixes taken for some data, ``P`` for every datum: which atoms, and no more.
    What a prefix reads and weighs is of the cascade it is followed in (``followed``)."""

    atoms: tuple[Int[Array, "B P"], ...]
    """The atom of the prefix at every level before the last, the level 0 first."""


class Read(eqx.Module):
    """What a level reads along the prefixes of some data."""

    states: Float[Array, "B P D"]
    """Its input states."""
    weighing: Float[Array, "B P G"]
    """``φ``: the features of the logits there."""
    moving: Float[Array, "B P F"]
    """``ψ``: the features of the moves there."""
    logs: Float[Array, "B P R"]
    """``log w_j`` of every atom of the level there."""


def pairs(first: Float[Array, "B P A"], second: Float[Array, "B P C"]) -> Float[Array, "BP AC"]:
    """``first ⊗ second`` of every prefix of every datum, a row each: the pair ``(a, c)`` at
    the place ``a C + c``."""
    rows = first.shape[0] * first.shape[1]
    return product("npa,npc->npac", first, second).reshape(rows, -1)


def over(shares: Float[Array, "B P R"], rows: Float[Array, "BP C"]) -> Float[Array, "R C"]:
    """``Σ shares · rows`` over the prefixes of the data, for every atom."""
    return shares.reshape(rows.shape[0], -1).T @ rows


def apart(
    batch: Float[Array, "B D"],
    states: Float[Array, "B P D"],
    moving: Float[Array, "B P F"],
    moves: Float[Array, "R F D"],
    step: float,
) -> Float[Array, "B P R"]:
    """``|y_n − x − s b_jᵀ ψ(x)|²`` for every datum of ``batch``, every one of its ``states``
    with the features ``moving`` of the moves there, and every atom of ``moves``,
    ``s = step``: by two products of matrices,
    ``|y − x|² − 2 s ψᵀ b_j (y − x) + s² ψᵀ b_j b_jᵀ ψ``."""
    (count, prefixes, _), atoms = states.shape, moves.shape[0]
    left = batch[:, None, :] - states
    gram = product("kfd,kgd->kfg", moves, moves).reshape(atoms, -1)
    across = pairs(moving, left) @ moves.reshape(atoms, -1).T
    sizes = pairs(moving, moving) @ gram.T
    away = jnp.sum(left**2, axis=2).reshape(-1, 1) - 2.0 * step * across + step**2 * sizes
    return jnp.maximum(away, 0.0).reshape(count, prefixes, atoms)


def picked[T: Array](values: T, places: Int[Array, "B P"]) -> T:
    """``values`` of every datum at the prefixes ``places`` of it."""
    index = places.reshape(*places.shape, *([1] * (values.ndim - 2)))
    return jnp.take_along_axis(values, index, axis=1)  # pyright: ignore[reportReturnType]


def taken(values: Float[Array, "B P R"], atom: Int[Array, "B P"]) -> Float[Array, "B P"]:
    """``values`` of every prefix at the atom ``atom`` of it."""
    return jnp.take_along_axis(values, atom[:, :, None], axis=2)[:, :, 0]


def read(at: Cascade, level: int, states: Float[Array, "B P D"]) -> Read:
    """What the level ``level`` of ``at`` reads at ``states``."""
    weighing = at.of_logits.features(states)
    return Read(
        states, weighing, at.of_moves.features(states), at.levels[level].log_weights(weighing)
    )


def reach(
    at: Cascade, kernels: tuple[Gaussian, ...], prefixes: int, batch: Float[Array, "B D"]
) -> Beam:
    """The prefixes of the data ``batch`` in the cascade ``at``: ``prefixes`` for a datum,
    or all there are where they are fewer (the top of this file)."""
    (count, wide), half = batch.shape, 0.5 * batch.shape[1]
    states, logs = zeros(count, 1, wide), zeros(count, 1)
    atoms: tuple[Int[Array, "B P"], ...] = ()
    for level in range(at.depth - 1):
        here, seen = at.levels[level], read(at, level, states)
        away = apart(batch, states, seen.moving, here.moves, scale(level))
        scores = logs[:, :, None] + seen.logs + half - away / (2.0 * kernels[level].variance)
        best = largest(scores.reshape(count, -1), min(prefixes, states.shape[1] * here.count))
        prefix, atom = best // here.count, best % here.count
        moving = picked(seen.moving, prefix)
        moved = product("npf,npfd->npd", moving, here.moves[atom])
        atoms = (*(picked(one, prefix) for one in atoms), atom)
        states = picked(states, prefix) + scale(level) * moved
        logs = picked(logs, prefix) + taken(picked(seen.logs, prefix), atom)
    return Beam(atoms)


def followed(
    at: Cascade, beam: Beam, count: int
) -> tuple[tuple[Read, ...], Float[Array, "B P D"], Float[Array, "B P"]]:
    """The prefixes ``beam`` of ``count`` data followed in ``at``: what every level before the
    last reads on them, the states they end at, and ``log w`` of each."""
    prefixes = beam.atoms[0].shape[1] if beam.atoms else 1
    states, logs = zeros(count, prefixes, at.dimension), zeros(count, prefixes)
    reads: tuple[Read, ...] = ()
    for level, atom in enumerate(beam.atoms):
        seen = read(at, level, states)
        moved = product("npf,npfd->npd", seen.moving, at.levels[level].moves[atom])
        reads = (*reads, seen)
        states, logs = states + scale(level) * moved, logs + taken(seen.logs, atom)
    return reads, states, logs


def summed(
    count: int, atom: Int[Array, "B P"], values: Float[Array, "B P *E"]
) -> Float[Array, "R ..."]:
    """``Σ values`` over the prefixes that take each of ``count`` atoms."""
    return zeros(count, *values.shape[2:]).at[atom].add(values)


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
        atoms: int,
        of_logits: Basis,
        of_moves: Basis,
        budget: float,
    ) -> Chosen:
        """On ``values``, for cascades of ``atoms`` atoms a level on the features
        ``of_logits`` and ``of_moves``, in batches whose tables stay within ``budget`` bytes.
        A prefix of a datum is counted as a number for every atom of every level, a few
        tables of the features, and with more than one level a block of ``(F D)²``: counted
        from the code, not measured."""
        wide, signs, marks = values.shape[1], of_logits.count, of_moves.count
        tables = len(kernels) * atoms + 4 * (marks * wide + marks**2 + signs**2 + wide**2)
        blocks = (marks * wide) ** 2 if len(kernels) > 1 else 0
        return cls(Batches.within(values, prefixes * (tables + blocks), budget), kernels, prefixes)

    @eqx.filter_jit
    def __call__(self, at: Cascade) -> PathMoments:
        """The moments at ``at``, a cascade of as many levels as there are kernels."""
        depth, wide = at.depth, at.dimension
        last, step, variance = at.levels[-1], scale(depth - 1), self.kernels[-1].variance
        marks, signs = at.of_moves.count, at.of_logits.count
        gram = product("kfd,kgd->kfg", last.moves, last.moves).reshape(last.count, -1)
        eye, half = identity(wide), 0.5 * wide

        def of(batch: Float[Array, "B D"]) -> PathMoments:
            count = batch.shape[0]
            beam = reach(at, self.kernels, self.prefixes, batch)
            reads, states, logs = followed(at, beam, count)
            prefixes = states.shape[1]
            seen = read(at, depth - 1, states)
            left = batch[:, None, :] - states
            away = apart(batch, states, seen.moving, last.moves, step)
            scores = logs[:, :, None] + seen.logs + half - away / (2.0 * variance)
            total = jax.nn.logsumexp(scores, axis=(1, 2))
            shares = jnp.exp(scores - total[:, None, None])
            own = jnp.sum(shares, axis=2)

            def of_logits(
                level: Read, lean: Float[Array, "B P R"]
            ) -> tuple[Float[Array, " R"], Float[Array, "R G"], Float[Array, "R G G"]]:
                """What every atom of a level that reads ``level`` is due, and the slope and
                the block of its logits; ``lean`` what every atom is taken more than it
                weighs."""
                mass = own[:, :, None] * jnp.exp(level.logs)
                block = over(mass, pairs(level.weighing, level.weighing))
                return (
                    jnp.sum(mass, axis=(0, 1)),
                    product("npj,npg->jg", lean, level.weighing),
                    block.reshape(mass.shape[2], signs, signs),
                )

            lean = shares - own[:, :, None] * jnp.exp(seen.logs)
            spread = over(shares, pairs(seen.moving, seen.moving)).reshape(-1, marks, marks)
            drawn = over(shares, pairs(seen.moving, left)).reshape(-1, marks, wide)
            pull = drawn - step * product("jfg,jgd->jfd", spread, last.moves)
            of_last = LevelMoments(
                jnp.sum(shares, axis=(0, 1)),
                *of_logits(seen, lean),
                (step / variance) * pull,
                (step**2 / variance) * spread,
            )
            if depth == 1:
                return PathMoments((of_last,), jnp.sum(total), whole(count))

            # what the shares of a prefix make of the atoms of the last level, together
            flat = shares.reshape(count * prefixes, last.count)
            mean = (flat @ last.moves.reshape(last.count, -1)).reshape(count, prefixes, marks, wide)
            cover = (flat @ gram).reshape(count, prefixes, marks, marks)
            turn = at.of_moves.slopes(states)
            short = own[:, :, None] * left - step * product("npfd,npf->npd", mean, seen.moving)
            inner = product("npfd,npd->npf", mean, left) - step * product(
                "npfg,npg->npf", cover, seen.moving
            )
            slope = (short + step * product("npfc,npf->npc", turn, inner)) / variance
            slope = slope + product(
                "npgc,npg->npc", at.of_logits.slopes(states), lean @ last.logits
            )
            cross = product("npfc,npfd->npcd", turn, mean)
            curve = (
                own[:, :, None, None] * eye
                + step * (cross + jnp.swapaxes(cross, 2, 3))
                + step**2 * product("npfc,npfg,npge->npce", turn, cover, turn)
            ) / variance
            after = jnp.broadcast_to(eye, (count, prefixes, wide, wide))

            before: list[LevelMoments] = []
            for level in range(depth - 2, -1, -1):
                here, atom, seen = at.levels[level], beam.atoms[level], reads[level]
                size = scale(level)
                bent = product("npca,npcd,npdb->npab", after, curve, after)
                block = product("npf,npg,npab->npfagb", seen.moving, seen.moving, bent)
                chosen = jax.nn.one_hot(atom, here.count, dtype=shares.dtype)
                lean = own[:, :, None] * (chosen - jnp.exp(seen.logs))
                before.append(
                    LevelMoments(
                        summed(here.count, atom, own),
                        *of_logits(seen, lean),
                        size
                        * summed(here.count, atom, product("npf,npd->npfd", seen.moving, slope)),
                        size**2
                        * zeros(here.count, marks * wide, marks * wide)
                        .at[atom.reshape(-1)]
                        .add(block.reshape(-1, marks * wide, marks * wide)),
                    )
                )
                if level == 0:
                    break
                turned = product(
                    "npfd,npfc->npdc", here.moves[atom], at.of_moves.slopes(seen.states)
                )
                along = eye + size * turned
                tilt = here.logits[atom] - jnp.exp(seen.logs) @ here.logits
                slope = product("npdc,npd->npc", along, slope) + own[:, :, None] * product(
                    "npgc,npg->npc", at.of_logits.slopes(seen.states), tilt
                )
                after = product("npab,npbc->npac", after, along)
            return PathMoments((*reversed(before), of_last), jnp.sum(total), whole(count))

        return self.data.summed(of, PathMoments.none(at))
