"""The E-step of a cascade through prefixes (``dyadic.em.paths``) and the step of every atom
(``dyadic.em.blocks``): against the mixture of the endpoints, against the slope of the
objective written over every path, and against the sums of the blocks taken a path at a
time."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from jaxtyping import Array, Float, PRNGKeyArray
from scipy.special import logsumexp

from dyadic.data import Batches
from dyadic.em.blocks import Blocks
from dyadic.em.expectation import Direct
from dyadic.em.paths import Chosen, PathMoments, apart, reach
from dyadic.em.step import Step
from dyadic.model.basis import Basis
from dyadic.model.cascade import Cascade, scale
from dyadic.model.kernel import Gaussian
from dyadic.model.level import Level
from dyadic.numbers import identity, product, real, zeros
from dyadic.scene.target import Scene

WIDE = 3
KERNELS = (Gaussian.of(0.5), Gaussian.of(0.2), Gaussian.of(0.09))
LOGITS, MOVES = Basis.of(2.0, WIDE, 2, 1), Basis.of(2.0, WIDE, 2)
ATOMS = (5, 3, 4)

type Doubles = npt.NDArray[np.float64]
type Levels = tuple[Level, ...]


def double(values: Float[Array, ...]) -> Doubles:
    """``values`` in double precision."""
    return np.asarray(values, np.float64)


@pytest.fixture(scope="module")
def deep() -> Scene:
    """A truth of three levels from the prior, 4 atoms in each, in 3 dimensions: 64
    endpoints, 300 data."""
    return Scene.drawn(jax.random.key(1), 4, WIDE, 300, 200, 0.3, 3, LOGITS, MOVES)


def near(level: Level, count: int, key: PRNGKeyArray, more: int = 0) -> Level:
    """The first ``count`` atoms of ``level``, each a little off, and ``more`` of them
    again a little further."""
    of_logits, of_moves = jax.random.split(key)
    logits = level.logits + 0.2 * jax.random.normal(of_logits, level.logits.shape, jnp.float32)
    moves = level.moves + 0.2 * jax.random.normal(of_moves, level.moves.shape, jnp.float32)
    logits, moves = logits[:count], moves[:count]
    masses = 0.5 * jax.random.normal(jax.random.fold_in(key, 7), (count + more,), jnp.float32)
    return Level(
        jnp.concatenate([logits, logits[:more] + 0.1]),
        jnp.concatenate([moves, moves[:more] + 0.3]),
        masses,
    )


@pytest.fixture(scope="module")
def point(deep: Scene) -> Cascade:
    """A cascade near the truth of ``deep``, of 5, 3 and 4 atoms: 60 paths."""
    truth, keys = deep.target.levels, jax.random.split(jax.random.key(5), 3)
    assert truth is not None
    levels = (
        near(truth.levels[0], 4, keys[0], 1),
        near(truth.levels[1], 3, keys[1]),
        near(truth.levels[2], 4, keys[2]),
    )
    return Cascade(levels, LOGITS, MOVES)


def drawn(of_logits: Basis, of_moves: Basis) -> Cascade:
    """A cascade of 5, 3 and 4 atoms on the features given, from the prior and drawn in by
    0.7: a point that is near nothing."""
    levels = tuple(
        Level.drawn(jax.random.fold_in(jax.random.key(5), place), count, of_logits, of_moves)
        for place, count in enumerate(ATOMS)
    )
    masses = tuple(
        0.5 * jax.random.normal(jax.random.fold_in(jax.random.key(9), place), (count,), jnp.float32)
        for place, count in enumerate(ATOMS)
    )
    return Cascade(
        tuple(
            Level(0.7 * one.logits, 0.7 * one.moves, mass)
            for one, mass in zip(levels, masses, strict=True)
        ),
        of_logits,
        of_moves,
    )


def every(deep: Scene, prefixes: int = 100, depth: int = 3, batch: int = 128) -> Chosen:
    """The E-step on the data of ``deep`` for cascades of ``depth`` levels, through every
    prefix unless fewer are asked."""
    return Chosen(Batches.cut(deep.data, batch), KERNELS[:depth], prefixes)


def scores(deep: Scene, at: Cascade, variance: float) -> Float[Array, "N Q"]:
    """``log (w_π k_t(y_n − e_π)) + H`` of every datum of ``deep`` and every path of ``at``."""
    ends = at.endpoints
    away = jnp.sum((deep.data[:, None, :] - ends.positions[None, :, :]) ** 2, axis=-1)
    return ends.log_weights[None, :] + 0.5 * WIDE - away / (2.0 * variance)


def written(
    deep: Scene, of_logits: Basis, of_moves: Basis, levels: Levels, concentration: float = 0.0
) -> Float[Array, ""]:
    """``ℓ`` written out over every path, less ``N H``, with ``a = concentration``."""
    at = Cascade(levels, of_logits, of_moves)
    variance = float(KERNELS[len(levels) - 1].variance)
    like = jnp.sum(jax.nn.logsumexp(scores(deep, at, variance), axis=1))
    of_masses = sum(jnp.sum(level.log_masses) for level in levels)
    return -like + at.energy - (concentration - 1.0) * of_masses


def sloped(deep: Scene, at: Cascade, concentration: float = 0.0) -> Levels:
    """The slope of ``written`` in every coefficient and every logit of a mass of ``at``, by
    autodiff."""
    slopes = jax.grad(written, argnums=3)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return slopes(deep, at.of_logits, at.of_moves, at.levels, concentration)  # pyright: ignore[reportUnknownVariableType]


def shares(deep: Scene, at: Cascade) -> Doubles:
    """``r_nπ`` of every datum of ``deep`` and every path of ``at``, in double precision."""
    logs = double(scores(deep, at, float(KERNELS[at.depth - 1].variance)))
    return np.exp(logs - logsumexp(logs, axis=1, keepdims=True))


def paths(at: Cascade) -> list[tuple[int, ...]]:
    """Every path of ``at``, in the order of its endpoints."""
    return list(itertools.product(*(range(level.count) for level in at.levels)))


def gone(
    at: Cascade, level: int, atoms: tuple[int, ...], state: Float[Array, " D"]
) -> Float[Array, " D"]:
    """Where the atoms ``atoms`` of the levels from ``level`` on take ``state``."""
    for place, atom in enumerate(atoms, start=level):
        state = at.read(place, state)[1][atom]
    return state


def turned(
    at: Cascade, level: int, atoms: tuple[int, ...], state: Float[Array, " D"]
) -> Float[Array, "D D"]:
    """``Q``: how ``gone`` moves with the state it starts from, by autodiff."""
    if not atoms:
        return identity(WIDE)

    def end(start: Float[Array, " D"]) -> Float[Array, " D"]:
        return gone(at, level, atoms, start)

    return jax.jacfwd(end)(state)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]


def test_how_far_every_atom_takes_a_state_from_a_datum() -> None:
    keys = jax.random.split(jax.random.key(0), 3)
    batch = jax.random.normal(keys[0], (7, WIDE), jnp.float32)
    states = jax.random.normal(keys[1], (7, 2, WIDE), jnp.float32)
    level, step = Level.drawn(keys[2], 6, LOGITS, MOVES), 0.25
    moving = MOVES.features(states)
    after = states[:, :, None, :] + step * level.displacements(moving)
    direct = jnp.sum((batch[:, None, None, :] - after) ** 2, axis=-1)
    np.testing.assert_allclose(
        apart(batch, states, moving, level.moves, step), direct, rtol=1e-4, atol=1e-4
    )


def test_the_prefixes_taken_are_the_heaviest_under_the_kernel_of_their_level(
    deep: Scene, point: Cascade
) -> None:
    whole = reach(point, KERNELS, 100, deep.data)
    assert [one.shape for one in whole.atoms] == [(300, 15), (300, 15)]
    all_of_them = {(first, second) for first in range(5) for second in range(3)}
    taken = zip(np.asarray(whole.atoms[0][0]), np.asarray(whole.atoms[1][0]), strict=True)
    assert {(int(first), int(second)) for first, second in taken} == all_of_them
    few = reach(point, KERNELS, 2, deep.data)
    assert [one.shape for one in few.atoms] == [(300, 2), (300, 2)]
    y = double(deep.data)
    logs, after = point.read(0, zeros(WIDE))
    away = ((y[:, None, :] - double(after)[None, :, :]) ** 2).sum(-1)
    first = double(logs)[None, :] - away / (2.0 * float(KERNELS[0].variance))
    kept = np.argsort(-first, axis=1)[:, :2]
    more, further = point.read(1, after)
    away = ((y[:, None, None, :] - double(further)[None, :, :, :]) ** 2).sum(-1)
    second = (double(logs)[:, None] + double(more))[None] - away / (
        2.0 * float(KERNELS[1].variance)
    )
    for datum in range(300):
        ranked = sorted(
            (
                (second[datum, start, atom], (int(start), atom))
                for start in kept[datum]
                for atom in range(3)
            ),
            reverse=True,
        )
        found = zip(np.asarray(few.atoms[0][datum]), np.asarray(few.atoms[1][datum]), strict=True)
        assert [(int(start), int(atom)) for start, atom in found] == [
            place for _, place in ranked[:2]
        ]


def test_every_path_is_the_mixture_of_the_endpoints(deep: Scene, point: Cascade) -> None:
    """Through every prefix the E-step is that of the flat mixture of the endpoints, for a
    cascade of three levels, of two and of one."""
    moments = every(deep)(point)
    flat = Direct(Batches.cut(deep.data, 128), KERNELS[-1])(point.endpoints)
    assert float(moments.excess) == pytest.approx(float(flat.excess), rel=1e-5)
    held = flat.held.reshape(5, 3, 4)
    np.testing.assert_allclose(moments.levels[0].held, held.sum((1, 2)), atol=1e-3)
    np.testing.assert_allclose(moments.levels[1].held, held.sum((0, 2)), atol=1e-3)
    np.testing.assert_allclose(moments.levels[2].held, held.sum((0, 1)), atol=1e-3)
    assert int(moments.count) == 300
    for depth in (2, 1):
        fewer = Cascade(point.levels[:depth], LOGITS, MOVES)
        shallow = every(deep, depth=depth)(fewer)
        level = Direct(Batches.cut(deep.data, 128), KERNELS[depth - 1])(fewer.endpoints)
        assert float(shallow.excess) == pytest.approx(float(level.excess), rel=1e-5)
        np.testing.assert_allclose(shallow.levels[-1].held.sum(), 300.0, rtol=1e-5)


def test_fewer_prefixes_hold_no_more(deep: Scene, point: Cascade) -> None:
    whole, few = every(deep)(point), every(deep, 2)(point)
    assert float(few.excess) < float(whole.excess) - 1.0
    for level in few.levels:
        assert float(jnp.sum(level.held)) == pytest.approx(300.0, rel=1e-4)


def test_the_sums_do_not_depend_on_the_batches(deep: Scene, point: Cascade) -> None:
    cut, whole = every(deep)(point), every(deep, batch=1 << 20)(point)
    assert float(cut.excess) == pytest.approx(float(whole.excess), rel=1e-5)
    for here, there in zip(cut.levels, whole.levels, strict=True):
        np.testing.assert_allclose(here.logit_slope, there.logit_slope, rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(here.move_slope, there.move_slope, rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(here.logit_block, there.logit_block, rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(here.move_block, there.move_block, rtol=1e-3, atol=2e-3)


def test_batches_are_cut_within_a_budget(deep: Scene) -> None:
    a_prefix = 3 * 600 + 4 * (4 * 3 + 16 + 16 + 9) + 12**2
    chosen = Chosen.within(deep.data, KERNELS, 5, 600, LOGITS, MOVES, 3 * 4 * 5 * a_prefix * 70.0)
    assert chosen.data.full.shape == (4, 70, WIDE) and chosen.data.rest.shape == (20, WIDE)
    assert chosen.prefixes == 5 and len(chosen.kernels) == 3
    one = Chosen.within(deep.data, KERNELS[:1], 5, 600, LOGITS, MOVES, 1e12)
    assert one.data.full.shape == (1, 300, WIDE)


@pytest.mark.parametrize(("of_logits", "of_moves"), [(3, 2), (2, 3), (1, 1)])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_the_slopes_are_those_of_the_objective(
    deep: Scene, of_logits: int, of_moves: int, depth: int
) -> None:
    """In every coefficient of every level, for logits and moves cut at one, two and three
    orders: the slope of ``ℓ`` written over every path, by autodiff, is ``θ_j`` less the
    slope summed by the E-step; and in the logit of a mass it is
    ``Ñ_j − N_j − (a − 1)(1 − R π_j)``."""
    whole = drawn(Basis.of(2.0, WIDE, of_logits, 1), Basis.of(2.0, WIDE, of_moves))
    at = Cascade(whole.levels[:depth], whole.of_logits, whole.of_moves)
    moments = every(deep, depth=depth)(at)
    value = written(deep, at.of_logits, at.of_moves, at.levels)
    assert float(Blocks().potential(at, moments)) == pytest.approx(float(value), rel=1e-5)
    slopes = sloped(deep, at)
    for here, sums, slope in zip(at.levels, moments.levels, slopes, strict=True):
        assert float(jnp.max(jnp.abs(slope.moves))) > 50.0
        masses = jnp.exp(here.log_masses)
        np.testing.assert_allclose(
            here.logits - sums.logit_slope, slope.logits, rtol=2e-4, atol=1e-2
        )
        np.testing.assert_allclose(here.moves - sums.move_slope, slope.moves, rtol=2e-4, atol=1e-2)
        of_masses = sums.due - sums.held + (1.0 - here.count * masses)
        np.testing.assert_allclose(of_masses, slope.masses, rtol=2e-4, atol=1e-2)


def test_the_blocks_are_the_sums_over_every_path(deep: Scene, point: Cascade) -> None:
    """The block of every logit and of every move, a path at a time: ``Q`` of a path by
    autodiff of the levels after."""
    moments = every(deep)(point)
    held, variance = shares(deep, point).sum(0), float(KERNELS[-1].variance)
    for level, (here, sums) in enumerate(zip(point.levels, moments.levels, strict=True)):
        last = level == point.depth - 1
        size = 4 if last else 4 * WIDE
        of_logits, of_moves = np.zeros((here.count, 3, 3)), np.zeros((here.count, size, size))
        for share, path in zip(held, paths(point), strict=True):
            state = gone(point, 0, path[:level], zeros(WIDE))
            weighing, moving = double(LOGITS.features(state)), double(MOVES.features(state))
            logs, after = point.read(level, state)
            weights = np.exp(double(logs))
            of_logits += share * weights[:, None, None] * np.outer(weighing, weighing)
            through = double(turned(point, level + 1, path[level + 1 :], after[path[level]]))
            pairs = np.outer(moving, moving)
            seen = pairs if last else np.kron(pairs, through.T @ through)
            of_moves[path[level]] += share * (scale(level) ** 2 / variance) * seen
        assert sums.move_block.shape == (here.count, size, size)
        np.testing.assert_allclose(sums.logit_block, of_logits, rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(sums.move_block, of_moves, rtol=2e-3, atol=2e-3)


def test_the_slope_is_the_block_times_the_way_to_the_best(deep: Scene, point: Cascade) -> None:
    """For the logit and the move of every atom of every level: the slope of ``ℓ`` is the
    block of the atom, with the identity of the prior, times how far the atom is from where
    a whole step takes it; and for its mass, ``Ñ_j`` times how far its logit is."""
    moments: PathMoments = every(deep)(point)
    best, slopes = Blocks().best(point, moments), sloped(deep, point)
    assert best.depth == 3 and best.of_moves is point.of_moves
    for here, there, sums, slope in zip(
        point.levels, best.levels, moments.levels, slopes, strict=True
    ):
        of_logits = sums.logit_block + identity(3)
        way = product("jgh,jh->jg", of_logits, here.logits - there.logits)
        np.testing.assert_allclose(way, slope.logits, rtol=1e-3, atol=2e-2)
        size = sums.move_block.shape[1]
        of_moves = sums.move_block + identity(size)
        np.testing.assert_allclose(
            sums.due * (here.log_masses - there.masses), slope.masses, rtol=1e-3, atol=2e-2
        )
        far = (here.moves - there.moves).reshape(here.count, size, -1)
        way = product("jab,jbc->jac", of_moves, far).reshape(here.moves.shape)
        np.testing.assert_allclose(way, slope.moves, rtol=1e-3, atol=2e-2)
        assert float(jnp.max(jnp.abs(slope.moves))) > 20.0


def test_a_whole_step_of_a_move_of_the_last_level_is_its_m_step(
    deep: Scene, point: Cascade
) -> None:
    """With the shares held, ``(1/2t) Σ r |y − x − s bᵀ ψ(x)|² + ½ |b|²`` is least in the
    move of an atom of the last level where a whole step takes it."""
    best = Blocks().best(point, every(deep)(point)).levels[-1].moves
    held, variance, step = shares(deep, point), float(KERNELS[-1].variance), scale(2)
    y = double(deep.data)
    blocks, sides = np.zeros((4, 4, 4)), np.zeros((4, 4, WIDE))
    for place, path in enumerate(paths(point)):
        state = gone(point, 0, path[:2], zeros(WIDE))
        moving, own = double(MOVES.features(state)), held[:, place]
        blocks[path[2]] += (step**2 / variance) * own.sum() * np.outer(moving, moving)
        sides[path[2]] += (step / variance) * np.outer(moving, own @ (y - double(state)))
    least = np.linalg.solve(blocks + np.eye(4), sides)
    np.testing.assert_allclose(best, least, rtol=2e-3, atol=2e-3)


def test_a_cascade_of_one_level_is_a_mixture(deep: Scene, point: Cascade) -> None:
    """The level 0 reads the origin: its atoms are the shifts ``b_j`` with their masses for
    weights.  A whole step takes a shift to ``(N_j/t) ȳ_j / (N_j/t + 1)``, the M-step of a
    mixture under the prior ``N(0, I)``, and what the origin does not read to nothing; and
    the logit of a mass by ``(N_j − N π_j + (a − 1)(1 − R π_j)) / (N π_j)``."""
    one = Cascade(point.levels[:1], LOGITS, MOVES)
    variance = float(KERNELS[0].variance)
    best = Blocks().best(one, every(deep, depth=1)(one)).levels[0]
    held, y = shares(deep, one), double(deep.data)
    counts = held.sum(0)
    masses = np.exp(double(one.levels[0].log_masses))
    np.testing.assert_allclose(double(one.endpoints.weights), masses, rtol=1e-5)
    means = (held.T @ y) / variance / (counts / variance + 1.0)[:, None]
    np.testing.assert_allclose(best.moves[:, 0, :], means, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(best.moves[:, 1:, :], 0.0, atol=1e-6)
    np.testing.assert_allclose(best.logits, 0.0, atol=1e-6)
    whole = (counts - 300.0 * masses - (1.0 - 5.0 * masses)) / (300.0 * masses)
    np.testing.assert_allclose(best.masses - one.levels[0].log_masses, whole, rtol=1e-3, atol=1e-3)


def test_the_masses_rest_where_the_m_step_is(deep: Scene, point: Cascade) -> None:
    """Of a cascade of one level, with its shifts held: steps of the masses alone take them
    to ``π_j ∝ N_j + a − 1`` of the shares where they rest, and to nothing an atom that
    holds less than ``1 − a``: here the copy of an atom."""
    one = Cascade(point.levels[:1], LOGITS, MOVES)
    seen, aim, at = every(deep, depth=1), Blocks(real(0.5)), one
    for _ in range(1500):
        best = aim.best(at, seen(at)).levels[0]
        level = Level(at.levels[0].logits, at.levels[0].moves, best.masses)
        at = at.toward(Cascade((level,), LOGITS, MOVES), 0.5)
    counts = double(seen(at).levels[0].held)
    rest = np.maximum(counts - 0.5, 0.0) / np.maximum(counts - 0.5, 0.0).sum()
    np.testing.assert_allclose(np.exp(double(at.levels[0].log_masses)), rest, rtol=2e-3, atol=1e-6)


def test_an_atom_that_is_due_nothing_loses_its_mass(deep: Scene, point: Cascade) -> None:
    """Below ``a = 1`` an atom that holds less than it is due goes down, and one whose mass
    a float32 holds as nothing is read by nothing and stays where it is."""
    middle = point.levels[1]
    faint = Level(middle.logits, middle.moves, middle.masses.at[1].set(-20.0))
    with_it = Cascade((point.levels[0], faint, point.levels[2]), LOGITS, MOVES)
    step = Step(every(deep), Blocks(), real(0.1))
    lower = step(with_it)[0].levels[1].log_masses[1]
    assert float(lower) < float(faint.log_masses[1]) - 1.0
    kept = Step(every(deep), Blocks(real(1.0)), real(0.1))(with_it)[0].levels[1]
    assert abs(float(kept.log_masses[1] - faint.log_masses[1])) < 1.0
    light = Level(middle.logits, middle.moves, middle.masses.at[1].set(-200.0))
    without = Cascade((point.levels[0], light, point.levels[2]), LOGITS, MOVES)
    after, info = step(without)
    assert bool(jnp.isfinite(info.potential))
    assert float(jnp.exp(after.levels[1].log_masses[1])) == 0.0
    np.testing.assert_array_equal(after.levels[1].moves[1], light.moves[1])
    np.testing.assert_array_equal(after.levels[1].logits[1], light.logits[1])
    assert all(bool(jnp.all(jnp.isfinite(level.moves))) for level in after.levels)


@pytest.mark.parametrize("pace", [0.25, 0.5])
def test_steps_at_part_of_the_way_go_down(deep: Scene, point: Cascade, pace: float) -> None:
    """From this point on this scene, through every prefix.  At the whole way the potential
    of three levels moved together rises and does not come back (measured), which is why
    nothing is claimed of it."""
    step, at, values = Step(every(deep), Blocks(), real(pace)), point, list[float]()
    for _ in range(60):
        at, info = step(at)
        values.append(float(info.potential))
    rises = np.diff(np.asarray(values))
    assert values[-1] < values[0] - 100.0 and float(rises.max()) < 1e-4 * abs(values[-1])
    assert all(bool(jnp.all(jnp.isfinite(level.moves))) for level in at.levels)
