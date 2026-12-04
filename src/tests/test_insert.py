"""Insertion candidates on lists (``clear.insert``) against the code as it was
(``clean.moves.ghosts``) and against what §4.2 says of them; and one insertion descended and
judged.  Run: python -m pytest tests -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from clean import moves as old_moves  # noqa: E402
from test_em import ROOM, TIGHT, as_it_was  # noqa: E402
from test_moves import STOP, as_it_was_judged, fitted  # noqa: E402

from clear.hessian import seen_atoms  # noqa: E402
from clear.insert import Climb, Vacancy, best_mass, ghosts  # noqa: E402
from clear.lists import listed_log_likelihood, twinned_everywhere  # noqa: E402
from clear.moves import Criteria, evaluated, inserted, tried  # noqa: E402
from clear.support import free_slot  # noqa: E402
from scenes import VARIANCE  # noqa: E402

CASES = pytest.mark.parametrize(
    "sizes, truth_sizes", [((2, 2), (3, 3)), ((1, 2), (3, 2)), ((2, 1, 2), (2, 2, 2)), ((2,), (3,))]
)
CLIMB = Climb(starts=6, tolerance=1e-10, most=400)


@CASES
def test_the_ghosts_are_those_of_the_code_as_it_was(sizes, truth_sizes):
    """The use ``g_l`` of every ghost is that of the code as it was.  So are the ghost and its
    mass, but for a ghost that answers for one datum alone: its system then has directions
    that are determined only to rounding, and the two codes may settle on different ghosts of
    the same use."""
    fit, data = fitted(sizes, truth_sizes)
    state = as_it_was(fit.cascade, fit.lists)
    same = []
    for level in range(fit.cascade.depth):
        ours = ghosts(fit.cascade, fit.lists, fit.found, data, level, CLIMB)
        theirs = old_moves.ghosts(
            state, data, fit.cascade.scales, jnp.asarray(VARIANCE), jnp.asarray(CLIMB.tolerance),
            level=level, starts=CLIMB.starts, max_steps=CLIMB.most,
        )  # fmt: skip
        assert jnp.allclose(ours.log_use, theirs.logg, rtol=1e-7, atol=1e-7)
        for ghost in range(CLIMB.starts):
            alike = jnp.allclose(ours.atoms[ghost], theirs.theta[ghost], rtol=1e-6, atol=1e-8)
            same.append(bool(alike))
            if alike:
                assert float(ours.mass[ghost]) == pytest.approx(float(theirs.eps[ghost]), rel=1e-6)
    assert sum(same) >= 0.9 * len(same)


@CASES
def test_a_start_explains_its_datum_and_a_climb_does_not_lower_the_use(sizes, truth_sizes):
    fit, data = fitted(sizes, truth_sizes)
    for level in range(fit.cascade.depth):
        vacancy = Vacancy.of(fit.cascade, fit.lists, fit.found, data, level)
        worst = int(jnp.argmin(fit.found.log_likelihood))
        entry = worst * fit.lists.size + int(jnp.argmax(fit.found.shares[worst]))
        start = vacancy.started(entry)
        assert jnp.allclose(vacancy.gaps(start)[entry], 0.0, atol=1e-9)
        ghost, uses = start, [float(vacancy.log_use(start))]
        for _ in range(5):
            ghost = vacancy.stepped(ghost)
            uses.append(float(vacancy.log_use(ghost)))
        assert all(later >= earlier - 1e-9 for earlier, later in zip(uses, uses[1:], strict=False))
        assert float(vacancy.log_use(vacancy.climbed(start, CLIMB))) >= uses[0] - 1e-9


@CASES
def test_the_use_of_a_ghost_is_what_the_likelihood_gains_from_it(sizes, truth_sizes):
    """With a share ``ε`` of a level's weight on the ghost, the log-likelihood on the lists
    with its twins rises by ``Σ_n log(1 + ε (u_n − 1))``; ``g_l`` is the mean of ``u``."""
    fit, data = fitted(sizes, truth_sizes)
    before = jnp.sum(fit.found.log_likelihood)
    for level in range(fit.cascade.depth):
        vacancy = Vacancy.of(fit.cascade, fit.lists, fit.found, data, level)
        found = ghosts(fit.cascade, fit.lists, fit.found, data, level, CLIMB)
        width = seen_atoms(fit.cascade)[level].shape[2]
        for ghost in range(2):
            ratios = jnp.exp(vacancy.per_datum(found.atoms[ghost][:, :width]))
            assert float(jnp.log(jnp.mean(ratios))) == pytest.approx(
                float(found.log_use[ghost]), rel=1e-9, abs=1e-9
            )
            for mass in (1e-3, 0.2):
                proposal = inserted(fit, level, found.atoms[ghost], mass)
                after = jnp.sum(listed_log_likelihood(proposal.cascade, proposal.lists, data))
                gain = jnp.sum(jnp.log1p(mass * (ratios - 1.0)))
                assert float(after - before) == pytest.approx(float(gain), rel=1e-8, abs=1e-8)


def test_the_mass_of_a_ghost_is_where_the_likelihood_stops_rising():
    excess = jnp.asarray([3.0, -0.5, -0.9, 0.2, -0.3])
    mass = float(best_mass(jnp.log1p(excess)))
    assert 0.0 < mass < 1.0
    assert float(jnp.sum(excess / (1.0 + mass * excess))) == pytest.approx(0.0, abs=1e-9)
    assert float(best_mass(jnp.log1p(jnp.asarray([-0.5, -0.2])))) == pytest.approx(0.0, abs=1e-12)
    assert float(best_mass(jnp.log1p(jnp.asarray([0.5, 0.2])))) == pytest.approx(1.0, abs=1e-12)


def test_an_inserted_atom_takes_its_share_and_is_on_every_list():
    fit, data = fitted((2, 2), (3, 3))
    found = ghosts(fit.cascade, fit.lists, fit.found, data, 1, CLIMB)
    proposal = inserted(fit, 1, found.atoms[0], 0.25)
    level, old = proposal.cascade.levels[1], fit.cascade.levels[1]
    slot = int(free_slot(old))
    assert int(proposal.slot) == slot and bool(level.support[slot])
    assert float(level.weights[slot]) == pytest.approx(0.25)
    assert jnp.allclose(jnp.sum(level.weights), 1.0)
    assert jnp.allclose(level.weights[:slot], 0.75 * old.weights[:slot])
    assert jnp.array_equal(level.atoms[slot], found.atoms[0])
    both = twinned_everywhere(fit.lists, 1, slot)
    assert both.size == 2 * fit.lists.size
    paths = np.where(np.asarray(both.listed)[:, :, None], np.asarray(both.slots), -1)
    for datum in paths:  # no path twice on a list
        listed = [tuple(path) for path in datum if path[0] >= 0]
        assert len(listed) == len(set(listed))
    assert bool(jnp.all(jnp.any(both.listed & (both.slots[:, :, 1] == slot), axis=1)))


@pytest.mark.parametrize("sizes, truth_sizes", [((2, 2), (3, 3)), ((1, 2), (3, 2))])
def test_an_insertion_is_judged_as_the_code_as_it_was_would(sizes, truth_sizes):
    fit, data = fitted(sizes, truth_sizes)
    base = evaluated(fit, data)
    before, rest_before = as_it_was_judged(fit, data)
    criteria, tries = Criteria(), 0
    for level in range(fit.cascade.depth):
        found = ghosts(fit.cascade, fit.lists, fit.found, data, level, CLIMB)
        chosen = np.flatnonzero(np.asarray(found.candidate(criteria.merged * VARIANCE)))
        for ghost in chosen[:2]:
            proposal = inserted(fit, level, found.atoms[ghost], found.mass[ghost])
            trial = tried(proposal, base, data, ROOM, TIGHT, STOP, criteria)
            tries += 1
            if not bool(trial.judged):
                continue
            after, rest_after = as_it_was_judged(trial.fit, data)
            theirs = -(float(jnp.sum(after - before)) + float(rest_after - rest_before))
            assert float(trial.gain) == pytest.approx(theirs, rel=1e-7, abs=1e-6)
    assert tries
