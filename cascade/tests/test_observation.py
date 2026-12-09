"""How an endpoint is seen (``cascade.observation``, ``gaussian``, ``counts``, ``gamma``): the
laws against automatic differentiation and their own sums, the data at a temperature against
data drawn there, and the metric and the search of paths under a law that is no Gaussian.
Run: python -m pytest cascade/test_observation.py -q"""

from cascade import jx

jx.double_precision()

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax import Array  # noqa: E402

from cascade.annealing import Heated  # noqa: E402
from cascade.counts import Binomial, NegativeBinomial, Poisson  # noqa: E402
from cascade.euclidean import Coordinates, Level, Logits  # noqa: E402
from cascade.expectation import expected  # noqa: E402
from cascade.gamma import Gamma  # noqa: E402
from cascade.gaussian import Gaussian  # noqa: E402
from cascade.geometry import Point  # noqa: E402
from cascade.index import Paths  # noqa: E402
from cascade.metric import empirical_fisher  # noqa: E402
from cascade.model import Model  # noqa: E402
from cascade.objective import PriorTerms  # noqa: E402
from cascade.observation import Observation  # noqa: E402
from cascade.search import Beam, Whole  # noqa: E402
from cascade.test_walk import DIMENSION, exactly, leaves, scattered  # noqa: E402

COLD = {
    "gaussian": Gaussian(0.05),
    "poisson": Poisson(1.0 / 6.0),
    "negative binomial": NegativeBinomial(1.0 / 5.0),
    "binomial": Binomial(1.0 / 12.0),
    "gamma": Gamma(1.0 / 4.0),
}
"""Every law at the temperature of its data."""
LAWS = pytest.mark.parametrize("law", list(COLD.values()), ids=list(COLD))
COUNTS = pytest.mark.parametrize(
    "law", [COLD[name] for name in ("poisson", "negative binomial", "binomial")]
)
DIVIDED = pytest.mark.parametrize(
    "law", [law for name, law in COLD.items() if name != "gaussian"], ids=list(COLD)[1:]
)


def endpoints(count: int, seed: int = 0) -> Array:
    return 0.6 * jx.normal(jx.key(seed), (count, DIMENSION), jnp.float64)


@LAWS
def test_the_partials_of_a_law_are_those_of_its_log_density(law: Observation) -> None:
    ends = endpoints(30)
    for seen in (law, law.at(3.0 * law.temperature)):
        data = seen.sample(jx.key(1), ends)

        def logged(at: Array, seen: Observation = seen, data: Array = data) -> Array:
            return jnp.sum(seen.log_density(data, at))

        def slope(at: Array) -> Array:
            return jnp.sum(jx.value_and_grad(logged)(at)[1])

        first = jx.value_and_grad(logged)(ends)[1]
        second = jx.value_and_grad(slope)(ends)[1]
        along = seen.derivatives(data, ends)
        assert along.first.shape == along.second.shape == ends.shape
        np.testing.assert_allclose(along.first, first, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(along.second, second, rtol=1e-9, atol=1e-10)


@COUNTS
def test_the_law_of_a_count_sums_to_one(law: Observation) -> None:
    counts = jx.arange(400).astype(jnp.float64)[:, None]
    for at in (-1.0, 0.0, 0.7):
        for seen in (law, law.at(2.0 * law.temperature)):
            logged = seen.log_density(counts, jx.full((1, 1), at))
            np.testing.assert_allclose(jnp.sum(jnp.exp(logged)), 1.0, rtol=1e-9)


def test_the_gamma_and_the_gaussian_laws_integrate_to_one() -> None:
    grid = jx.linspace(1e-9, 60.0, 400_001)[:, None]
    for seen in (COLD["gamma"], COLD["gamma"].at(0.5)):
        density = jnp.exp(seen.log_density(grid, jx.full((1, 1), 0.3)))
        np.testing.assert_allclose(jnp.trapezoid(density, grid[:, 0]), 1.0, rtol=1e-5)
    grid = jx.linspace(-8.0, 8.0, 200_001)[:, None]
    density = jnp.exp(COLD["gaussian"].log_density(grid, jx.full((1, 1), 0.3)))
    np.testing.assert_allclose(jnp.trapezoid(density, grid[:, 0]), 1.0, rtol=1e-9)
    np.testing.assert_allclose(
        COLD["gaussian"].constant(1), -0.5 * np.log(2 * np.pi * 0.05), rtol=1e-12
    )


@LAWS
def test_the_mean_of_a_datum_grows_with_the_amount(law: Observation) -> None:
    """A datum drawn at twice the temperature has half the amount: for a Gaussian the same
    mean and twice the variance, for the others half the mean."""
    ends = jx.full((200_000, 1), 0.2)
    cold = law.sample(jx.key(0), ends)
    hot = law.at(2.0 * law.temperature).sample(jx.key(1), ends)
    if isinstance(law, Gaussian):
        np.testing.assert_allclose(jnp.var(hot), 2.0 * jnp.var(cold), rtol=0.02)
    else:
        np.testing.assert_allclose(jnp.mean(hot), 0.5 * jnp.mean(cold), rtol=0.02)


@LAWS
def test_noised_data_are_data_of_the_law_at_the_temperature(law: Observation) -> None:
    """Data of the cold law, noised, against data drawn at the temperature: the same mean,
    variance and third moment about it; and on average the datum over ``τ``."""
    ends = jx.full((300_000, 1), 0.2)
    cold = float(law.temperature)
    data = law.sample(jx.key(0), ends)
    draw = law.drawn(jx.key(1), data)
    for heat in (1.5, 4.0):
        seen = law.at(heat * cold)
        noised = seen.noised(data, draw, cold)
        fresh = seen.sample(jx.key(2), ends)
        for power in (1, 2, 3):
            own = jnp.mean((noised - jnp.mean(noised)) ** power) if power > 1 else jnp.mean(noised)
            due = jnp.mean((fresh - jnp.mean(fresh)) ** power) if power > 1 else jnp.mean(fresh)
            scale = float(jnp.std(fresh)) ** power
            assert abs(float(own - due)) < 0.03 * scale, (heat, power, float(own), float(due))
        if not isinstance(law, Gaussian):
            np.testing.assert_allclose(jnp.mean(noised), jnp.mean(data) / heat, rtol=0.01)


@DIVIDED
def test_noised_data_grow_as_the_temperature_falls_and_end_as_the_data(law: Observation) -> None:
    ends = endpoints(2000)
    cold = float(law.temperature)
    data = law.sample(jx.key(0), ends)
    heated = Heated(data, law.drawn(jx.key(1), data), cold, law)
    assert heated.at(cold) is data
    seen = [heated.at(heat * cold) for heat in (30.0, 6.0, 2.0, 1.2, 1.0 + 1e-9)]
    for hotter, colder in zip(seen[:-1], seen[1:], strict=True):
        assert bool(jnp.all(hotter <= colder + 1e-12))
    assert bool(jnp.all(seen[-1] <= data + 1e-12))
    np.testing.assert_allclose(seen[-1], data, rtol=1e-6, atol=1e-12)
    assert bool(jnp.all(seen[0] >= 0.0))


@DIVIDED
def test_the_noised_log_density_is_on_average_the_cold_one_to_a_power(law: Observation) -> None:
    """``E[log p_t(ỹ | x) | y] = (1/τ) log p(y | x)`` up to what does not involve ``x``:
    their differences between two endpoints agree, over many draws for one datum."""
    cold, heat = float(law.temperature), 3.0
    datum = law.sample(jx.key(0), jx.full((1, 1), 0.2))
    data = jnp.broadcast_to(datum, (400_000, 1))
    seen = law.at(heat * cold)
    if isinstance(law, Binomial):
        assert isinstance(seen, Binomial)
        heat = float(law.trials / seen.trials)
    noised = seen.noised(data, law.drawn(jx.key(1), data), cold)
    here, there = jx.full((1, 1), -0.3), jx.full((1, 1), 0.5)
    own = jnp.mean(seen.log_density(noised, here) - seen.log_density(noised, there))
    due = (law.log_density(datum, here) - law.log_density(datum, there))[0] / heat
    np.testing.assert_allclose(own, due, rtol=0.02, atol=2e-3)


def test_about_a_state_the_gaussian_law_is_its_second_order() -> None:
    """``Observation.around`` to the second order is the whole of it for a Gaussian, up to a
    constant."""
    law = COLD["gaussian"]
    data, states = endpoints(8, 1), endpoints(8, 2)
    spread = jx.linspace(0.0, 2.0, 8)
    exact = law.around(data, states, spread)
    second = Observation.around(law, data, states, spread)
    np.testing.assert_allclose(second - exact, (second - exact)[0], rtol=1e-9, atol=1e-9)


def scene(
    law: Observation, depth: int, atoms: int, affine: bool, count: int = 40
) -> tuple[Model, Point[Coordinates], Array]:
    """A model seen through ``law``, a point with scattered atoms and unequal weights, and
    data drawn from them."""
    model = Model.geometric(depth, law, dtype=jnp.float64)
    drawn = scattered(jx.key(0), depth, atoms, affine)
    uneven = jnp.log(jx.linspace(1.0, 2.0, atoms) / jnp.sum(jx.linspace(1.0, 2.0, atoms)))
    x = Point(Coordinates(drawn.value.levels.map(lambda level: Level(level.atoms, Logits(uneven)))))
    chosen, noise = jx.split_key(jx.key(1), 2)
    spread = jnp.broadcast_to(uneven, (count, atoms))
    keys = jx.split_key(chosen, depth)
    paths = Paths(jnp.stack([jx.categorical_logits(key, spread) for key in keys], axis=-1))
    return model, x, law.sample(noise, model.reached(x.value, paths).endpoint)


@DIVIDED
@pytest.mark.parametrize("affine,depth", [(False, 2), (True, 3)])
def test_the_metric_under_a_law_against_automatic_differentiation(
    law: Observation, affine: bool, depth: int
) -> None:
    """``Σ_n (∂ log p(y_n))²`` and its partial for every coordinate, the second partials of
    the law not the same at every endpoint and carried back through the later levels."""
    for seen in (law, law.at(2.5 * law.temperature)):
        model, x, data = scene(seen, depth, 2 if depth == 3 else 3, affine)
        found = expected(x, model, data, Whole())
        exact = exactly(x, model, data, PriorTerms())
        fisher = empirical_fisher(x, model, found, data)
        np.testing.assert_allclose(leaves(fisher.weight), exact.sums, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(leaves(fisher.derivative), exact.slopes, rtol=1e-7, atol=1e-9)


@DIVIDED
def test_a_beam_as_wide_as_the_paths_finds_them_all_heaviest_first(law: Observation) -> None:
    model, x, data = scene(law, 2, 3, True)
    found = expected(x, model, data, Beam(9, 9))
    whole = expected(x, model, data, Whole())
    np.testing.assert_allclose(found.log_likelihood, whole.log_likelihood, rtol=1e-10)
    assert bool(jnp.all(found.shares[:, :-1] >= found.shares[:, 1:] - 1e-12))
    narrow = expected(x, model, data, Beam(3, 6))  # every prefix is kept: the three heaviest
    heaviest = jnp.sort(model.log_joint(x.value, whole.paths, data), axis=-1)[:, -3:]
    np.testing.assert_allclose(narrow.log_likelihood, jx.logsumexp_last(heaviest), rtol=1e-10)
