"""The prior of the atoms (``clear.prior``) against the quadratic term of the code as it was
(``clean.model.penalty``).  Run: python -m pytest tests -q"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402
from clean import model  # noqa: E402

from clear.prior import GaussianAtoms  # noqa: E402
from scenes import DIMENSION, affine_pair, translation_pair  # noqa: E402

SIZES = pytest.mark.parametrize("sizes", [(3, 2), (2, 3, 2), (1, 1), (3,)])


@SIZES
def test_the_log_prior_is_the_quadratic_term_of_the_code_as_it_was(sizes):
    _, cascade, _ = affine_pair(sizes)
    state = model.State(cascade.atoms, None, None, None)
    assert jnp.allclose(cascade.log_prior, -model.penalty(state), rtol=1e-12)


@SIZES
def test_the_precision_of_the_prior_is_the_dimension(sizes):
    for pair in (affine_pair, translation_pair):
        _, cascade, _ = pair(sizes)
        assert cascade.prior == GaussianAtoms(float(DIMENSION))


def test_a_slot_that_holds_no_atom_has_no_density():
    _, cascade, _ = affine_pair((3, 3))
    level = cascade.levels[0]
    support = level.support.at[1].set(False)
    fewer = type(level)(level.atoms, level.weights, support)
    kept = jnp.sum(jnp.where(support[:, None, None], level.atoms**2, 0.0))
    assert jnp.allclose(cascade.prior.log_density(fewer), -0.5 * DIMENSION * kept, rtol=1e-12)
    filled = fewer.with_atoms(level.atoms.at[1].set(7.0))
    assert jnp.allclose(cascade.prior.log_density(filled), cascade.prior.log_density(fewer))


def test_the_density_of_atoms_of_several_leaves_sums_over_them():
    _, cascade, _ = affine_pair((3,))
    level = cascade.levels[0]
    pair = type(level)((level.atoms[:, :, 0], level.atoms[:, :, 1:]), level.weights, level.support)
    prior = GaussianAtoms(float(DIMENSION))
    assert jnp.allclose(prior.log_density(pair), cascade.prior.log_density(level), rtol=1e-12)
