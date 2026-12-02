"""What the type checker must refuse.

Every line marked ``# pyright: ignore[...]`` below is an error on purpose.  The project sets
``reportUnnecessaryTypeIgnoreComment``, so if one of them ever type-checks, the ignore that
suppresses nothing is reported and ``pyright`` fails.  Nothing here is run: the functions
exist to be checked.
"""

from __future__ import annotations

from jax import Array

from clear.cascade import Cascade
from clear.geometry import Cotangent, Point, Tangent
from clear.jx import Scalar
from clear.measure import AtomicMeasure
from clear.metric import Flat, differential, moved
from clear.observation import Gaussian
from clear.rule import Affine, Rule, Translation


def a_tangent_is_not_a_state(rule: Translation, move: Tangent[Array], atom: Array) -> None:
    rule.increment(move, atom)  # pyright: ignore[reportArgumentType]


def a_covector_is_not_a_tangent(covector: Cotangent[Array]) -> Tangent[Array]:
    return covector  # pyright: ignore[reportReturnType]


def an_increment_is_not_a_state(rule: Affine, state: Point[Array], atom: Array) -> Point[Array]:
    return rule.increment(state, atom)  # pyright: ignore[reportReturnType]


def a_rule_takes_its_own_atoms(
    levels: tuple[AtomicMeasure[tuple[Array, Array]], ...], rule: Rule[Array], scales: Array
) -> None:
    Cascade(levels, rule, Gaussian(1.0), scales)  # pyright: ignore[reportArgumentType]


def a_datum_has_the_type_of_the_observation(
    cascade: Cascade[Array, Array], path: Array, datum: tuple[Array, Array]
) -> None:
    cascade.log_joint(datum, path)  # pyright: ignore[reportArgumentType]


def the_partials_are_not_a_direction(x: Point[Array]) -> Point[Array]:
    def value(coordinates: Array) -> Scalar:
        return coordinates.sum()

    return moved(x, differential(value, x)[1])  # pyright: ignore[reportArgumentType]


def a_metric_raises_a_covector_only(x: Point[Array], u: Tangent[Array]) -> Tangent[Array]:
    return Flat[Array]().sharp(x, u)  # pyright: ignore[reportArgumentType]


def test_nothing_here_is_run() -> None:
    """The checks of this file are pyright's."""
