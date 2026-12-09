"""The move of a step (``cascade.dynamics.em_step.EMStep.moved``: everything after the E-step) in three metrics,

    diagonal   ``cascade.dynamics.metric.Diagonal``: ``Σ_n a_n²`` of every coordinate, as the runs use
    blocks     ``cascade.dynamics.metric.Blocks``: for every row of an atom the whole ``Σ_n a_n a_nᵀ``
    exact      the whole matrix ``Σ_n a_n a_nᵀ`` over all the coordinates at once, by automatic
               differentiation and a dense solve: here only, as the reference

each with the same priors.  From one point and one set of data, a few steps without noise are
taken in each (``x ← R(x − c (dF)^#)``, the E-step found anew before each), and reported are

    accuracy   at the first point, the direction ``(dF)^#`` of a metric against the exact one:
               the cosine between them in the exact metric, and what part of the fall of ``F``
               the exact direction promises to first order the direction gets
    progress   ``F`` per datum after each step
    time       of the compiled move, the median of several calls after the first

The point is the truth with its atoms moved (the default), or a snapshot of a recorded run
(``--snapshot``, with ``--scene`` the ``scene.npz`` beside it and ``--t`` its temperature).

    python -m cascade.studies.fisher_metric_comparison --d 8 --ks 8 8 8 --n 1000 --t 1e-3
    (from cascade-clean)
"""

import argparse
import statistics
import time

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=8)
ap.add_argument("--ks", type=int, nargs="+", default=[8, 8, 8])
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--sigma", type=float, default=1e-5)
ap.add_argument("--t", type=float, default=1e-3, help="the temperature of the steps")
ap.add_argument(
    "--away",
    type=float,
    default=0.3,
    help="how far the atoms are moved from the truth, in their own size",
)
ap.add_argument("--paths", type=int, default=16)
ap.add_argument("--caution", type=float, nargs="+", default=[0.1, 1.0])
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--snapshot", help="start from this snapshot of a recorded run (.npz)")
ap.add_argument("--scene", help="with --snapshot: the scene.npz of the run")
ap.add_argument("--dirichlet", type=float, default=1.0)
ap.add_argument("--no-exact", action="store_true", help="leave the exact metric out")
ap.add_argument("--double", action="store_true", help="float64 (default: float32, as the runs)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

from cascade.base import jx  # noqa: E402

if args.double:
    jx.double_precision()

from collections.abc import Callable  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import Array  # noqa: E402
from jaxtyping import PRNGKeyArray  # noqa: E402

from cascade.base.geometry import Cotangent, Frozen, Point, Tangent  # noqa: E402
from cascade.base.riemannian import differential  # noqa: E402
from cascade.density.euclidean import Coordinates  # noqa: E402
from cascade.density.expectation import Expected, expected  # noqa: E402
from cascade.density.model import Model  # noqa: E402
from cascade.density.objective import Objective, PriorTerms  # noqa: E402
from cascade.density.search import Beam  # noqa: E402
from cascade.dynamics.em_step import EMStep, Pace  # noqa: E402
from cascade.dynamics.metric import Blocks, Diagonal  # noqa: E402
from cascade.studies.fisher_common import drawn_scene, recorded_scene  # noqa: E402

real = jnp.float64 if args.double else jnp.float32


# ----------------------------------------------------------------------- the exact metric
class DenseMetric(Frozen):
    """The whole matrix ``G`` over all the coordinates, held by its inverse."""

    inverse: Array
    like: Coordinates

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        flat, shaped = jx.ravel(xi.value)
        return Tangent(shaped(self.inverse @ flat))

    def cometric(self) -> Coordinates:
        return jx.ravel(self.like)[1](jx.diagonal(self.inverse))

    def divergence(self) -> Tangent[Coordinates]:
        """Not worked out: the steps here are without noise, which do not take it."""
        return Tangent(self.like.zeros())

    def noise(self, key: PRNGKeyArray) -> Tangent[Coordinates]:
        return Tangent(self.like.zeros())


class Dense(Frozen):
    """``G = (the priors' diagonal) + Σ_n a_n a_nᵀ``, ``a_n`` the partials of ``log p(y_n)``
    over the paths of ``found`` in every coordinate."""

    def at(
        self, x: Point[Coordinates], model: Model, found: Expected, batch: Array, priors: PriorTerms
    ) -> DenseMetric:
        flat, shaped = jx.ravel(x.value)

        def log_p(vector: Array) -> Array:
            return jx.logsumexp_last(model.log_joint(shaped(vector), found.paths, batch))

        scores = jx.jacobian_reverse(log_p)(flat)  # (N, m)
        prior = jx.ravel(priors.form(x).weight)[0]
        whole = scores.T @ scores + jnp.diag(prior)
        return DenseMetric(jx.inverse(whole), x.value)


type Compared = Diagonal | Blocks | Dense
"""A metric of this comparison."""

# ------------------------------------------------------------------------------ the point
if args.snapshot:
    model, start, data = recorded_scene(
        args.snapshot, args.scene, args.t, args.sigma, args.seed, real
    )
else:
    model, start, data = drawn_scene(args.d, args.ks, args.n, args.t, args.away, args.seed, real)
count = data.shape[0]
room = max(level.atoms.count for level in start.value.levels)
search = Beam(args.paths, 2 * args.paths)
objective = Objective(PriorTerms(prior=1.0, dirichlet=args.dirichlet))
metrics: dict[str, Compared] = {"diagonal": Diagonal(), "blocks": Blocks()}
if not args.no_exact:
    metrics["exact"] = Dense()
size = sum(leaf.size for leaf in jx.tree_leaves(start.value))
print(f"device {jx.device_name()}, {'float64' if args.double else 'float32'}; N {count}, d {data.shape[1]}, "
      f"{len(start.value.levels)} levels of up to {room} atoms, {size} coordinates; t {args.t:g}, {args.paths} paths a datum")  # fmt: skip


@jx.compiled
def e_step(x: Point[Coordinates]) -> Expected:
    return expected(x, model, data, search)


@jx.compiled
def potential(x: Point[Coordinates], found: Expected) -> jx.Scalar:
    return objective.potential(x, model, found)


def mover(
    fisher: Compared, caution: float
) -> Callable[[Point[Coordinates], Expected], Point[Coordinates]]:
    pace = Pace(caution=jx.asarray(caution, real), noise=jx.asarray(0.0, real))

    @jx.compiled
    def move(x: Point[Coordinates], found: Expected) -> Point[Coordinates]:
        return EMStep(objective, fisher, search, pace).moved(x, model, found, data, jx.key(0))[0]

    return move


# ------------------------------------------------------------------------------- accuracy
found = e_step(start)


def held(coordinates: Coordinates) -> jx.Scalar:
    return objective(coordinates, model, found, data)


xi = differential(held, start)[1]
flat_xi = jx.ravel(xi.value)[0]


def raised(fisher: Compared) -> Array:
    """``(dF)^#`` at the first point in the metric ``fisher``, as a vector."""

    @jx.compiled
    def risen() -> Coordinates:
        return fisher.at(start, model, found, data, objective.priors).sharp(xi).value

    return jx.ravel(risen())[0]


@jx.compiled
def exact_inverse() -> Array:
    return Dense().at(start, model, found, data, objective.priors).inverse


risen = {name: raised(fisher) for name, fisher in metrics.items()}
if "exact" in risen:
    whole = jx.inverse(exact_inverse())
    best = float(flat_xi @ risen["exact"])
    print("\naccuracy at the first point, against the exact direction (in the exact metric):")
    for name, u in risen.items():
        along = float(flat_xi @ u)
        length = float(u @ whole @ u)
        cosine = along / np.sqrt(length * best)
        # the fall of the quadratic model along u with the best step along it, over the exact fall
        print(f"  {name:9s} cosine {cosine:6.3f}   part of the exact fall, with the best step along it {cosine**2:6.3f}   "
              f"with the step as taken (c = 1) {(2 * along - length) / best:8.3f}")  # fmt: skip

# ------------------------------------------------------------------------------- progress
for caution in args.caution:
    print(f"\nprogress, c = {caution:g}: F / N after each step (the E-step found anew)")
    for name, fisher in metrics.items():
        move, x = mover(fisher, caution), start
        values: list[float] = []
        for _ in range(args.steps + 1):
            seen = e_step(x)
            values.append(float(potential(x, seen)) / count)
            x = move(x, seen)
        print(f"  {name:9s} " + "  ".join(f"{value:11.4f}" for value in values))

# ----------------------------------------------------------------------------------- time
print("\ntime of the compiled move (everything after the E-step), median of 10 calls:")
for name, fisher in metrics.items():
    move = mover(fisher, 0.1)
    jx.ready(move(start, found))
    laps: list[float] = []
    for _ in range(10 if name != "exact" else 3):
        began = time.perf_counter()
        jx.ready(move(start, found))
        laps.append(time.perf_counter() - began)
    print(f"  {name:9s} {1e3 * statistics.median(laps):9.2f} ms")
began = time.perf_counter()
jx.ready(e_step(start))
print(f"  (the E-step {1e3 * (time.perf_counter() - began):9.2f} ms)")
