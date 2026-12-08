"""The move of a step (``langevin.walk.moved``: everything after the E-step) in three metrics,

    diagonal   ``langevin.metric.Diagonal``: ``Σ_n a_n²`` of every coordinate, as the runs use
    blocks     ``langevin.metric.Blocks``: for every row of an atom the whole ``Σ_n a_n a_nᵀ``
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

    python langevin/scripts/fisher_metric_comparison.py --d 8 --ks 8 8 8 --n 1000 --t 1e-3
    (from cascade-clean/src)
"""

import argparse
import statistics
import sys
import time

sys.path[:0] = ["."]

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

import jax  # noqa: E402

if args.double:
    jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from langevin import jx  # noqa: E402
from langevin.euclidean import AffineMaps, Coordinates, Level, Logits, Shifts  # noqa: E402
from langevin.expectation import expected  # noqa: E402
from langevin.gaussian import Gaussian  # noqa: E402
from langevin.geometry import Cotangent, Frozen, Point, Tangent  # noqa: E402
from langevin.index import Paths  # noqa: E402
from langevin.metric import Blocks, Diagonal  # noqa: E402
from langevin.model import Model  # noqa: E402
from langevin.objective import Objective, PriorTerms  # noqa: E402
from langevin.riemannian import differential  # noqa: E402
from langevin.search import Beam  # noqa: E402
from langevin.walk import Pace, begun, moved  # noqa: E402

real = jnp.float64 if args.double else jnp.float32


# ----------------------------------------------------------------------- the exact metric
class DenseMetric(Frozen):
    """The whole matrix ``G`` over all the coordinates, held by its inverse."""

    inverse: jax.Array
    like: Coordinates

    def sharp(self, xi: Cotangent[Coordinates]) -> Tangent[Coordinates]:
        flat, shaped = jx.ravel(xi.value)
        return Tangent(shaped(self.inverse @ flat))

    def cometric(self) -> Coordinates:
        return jx.ravel(self.like)[1](jnp.diagonal(self.inverse))

    def divergence(self) -> Tangent[Coordinates]:
        """Not worked out: the steps here are without noise, which do not take it."""
        return Tangent(self.like.zeros())

    def noise(self, key) -> Tangent[Coordinates]:
        return Tangent(self.like.zeros())


class Dense(Frozen):
    """``G = (the priors' diagonal) + Σ_n a_n a_nᵀ``, ``a_n`` the partials of ``log p(y_n)``
    over the paths of ``found`` in every coordinate."""

    def at(self, x, model, found, batch, priors) -> DenseMetric:
        flat, shaped = jx.ravel(x.value)

        def log_p(vector):
            return jx.logsumexp_last(model.log_joint(shaped(vector), found.paths, batch))

        scores = jax.jacrev(log_p)(flat)  # (N, m)
        prior = jx.ravel(priors.form(x).weight)[0]
        whole = scores.T @ scores + jnp.diag(prior)
        return DenseMetric(jnp.linalg.inv(whole), x.value)


# ------------------------------------------------------------------------------ the point
def drawn_scene():
    """A truth of the prior under the affine rule with equal weights, data drawn from it, and
    the point: the truth with every coordinate of its atoms moved."""
    rng = np.random.default_rng(args.seed)
    d, depth = args.d, len(args.ks)
    model = Model.geometric(depth, args.t, dtype=real)

    def level(index: int, atoms: int, off: float) -> Level:
        b = rng.normal(size=(atoms, d)) / np.sqrt(d)
        a = rng.normal(size=(atoms, d, d)) / np.sqrt(d)
        b = b + off * rng.normal(size=b.shape) / np.sqrt(d)
        a = a + off * rng.normal(size=a.shape) / np.sqrt(d)
        held = Shifts(jnp.asarray(b, real)) if index == 0 else AffineMaps(jnp.asarray(b, real), jnp.asarray(a, real))  # fmt: skip
        return Level(held, Logits(jnp.full((atoms,), -np.log(atoms), real)))

    state = rng.bit_generator.state
    truth = Coordinates(tuple(level(i, k, 0.0) for i, k in enumerate(args.ks)))
    rng.bit_generator.state = state  # the same draws, then moved
    start = Coordinates(tuple(level(i, k, args.away) for i, k in enumerate(args.ks)))
    paths = Paths(jnp.asarray(np.stack([rng.integers(0, k, args.n) for k in args.ks], axis=-1)))
    ends = model.reached(truth, paths).endpoint
    data = ends + np.sqrt(args.t) * jnp.asarray(rng.normal(size=ends.shape), real)
    return model, Point(start), data


def recorded_scene():
    """The point of a snapshot of a recorded run, and the data its walk saw at ``--t``."""
    scene, held = np.load(args.scene), np.load(args.snapshot)
    scales, data = scene["scales"], jnp.asarray(scene["data"], real)
    d, sigma2 = data.shape[1], args.sigma**2
    blur = jax.random.normal(jax.random.key(args.seed + 7), data.shape, jnp.float32)
    data = data + np.sqrt(max(args.t - sigma2, 0.0)) * blur.astype(real)

    def level(index: int) -> Level:
        atoms, weights = held[f"atoms_{index}"], held[f"weights_{index}"]
        b = jnp.asarray(atoms[:, :d], real)
        turns = jnp.asarray(atoms[:, d:].reshape(len(atoms), d, d), real)
        logits = Logits(jnp.asarray(np.log(np.maximum(weights, 1e-35)), real))
        return Level(Shifts(b) if index == 0 else AffineMaps(b, turns), logits)

    levels = tuple(level(index) for index in range(len(scales)))
    return Model(jnp.asarray(scales, real), Gaussian(jnp.asarray(args.t, real))), Point(Coordinates(levels)), data  # fmt: skip


model, start, data = recorded_scene() if args.snapshot else drawn_scene()
count = data.shape[0]
room = max(level.atoms.count for level in start.value.levels)
search = Beam(args.paths, 2 * args.paths)
objective = Objective(PriorTerms(prior=1.0, dirichlet=args.dirichlet))
metrics = {"diagonal": Diagonal(), "blocks": Blocks()} | (
    {} if args.no_exact else {"exact": Dense()}
)
size = sum(leaf.size for leaf in jx.tree_leaves(start.value))
print(f"device {jax.devices()[0]}, {'float64' if args.double else 'float32'}; N {count}, d {data.shape[1]}, "
      f"{len(start.value.levels)} levels of up to {room} atoms, {size} coordinates; t {args.t:g}, {args.paths} paths a datum")  # fmt: skip

e_step = jax.jit(lambda x: expected(x, model, data, search))
potential = jax.jit(lambda x, found: objective.potential(x, model, found))


def mover(fisher, caution: float):
    pace = Pace(caution=jnp.asarray(caution, real), noise=jnp.asarray(0.0, real))
    return jax.jit(
        lambda x, found: (
            moved(begun(x), model, found, data, jx.key(0), objective, pace, fisher).point
        )
    )


# ------------------------------------------------------------------------------- accuracy
found = e_step(start)
xi = differential(lambda held: objective(held, model, found, data), start)[1]
flat_xi = jx.ravel(xi.value)[0]
risen = {
    name: jx.ravel(jax.jit(lambda fisher=fisher: fisher.at(start, model, found, data, objective.priors).sharp(xi).value)())[0]
    for name, fisher in metrics.items()
}  # fmt: skip
if "exact" in risen:
    dense = jax.jit(lambda: Dense().at(start, model, found, data, objective.priors).inverse)()
    whole = jnp.linalg.inv(dense)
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
        move, x, values = mover(fisher, caution), start, []
        for _ in range(args.steps + 1):
            seen = e_step(x)
            values.append(float(potential(x, seen)) / count)
            x = move(x, seen)
        print(f"  {name:9s} " + "  ".join(f"{value:11.4f}" for value in values))

# ----------------------------------------------------------------------------------- time
print("\ntime of the compiled move (everything after the E-step), median of 10 calls:")
for name, fisher in metrics.items():
    move = mover(fisher, 0.1)
    jax.block_until_ready(move(start, found))
    laps = []
    for _ in range(10 if name != "exact" else 3):
        began = time.perf_counter()
        jax.block_until_ready(move(start, found))
        laps.append(time.perf_counter() - began)
    print(f"  {name:9s} {1e3 * statistics.median(laps):9.2f} ms")
began = time.perf_counter()
jax.block_until_ready(e_step(start))
print(f"  (the E-step {1e3 * (time.perf_counter() - began):9.2f} ms)")
_ = eqx
