"""How the metrics of the walk stand to the Hessian of its objective, and what that is worth.

At one point, with the E-step there held, ``F`` on the paths found is a function of the
coordinates with the Hessian ``H`` (the shares its own: the likelihood, not the function of
the M-step).  For each metric ``G``,

    diagonal   ``cascade.dynamics.metric.Diagonal``
    blocks     ``cascade.dynamics.metric.Blocks``
    whole      ``fisher_common.Whole``: the whole ``D + Σ_n a_n a_nᵀ``
    gauss      ``fisher_common.Gauss``: Gauss–Newton, ``D + Σ_n Σ_κ r_κ J_κᵀJ_κ / t`` (small scenes)

this reports

    along the step    with ``u = (dF)^#``: ``dF(u) / N``, the fall of ``F`` per datum and unit
                      of ``c`` to first order; ``ρ = uᵀHu / uᵀGu``, so that ``c = 1 / ρ`` is
                      the best step along ``u``; and the fall that step promises
    the range         the largest and the smallest ``λ`` with ``H v = λ G v`` (Lanczos on
                      ``H G⁻¹`` in the product of ``G⁻¹``): a step is stable for
                      ``c < 2 / λ_max``, and a direction of ``λ`` is forgotten in
                      ``1 / (c λ)`` steps
    the spectrum      (``--dense``) every ``λ``, by the matrices themselves
    descent           ``F / N`` along steps without noise, the E-step found anew before each,
                      at fixed ``c`` and at the measured ``c = κ / ρ`` (one product by ``H``
                      a step), with the time of a step

    python -m cascade.studies.fisher_metric_study --d 8 --ks 8 8 8 --n 1000 --t 1e-3 --dense
    (from cascade-clean)
"""

import argparse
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
ap.add_argument("--snapshot", help="start from this snapshot of a recorded run (.npz)")
ap.add_argument("--scene", help="with --snapshot: the scene.npz of the run")
ap.add_argument("--dirichlet", type=float, default=1.0)
ap.add_argument("--double", action="store_true", help="float64 (default: float32, as the runs)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--metrics", nargs="+", default=["diagonal", "blocks", "whole"])
ap.add_argument(
    "--settle",
    type=int,
    default=0,
    help="first take this many steps with noise (diagonal, c = 0.1)",
)
ap.add_argument(
    "--lanczos", type=int, default=60, help="products by H for the range; 0: leave it out"
)
ap.add_argument("--dense", action="store_true", help="every λ, from the matrices")
ap.add_argument("--descent", type=int, default=0, help="steps without noise to take in each metric")
ap.add_argument("--caution", type=float, nargs="*", default=[0.1, 0.3, 1.0])
ap.add_argument("--measured", type=float, nargs="*", default=[1.0], help="κ: descent at c = κ / ρ")
ap.add_argument("--most", type=float, default=10.0, help="the measured c is at most this")
args = ap.parse_args()

from cascade.base import jx  # noqa: E402

if args.double:
    jx.double_precision()

from collections.abc import Callable  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import Array  # noqa: E402
from jaxtyping import PRNGKeyArray  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from cascade.base.geometry import Cotangent, Point  # noqa: E402
from cascade.density.euclidean import Coordinates  # noqa: E402
from cascade.density.expectation import Expected, expected  # noqa: E402
from cascade.density.objective import Objective, PriorTerms  # noqa: E402
from cascade.density.search import Beam  # noqa: E402
from cascade.dynamics.em_step import EMStep, Pace  # noqa: E402
from cascade.dynamics.metric import Blocks, Diagonal  # noqa: E402
from cascade.studies.fisher_common import (  # noqa: E402
    Gauss,
    Studied,
    StudiedAt,
    Whole,
    drawn_scene,
    recorded_scene,
)

real = jnp.float64 if args.double else jnp.float32
if args.snapshot:
    model, start, data = recorded_scene(
        args.snapshot, args.scene, args.t, args.sigma, args.seed, real
    )
else:
    model, start, data = drawn_scene(args.d, args.ks, args.n, args.t, args.away, args.seed, real)
count = data.shape[0]
search = Beam(args.paths, 2 * args.paths)
objective = Objective(PriorTerms(prior=1.0, dirichlet=args.dirichlet))
every: dict[str, Studied] = {
    "diagonal": Diagonal(),
    "blocks": Blocks(),
    "whole": Whole(),
    "gauss": Gauss(),
}
metrics: dict[str, Studied] = {name: every[name] for name in args.metrics}
flat_start, shaped = jx.ravel(start.value)
size = flat_start.shape[0]
print(f"device {jx.device_name()}, {'float64' if args.double else 'float32'}; N {count}, d {data.shape[1]}, "
      f"{len(start.value.levels)} levels, {size} coordinates; t {args.t:g}, {args.paths} paths a datum")  # fmt: skip


@jx.compiled
def e_step(x: Point[Coordinates]) -> Expected:
    return expected(x, model, data, search)


@jx.compiled
def potential(x: Point[Coordinates], found: Expected) -> jx.Scalar:
    return objective.potential(x, model, found)


if args.settle:
    pace = Pace(caution=jx.asarray(0.1, real), noise=jx.asarray(1.0, real))

    @jx.compiled
    def settled(x: Point[Coordinates]) -> tuple[Point[Coordinates], Array]:
        step = EMStep(objective, Diagonal(), search, pace)

        def stepped(
            point: Point[Coordinates], key: PRNGKeyArray
        ) -> tuple[Point[Coordinates], Array]:
            after, info = step(point, model, data, key)
            return after, info.potential

        return jx.scan(stepped, x, jx.split_key(jx.key(args.seed + 1), args.settle))

    start, trace = settled(start)
    flat_start = jx.ravel(start.value)[0]
    print(f"after {args.settle} steps with noise (diagonal, c = 0.1): F / N {float(trace[0]) / count:.4f} → {float(trace[-1]) / count:.4f}")  # fmt: skip


# ------------------------------------------------------------------- F, dF and H at a point
def likelihood(vector: Array, found: Expected) -> jx.Scalar:
    """``F`` on the paths of ``found`` with the shares its own, of the coordinates as a vector."""
    held = shaped(vector)
    return -jnp.sum(jx.logsumexp_last(model.log_joint(held, found.paths, data))) - objective.log_priors(held)  # fmt: skip


def bent(vector: Array, found: Expected, along: Array) -> Array:
    """``H`` of ``along`` at ``vector``: forward mode over the partials of ``likelihood``."""

    def sloped(at: Array) -> Array:
        return jx.grad(likelihood)(at, found)

    return jx.jvp(sloped, vector, along)[1]


def builder(fisher: Studied) -> Callable[[Point[Coordinates], Expected], StudiedAt]:
    """The compiled map of a point and its E-step to the metric ``fisher`` there."""

    @jx.compiled
    def build(x: Point[Coordinates], found: Expected) -> StudiedAt:
        return fisher.at(x, model, found, data, objective.priors)

    return build


@jx.compiled
def sharp(metric: StudiedAt, vector: Array) -> Array:
    return jx.ravel(metric.sharp(Cotangent(shaped(vector))).value)[0]


slope = jx.compiled(jx.grad(likelihood))
curved = jx.compiled(bent)
built = {name: builder(fisher) for name, fisher in metrics.items()}


def ranged(
    curve: Callable[[Array], Array], raise_: Callable[[Array], Array], first: Array, products: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The Ritz values of ``H G⁻¹`` after ``products`` steps of Lanczos from ``first``, in
    the product ``⟨ξ, η⟩ = ξ·G⁻¹η`` in which it is symmetric; every vector kept and the new
    one made orthogonal to all.  Also the tangent ``v`` of the largest, ``H v = λ G v``."""
    covectors: list[NDArray[np.float64]] = []
    tangents: list[NDArray[np.float64]] = []
    diagonal: list[float] = []
    beside: list[float] = []
    xi = np.asarray(first, np.float64)
    risen = np.asarray(raise_(jx.asarray(xi, real)), np.float64)
    length = float(np.sqrt(xi @ risen))
    covectors.append(xi / length)
    tangents.append(risen / length)
    for _ in range(products):
        new = np.asarray(curve(jx.asarray(tangents[-1], real)), np.float64)
        diagonal.append(float(new @ tangents[-1]))
        for _ in range(2):
            for xi, risen in zip(covectors, tangents, strict=True):
                new = new - (new @ risen) * xi
        risen = np.asarray(raise_(jx.asarray(new, real)), np.float64)
        length = float(np.sqrt(max(float(new @ risen), 0.0)))
        if length < 1e-9 * abs(diagonal[0]):
            break
        beside.append(length)
        covectors.append(new / length)
        tangents.append(risen / length)
    order = len(diagonal)
    table = np.diag(diagonal) + np.diag(beside[: order - 1], 1) + np.diag(beside[: order - 1], -1)
    values, vectors = np.linalg.eigh(table)
    return values, np.stack(tangents[:order], axis=1) @ vectors[:, -1]


def labels() -> list[tuple[str, slice]]:
    """Where the coordinates of every level are in the vector: its ``b``, ``A`` and logits."""
    named: list[tuple[str, slice]] = []
    place = 0
    for index, level in enumerate(start.value.levels):
        leaves = jx.tree_leaves(level)
        names = ["b", "z"] if len(leaves) == 2 else ["b", "A", "z"]
        for name, leaf in zip(names, leaves, strict=True):
            named.append((f"{name}{index}", slice(place, place + leaf.size)))
            place += leaf.size
    return named


found = e_step(start)
xi = slope(flat_start, found)
metric_at = {name: built[name](start, found) for name in metrics}

print("\nalong the step u = (dF)^#:")
print(f"  {'':9s} {'dF(u) / N':>11s} {'ρ = uHu/uGu':>12s} {'c = 1/ρ':>9s} {'fall / N at it':>15s}")
for name in metrics:
    u = sharp(metric_at[name], xi)
    first, second = float(xi @ u), float(u @ curved(flat_start, found, u))
    rho = second / first
    print(f"  {name:9s} {first / count:11.4f} {rho:12.4f} {1 / rho:9.4f} {first / (2 * rho * count):15.4f}")  # fmt: skip

if args.lanczos:
    print(f"\nthe range of λ, H v = λ G v ({args.lanczos} products by H):")
    probe = jx.normal(jx.key(args.seed + 3), (size,), real)

    def curve(along: Array) -> Array:
        return curved(flat_start, found, along)

    def raiser(metric: StudiedAt) -> Callable[[Array], Array]:
        def raised(vector: Array) -> Array:
            return sharp(metric, vector)

        return raised

    for name in metrics:
        values, top = ranged(curve, raiser(metric_at[name]), probe, args.lanczos)
        print(f"  {name:9s} λ_max {values[-1]:10.4f}   stable for c < {2 / values[-1]:7.4f}   λ_min {values[0]:10.4f}   next below λ_max {values[-2]:.3f} {values[-3]:.3f}")  # fmt: skip
        parts = sorted(((float(np.sum(top[where] ** 2) / np.sum(top**2)), label) for label, where in labels()), reverse=True)  # fmt: skip
        most = np.sort(top**2)[::-1] / np.sum(top**2)
        print("            its direction: " + ", ".join(f"{label} {part:.2f}" for part, label in parts[:4]) + f"; the 10 largest coordinates hold {np.sum(most[:10]):.2f}")  # fmt: skip

if args.dense:
    print("\nevery λ, H v = λ G v:")
    places = jx.arange(size)

    def basis(place: Array) -> Array:
        return jx.zeros((size,), real).at[place].set(1.0)

    @jx.compiled
    def whole_hessian(found: Expected) -> Array:
        def column(place: Array) -> Array:
            return curved(flat_start, found, basis(place))

        return jx.mapped(column, places, 128)

    @jx.compiled
    def whole_inverse(metric: StudiedAt) -> Array:
        def column(place: Array) -> Array:
            return sharp(metric, basis(place))

        return jx.mapped(column, places, 128)

    hessian = whole_hessian(found)
    hessian = 0.5 * (hessian + hessian.T)
    marks = [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]
    print(f"  {'':9s} " + " ".join(f"{f'{100 * mark:g}%':>10s}" for mark in marks) + f" {'λ < 0':>7s} {'λ_max / median':>15s}")  # fmt: skip
    for name in ["none", *metrics]:
        if name == "none":
            values = np.asarray(jx.eigenvalues(hessian))
        else:
            inverse = whole_inverse(metric_at[name])
            root = jx.cholesky(0.5 * (inverse + inverse.T))
            values = np.asarray(jx.eigenvalues(root.T @ hessian @ root))
        shown = " ".join(f"{np.quantile(values, mark):10.4g}" for mark in marks)
        print(f"  {name:9s} {shown} {int(np.sum(values < 0)):7d} {values[-1] / np.median(values):15.1f}")  # fmt: skip

# -------------------------------------------------------------------------------- descent
if args.descent:
    shown_steps = sorted({step for step in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if step < args.descent} | {args.descent})  # fmt: skip
    print("\ndescent without noise, F / N after the steps " + ", ".join(map(str, shown_steps)) + "; then ms a step, and the c taken (least, median, most)")  # fmt: skip

    def mover(
        fisher: Studied,
    ) -> Callable[[Point[Coordinates], Expected, Array], Point[Coordinates]]:
        @jx.compiled
        def move(x: Point[Coordinates], found: Expected, caution: Array) -> Point[Coordinates]:
            pace = Pace(caution=caution, noise=jx.asarray(0.0, real))
            return EMStep(objective, fisher, search, pace).moved(x, model, found, data, jx.key(0))[
                0
            ]

        return move

    def measure(
        fisher: Studied,
    ) -> Callable[[Point[Coordinates], Expected, Array, Array], Array]:
        @jx.compiled
        def measured(x: Point[Coordinates], found: Expected, factor: Array, most: Array) -> Array:
            """``κ / ρ`` along the step at ``x``, no more than ``most``; ``most`` where
            ``uᵀHu`` is not positive."""
            vector = jx.ravel(x.value)[0]
            xi = jx.grad(likelihood)(vector, found)
            metric = fisher.at(x, model, found, data, objective.priors)
            u = jx.ravel(metric.sharp(Cotangent(shaped(xi))).value)[0]
            second = u @ bent(vector, found, u)
            return jnp.where(second > 0, jnp.minimum(factor * (xi @ u) / second, most), most)

        return measured

    for name, fisher in metrics.items():
        move, measured = mover(fisher), measure(fisher)
        plans: list[tuple[str, float | None, float | None]] = [
            *((f"c = {c:g}", c, None) for c in args.caution),
            *((f"c = {k:g}/ρ", None, k) for k in args.measured),
        ]
        for label, fixed, factor in plans:
            x = start
            falls: list[float] = []
            taken: list[float] = []
            began = 0.0
            for step in range(args.descent + 1):
                if step == 1:
                    began = time.perf_counter()  # the first step compiles
                seen = e_step(x)
                falls.append(float(potential(x, seen)) / count)
                if not np.isfinite(falls[-1]) or step == args.descent:
                    break
                caution = jx.asarray(fixed, real) if factor is None else measured(x, seen, jx.asarray(factor, real), jx.asarray(args.most, real))  # fmt: skip
                taken.append(float(caution))
                x = move(x, seen, caution)
            lap = 1e3 * (time.perf_counter() - began) / max(len(falls) - 2, 1)
            row = "  ".join(
                f"{falls[step]:10.4f}" if step < len(falls) else f"{'—':>10s}"
                for step in shown_steps
            )
            print(f"  {name:9s} {label:10s} {row}   {lap:7.1f} ms   c {min(taken):.3g} {np.median(taken):.3g} {max(taken):.3g}")  # fmt: skip
