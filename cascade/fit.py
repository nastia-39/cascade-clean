"""A fit of a drawn scene: the atoms and the weights of a cascade walked from the origin, with
the temperature cooled from hot to that of the data.

    python -m cascade.fit --name "why" --ks 5 5 --equal-weights --atoms 50 --d 15 --sigma 1e-5

The passes of the fit are those of ``cascade.loop``, taken on the device until one is due to
be kept; that one is kept (``cascade.log``), and so on until the annealing says the fit is over
(``cascade.dynamics.annealing``).
"""

import jax.numpy as jnp

from cascade.base import jx
from cascade.base.geometry import Point
from cascade.density.euclidean import Coordinates
from cascade.density.evaluation import Evaluation
from cascade.density.model import Model
from cascade.density.objective import Objective, PriorTerms
from cascade.density.resolved import Resolved
from cascade.density.search import Beam, Whole
from cascade.dynamics.annealing import Annealing, Cooling, Rest
from cascade.dynamics.em_step import EMStep, Pace
from cascade.dynamics.held import Held
from cascade.dynamics.metric import Blocks, Diagonal
from cascade.log import Log
from cascade.loop import Loop
from cascade.record.store import Store
from cascade.scene import Scene
from cascade.settings import Settings

settings = Settings.parsed()
scene, keys = Scene.drawn(settings), settings.keys
cascade, data, eval_data = scene.cascade, scene.data, scene.eval_data
fitted = Model.geometric(settings.fitted, cascade.law, dtype=jnp.float32)
"""The model of the fit: that of the truth, with the levels of the fit."""


def real(value: float) -> jx.Scalar:
    return jx.asarray(value, jnp.float32)


em_step = EMStep(
    Objective(PriorTerms(prior=real(settings.prior), dirichlet=real(settings.dirichlet))),
    Blocks() if settings.blocks else Held() if settings.held else Diagonal(),
    Whole() if settings.all_paths else Beam(settings.paths, settings.width or 2 * settings.paths),
    Pace(caution=real(settings.caution), noise=real(settings.noise)),
)
scored = Beam(settings.paths, 4 * settings.paths)
resolved = (
    Resolved.of(scored, data.values, eval_data.values, jx.fold_key(keys.noise, 1))
    if settings.gaussian
    else None
)
evaluate = Evaluation(scored, (scene.truth, cascade), resolved)
theta = Point(
    Coordinates.centred(settings.fitted, settings.atoms, settings.d, jnp.float32, settings.affine)
)
annealing = Annealing.begun(
    theta,
    keys.walk,
    Cooling(settings.hot * float(cascade.law.wide(data.values)), settings.cold, settings.step),
    Rest(settings.settle, settings.rest, settings.steps, settings.most),
    settings.patience,
)

loop = Loop(fitted, data, eval_data, em_step, evaluate, keys.noise, settings.every, settings.bare)

with Log.opened(Store.default(), settings, scene) as log:
    while annealing.unfinished:
        annealing, theta, info = loop.until_due(annealing, theta)
        log.record(info)
    log.finished(theta, fitted.at(annealing.t), scene, evaluate, annealing)
