"""A fit of a drawn scene: the atoms and the weights of a cascade walked from the origin, with
the temperature cooled from hot to that of the data.

    python -m cascade.fit --name "why" --ks 5 5 --equal-weights --atoms 50 --d 15 --sigma 1e-5

The fit is that of ``cascade.annealed``, from every atom at the origin at the hottest
temperature.
"""

import jax.numpy as jnp

from cascade.annealed import Annealed
from cascade.base.geometry import Point
from cascade.density.euclidean import Coordinates
from cascade.record.store import Store
from cascade.scene import Scene
from cascade.settings import Settings

settings = Settings.parsed()
annealed = Annealed(settings, Scene.drawn(settings), Store.default())
annealed(
    Point(
        Coordinates.centred(
            settings.fitted, settings.atoms, settings.d, jnp.float32, settings.affine
        )
    ),
    annealed.hottest,
)
