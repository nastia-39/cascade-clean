"""Langevin dynamics of the atoms and the weights of a cascade with a fixed support: a
variation of the clean room's algorithm, not part of its derivation (``CLAUDE.md`` §4 and
``ALGORITHM.md`` describe the algorithm; ``LANGEVIN.md`` describes this one).

    index          what levels and atoms are numbered by, and the structures so numbered
    euclidean      the coordinates of a point, and the rule ``φ``
    model          the cascade as a density: the scales, ``t``, the states along a path
    search         which paths a datum has
    expectation    the E-step: the paths of every datum and their shares
    objective      ``F``, with the weights of its priors
    metric         the metric at a point: the form of the priors and that of the data
    walk           one step, a block of steps, and whether the walk is at rest
    annealing      a fit: the walk settled at every ``t`` of a cooling
    run            a fit of a drawn scene, scored and recorded

``test_langevin.py`` holds the checks."""
