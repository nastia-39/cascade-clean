"""Langevin dynamics of the atoms and the weights of a cascade with a fixed support: a
variation of the clean room's algorithm, not part of its derivation (``CLAUDE.md`` §4 and
``ALGORITHM.md`` describe that algorithm; ``WALK.md`` describes this one).

    index          what levels and atoms are numbered by, and the structures so numbered
    euclidean      the coordinates of a point, and the rule ``φ``
    observation    how an endpoint is seen: the law of a datum at a temperature, and the
                   data of a colder law made data of it
    gaussian       the Gaussian law, ``y = x + √t ξ``
    counts         the laws of a count: Poisson, negative binomial, binomial
    gamma          the Gamma law
    model          the cascade as a density: the scales, how an endpoint is seen, the states
                   along a path
    search         which paths a datum has
    expectation    the E-step: the paths of every datum and their shares
    objective      ``F``, with the weights of its priors
    metric         the metric at a point: the form of the priors and that of the data
    walk           one step, a block of steps, and whether the walk is at rest
    annealing      a fit: the walk settled at every ``t`` of a cooling
    run            a fit of a drawn scene, scored and recorded

    stiffness      how stiff the function is at a point: what bounds the step
    transport      the transport distance of a fit from the truth
    store          the fits kept: the runs and the experiments in ``runs/runs.db``, the
                   arrays of every fit beside it
    labels         what the settings of a run say of its scene and its method
    frames         the fits kept of a run, read back for the animation
    pages          the pages of the dashboard, as HTML
    dashboard      the server of those pages

and beneath them

    jx             the typed boundary to JAX
    geometry       points, tangents and covectors as three types
    riemannian     a metric at a point, diagonal or in blocks

``test_walk.py``, ``test_observation.py`` and ``test_store.py`` hold the checks;
``scripts`` holds the studies of the metric.

**Numerical only.**  The products of float32 matrices are set to full precision, and the
memory of the GPU is not taken ahead of its use, wherever this package is imported
(``cascade.jx``).
"""
