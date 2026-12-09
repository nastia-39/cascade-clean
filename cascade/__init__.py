"""Langevin dynamics of the atoms and the weights of a cascade with a fixed support: a
variation of the clean room's algorithm, not part of its derivation (``CLAUDE.md`` §4 and
``ALGORITHM.md`` describe that algorithm; ``WALK.md`` describes this one).

    base/          the typed ground
        jx             the typed boundary to JAX
        geometry       points, tangents and covectors as three types
        riemannian     a metric at a point, diagonal or in blocks
        index          what levels and atoms are numbered by, and the structures so numbered

    laws/          how an endpoint is seen
        observation    the law of a datum at a temperature, and the data of a colder law made
                       data of it
        data           the data as they were observed, by what a datum is
        gaussian       the Gaussian law, ``y = x + √t ξ``
        counts         the laws of a count: Poisson, negative binomial, binomial
        gamma          the Gamma law

    density/       the cascade as a density
        euclidean      the coordinates of a point, and the rule ``φ``
        model          the scales, how an endpoint is seen, the states along a path
        search         which paths a datum has
        expectation    the E-step: the paths of every datum and their shares
        objective      ``F``, with the weights of its priors
        evaluation     how a point scores on data it was not fitted to

    dynamics/      the walk
        metric         the metric at a point: the form of the priors and that of the data
        stiffness      how stiff the function is at a point: what bounds the step
        em_step        one step, whole: the E-step, then a noisy step in the metric
        annealing      a fit, a step at a time: its temperatures, and when it is at rest

    record/        what is kept of a fit, and how it is shown (no numerical code)
        store          the runs and the experiments in ``runs/runs.db``, the arrays of every
                       fit beside it
        labels         what the settings of a run say of its scene and its method
        frames         the fits kept of a run, read back for the animation
        pages          the pages of the dashboard, as HTML
        dashboard      the server of those pages

    settings       every setting of a fit, and its command line
    scene          a truth drawn from the prior, and data drawn from it
    log            what is kept of a fit: its scene, its rows, how it ended
    loop           one pass of a fit, and passes until one is to be kept
    fit            a fit of a drawn scene, by the loop
    transport      the transport distance of a fit from the truth

    studies/       the studies of the metric
    tests/         the checks

A folder imports only from those above it in this list.

**Numerical only.**  The products of float32 matrices are set to full precision, and the
memory of the GPU is not taken ahead of its use, wherever this package is imported
(``cascade.base.jx``).
"""
