# Implementation of `ALGORITHM.md` (affine rule, every path enumerated)

Code in `clean/`, checks in `tests/`, entry point `run.py`.  Each function names the section of
`ALGORITHM.md` it implements.  This file lists only what the code had to decide because
`ALGORITHM.md` leaves it open, and what is numerical.  None of it is in `CLAUDE.md` §6 yet:
that page changes only by the user's decision.

## Where the code follows the text literally

- Objective `F_t` and the Laplace formula for `−log Z_t` (§2): `evidence.py`.  The Hessian is
  exact (not Gauss–Newton), including the term from the endpoint being bilinear in the atoms
  of two levels.  Checked against automatic differentiation of a path-by-path statement of the
  model, for two and three levels (`tests/test_exact.py`).
- Descent (§3): `descent.py`.  Weights `w ← w g_l`; positions by the least-squares problem per
  level, levels in turn with responsibilities frozen.
- Split candidates, their size, the threshold `μ > 2 d t²` (§4.1): `moves.splits`.
- Ghosts: start, climb, test, mass (§4.2): `moves.ghosts`.
- Descent and acceptance, one proposal kept (§4.3, §4.4); removals (§5); the loop (§6);
  cooling with prediction (§7); the whole (§8): `anneal.py`.
- Differences of `−log Z_t` are summed per datum (§2).

## Decided in the code because the text leaves it open

| What | Value | Where in the text |
|---|---|---|
| Which split candidates of a level are tried (§4.4, within a level) | all of them: each is descended and judged by `−log Z_t`.  This is what the section calls "the exact version", chosen by the user on 2026-11-30 after test §11.7 failed on the ratio-0.2 scene (the candidate of lowest `ΔF_t^split` gave −247 nats after descent, the one ranked last −518).  `Constants.every_split = False` gives the ranking of the text | §4.4, §11.7 |
| Two atoms count as merged | mean squared distance between the endpoints they give, over the paths of the other levels, below `0.01 t` | §10, open as `CLAUDE.md` §3.5 |
| A weight counts as lost | the atom holds less than 1 datum (`N w < 1`) | §10, open as `CLAUDE.md` §3.5 |
| A state that the *descent* leaves with a lost weight or a merged pair | the atom is removed, or the pair made one, without a test | not in the text.  §5 compares `−log Z_t`, but says the determinant is invalid there; taken at face value the formula of §2 keeps an atom of zero weight (seen on the first small scene: `+0.21` nats against removing it) |
| Stopping tolerance of the descent | a step lowers `F_t` by at most `1e-3` nats; at most 20000 steps | §10 |
| Ghost starts per level | 16 | §10 |
| Ghost climb "to a fixed point" | until `log g_l` rises by less than `1e-6`; at most 200 steps | §4.2 |
| Split root for the affine rule | bisection in `log t`, 30 halvings | §7.2 |
| Cooling step | `Δ log t = (1/8) log(s_l²/s_{l+1}²)` with the scales of the data | §7.3 |
| §7.1 "raise `t` by steps until no candidate" | the state is descended at each trial `t` before the tests | §7.1 |
| A trial whose determinant does not exist | refused | §4.3 |
| The loop of §6 on a state already stable at this `t` | not run again (it is deterministic and would refuse the same proposals) | §8 |

The scales are those of the data.  `CLAUDE.md` §1 fixes `s_l = 2^{-l}`; the earlier project's
scenes were drawn with `s = (1, ρ, ρ², …)`.

## Numerical only

- float32 throughout.  The GPU's default float32 matrix product keeps a 10-bit mantissa
  (relative error `2e-4` measured); it is switched to full float32 in `clean/__init__.py`.
  Without that the determinant failed on states where double precision finds it.
- Atom coordinates are rotated per level (`model.py`, "working coordinates") so that the
  coordinates the data do not see stay apart from those they see, and the components of the
  input states along the unseen directions are set to zero exactly.  Both change nothing in
  exact arithmetic.
- The position update solves `(G + t d I) δ = rhs` through the eigen-decomposition of `G`
  with eigenvalues held at zero or above (`descent.solve_shifted`).  Exact in exact
  arithmetic; a Cholesky factor fails in float32 once `t d` is below the noise in the null
  space of `G`.
- A split candidate needs `μ > 2 d t²` by more than the float resolution of `μ`
  (§10, "tolerance of the eigenvector computation").  Without it a computed zero passed the
  test at small `t` and gave splits of size `1e5`.
- §4.1 asks only for products with `𝓜`; here the matrix is formed and diagonalized.
- The pseudo-inverse of the ghost climb drops eigenvalues below float resolution.
- The `A` of a level-1 atom is never seen (the input state is the origin) and is left out of
  the determinant, where it cancels exactly.

## What float32 cannot do here (measured on the two-level reference scene)

With the affine rule and at most `d` input states on a level, the likelihood is exactly flat
along `K_1 d` directions (move a level-1 atom, compensate in every level-2 atom); the prior
alone holds them (`ALGORITHM.md` §11, known limits).  Their curvature is of order `d`, the
others' of order `N s²/t`.  Once the ratio passes `1/eps` the determinant of §2 cannot be
computed: on the reference scene from `t ≈ 1.3e-6` down (`σ² = 1e-10`).  It is not a matter of
how the Hessian is assembled: the exact (double precision) Hessian evaluated at a
float32-converged state is itself indefinite there, because the flat directions need the
residual sums to a precision float32 positions do not have.  In double precision the
determinant exists at every `t` down to `σ²` (checked at the truth).

Consequence: in float32, below that `t` no proposal can be judged; the support is frozen and
only the descent continues.  `run.py --x64` runs everything in double precision.

## Lists of paths (§9), added 2026-11-30

§9 is a sketch; the code fills it in as follows.  The first two rows are the user's decisions.

| What | In the code | Where in the text |
|---|---|---|
| How a datum's list is chosen | by sampling from the posterior, not by keeping the most responsible paths (user, 2026-11-30) | §9 says "its `S` most responsible paths" |
| Drawing | without replacement: the candidates are the listed paths with every atom of one level in turn, and `S` of them are drawn in proportion to their weights (`clean/lists.py`).  Every candidate is listed when there are at most `S`.  Drawing with replacement was tried first: at hot `t` it left paths out of some lists and the fit cycled between accepting an atom and removing it | "improved by changing one level's atom at a time" |
| What the sums are | over the distinct listed paths, each with its exact weight: a lower bound on `p_t`, never an importance-sampling average | §9 |
| When lists are drawn | at the start of each fixed-`t` loop, and after each accepted move (the state is then descended and judged again on its new lists) | not in the text |
| The lists of a trial | the lists of the state it starts from, with: for a split, a copy through the new half of every listed path through the split atom; for an insertion, a copy through the new atom of every listed path; for a removal, the lists redrawn on that level; for a merge, the paths through one atom moved to the other.  They are frozen during the trial's descent | "both sides of an acceptance test use the same lists"; "when an atom is split, every listed path through it becomes two" |
| "Found coarse to fine" | the lists are inherited down the cooling: they start as every path while the paths can be enumerated, and are carried through each move | §9 |
| When enumeration ends | when the arrays would hold more than `Constants.every` paths (4096) | §9, "too large to enumerate" |
| `S` | `Constants.paths` = 64 | §9 gives no number |
| Evaluation (held-out likelihood, KL) | by enumerating every path of the law in chunks, not on the fit's lists | §8 |

Checked: with every path of the support in every list, the list code reproduces full
enumeration to `1e-8` (descent, evidence, split candidates, ghosts, separations; two and three
levels, double precision).  On the small two-level scene, lists of 8 of 9 paths give the same
support and the same KL as full enumeration.

## Transfers between adjacent levels, added 2026-11-30 (the user's decision; not in ALGORITHM.md)

Where one of two adjacent levels holds a single atom, the fixed-`t` loop offers, after the
creating and removing candidates, the same endpoints with the atoms of the other level moved
onto it (`moves.transferred`, `Fit.transfers`); it is descended and accepted only if
`−log Z_t` is lower.  Reason: the level of an atom was fixed at its birth, when the pair it
belongs to is close together; the evidence then prices it lower on the finer level (measured at
the first split of the five-level scene: Occam part 46 against 56 nats, prior quadratic 9
against 4), and no move could change the level later.

Also changed: §4.3.2 refuses a trial in which *any* atom has lost its weight, not only the new
one.  With only the new atom checked, an inserted atom could take over the data of an existing
one; the state with the emptied atom scored 2.8 nats lower (the determinant is invalid there),
was accepted, the empty atom was then removed, and the same insertion was proposed again
without end (seen on the `√2`-scales scene at `t = 0.013`).

## Sums of per-path blocks, regrouped 2026-12-01 (numerical only)

On level `l` the `(d r) × (d r)` block of a path is `X_κ ⊗ f_κ f_κᵀ`.  `f_κ` is the input state
of the level and depends on the path only through its atoms before the level; `D_κ` (inside
`X_κ`) depends on it only through its atoms after the level.  A sum of blocks over the paths of
an atom is therefore taken over groups of paths that share one factor, with the other factor
summed inside each group first (`model.shared`, `blocks`, `blocks_after`): the same sum in
another order.  Used in the position update of the descent (the fewer of the two groupings),
the same-atom blocks of the Hessian and the matrices of the split candidates (grouped by the
atoms before the level).  A unit test checks both groupings against the sum over the rows.

Measured at the checkpoint `K = (20, 20, 17, 1, 8)` of the five-level scene (30,900 listed
paths): one descent step 177 ms → 46 ms, of which 35 ms are the eigen-decompositions of
`solve_shifted`; a split trial's descent 28.1 s → 5.4 s; same split scores, evidence within
0.015 nats, same verdict on the trial.  Cutting the lists short instead was measured and not
adopted: with the sums regrouped it changes a step by 3 ms, and four paths per datum lose
63 nats.

## Taking a fit up again, added 2026-12-01 (bookkeeping, not the algorithm)

`run.py` writes `checkpoint.npz` (atoms, weights, `t`, seconds) at every state the fit records;
`--resume` goes on from such a file or from a snapshot of a recorded run (`--at`, `--elapsed`,
`--resume-run`).  The fit re-enters the loop at fixed `t` from the stored atoms (`Fit.stored`,
`Fit.run(resume)`).  The lists of §9 are not stored: each datum starts from one path and the
lists are redrawn level by level until the sum over them stops rising (`lists.fresh`); the
random draws are not those the first fit would have made.  A test checks that a fit taken up
again from its first accepted state ends on the same support and likelihood.

## Cheaper steps and evidence, 2026-12-01 (numerical only; the user's choice among the options)

- **The step's linear solves.**  `solve_shifted` has a Cholesky form, about 25 times cheaper
  than the eigen-decomposition on the `420 × 420` systems.  `descend` takes a step that way
  first; if the step does not lower `F_t` by more than `tol` (no factor, a poor solve, or the
  end of the descent) it is taken again through the eigen-decomposition, and so are all later
  steps.  The step that ends a descent is therefore always of the eigen kind, as before.
- **The geometry inside a step** is carried from one level's update to the next, and from a
  step to the moments after it; the working coordinates `Q` are computed anew only for the
  level whose input states the update just changed (`geometry(known, fresh)`).
- **The evidence on the atoms in use.**  `Fit.evaluate` calls `laplace` on `model.packed(state)`:
  the atoms in use at the front of arrays cut to their number (rounded up to a multiple of 4).
  The Hessian is then built and factored on about 24,000 coordinates instead of the 41,000 the
  arrays have room for.  The value does not depend on the order of the atoms.
- **The cross-level blocks of the Hessian** are summed by pieces of up to 64 rows through the
  same pair of atoms (`model.pieces`): one matrix product per piece instead of one outer product
  per row.

Tried at the user's request and not adopted: several trials descended at once on the GPU.
Measured at `K = (20, 20, 18, 1, 12)`: 18 ms per trial and step in a batch of 8 against 22 ms
alone, and the evidence slower in a batch than alone (1.37 s against 0.96 s per trial).  The
work is bound by memory traffic, so a batch has nothing idle to use.
