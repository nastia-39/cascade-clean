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

## The translation rule, added 2026-12-01 (the user's decision)

`clean/shift.py` implements `φ(x; θ) = b` (CLAUDE.md §1), the rule ALGORITHM.md works out in
full.  The loop of `anneal.Fit`, the lists of §9 and the changes of support are shared with the
affine rule: `Fit` now calls its rule's functions through one object (`anneal.affine()`, or
`shift.kit(d)`), and `lists.start`, `resample` and `fresh` take the rule's responsibilities and
alternatives as arguments.  The affine behaviour is unchanged (its 19 tests pass as before).

- **One small system.**  The endpoint is `e_κ = c_κᵀ B`, linear in all atoms at once, so the
  sums of the algorithm reduce to `C = Σ_κ N_κ c_κ c_κᵀ` of size `Σ_l cap_l`, the same for every
  coordinate (§3.3).  The position update solves `(C + t d I) δB = Σ_κ c_κ m_κᵀ − t d B` for all
  atoms jointly: it is the exact minimizer of the frozen bound, not one level at a time.
- **The evidence without the big matrix.**  With the responsibilities in the mean, the Hessian
  in the atoms is `(d I + C/t) ⊗ I_d`; its half log-determinant less the prior's normalization
  is `(d/2) log det(I + C/(t d))`.  The free weights add the determinant of `N_a / w_a²` tied
  by their sum.  The data that are not sure of their path subtract `Σ_n Cov_n(z)`, a sum of one
  term per listed entry, which enters by the matrix determinant lemma as a matrix as large as
  the number of such entries (`_undecided`).  Entries with a responsibility below the float
  resolution of the sums are left out: in double precision that is none of them.  Checked
  against the Hessian of the slow objective by automatic differentiation, to `1e-6`.
- **Two dimensions.**  `d` is the dimension of the model; the arrays may be narrower, the data
  given in the coordinates of their span (`shift.span`, used by `run.py` when there are fewer
  data than dimensions).  Every atom the algorithm makes lies in that span, and the coordinates
  left out see the same `C` and no residual, so the fit is the same with `d` entering as a
  number: in the prior, in `t d`, in `2 d t²` and in the factor `d/2` of the determinant.
  Checked: a fit in all coordinates and the fit in the span agree in atoms, likelihood, evidence
  and split scores.

Numerical only:

- `C` is singular along a shift of one level against another and for atoms not in use; the
  right-hand side is exactly zero there.  Those directions are told from float noise by the
  singular values (the rule `geometry` uses for unseen coordinates).
- The singular values are taken from the factor `√N_κ c_κ` (a QR, then an SVD of the triangle)
  and not from `C`: the levels' scales put its eigenvalues `s_l²` apart, and the factor halves
  that range in digits.
- `rest` is summed on the host term by term.  Its two large parts are of order `d` per atom,
  and a float32 total would not resolve a nat.
- The fall of the prior term in a step is computed from the change of the atoms, not as the
  difference of two totals.

Limits, as it stands:

- The split direction is the top eigenvector of an `m × m` matrix per atom, formed and
  diagonalized: fine for `m` of about a thousand, not beyond.
- Under full enumeration the residuals are stored per datum and row of the table, so at large
  `m` the lists must start early (`--every` small).
- A law with too many paths to enumerate is scored on a list of paths per datum
  (`shift.listed_nll`), an upper bound of `−log p` for the fit and for the truth alike.
  `run.py` also reports a floor: the true support with its atoms fitted to the same data.
- Not recorded in the runs database yet (the recorder's held-out score enumerates paths).

## Lists drawn with replacement, an option added 2026-12-01 (the user's request)

`Constants.replace` (`run.py --with-replacement`): each redraw of a level takes `S` independent
draws in proportion to the weights and the repeats are one entry of the list
(`lists._draw(replace=True)`), so a list holds at most `S` paths and as few as one where a
datum is sure of its path.  The sums are as before: over the distinct listed paths, each with
its exact weight.  The default stays without replacement.

Measured so far, nothing more: on a shift-only scene whose data are sure of their paths the
two give the same fit to every digit; on the two-level affine check with lists forced on from
the first state and 8 draws (`--every 4 --paths 8`), drawing with replacement cycles at the
first temperature between `K = (1,1)` and `(2,1)`, as it did when it was first tried: a split
is judged with its twins listed and accepted by about a nat, then the redraw leaves the minor
path out of most lists and the atom is removed.

## Lists kept with the state, an option added 2026-12-02 (the user's decision)

`Constants.keep` (`run.py --keep-heaviest`).  The reason: with drawn lists the loop at fixed `t`
compares numbers that are not of the same kind.  A creation is judged on the lists of the state
before with their twins; once accepted, the lists are drawn anew, and the same state has another
`−log Z_t` on them.  A removal can then be accepted against that second number, and the loop
returns to where it was (seen with 15 draws per datum, and with an atom of one datum that is
whole on the trial's lists and lost on the next).

With the option the lists are part of the state and a state is only judged on the lists it
keeps:

- Nothing is drawn.  A list is updated to the heaviest paths among its own and their neighbours
  on one level (`lists._draw(heaviest=True)`).  The listed paths are among the candidates, so a
  list of at most `S` paths loses no listed mass at the state it is updated at.
- A trial whose lists are wider than `S` (the twins of §9) is descended on them, cut to its `S`
  heaviest paths on the level of the move, and descended again; it is judged there and, if
  accepted, keeps those lists (`Fit.best`).  Nothing is redrawn after an acceptance.
- Any other update of the lists (at the start of a loop, and after an acceptance, over all
  levels) is taken only if `−log Z_t` on the new lists is not higher and no atom is lost or
  merged by it (`Fit.renewed`).

Every accepted change within one loop then lowers one number, `−log Z_t` of the state on its
lists, so the loop cannot return to a state it has left.  `Fit.mend` still removes without a
test, but only a state that a change of `t` has broken.

What it gives up: §9 has the two sides of a test share their lists.  Here the trial is on its
own `S` heaviest paths, so where `S` paths do not hold a datum's posterior a creation is charged
for the mass its twins push out of the list (up to `log 2` for a datum that is undecided between
the two halves), and the fit then creates later than it should.  Where the lists hold the
posterior the two are the same.  Not yet measured beyond the checks in `tests`.

## Rounding allowed in the "lost" test, 2026-12-02 (numerical only; the user's request)

An atom is lost when it holds fewer than `Constants.lost = 1.0` data, that is when `N w < 1`.
An atom that holds exactly one datum has `N w = 1` to the rounding of a sum of `N`
responsibilities, and float32 put it on either side: in run ee5b37a4 three such atoms stood at
1.0000002 to 1.0000007 data, were removed without a test when a redraw or a new `t` moved the
last digit, and made most trials end "lost".  The test is now `N w < 1 − N · eps` (`Fit.lost`;
`eps` the spacing of the fit's precision: `1.2e-4` data for `N = 1000` in float32), a bound on
that rounding.  The definition is unchanged: an atom whose datum gives it less than that, by a
real share of the datum on other paths, is lost as before.  Whether an atom of one datum should
be allowed at all is CLAUDE.md §3.5 and is not touched.

## Arrays of fixed sizes, an option added 2026-12-02 (numerical only; the user's request)

`Constants.fixed` (`run.py --fixed-slots N`).  Without it the sizes of the arrays follow the
support and the table of paths, and every new combination of sizes is compiled again: about a
quarter of run ee5b37a4 went there.  With it no value of the algorithm changes, and the sizes
depend only on `N`, the list width `S`, `d`, `L` and the `N` slots per level:

- **Atoms.**  `N` slots per level from the first state, the unused ones masked (`State.on`, as
  before).  The fit therefore starts on lists (the slots cannot be enumerated).  A level that
  fills its slots still doubles them; that is recorded (`event = "slots doubled"`).
- **Lists.**  Width `S` for a state and `2S` for a trial with its twins, as before: two widths.
- **Table** (`lists.build(room)`).  Room for `N · width` rows, as many as the lists can hold.
  A table built from one of fixed sizes has fixed sizes (`Paths.room`).
- **Groups of rows** (`model.shared(room)`).  The grouping by the atoms up to a level has room
  for every combination of slots up to it (or every row, if fewer); the grouping by the atoms
  from the level on has the same, but at most `Constants.group_room = 4096`.  Both always have
  arrays, and which one the level's sum of blocks goes by is a value, not a size
  (`Paths.side`, read by `descent.positions` through `lax.cond`): the grouping by the atoms
  from the level on when it fits and its room is not more.
- **Evidence** (`evidence.laplace_alive`).  `model.packed` with room for all `N` slots, so its
  arrays do not follow the support; the rows are cut into at least `Constants.piece_room = 1024`
  pieces.  The Hessian is built in compiled code at that size.  Its coordinates in use are then
  taken out and only they are factored: a coordinate not in use is a row of the identity and
  does not enter the determinant.  Their number is rounded up to a multiple of 1024 with such
  coordinates, so that the factor is compiled for few sizes.

What can still change a size: a level doubling its slots; more groups from a level on than
`group_room` has room for costs time, not a compilation (the level then sums by the other
grouping); more pieces than `piece_room`.  `run.py --log-compiles` writes every compilation JAX
does, with its seconds, to `compiles.jsonl`.

The translation rule takes the option too: its slots, lists and table are fixed in the same way,
and its evidence (`shift._laplace`) is computed on the arrays as they are, so it needs no step
like `laplace_alive`.  The number of undecided entries it selects is still rounded to powers of
two from 64.

The price is padding: the table has its full room from the first state, so the early part of a
fit, where the table is small, does more work per step than without the option.

## Two levels written as one, an option added 2026-12-02

`Constants.fold` (`run.py --fold-levels`, translation rule only; the user's decision after run
f7a220f7).  What it answers is CLAUDE.md §3.1, which is still open: this is a move, not a
decision of that section.

What happened in f7a220f7 (d = 1000, K = 20, L = 8, N = 2000): at t = 6.1e-4 the split of the
large cluster of level 3 was refused by the evidence (+643) and the same split on level 4 was
accepted (−213).  An atom of a finer level costs less in the determinant, `(d/2) log(1 + N_k
s_l²/(t d))` with `s_l²` four times smaller, while its two halves are still close.  From there
every later level held the structure of the level before it, and no move could undo it: the
transfer acts only where one of the two levels holds a single atom.  Written back on one level
the same endpoints had a lower `−log Z_t` from soon after (−1,335 at the same `t`, −34,000 by
t = 4.8e-6), and at σ² the true support had one lower by 232,600 than the fit.

The move (`Fit.folds`, `shift.folded`): for two adjacent levels that both hold several atoms,
the first is given the pairs of their atoms that hold data, `b_a + (s'/s) b_m` with the weight
of the pair; every later level takes the atoms of the level after it, scaled so that the shifts
are the same; the last level is left with one atom at zero.  It is tried with the transfers,
when no creation and no removal is accepted, and judged like them by `−log Z_t`.

Not derived, and so candidates for CLAUDE.md §6:
- a pair is kept if it holds at least `lost` data, before the descent and after it (a pair that
  loses its data in the descent is removed, as `Fit.mend` removes an atom);
- the fold is proposed only if every level has the slots for it as the arrays are.  This is a
  limit on the cost of a trial, not a criterion: two levels that are a product of many atoms
  would otherwise be written out as one level of hundreds of pairs to be refused.

Only this direction is written (into the coarser level, the later ones moving up); the affine
rule has no fold.
