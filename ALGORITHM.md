# Cascade algorithm (draft)

Status: written from the discussion of 2026-11-29/30.  It follows `CLAUDE.md`; where the two
disagree, the page is right and this file is to be corrected.  Everything here is derived on paper; nothing has been fitted.  The only numerical
checks so far concern the geometry of random atoms (§0, A3).  §11 lists what must be tested
before any of this is relied on, and §10 lists every constant that is chosen and not derived.

The translation rule is worked out in full.  For the affine rule, the creation of an atom (§4)
is worked out and its formulas were checked on one small enumerated scene (§11); the position
update of the descent (§3) is described but not written out.

## 0. What this file takes from `CLAUDE.md`, and what it proposes

Decided in the page (`CLAUDE.md` §1–2) and used here as given:

- **A1. Scales.**  $s_l = 2^{-l}$, so $s_l^2 = 4^{-l}$.  The alternative $s_l = \sqrt2^{\,-l}$
  is open (`CLAUDE.md` §3.4); it would change only the cooling step (§7) and the margins in
  §11.
- **A2. Atoms are parameters.**  Level $l$ has $K_l$ atoms $\theta_{l,k}$ with weights
  $w_{l,k}$, $\sum_k w_{l,k} = 1$.  The unknowns are $K = (K_1, \dots, K_L)$, the atoms and the
  weights.
- **A3. Prior.**  Atoms are i.i.d. with every coordinate $N(0, 1/d)$; weights are uniform on
  the simplex.  In high dimension this makes atoms of one level have norm near 1 and be nearly
  orthogonal.  Checked numerically for the translation rule: the predicted endpoint geometry
  holds at $d = 300$ and $3000$ and fails at $d = 30$.
- **A4. Temperature.**  $t \ge \sigma^2$ replaces $\sigma^2$ in the likelihood (`CLAUDE.md`
  §2.4).  It is a search device.  Claims are made only at $t = \sigma^2$.
- **A5. Evidence.**  Supports of different size are compared by integrating atoms and weights
  out (`CLAUDE.md` §2.6).

Proposed here, and open in the page until the user decides:

| Open decision in `CLAUDE.md` | Proposal in this file |
|---|---|
| §3.1 What divides structure among the levels | §4.4 |
| §3.2 How $g_l \le 1$ off the atoms is checked | §4.2 |
| §3.3 How $t$ is lowered | §7 |
| §3.5 When atoms count as merged, a weight as lost | not specified (§10) |

Which of the two rules the clean room starts with is also still to be confirmed (`CLAUDE.md`
§1).  §4 covers both; §3 writes out only translation.

## 1. Notation

- A path is $\kappa = (k_1, \dots, k_L)$, with weight $\pi_\kappa = \prod_l w_{l,k_l}$ and
  endpoint $e_\kappa = e(\theta_{1,k_1}, \dots, \theta_{L,k_L})$.  For the translation rule
  $e_\kappa = \sum_l s_l\, b_{l,k_l}$.
- Data law: $p_t(y) = \sum_\kappa \pi_\kappa\, k_t(y - e_\kappa)$.
- Responsibility of a path for a datum: $r_{n,\kappa} = \pi_\kappa\, k_t(y_n - e_\kappa) / p_t(y_n)$.
- Responsibility of an atom: $\rho_{n,l,k} = \sum_{\kappa \ni (l,k)} r_{n,\kappa}$.
- Co-occurrence of two atoms: $C_{(l,k),(m,j)} = \sum_n \sum_{\kappa \ni (l,k),(m,j)} r_{n,\kappa}$.
  On the diagonal it is $\sum_n \rho_{n,l,k}$; for two different atoms of one level it is 0.
- First variation (`CLAUDE.md` §2.2):
  $g_l(\theta) = \frac1N \sum_n p_t(y_n \mid \theta_l = \theta) / p_t(y_n)$.

## 2. Objective at fixed $t$

At fixed $K$, over atoms and weights:

$$F_t(\theta, w; K) = -\sum_n \log p_t(y_n) + \frac d2 \sum_{l,k} \|\theta_{l,k}\|^2 .$$

Over $K$, with $(\hat\theta, \hat w)$ the minimizer of $F_t$ and $H$ the Hessian of $F_t$ there
(in all atom coordinates and the $K_l - 1$ free weights of each level):

$$-\log Z_t(K) \approx F_t(\hat\theta, \hat w; K) + \tfrac12 \log\det\!\big(\tfrac{1}{2\pi} H\big)
 - \sum_l \Big[\tfrac{d_\theta K_l}{2} \log\tfrac{d}{2\pi} + \log (K_l - 1)! + \log K_l!\Big].$$

$d_\theta$ is the number of coordinates of an atom: $d$ for translation, $d\,(d+1)$ for the
affine rule.  The bracket holds
the normalization of the atom prior, the density of the uniform weight prior, and the
relabelings of the atoms.

- The first term of $F_t$ is $\mathcal L_t$ of `CLAUDE.md` §2.1.  At $t = \sigma^2$ it is the
  likelihood of the model.
- The quadratic term is A3.  It decides what the likelihood leaves open (`CLAUDE.md` §2.5): the
  level an atom belongs to, the shift between levels, and the collapse onto level 1.
- The determinant charges each atom for how precisely the data locate it.  It is a Laplace
  approximation, invalid where two atoms coincide or a weight is zero.

**Differences of $-\log Z_t$** between two supports are accumulated per datum (each term is of
order 1) and never as the difference of two totals of order $N d$.

## 3. Descent at fixed $K$ and $t$

EM on $F_t$.  Every step lowers $F_t$; the fixed points are those of the flow in
`CLAUDE.md` §2.3 with the prior added.

1. **Responsibilities.**  Compute $r_{n,\kappa}$, then $\rho$ and $C$.
2. **Weights.**  $w_{l,k} \leftarrow \frac1N \sum_n \rho_{n,l,k}$.  (This is $w \leftarrow w\, g_l$.)
3. **Positions (translation).**  Solve, for all atoms jointly,

$$s_l \sum_{(m,j)} s_m\, C_{(l,k),(m,j)}\, b_{m,j} + t\, d\, b_{l,k} = s_l \sum_n \rho_{n,l,k}\, y_n
 \qquad \text{for every } (l,k).$$

   The system has size $\sum_l K_l$ and is the same for all $d$ coordinates.  The term $t\,d$
   comes from the prior and makes it non-singular.
4. Repeat until the change is below the tolerance of §10.

For the affine rule the endpoint is still linear in the atoms of one level with the others
fixed, so step 3 becomes a least-squares problem per level.  An atom $(b, A)$ is stored in
full, as $d$ and $d \times d$ numbers.

## 4. Creating an atom

The move is $K_l \to K_l + 1$ on one level.  A split and an insertion are two ways to choose
where the new atom starts; the descent and the test that follow are the same.

### 4.0 How one atom moves the endpoints

Both rules are written as one.  An atom of level $l$ is the $d \times (d+1)$ matrix
$\Theta = [\,b \;\; A\,]$, and $\phi(x; \Theta) = \Theta \tilde x$ with $\tilde x = (1, x)$.  The
translation rule is the case $A = 0$, where only the first column exists.

Fix a path $\kappa$ and look at its atom on level $l$, with the other levels held fixed:

- $u_\kappa$ is the input state of level $l$ on that path, and $\tilde u_\kappa = (1, u_\kappa)$;
- $D_\kappa = \prod_{j > l} (I + s_j A_{j,k_j})$, taken in order of increasing $j$ from right to
  left, carries a change of $x_l$ to the endpoint;
- $a_\kappa$ is the endpoint the path would have with $\Theta = 0$ on level $l$.

Then the endpoint is linear in the atom:

$$e_\kappa = a_\kappa + s_l\, D_\kappa\, \Theta\, \tilde u_\kappa ,$$

and a change $\delta\Theta$ of the atom moves it by $\eta_\kappa = s_l\, D_\kappa\, \delta\Theta\, \tilde u_\kappa$.
For the translation rule $D_\kappa = I$ and $\eta_\kappa = s_l\, \delta b$ on every path.

For the affine rule:

- An atom has $d_\theta = d\,(d+1)$ coordinates and is always handled as the full
  $d \times (d+1)$ matrix.
- On level 1 the only input state is the origin, so $\tilde u = (1, 0)$ and only $b$ acts.
- The data see an atom only through $\Theta \tilde u$ over the input states of its level.  On a
  level with fewer than $d + 1$ input states some coordinates of $\Theta$ are not seen at all.
  They need no special handling: the prior holds them at zero, and in $-\log Z_t$ they cancel
  exactly between the determinant and the normalization of the prior.

### 4.1 Split candidates

For each path $\kappa$ through the atom $(l,k)$, let $N_\kappa = \sum_n r_{n,\kappa}$ and

$$\Sigma_\kappa = \frac{1}{N_\kappa} \sum_n r_{n,\kappa}\, (y_n - e_\kappa)(y_n - e_\kappa)^\top .$$

Define the quadratic form on changes $\delta\Theta$ of the atom

$$\mathcal Q_{l,k}(\delta\Theta) = \sum_{\kappa \ni (l,k)} N_\kappa\; \eta_\kappa^\top (\Sigma_\kappa - t I)\, \eta_\kappa ,
 \qquad \eta_\kappa = s_l\, D_\kappa\, \delta\Theta\, \tilde u_\kappa .$$

As a matrix acting on $\mathrm{vec}(\delta\Theta)$ it is

$$\mathcal M_{l,k} = s_l^2 \sum_{\kappa \ni (l,k)} N_\kappa\; \big(\tilde u_\kappa \tilde u_\kappa^\top\big) \otimes
 \big(D_\kappa^\top (\Sigma_\kappa - t I)\, D_\kappa\big) .$$

Let $\mu$ be its largest eigenvalue and $V$ the eigenvector, with $\|V\|_F = 1$.  The atom is a
candidate if

$$\mu > 2\, d\, t^2 .$$

Proposal: replace $(w, \Theta)$ by $(\tfrac w2,\ \Theta + a V)$ and $(\tfrac w2,\ \Theta - a V)$ with

$$a^2 = \frac{\mu}{s_l^4 \sum_{\kappa \ni (l,k)} N_\kappa\, |\zeta_\kappa|^4}, \qquad \zeta_\kappa = D_\kappa\, V\, \tilde u_\kappa .$$

Only the product of $\mathcal M_{l,k}$ with a matrix is needed, so $\mu$ and $V$ come from a few
such products and $\mathcal M_{l,k}$ is never formed.  It is not positive definite; the
eigenvalue wanted is the largest, not the largest in size.

For the translation rule all paths share $\eta = s_l\, \delta b$, so with
$\Sigma_{l,k} = \frac{1}{N w} \sum_\kappa N_\kappa \Sigma_\kappa$ and $\lambda$, $v$ its largest
eigenvalue and eigenvector, this reduces to: $\mu = N w\, s_l^2 (\lambda - t)$, the candidate
condition $\lambda > t + 2 d t^2 / (N w\, s_l^2)$, and the proposal
$b \pm \sqrt{\lambda - t}\; v / s_l$.

Reasons.  The model says the data on a path have variance $t$ in every direction about its
endpoint; $\Sigma_\kappa$ is the variance observed.  To second order the split changes the
objective by

$$\Delta F_t = \tfrac d2 \|\Theta\|_F^2 + d\,\|\delta\Theta\|_F^2 - \frac{1}{2 t^2}\, \mathcal Q_{l,k}(\delta\Theta) ,$$

and the threshold is where the last two terms balance.  The pair keeps the weight and the mean
of the atom, so the first-order change cancels.  The size $a$ is the least-squares match of the
second moment the pair adds on each path, $\eta_\kappa \eta_\kappa^\top$, to the excess
$\Sigma_\kappa - t I$ observed there.

What the affine rule adds: one atom serves several input states, and a split is favourable
only if a single $\delta\Theta$ lowers the objective summed over all of them.  Excess variance
on one input state can be offset by a deficit on another.

### 4.2 Insertion candidates

A ghost atom on level $l$ has position $\Theta$ and zero weight, so it does not change the fit.
Write $\kappa'$ for a path with level $l$ left open; $a_{\kappa'}$, $D_{\kappa'}$ and
$\tilde u_{\kappa'}$ are as in §4.0 and do not depend on the ghost.  With the fit frozen,

$$q_{n,\kappa'}(\Theta) = \frac{\pi_{\kappa'}\, k_t\big(y_n - a_{\kappa'} - s_l D_{\kappa'} \Theta\, \tilde u_{\kappa'}\big)}{p_t(y_n)}, \qquad
 g_l(\Theta) = \frac1N \sum_n \sum_{\kappa'} q_{n,\kappa'}(\Theta) .$$

1. **Start.**  Take the data with the lowest $p_t(y_n)$.  For each, take $\kappa'$ from its
   most responsible path and start the ghost at the smallest $\Theta$ that explains the datum
   exactly on that path:

$$\Theta = \frac{D_{\kappa'}^{-1}(y_n - a_{\kappa'})\; \tilde u_{\kappa'}^\top}{s_l\, |\tilde u_{\kappa'}|^2} .$$

2. **Climb.**  With $q$ frozen at the current $\Theta$, replace $\Theta$ by the minimizer of
   $\sum_{n,\kappa'} q_{n,\kappa'}\, |y_n - a_{\kappa'} - s_l D_{\kappa'} \Theta\, \tilde u_{\kappa'}|^2$,
   that is the solution of smallest norm of

$$s_l \sum_{n,\kappa'} q_{n,\kappa'}\; D_{\kappa'}^\top D_{\kappa'}\, \Theta\, \tilde u_{\kappa'} \tilde u_{\kappa'}^\top
 = \sum_{n,\kappa'} q_{n,\kappa'}\; D_{\kappa'}^\top (y_n - a_{\kappa'})\, \tilde u_{\kappa'}^\top .$$

   Repeat to a fixed point.  This is the EM position update for an atom of zero weight, and
   each step increases $g_l$.  The system is singular when the level has fewer than $d + 1$
   input states; the smallest-norm solution sets the coordinates the data do not see to zero,
   as the prior would.
3. **Test.**  The ghost is a candidate if $g_l(\Theta) > 1$ and it is not at an existing atom.
4. **Mass.**  Move a fraction $\varepsilon$ of the level's mass to it, with $\varepsilon$ the
   minimizer of $\mathcal L_t$ along that line.  The problem is one-dimensional and convex
   (`CLAUDE.md` §2.1).

Reasons.  This is the condition $g_l \le 1$ off the atoms (`CLAUDE.md` §2.2), searched from the
points where it is most likely to fail.  A split misses structure that is far away with little
weight, because small mass adds little variance.  A rough calculation for $K$ equal, nearly
orthogonal atoms at scale $s$ puts the split below $t \approx s^2 / K$ and the insertion below
$t \approx s^2 (1 - 1/K) / (2 \log K)$: the insertion comes first from about $K = 4$.

For the translation rule $D_{\kappa'} = I$ and $\tilde u = 1$, so the start is
$b = (y_n - a_{\kappa'}) / s_l$ and the climb is the weighted mean
$b \leftarrow \sum q_{n,\kappa'}\,(y_n - a_{\kappa'}) \big/ \big(s_l \sum q_{n,\kappa'}\big)$.

What the affine rule adds: while its level has at most $d$ input states, a ghost can explain a
different cluster on each of them at once, so $g_l > 1$ is easier to reach.  The acceptance
test is what restrains it, through the charge for the $d\,(d+1)$ coordinates of an atom.

When no ghost finds $g_l > 1$, that is evidence for the condition at this $t$, not a proof.

### 4.3 Descent and acceptance

For a proposal of either kind:

1. Descend $F_t$ on the enlarged support (§3).
2. Reject if the new atom has merged with another or lost its weight (criteria in §10).
3. Accept only if $-\log Z_t$ is lower than before the proposal.

Reasons.  The best $F_t$ never rises when an atom is added, so $F_t$ cannot decide.  The gain
of a new atom depends on where the descent ends, so the decision cannot be made before it.

### 4.4 Choosing among candidates

**Within a level.**  For every split candidate of the level (§4.1), evaluate the change of $F_t$
at the proposed split, before any descent:

$$\Delta F_t^{\text{split}}(l,k) = F_t\big(\Theta_{l,k} \to \Theta_{l,k} \pm aV,\ \text{half the weight each}\big) - F_t ,$$

with $V$ and $a$ from §4.1.  The prior part is exact, $\tfrac d2 \|\Theta_{l,k}\|_F^2 + d\,a^2$;
the data part needs one likelihood pass over the paths through $(l,k)$ only.  The level's split
proposal is the candidate with the lowest $\Delta F_t^{\text{split}}$.  The level's insertion
proposal is the ghost with the largest $g_l$.

Reason.  The excess $\mu_{l,k} - 2\,d\,t^2$ is the rate at which $F_t$ falls per unit $a^2$; it
does not say how far the split can go, and that distance differs between atoms.
$\Delta F_t^{\text{split}}$ uses the proposed size, so it is a gain and not a rate.  Atoms of one
level share $s_l$ and the same counting terms of $-\log Z_t$, so within a level $F_t$ is enough
to rank them.  What this ranking ignores is what the descent adds afterwards; the exact version
descends every candidate and costs one descent each.

**Across levels.**  Try each level's proposals from the same starting state (§4.3).  Keep the
single proposal with the lowest $-\log Z_t$, if it is accepted.

The level is chosen by the objective because the instability shows on every level at once: the
sign of the split test does not depend on $s_l$.

## 5. Removing an atom

Candidates on each level: the atom of lowest weight (remove it) and the closest pair (replace
it by one atom at the weighted mean with the summed weight).  Descend, and accept only if
$-\log Z_t$ is lower.

Reason.  The descent drives a weight toward zero but never deletes the atom, and the
determinant is invalid at exactly those configurations.

## 6. The loop at fixed $t$

```
repeat
    descend (§3)
    try the creating candidates (§4.4); if one is accepted, continue
    try the removing candidates (§5);   if one is accepted, continue
    stop
```

On exit the state is stable at $t$: a fixed point at which no single creation or removal lowers
$-\log Z_t$.

## 7. Cooling

Principle: an atom is created at the highest $t$ at which the objective accepts it, because
the landscape for positions is smoothest there.

1. **Start.**  One atom per level.  Begin at $t = \lambda_{\max}(\mathrm{Cov}(y))$, where the
   split test first fires, and raise $t$ by steps until neither §4.1 nor §4.2 finds a
   candidate.  Descend.
2. **Predict.**  With the fit frozen, find the largest $t$ below the current one at which a
   candidate appears:
   - split of atom $(l,k)$: with $c = 2d / (N w\, s_l^2)$, the root
     $t^\ast = \big(\sqrt{1 + 4 c \lambda} - 1\big) / (2c)$ for the translation rule.  For the
     affine rule, $\mathcal M_{l,k}$ is $\mathcal M^0_{l,k} - t\, \mathcal G_{l,k}$ with
     $\mathcal G_{l,k} = s_l^2 \sum_\kappa N_\kappa (\tilde u_\kappa \tilde u_\kappa^\top) \otimes (D_\kappa^\top D_\kappa)$
     positive semi-definite, so its largest eigenvalue falls as $t$ rises while $2 d t^2$
     grows: $t^\ast$ is the single root of $\mu(t) = 2 d t^2$, found by bisection;
   - insertion: the largest $t$ on the step lattice at which a ghost reaches $g_l > 1$,
     recomputing $p_t$ and $g_l$ at each trial $t$ without descending.

   Jump to the larger of the two.
3. **Step.**  Run the loop of §6.  If nothing was accepted, lower $\log t$ by one step and run
   it again.  The step is

$$\Delta \log t = \tfrac18 \log\!\big(s_l^2 / s_{l+1}^2\big) ,$$

   which is $0.17$ for $s_l = 2^{-l}$ and $0.087$ for $s_l = \sqrt2^{\,-l}$.
4. **Continue.**  After an accepted move, return to step 2.
5. **Stop.**  When the prediction of step 2 lies below $\sigma^2$, set $t = \sigma^2$ and run
   the loop of §6 a last time.

Between events the atoms only drift, so the jump of step 2 skips nothing.  The prediction
freezes the fit and is therefore approximate; a wrong prediction costs time, not correctness,
because step 3 follows it.

## 8. The whole algorithm

```
state  <- one atom per level
t      <- starting temperature (§7.1)
loop
    t_next <- predicted next event (§7.2)
    if t_next < sigma^2: break
    t <- t_next
    until a move is accepted:
        run the fixed-t loop (§6)
        if nothing accepted: log t <- log t - step (§7.3); if t < sigma^2: break
t <- sigma^2
run the fixed-t loop (§6)
return K, atoms, weights
```

The result is the endpoint law $\sum_\kappa \pi_\kappa\, \delta_{e_\kappa}$.  It is judged by
the KL divergence of its smoothed law $p_{\sigma^2}$ from the true one, estimated by held-out
likelihood.

## 9. Subsampling paths (later)

When $\prod_l K_l$ is too large to enumerate, each datum keeps a list of its $S$ most
responsible paths.  The list is found coarse to fine and improved by changing one level's atom
at a time.  Sums over paths become sums over the list, which gives a lower bound on $p_t(y_n)$;
the descent stays monotone, on a bound of $F_t$.

- $S$ must cover the levels not yet resolved, usually the one or two that have just opened.
- Both sides of an acceptance test use the same lists.  When an atom is split, every listed
  path through it becomes two.
- Full enumeration is the case where the list is every path.  The code represents paths as a
  list from the start, so the two versions are the same code.

By `CLAUDE.md` §5 this comes after the exact version and must reproduce it.

## 10. Constants that are chosen, not derived

Candidates for `CLAUDE.md` §6.

| Constant | Where | Reason, and how it is checked |
|---|---|---|
| The Laplace approximation of $Z_t$ | §2 | The integral over atoms is not available in closed form.  Checked by comparing its ranking of supports with held-out likelihood. |
| Stopping tolerance of the descent | §3 | A fixed point is reached only in the limit.  The result must not change when it is tightened. |
| The factor $\tfrac18$ in $\Delta \log t$ | §7.3 | A resolution, between the gap separating levels and the precision of the acceptance test.  The result must not change when the step is halved. |
| Number of ghost starts per level | §4.2 | The search cannot be exhaustive in $d$ dimensions.  The result must not change when it is doubled. |
| When two atoms count as merged, and a weight as lost | §4.3, §5 | Not yet specified; open as `CLAUDE.md` §3.5. |
| Tolerance of the eigenvector computation | §4.1 | Numerical only. |

## 11. Not yet tested

Tests, all possible on scenes small enough to enumerate:

1. **Evidence against held-out likelihood.**  Does $-\log Z_{\sigma^2}$ rank supports the way
   held-out $\mathcal L_{\sigma^2}$ does?  If not, held-out likelihood replaces it in §4.3.
2. **The one-level bound.**  The one-level problem is convex and its minimum can be certified
   by $g \le 1$.  The gap between the cascade's $\mathcal L_{\sigma^2}$ and that minimum
   measures what the cascade gives up in fit.
3. **Annealing against restarts.**  Does the path from high $t$ end lower than direct fitting
   at $\sigma^2$ from many starts?
4. **The objective over $K$.**  On a grid of $(K_1, K_2)$: is $-\log Z_{\sigma^2}$ close to a
   sum of one-level curves, each with one minimum?
5. **Split against insertion.**  The thresholds quoted in §4.2 come from a rough calculation.
6. **Resolution.**  Halve the cooling step and double the ghost starts.
7. **Ranking within a level.**  Does the candidate with the lowest $\Delta F_t^{\text{split}}$
   (§4.4) agree with the one that has the lowest $-\log Z_t$ after descent?  Compare also with
   ranking by the excess $\mu_{l,k} - 2\,d\,t^2$.

Checked so far (one small scene, $d = 5$, three levels with 2, 3, 2 atoms, 400 data, affine
rule, double precision):

- the second-order formula for $\Delta F_t$ in §4.1 agrees with the actual change of the data
  term to four digits as the split size goes to zero;
- $\mathcal M_{l,k}$, formed in full with $d\,(d+1)$ rows, reproduces $\mathcal Q_{l,k}$;
- the ghost climb of §4.2 never decreased $g_l$ over 30 steps.

This checks the formulas, not the behaviour of the algorithm.  The size $a$ of a split and the
threshold $\mu > 2 d t^2$ have not been exercised: on that scene no direction was unstable.

Known limits:

- Near a split, the error of the determinant is of the same size as the quantity it decides.
- Levels with $s_l^2 \lesssim \sigma^2$ are fixed by the prior, not by the data.
- With $s_l = \sqrt2^{\,-l}$ and $d$ below a few hundred, the levels' critical temperatures
  overlap and the assignment of atoms to levels is not reliable.  The endpoint law is not
  affected by that.
- For the affine rule, atoms on a level with at most $d$ input states are tied together by the
  prior alone.
- The descent is serial: one move at a time, each followed by a full descent, slow near a
  critical $t$.
