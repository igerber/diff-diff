# Continuous Difference-in-Differences: Methodology Reference

**Paper:** Callaway, Goodman-Bacon & Sant'Anna (2024/2025), "Difference-in-Differences
with a Continuous Treatment," NBER Working Paper 32117 (arXiv: 2107.02637v8).

**R reference implementation:** `contdid` v0.1.0 (CRAN)

---

## 1. Problem Statement

In many DiD applications, treatment has a **dose** or intensity rather than binary on/off.
Examples: pollution exposure varying by distance, different minimum wage levels, varying
tax rates, different subsidy shares.

Binary DiD cannot:
1. Handle settings where all units receive *some* treatment (no clean untreated group)
2. Estimate dose-response relationships
3. Identify effects of marginal changes in treatment intensity

### What goes wrong with TWFE

The standard TWFE regression for continuous DiD:

```
Y_{i,t} = theta_t + eta_i + beta^{twfe} * D_i * Post_t + v_{i,t}    (Eq. 1.1)
```

beta^{twfe} suffers from multiple simultaneous problems:
- **Negative weights on levels**: Weights on ATT(l|l) integrate to *zero*, not one.
  Below-average dose units get negative weight.
- **Selection bias under standard PT**: A contamination term persists even under
  standard parallel trends.
- **Non-representative weighting under strong PT**: Even without selection bias,
  weights don't match the dose density, making beta^{twfe} sensitive to the untreated
  group share.
- **Scale dependence**: Rescaling dose (0-1 to 0-100) divides beta^{twfe} by 100, while the
  level effect ATT at the matching dose is unchanged. ACRT is an effect per unit of dose, so it
  is divided by 100 as well.

---

## 2. Setup and Notation

### Two-period baseline case

- Two periods: t=1 (pre), t=2 (post)
- In t=1, no unit is treated (all have dose 0)
- In t=2, some units receive dose D_i in D_+ subset (0, inf), rest remain at D_i = 0

### Key variables

| Symbol | Definition |
|--------|-----------|
| Y_{i,t} | Outcome for unit i at time t |
| D_i | Dose (treatment intensity). D_i in D = {0} union D_+ |
| D_+ = (d_L, d_U) | Support of continuous dose among treated |
| Y_{i,t}(d) | Potential outcome under dose d |
| Delta Y | Y_{t=2} - Y_{t=1} |
| f_{D\|D>0}(d) | Dose density conditional on being treated |

### Multi-period staggered notation

| Symbol | Definition |
|--------|-----------|
| G_i | Timing group: period when unit i first treated |
| G = inf | Never-treated units |
| W_{i,t} = D_i * 1{t >= G_i} | Treatment exposure at time t |
| Y_{i,t}(g,d) | Potential outcome if first treated in period g with dose d |

### What is a "dose"? What is a "group"?

- **Dose**: The amount/intensity of treatment. Can be continuous or multi-valued discrete.
  Crucially, dose is **time-invariant** for each unit (the amount doesn't change once assigned).
- **Group**: In two-period case, all units with the same dose d. In multi-period case,
  characterized by both timing (G_i) and dose (D_i).

---

## 3. Target Parameters / Estimands

### 3.1 Level treatment effects

**Local ATT** (effect of dose d on units who received dose d'):
```
ATT(d|d') = E[Y_{t=2}(d) - Y_{t=2}(0) | D = d']
```

When d' = d (the "own-dose" case):
```
ATT(d|d) = E[Y_{t=2}(d) - Y_{t=2}(0) | D = d]
```

**Global ATT** (effect of dose d across all treated):
```
ATT(d) = E[Y_{t=2}(d) - Y_{t=2}(0) | D > 0]
```

Key distinction: ATT(d|d) != ATT(d) when there is selection into dose groups on
treatment effects. Under standard PT, only ATT(d|d) is identified. When strong PT
holds as well, ATT(d|d) = ATT(d).

### 3.2 Average causal response (ACRT)

For **continuous** treatment:
```
ACRT(d|d') = d/dl ATT(l|d') |_{l=d}
ACRT(d)    = d/dd ATT(d)
```

For **discrete** (multi-valued) treatment:
```
ACRT(d_j|d_k) = [ATT(d_j|d_k) - ATT(d_{j-1}|d_k)] / (d_j - d_{j-1})
```

Level effects = height of dose-response curve (switching from 0 to d).
Causal responses = slope of dose-response curve (marginal increase in d).
These coincide for binary treatment; they diverge for continuous treatment.

### 3.3 Summary parameters

Four natural scalar summaries:
```
ATT^{loc}   = E[ATT(D|D)   | D > 0]    -- local levels, weighted by dose density
ATT^{glob}  = E[ATT(D)     | D > 0]    -- global levels, weighted by dose density
ACRT^{loc}  = E[ACRT(D|D)  | D > 0]    -- local slopes, weighted by dose density
ACRT^{glob} = E[ACRT(D)    | D > 0]    -- global slopes, weighted by dose density
```

`loc` = each dose group's own curve. `glob` = single curve for all treated.

### 3.4 Multi-period parameters

Group-time-dose specific:
```
ATT(g,t,d|g,d) = E[Y_t(g,d) - Y_t(0) | G=g, D=d]
```

Aggregated across groups/periods by dose:
```
ATT^{dose}(d|d) = weighted average of ATT(g,t,d|g,d) across (g,t) cells
```

Event-study versions:
```
ATT^{es}_{loc}(e) = E[ATT^{dose,es}(D|D,e) | G+e in [2,T], G <= T]
```

where e = event time (periods since treatment).

---

## 4. Identifying Assumptions

### Assumption PT (Standard / Weak Parallel Trends)

For all d in D_+:
```
E[Y_{t=2}(0) - Y_{t=1}(0) | D = d] = E[Y_{t=2}(0) - Y_{t=1}(0) | D = 0]
```

The average change in untreated potential outcomes is the same for every dose group and the
untreated group; outcome levels may differ. Direct analog of binary DiD parallel trends.

**Identifies**: ATT(d|d), ATT^{loc}. Does NOT identify ATT(d), ACRT, or any
cross-dose comparison.

### Assumption SPT (Strong Parallel Trends)

For all d in D:
```
E[Y_{t=2}(d) - Y_{t=1}(0) | D > 0] = E[Y_{t=2}(d) - Y_{t=1}(0) | D = d]
```

Given PT, SPT is equivalent to ATT(d|d) = ATT(d) for all d (pp. 12-13): no selection into
dose groups on the basis of the average effect of the dose. SPT alone does not imply it, because
SPT does not require PT for every dose group.

**Identifies**: ATT(d), ACRT(d), ACRT^{glob}, and cross-dose comparisons have causal
interpretation. Theorem 3.3 uses SPT for this in place of PT, not on top of it.

### Other assumptions

- **No anticipation**: Y_{i,t=1} = Y_{i,t=1}(0) for all units
- **Overlap**: P(D=0) > 0 (untreated units exist); f_{D|D>0}(d) > 0 on D_+
- **Multi-period PT-MP**: E[Delta Y_t(0) | G=g, D=d] = E[Delta Y_t(0) | G=inf, D=0]

### Comparison to binary DiD

When D in {0,1}: PT = SPT, ATT(1|1) = ATT(1) = ATT^{loc} = ATT^{glob},
ACRT = ATT. Everything collapses to standard Callaway & Sant'Anna (2021).

---

## 5. Estimation Procedures

### 5.1 Discrete treatment: saturated regression

**Implemented** via `ContinuousDiD(treatment_type="discrete")`.

When dose takes values d_1, ..., d_J (Eq. 4.1):
```
Delta Y_i = beta_0 + sum_{j=1}^{J} 1{D_i = d_j} * beta_j + epsilon_i
```

- beta_j estimates ATT(d_j)
- (beta_j - beta_{j-1}) / (d_j - d_{j-1}) estimates ACRT(d_j)
- Standard OLS inference applies

**Implementation notes (diff-diff):**
- **Intercept-free form.** The library subtracts the control counterfactual first
  (`Delta_tilde_Y_i = Delta Y_i - mean_control(Delta Y)`; with covariates see §6, "The dose curve
  with covariates") and then regresses `Delta_tilde_Y` on the `J` **indicator columns without an
  intercept** (`beta_j = mean_{D=d_j}(Delta_tilde_Y) = ATT(d_j)`). The paper's `beta_0` is the
  control-group trend `E[Delta Y | D = 0]`, which is exactly what the control-mean subtraction
  removes — so the two formulations coincide, and each `beta_j` is a per-level 2×2 DiD.
- **ACRT boundary (backward difference to `d_0 = 0`).** ACRT is the paper's backward difference on
  the grid `{d_0 = 0, d_1, ..., d_J}` where `d_0 = 0` is the omitted (untreated) category with
  `ATT(0) = 0`: `ACRT(d_j) = [ATT(d_j) - ATT(d_{j-1})]/(d_j - d_{j-1})`. At the lowest positive dose
  this references the zero-dose baseline, `ACRT(d_1) = ATT(d_1)/d_1`, so a single positive dose
  (`J = 1`, e.g. binary `D in {0,1}`) gives `ACRT(d_1) = ATT(d_1)/d_1` and, for `d_1 = 1`, the
  documented binary identity `ACRT = ATT`. **reg vs dr:** both share
  `ACRT(d_j)` and its SE for `j >= 2`, but `ACRT(d_1)` references the fixed baseline `ATT(0) = 0`, so
  they differ there by `eta_cont/d_1`. R `contdid` v0.1.0 does not implement
  the discrete path (§9, "Current limitations"), so there is no external R anchor — validated R-free
  (REGISTRY § ContinuousDiD Note #6).
- **Basis swap.** Estimation reuses the entire B-spline machinery by swapping the design /
  evaluation / derivative trio for an indicator / identity / finite-difference trio; the analytical
  SE of `ATT(d_j)` is the per-level 2×2 DiD SE with a leverage correction (§6) on fits without a survey design, without covariates and with a
  single post-treatment cell (except where the cell's control-side variance is not identified, §6,
  and at a level held by a single unit, which adds the plug-in variance of its error, §6);
  with covariates the levels come from the regression described in §6;
  with several cells the curve averages them and several cohorts add the cohort-share term (§6). With survey weights the analytical SE is the
  square root of the design-based variance of the once-weighted per-unit influence function plus the part its
  residuals miss (§6), under Taylor linearization or replicate weights, with the control mean and
  the averages over cohorts and doses from a jackknife (§6) (REGISTRY § ContinuousDiD Note #6). Multi-cohort fits with heterogeneous dose
  support across cohorts raise `NotImplementedError` (support-aware aggregation is deferred).

### 5.2 Continuous treatment: parametric (B-spline sieve)

**This is the default in the R package and the recommended starting point.**

For each (g,t) 2x2 cell:

1. Compute untreated counterfactual: E_n[Delta Y | D=0]
2. Demean treated outcomes: Delta tilde{Y}_i = Delta Y_i - E_n[Delta Y | D=0] for D_i > 0
3. Construct B-spline basis psi^K(D) of degree `degree` with `num_knots` interior knots
4. OLS regression among treated (Eq. 4.4):
   ```
   Delta tilde{Y}_i = psi^K(D_i)' beta_K + epsilon_i
   ```
5. Evaluate at dose grid (Eq. 4.5):
   ```
   ATT(d)  = psi^K(d)' * hat{beta}_K
   ACRT(d) = (d/dd psi^K(d))' * hat{beta}_K
   ```

**R package defaults**: degree=3 (cubic), num_knots=0 (global polynomial),
dose grid = quantiles P10 to P99 in 1% steps (90 points). With several cohorts whose dose ranges
overlap, the library keeps only the grid points inside the common range; when they do not overlap
it keeps the pooled grid and withholds per point (§6, "Doses outside a cohort's dose range").

### 5.3 Continuous treatment: nonparametric CCK

Adapts Chen, Christensen & Kankanala (2025) sieve estimator with data-driven
dimension selection. Same regression framework as 5.2 but:

- Sieve dimension K is selected automatically via Lepski-type method (Algorithm 1)
- Provides honest, sup-norm rate-adaptive uniform confidence bands
- **Restricted to two-period settings** (no staggered adoption)

Algorithm for sieve dimension selection:
1. Define candidate set K = {2^k + 3 : k in N_+ or k = 0}
2. Compute K_max based on sample size
3. For each K in candidate set, test stability of estimates across K values
4. Select smallest K where estimates are stable (within bootstrap critical value)

### 5.4 Summary parameter estimation

**ATT^{loc} (binarized DiD)**: Without covariates, under PT:
```
ATT^{loc} = E[Delta Y | D > 0] - E[Delta Y | D = 0]
```
Simple difference in means between any-treated and untreated, printed by `summary()` as
`ATT_loc`. It equals `ATT^{glob}` under SPT (Eq. 4.6). With `covariates=` the `reg` or `dr`
adjustment replaces the simple difference, and the two can differ (REGISTRY ContinuousDiD Note #19).

**ACRT^{glob} (plug-in)**:
```
ACRT^{glob} = (1/n_{D>0}) * sum_{i: D_i > 0} ACRT(D_i)
```
Average the estimated ACRT curve over treated units' doses.

With several `(g,t)` cells the library does this inside each cell, with the cell's own curve and its
own cohort's doses, and then averages the cells:
```
ACRT^{glob}      = sum_{g,t} pi_g / T_g * ACRT^{glob}(g,t)
ACRT^{glob}(g,t) = sum_{i in g} w_i * ACRT(g,t,D_i) / sum_{i in g} w_i
```
where `w_i` is the survey weight (1 without one), `pi_g` the cohort's share of the contributing
treated units' total weight and `T_g` its number of contributing post-treatment cells. That is not the average of the
reported, already aggregated `ACRT(d)` curve over the pooled doses: the two differ when both the
slopes and the dose mix vary across cohorts (REGISTRY § ContinuousDiD Note #12).

### 5.5 Multi-period estimation

For staggered adoption: apply two-period estimation to each (g,t) cell separately,
then aggregate. The R package handles this via the `ptetools` framework.

For event-study ATT^{es}_{loc}(e): can binarize treatment and use standard
Callaway & Sant'Anna (2021) machinery.

### 5.6 No untreated group (Remark 3.1)

When P(D=0) = 0 (all units receive some treatment), use the lowest dose group d_L
as comparison. Under PT, this recovers ATT(d|d) - ATT(d_L|d_L). Under SPT,
recovers ATT(d) - ATT(d_L).

**Implemented** via `control_group="lowest_dose"` (both `treatment_type="discrete"`
and the continuous B-spline path). Mechanically a control-group swap: the D=0
control pool is replaced by the d_L group, so `mu_0 = mean(ΔY | D = d_L)` and the
per-cell estimand becomes `ATT(d) - ATT(d_L)` (with `ATT(d_L) = 0` the omitted
reference). The continuous path requires a genuine mass point at d_L
(`P(D=d_L) > 0`, the Remark 3.1 identification condition); a singleton minimum
fails closed. Single-cohort only in v1 — multi-cohort (which needs a within-cohort
reference and support-aware cross-cohort aggregation) and `covariates=` ×
`lowest_dose` (conditional PT relative to d_L) raise `NotImplementedError`.

---

## 6. Inference

### Parametric / discrete case

Standard OLS inference applies. Can cluster as needed.

### Nonparametric CCK case

**Multiplier (Gaussian) bootstrap** — NOT standard nonparametric bootstrap:
1. Draw omega_i iid N(0,1) for i=1,...,n
2. Compute weighted sums of influence functions using these weights
3. Repeat B=1000 times
4. No re-estimation needed per bootstrap draw (computationally efficient)

**Pointwise confidence intervals**:
```
ATT(d) +/- z_{0.975} * sigma_K(d) / sqrt(n)
```

**Uniform confidence bands (UCBs)**:
1. Compute bootstrap distribution of sup-t statistic across all dose values
2. Critical value c_alpha from (1-alpha) quantile
3. Band: ATT(d) +/- (c_alpha + A * gamma) * sigma(d) / sqrt(n)
4. These are honest and rate-adaptive

### Summary parameter inference

ACRT^{glob} plug-in estimator is sqrt(n)-consistent and asymptotically normal.
Standard errors via influence functions or multiplier bootstrap.

### Estimated aggregation weights (library rule)

The cohort shares that weight the `(g,t)` cells and, for ACRT^{glob}, the treated dose mix are
sample quantities, so every aggregate's influence function carries their sampling variability
(with strata, a finite-population correction, PSUs or replicate weights the averages are computed again in each jackknife
sample instead, see below; `w_i` is the survey weight, 1 without one):

- **Cohort shares** (overall ATT and ACRT, `ATT(d)`, `ACRT(d)`, event-study bins): a treated unit of
  contributing cohort `g` adds `w_i (theta_g - theta) / sum(w)`, where `theta_g` is the cohort's own
  value and `theta` the aggregate. Zero with one cohort or equal cohort effects.
- **Dose mix** (ACRT^{glob} only, in every cell): a treated unit adds
  `w_i (ACRT(g,t,D_i) - ACRT^{glob}(g,t)) / sum_g(w)`, with `ACRT(g,t,.)` the cell's own curve: the
  sampling error of averaging it over the cohort's doses that were drawn (§5.4).

The analytical standard errors and the multiplier bootstrap use the same influence function. See
REGISTRY § ContinuousDiD Note #12 for the differences from R.

### Standard errors at rounding level (library rule)

On an outcome without noise, a standard error can be only rounding residue (when nothing
else, such as estimated cohort shares or the mix of doses, varies the estimate). A
positive standard error of at most `1e-12 * max|y|` is withheld with its t-statistic,
p-value and interval; the point estimate is kept. ACRT is a slope, so its cutoff is
multiplied by the sum of the absolute basis derivatives at the dose. The rule covers the
overall ATT, the overall ACRT, both curves and the event study, with analytical and
bootstrap inference. See `REGISTRY.md`, "Numerical conventions (all estimators)".

### Cells whose control-side variance is not identified (library rule)

Both the influence function and the multiplier bootstrap estimate the control side's variance
from the spread of the controls' scores in each `(g,t)` cell. When that spread is forced to zero
the control-side variance is not identified, and both would report an SE that leaves it out. This
happens with a single positive-weight control, with a control the covariate outcome regression
fits exactly (leverage 1), or, under a survey design, when every control lies in one PSU (on a
replicate-weight design, when every control carries the same replicate-weight ratios). The
library keeps the point estimates (unless the covariate identification rule below withholds them). For each target that carries weight on such a cell and that the
cell's control side enters, it reports NaN inference and warns once. Those targets are:

- the overall ATT, ATT(d) and the event-study bins, always;
- without covariates, every ACRT target when the spline design is rank-deficient;
- on a discrete treatment, ACRT(d_1) and ACRT^{glob}.

Controls in a certainty or full-census stratum are exempt, since their design variance is zero.
The full rule is REGISTRY § ContinuousDiD Deviation #11.

### Treated units the dose regression fits exactly (library rule)

A treated unit at leverage 1 in a cell's dose-response regression - the only unit of its cohort
at a discrete dose level, or the only one that identifies part of the spline (for example one unit
above the highest interior knot) or, with covariates, a covariate slope at its dose - has a zero residual, so the influence function carries none of
its error. A cohort's only treated unit also has a zero binarized-ATT score. The library adds a
separate plug-in term for each such unit: its exact loading on each target (the derivative of the
target with respect to its outcome change) times an error SD pooled from the cell's other treated
units, or, when they leave fewer than 20 effective residual degrees of freedom (fewer when a few units
carry most of the sampling weight), from its controls (the SD is
divided by the square root of the unit's weight under precision or frequency weights). With several post-treatment cells the unit's terms
are added in absolute value, a bound for any correlation of its errors across them. The analytical
variance adds the squared terms and uses a normal approximation for intervals. For the multiplier
bootstrap, each peer residual from the variance pool is divided by its model-implied residual SD
factor. Each cell's pool is centered and scaled to variance one, counting each row by its
frequency weight when present. The bootstrap draws a reflected, standardized peer residual
plus a normal term for the error in the peers' mean. The mean term has variance equal to the
sum of squared pool probabilities, or one divided by the number of observations under
frequency weights. Overall and dose targets that combine several post-treatment cells of the unit
keep the original normal draw: their variance term is the bound above, and a skewed draw of that
size would move the interval away from the estimate. So with rare errors that last over several periods
their coverage can stay low. Each event-study bin uses its own cell. All targets use the same pair
of random draws for a given unit and replicate. The combined draw is rescaled to variance one
because the loads already include each cell's pooled SD. Peers whose
own error makes up less than 80% of their residual's variance (such as two units alone at a dose) are
not drawn from, and a pool with fewer than 20 other observations is unusable. An unusable pool keeps
the original normal draw. With fewer than 500 such observations the peers show too little of the tails
of their error. The interval then runs to the outer limits of the two intervals from peer and from normal
draws, each tail of the p-value is the larger of the two, and the standard error is that of the normal
draws. Such an interval is never narrower than with normal draws alone. It often covers more than its
level: simulated 95% intervals covered 94 to 99% with 200 peers. The term assumes homoskedastic errors and the bootstrap assumes
the peers share the unit's error distribution (under precision weights, of the scaled errors). A jump
that hardly any of the peers show is missed: with one in 1% of the units and 200 peers, 95% intervals
covered 86%, as with normal draws. The term treats
the unit's role as a not-yet-treated control in earlier cells as independent. A dose a rounding
distance from a populated level is pooled with it (the
solve drops that direction), and a frequency weight above 1 is several observations, so neither is
fitted exactly. When neither pool leaves 20 residual degrees of freedom, every dose target of the cell (each
ATT(d), ACRT(d) and overall ACRT) gets NaN inference, and the binarized ATT too for a lone unit. All this is for fits without a design or with weights only. With strata, a
finite-population correction, PSUs or replicate weights the dose targets use the missing design variance of the
next section but one instead, and the overall ATT and the event study of a cohort's only treated unit have NaN
inference (see the jackknife below). The fit warns in every
case. See REGISTRY § ContinuousDiD Note #14.

### Doses where a few units determine the curve (library rule)

Below leverage 1 the dose regression still follows a unit of high leverage, so its residual is smaller than
its error. This happens at the highest of skewed doses, at an isolated dose, and at a dose level with few
units. The standard errors of ATT(d), ACRT(d) and ACRT^{glob} take a treated unit's error variance as `r^2 /
(1 - h) + h s^2`, with `h` its leverage and `s^2` the error variance pooled as in the previous section. The
first part enters the influence function (HC2); the second is a separate term, combined over a cohort's
post-treatment cells with the correlation of their residuals. Where nothing estimates `s^2`, HC3 is used.
The part with `s^2` assumes the same noise at all doses, so intervals at such doses are too narrow if the
noise is larger there. The combination over cells assumes that the errors of all of a cohort's units
correlate over time in the same way, so intervals are too narrow where the unit that determines the curve
has more persistent errors than the others. A unit that is a not-yet-treated control in
earlier cells is treated as independent of its later role. This rule covers fits without a survey design and
designs with weights only. The overall ATT and the event study do not use the dose regression and are not
affected. See REGISTRY § ContinuousDiD Note #18.

### The same doses under strata, PSUs or replicate weights (library rule)

With strata, a finite-population correction, PSUs or replicate weights the variance is a quadratic form in the
units' scores, built from contrasts between sampling units. The dose regression's residuals are too small in it
where few units or PSUs determine the curve. The library adds the expected missing part. It models the errors
as unit noise plus a shock shared by a sampling unit, estimates both variances from the residuals, and computes
how much of the design variance the residuals leave out. The errors are pooled over the cohort's treated units,
or over treated and control units together when the treated ones have too few degrees of freedom. The part also
covers units the regression fits exactly; when nothing estimates their error variance, the inference of
ATT(d), ACRT(d) and ACRT^{glob} is NaN. Under frequency weights without a named PSU every copy of a unit is a
sampling unit and a residual, as in the same data written out, except that a lone stored control adds none. In simulations the 95% interval of ATT(d) at the largest dose covers
the true value in 93-96% of samples, against 52-76% before. The part assumes the same error variance at all
doses, so intervals at the highest doses are still too narrow when the noise is larger there. When
nothing in the data estimates the shared shock (as many treated PSUs as basis functions, one dose each, and all
controls in one certainty PSU), the inference of the curve and ACRT^{glob} is NaN with a warning. See REGISTRY
§ ContinuousDiD Note #20.

### The overall ATT and the event study under strata, PSUs or replicate weights (library rule)

These targets are averages of weighted treated minus control means. The linear design variance uses deviations from
those means. When one PSU holds most of the weight of a side, the mean follows it and its shock hardly reaches the
standard error; in a PSU with treated and control units the two sides can also cancel. The library computes the
estimates again without one PSU at a time, the other PSUs of its stratum taking its weight, and builds the variance
from the changes (a stratified delete-one-PSU jackknife; Karim, Nielsen, MacKinnon and Webb 2026 without strata). With
replicate weights the means are computed again in each replicate. No refit is needed, since both work from PSU totals.
Replicate weights on another scale than the full weights are first divided by their average total relative to the full
weights, for every target, so `replicate_scale` must not correct for such a factor.
Under frequency weights without a named PSU one copy of a unit is left out at a time.
With 16 of 20 treated units in one PSU the analytical 95% interval of the overall ATT covers the true value in 95% of
samples, against 72% with the linear variance; in ordinary designs the two are close. The bootstrap's percentile
intervals have the same variance but are too narrow with few PSUs (coverage 71% with two sites, 90% with ten).

ATT(d) and, on a discrete treatment, ACRT(d_1) and ACRT^{glob} use the control mean, whose change enters in the same
way. With one dose level ATT(d) is the overall ATT and has its standard error, except where only a single treated
unit withholds that one (ATT(d) then keeps the rules of the two sections above). A mean that is gone without one sampling
unit has no such variance: the inference of the overall ATT and of the event-study bins that use it is NaN with a
warning. This is the case for a cohort with a single treated unit, for a side of a cell in one PSU, and when a
replicate gives one side of a cell no weight. The event-study standard errors differ from `CallawaySantAnna`'s default
ones. They equal its `vcov_type="jackknife", cluster=` ones for PSUs without strata, equal weights, no anticipation and
the same estimated cells, when leaving out a PSU removes none of them; that option takes no survey design. See REGISTRY
§ ContinuousDiD Note #21.

Under these designs two further averages are computed again in each sample, with the fitted coefficients held fixed: the
cohort shares in ATT(d), ACRT(d) and ACRT^{glob}, when several cohorts contribute, and the treated dose mix in
ACRT^{glob}. Without this the mean over the doses follows a dominant PSU's doses: with one dose per PSU, one PSU of 16
beside six of 2 and effect `2 d^2`, the interval of ACRT^{glob} covered 76% of samples, now 90%. The standard error can be
too large there when the effect is linear in the dose or shocks are large. ACRT^{glob} has no standard error when one PSU
holds all but a rounding share of a contributing cohort, or a replicate leaves it without weight, unless its slope is the
same at every dose; ATT(d) and ACRT(d) keep theirs, unless one replicate removes every contributing cohort at once and
the cohorts' values differ. When one PSU holds the whole cohort, the rule of the next section
withholds all of them.

### Cells whose treated-side variance is not identified (library rule)

Under a survey design the treated side has the same problem. The treated scores of a cell are
centered within its treated units (the dose regression's score sums to zero over them), so when
two or more positive-weight treated units all lie in one PSU (on a replicate-weight design, carry
the same replicate-weight ratios), that PSU's score total is zero and a shock it shares never
reaches the variance. The library keeps the point estimates, reports NaN inference for every
target the cell enters (the overall ATT, ATT(d), ACRT(d), ACRT^{glob} and the event-study bins),
and warns once. On a discrete treatment the same holds for the units at one dose level; there only
the targets that depend on that level's coefficient lose their inference: ATT(d_j), ACRT(d_j),
ACRT(d_{j+1}) and, unless its weight on that level cancels, ACRT^{glob}. The overall ATT and the
event study keep their standard errors, since their treated score is centered over the whole cell.
The rule covers only full concentration; when one PSU holds most of the weight, the two preceding
sections apply. Treated units in a certainty or full-census stratum are exempt. Under frequency weights
without a named PSU the rule also covers a cohort with one stored treated unit of frequency above 1, with weights only
too: identical copies do not show how treated units vary. A cohort's only treated unit of frequency 1
is covered by the preceding section, and a single unit at a dose by the added variance of the one before it. The full rule is REGISTRY § ContinuousDiD Note #15; the spline analog,
where the units that carry the curve at some doses all come from one PSU, is covered by the added variance of
that section (Note #20).

### Covariate-adjusted targets the controls do not identify (library rule)

With `covariates=`, each cell's treated counterfactual comes from the controls' outcome
regression. When a covariate is collinear among the controls only - constant among them while
treated units take other values, or a category no control has - that regression's coefficients are
not unique, and treated units whose covariates leave the span of the controls' covariates get a
counterfactual that depends on how the covariates are written: in issue #1004's example the overall
ATT was 1.57 against a true 2.47, the same under `x`, `x + 2` and `3x`.

The library finds those units exactly (integer arithmetic on the covariates as given: a profile
some control shares, or one on the controls' dependency, is kept; any departure from it is
flagged) together with the shifts their counterfactual can take:

- the overall ATT is withheld when the shifts do not sum to zero, and keeps its estimate with NaN
  inference when they do but are not the same for every treated unit; under `dr` the propensity
  model has no overlap there, so the overall ATT is withheld and that model is not fitted;
- the dose curve uses the controls only through the overall ATT (next section), so every `ATT(d)`
  follows it, and on the discrete path the lowest level's slope (measured from the fixed baseline)
  and the overall ACRT; all other slopes are kept, under `reg` and `dr`.

A withheld estimate is NaN with NaN inference. Aggregates, event-study bins and
`group_time_effects` follow the cells; one warning names the cells and covariates. The same targets
are withheld when covariates are so nearly collinear among the controls that the control regression
drops a direction in which they differ, which has its own warning. A duplicate up to rounding (the
same covariate in other units) is dropped without effect and still reported, except that near the
rank cutoff (a ratio of about `1e-7`) it can change which columns are kept and so withhold these
targets, with the warning. See REGISTRY ContinuousDiD Note #17 and
`benchmarks/python/cdid_covariate_identification_repro.py`.

When a cell has fewer control units than control-regression parameters (the covariates plus
an intercept), the fit raises `ValueError` naming the cohort, period and both counts. This is
independent of `rank_deficient_action`, in both `reg` and `dr`.

### The dose curve with covariates (library extension)

Under conditional parallel trends and conditional strong parallel trends (CGBS supplementary
appendix SE.3) the effect at given covariates is identified,
`ATT_x(d) = E[Delta Y | X = x, D = d] - E[Delta Y | X = x, D = 0]`. The reported curve averages it over
the covariates of all treated units, `ATT(d) = E[ATT_X(d) | D > 0]` (Hettinger et al. 2025,
arXiv 2401.14355). The library estimates it with a linear regression among the treated units of the
outcome change on the dose basis and its products with the centred covariates, that is, with a
separate covariate slope for each dose level or spline term:

- the shape of the curve and its slopes come from this regression, evaluated at the average treated
  covariates; they use no control;
- the level comes from the overall ATT (`reg` or `dr`), whose adjustment uses the controls.

Averaging the units at each dose with their own covariates instead would give `ATT(d|d)`, and slopes
that mix the dose response with the change in covariates, whenever the effect varies with a
covariate related to the dose. This is what the library reported through version 4.4.0 (issue #1307).

What to know when using it:

- The overall ATT averages the effects of the doses units received. It can differ from the
  average of the reported `ATT(D_i)` when the effect varies with covariates that are related to the
  dose.
- `dr` is doubly robust for the control trend only. The treated regression is linear in the
  covariates: for an effect curved in a covariate, add its square.
- **Overlap.** Averaging over all treated units needs units at every dose with the covariates found
  among them. Where the units at a dose cover only part of those values, `ATT(d)` extrapolates the
  linear model, under `reg` and `dr` alike. Compare the covariates across doses before reading the curve. With
  discrete doses a warning names the doses whose units do not surround the average treated covariates; the
  estimates are kept. Spline fits are not checked.
- `ATT(d)` needs every covariate slope at `d`. A category missing at a dose, too few treated units for
  the covariates (a spline cell needs about `K (1 + p)` units for `K` basis functions and `p`
  covariates: 20 for the default cubic with 4), or treated covariates that are nearly collinear
  withhold the targets concerned, in the cell and in the aggregates that use it. A warning names the
  cohorts, doses and reason; `rank_deficient_action="error"` raises. The overall ATT and the event
  study stay. Merge rare categories, drop a covariate, use `degree=1`, or leave a small cohort out.
- The separate slopes cost precision when the effect does not vary with the covariates.

See REGISTRY ContinuousDiD Note #19 and `benchmarks/python/cdid_covariate_curve_repro.py`.

### Doses outside a cohort's dose range (library rule)

The aggregate curve averages the cohorts' cell curves with fixed cohort shares,
`ATT(d) = sum_g P(G=g | treated) mean_t ATT_gt(d)`. The spline basis spans the pooled treated
doses, so at a dose that one cohort never received its curve is extrapolated, and the average is
not identified there (Appendix C, Assumption 2-MP(a), asks every cohort to have positive dose
density on the whole support). The fixed shares are the aggregation of this library and of
`contdid`; the paper's `ATT^{dose}(d|d)` (Appendix C.1) weights the cohorts by
`P(G=g | D=d, G<=T)`, which changes with the dose, and is not implemented. On the spline path the
library therefore:

- restricts the default grid (R's P10-P99 quantiles of the pooled doses) to the common range of
  the doses of the cohorts that can contribute (a post-treatment period and its base period in
  the panel); when the common range holds no grid point it uses the same quantiles of the
  doses inside it, and when the ranges do not overlap it keeps the pooled grid (these pre-fit
  ranges choose the grid; the rule below decides which of its points are withheld);
- reports NaN ATT(d), ACRT(d) and NaN inference at any grid dose (default or explicit `dvals`)
  outside the range of a cohort with a post-treatment cell, with one warning naming the cohorts
  and their ranges.

A cohort's range uses its units with a positive dose (above `d_L` under `lowest_dose`) and, under
a survey design, positive weight. A contributing cohort with a single dose has no slope to
identify (2-MP(a) fails for it at every other dose): ACRT(d) and overall ACRT are then NaN with
NaN inference and a warning, while ATT(d) is kept where every cohort's doses identify it. More generally, when a contributing cohort has
more units than basis functions but too few distinct doses for the spline (two doses under the
default cubic), a target its doses do not identify - an ATT(d) between them, an ACRT(d) or the
overall ACRT - would depend on which basis columns the solver drops; it is NaN with NaN inference
and a warning, in the aggregate and in that cohort's `group_time_effects`. When the average slope is
identified but the slope at each dose is not, overall ACRT keeps its estimate and its inference is
NaN, because its standard error uses each unit's slope. When a contributing cohort's doses cover so
small a share of the pooled range (about 1% or less under the default cubic) that the solver can fit
only a lower-order curve, ATT(d), ACRT(d) and overall ACRT are all NaN with NaN inference and a
warning. The check covers curves that vary on the scale of the cohort's dose range: one with a much
narrower spike at a knot, or with outcome noise millions of times smaller than the curve, can still
be reported from the reduced fit with a wrong estimate and interval. The overall ATT and the event study are not
affected, except that on a replicate-weight design a withheld dose column no longer reduces the
fit's survey degrees of freedom, which the overall targets and the event study use. The full rule is REGISTRY § ContinuousDiD Deviation #16.

### Treated units with zero dose under a survey design (library rule)

The fit drops treated units whose dose is zero, and the point estimates use the remaining units.
With a survey design, the dropped units stay in the variance design with zero weight and zero
influence (domain estimation): strata, PSU counts, FPC and the survey degrees of freedom come from
the full design. For replicate-weight designs this gives the same result as using the remaining
units' design. See REGISTRY § ContinuousDiD Note #13.

---

## 7. TWFE Decomposition (Theorem 3.4)

Four decompositions of beta^{twfe}, each revealing a different pathology:

| Decomposition | Weights positive? | Sum to 1? | Selection bias (under PT)? |
|:---|:---:|:---:|:---:|
| (a) Causal response | Yes | Yes | Yes |
| (b) Levels | No | No (sum to 0) | N/A |
| (c) Scaled levels | No | Yes | N/A |
| (d) Scaled 2x2 | Yes | Yes | Yes |

Even under SPT (best case), decomposition (a) uses TWFE-specific weights that
don't match the dose density, making beta^{twfe} an unappealing summary.

---

## 8. Key Theorems

| Theorem | Statement (plain English) |
|---------|--------------------------|
| 3.1 | Under PT: ATT(d\|d) = E[Delta Y \| D=d] - E[Delta Y \| D=0]. The local ATT for each dose group is identified by the standard DiD comparison. |
| 3.2 | Under PT: cross-dose comparisons mix causal effects with selection bias. The derivative of E[Delta Y\|D=d] does NOT identify ACRT without stronger assumptions. |
| 3.3 | Under SPT: ATT(d) = E[Delta Y\|D=d] - E[Delta Y\|D=0], and ACRT(d) = d/dd E[Delta Y\|D=d]. Cross-dose comparisons are causal. |
| 3.4 | TWFE decomposition: beta^{twfe} admits four representations, all problematic. |
| Cor 3.1 | ATT^{glob} = binarized DiD. ACRT^{glob} = weighted average of dose-specific slopes. |
| C.1 | Multi-period: ATT(g,t,d\|g,d) = E[Y_t - Y_{g-1}\|G=g,D=d] - E[Y_t - Y_{g-1}\|W_t=0]. |

---

## 9. R Package Implementation Details

### API surface

Main function: `cont_did()` returns `pte_dose_results` or `dose_obj`.

Key parameters:
```
cont_did(yname, dname, gname, tname, idname, data,
         target_parameter = "level"|"slope",
         aggregation = "dose"|"eventstudy"|"none",
         treatment_type = "continuous"|"discrete",
         dose_est_method = "parametric"|"cck",
         dvals = NULL,
         degree = 3, num_knots = 0,
         control_group = "notyettreated"|"nevertreated"|"eventuallytreated",
         anticipation = 0,
         bstrap = TRUE, boot_type = "multiplier", biters = 1000,
         cband = FALSE, alp = 0.05,
         base_period = "varying",
         ...)
```

### Core algorithm per (g,t) cell

1. Extract 2x2 subset: target group (g) + control group, pre-period + post-period
2. Construct B-spline basis from treated units' doses using `splines2::bSpline()`

   > **Boundary knot note**: The B-spline boundary knots are set from the
   > training doses (`range(dose_treated)`). Evaluation at `dvals` is clamped
   > to these boundaries. R's `contdid` v0.1.0 uses `range(dvals)` as boundary
   > knots when evaluating, which can cause extrapolation artifacts. This is an
   > intentional deviation. Clamping does not stop a cohort's curve from being
   > extrapolated past that cohort's own doses; the aggregate is withheld there
   > (§6, "Doses outside a cohort's dose range").

3. OLS: regress Delta Y on B-spline basis
4. Evaluate fitted spline at `dvals` -> ATT(d) vector
5. Evaluate derivative of spline at `dvals` -> ACRT(d) vector
6. Return estimates + influence functions for bootstrap

### Aggregation

- **`"dose"`**: Average across (g,t) cells at each dose point -> dose-response curve
- **`"eventstudy"`**: Average across dose at each event time e -> dynamic effects
- **`"none"`**: Return disaggregated (g,t,d) results

### Data conventions

- **Dose is time-invariant**: Set to actual value in ALL periods (pre and post)
- **Never-treated**: G=0, dose forced to 0 internally
- **Balanced panel required** in v0.1.0
- Units with treatment timing but zero dose are dropped

### Default dose grid

```
dvals = quantile(dose[dose > 0], probs = seq(0.10, 0.99, 0.01))
```
90 evaluation points, P10 to P99. Provides implicit tail trimming.

### Knot placement

Quantile-based by default: `choose_knots_quantile(dose[dose > 0], num_knots)`.
With `num_knots=0`, no interior knots (global polynomial of given degree).
When many units share a dose, a knot that falls on the lowest or highest dose, or that repeats one
dose more than `degree - 1` times (once for a linear spline), is left out with a warning (`contdid`
stops with an error at the boundary).
Knots are built **once globally** from all positive doses (of units with positive survey weight), not per (g,t) cell.
This ensures a common basis space across cells so that dose-response vectors
can be meaningfully aggregated.

### Dependencies mapping (R -> Python)

| R Package | Purpose | Python Equivalent |
|-----------|---------|-------------------|
| `splines2` | B-spline basis + derivatives | `scipy.interpolate.BSpline` + custom derivative |
| `sandwich` | Robust variance | Already in diff-diff `linalg.py` |
| `ptetools` | Group-time iteration, aggregation, bootstrap | Reimplement (mirrors existing CS framework) |
| `MASS::ginv` | Pseudo-inverse | `numpy.linalg.pinv` |
| `npiv` | CCK nonparametric | Reimplement for CCK method |

### Current limitations (v0.1.0)

- Covariates not supported (xformula = ~1 only)
- Discrete treatment not yet implemented
- Unbalanced panels not supported
- CCK restricted to 2-period case
- Repeated cross-sections not supported

---

## 10. Implementation Priorities for diff-diff

### Phase 1 (Core)
1. Parametric B-spline estimation for two-period case
2. ATT(d) and ACRT(d) dose-response curves
3. Summary parameters: ATT^{glob}, ACRT^{glob}
4. Bootstrap inference (multiplier)

### Phase 2 (Staggered)
5. Multi-period extension via (g,t) cell iteration
6. Dose aggregation and event-study aggregation
7. Control group options (not-yet-treated, never-treated)

### Phase 3 (Advanced)
8. CCK nonparametric estimation
9. Uniform confidence bands
10. Covariates support — **implemented** for outcome-regression (`reg`) and doubly-robust (`dr`)
   under conditional parallel trends (`covariates=`, `estimation_method=`). Each `(g,t)` cell's overall
   ATT replaces the unconditional control mean with a covariate-adjusted counterfactual (`reg`:
   `ΔY_i − X_i'γ̂`; `dr`: additionally minus the DRDID augmentation `η̄_cont`); the dose curve comes from a
   regression among the treated with a separate covariate slope per dose term (§6). On the single-cell validation panels, scalar `att` + SE match
   `DRDID::reg_did_panel` / `drdid_panel` (they need not where a control is fitted exactly, so the control-side variance is not identified, or for a cohort's only treated unit, whose error adds a plug-in variance - §6). `ipw`
   is not offered on the dose curve (it has no outcome regression to separate the covariates' part of
   the treated outcomes from the dose's), and `covariates=` + `survey_design=` is deferred. See REGISTRY
   § ContinuousDiD Note #19 and
   Note #5.

### Defer
- TWFE decomposition diagnostics

*Discrete treatment (saturated regression) is now implemented — see § 5.1.*
*Lowest-dose-as-control (Remark 3.1) is now implemented via `control_group="lowest_dose"` — see § 5.6.*
