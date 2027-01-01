# Paper Review: Estimating dynamic treatment effects in event studies with heterogeneous treatment effects

**Authors:** Liyang Sun (MIT), Sarah Abraham (Cornerstone Research)
**Citation:** Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. *Journal of Econometrics*, 225(2), 175-199. https://doi.org/10.1016/j.jeconom.2020.09.006
**PDF reviewed:** `papers/sa.pdf`, the published journal version (25 PDF pages = printed pp. 175-199; not committed, like all paper PDFs). Equation numbers are those of this version.
**Review date:** 2026-12-31

---

> **Scope.** Sections 1-6, Appendices A-C and the tables were read in full; the pages with Definition 4 and Proposition 6 (pp. 196-198) were checked against the rendered PDF, not only its text layer. The estimator is Section 4 with Appendix C. Section 3 and Appendices A-B decompose the conventional two-way fixed effects (FE) event study and are summarised only as far as they motivate the estimator.
>
> **Main result for this library.** Proposition 6 gives the asymptotic variance of the interaction-weighted estimator as the **sum of two terms**: the sampling error of the estimated cohort shares and that of the regression coefficients. The standard errors of `SunAbraham` contain both; `fixest::sunab`, and `SunAbraham(cohort_shares="fixed")`, contain the second only. See "Gaps and Uncertainties".

---

## Methodology Registry Entry

*This file supplements the `## SunAbraham` section of `docs/methodology/REGISTRY.md`, which remains the implementation contract.*

## SunAbraham

**Primary source:** Sun & Abraham (2021), DOI above.

**Setup (Section 2, p. 177):** a random sample of `N` units over `T + 1` periods, `T` fixed, i.i.d. across units; Appendix A states a balanced panel. Treatment is absorbing. `E_i` is the period of first treatment and defines the cohort; `E_i = ∞` for never-treated units. `D^ℓ_{i,t} = 1{t - E_i = ℓ}`, and 0 for never-treated units (p. 180).

**Building block (Definition 1, Equation 3, p. 177):**

```
CATT_{e,ℓ} = E[ Y_{i,e+ℓ} - Y^∞_{i,e+ℓ} | E_i = e ]
```

**Key implementation requirements:**

*Assumptions (Section 2.2, p. 178):*
- **Assumption 1, parallel trends in baseline outcomes:** `E[Y^∞_{i,t} - Y^∞_{i,s} | E_i = e]` is the same for all `e` in the support of `E_i`, for all `s ≠ t`. If never-treated units are unlikely to satisfy it, they should be excluded from the estimation (p. 178).
- **Assumption 2, no anticipation:** `E[Y^e_{i,e+ℓ} - Y^∞_{i,e+ℓ} | E_i = e] = 0` for all `e` and all `ℓ < 0`. It may be limited to a subset of pre-periods if the periods with anticipation are known. The pre-period and the control cohorts must then be chosen so that their outcomes are free of anticipation (p. 187); the default pre-period `e - 1` is not, if units anticipate by one period.
- **Assumption 3, homogeneity:** `CATT_{e,ℓ}` does not depend on `e`. The proposed estimator does **not** need it. For the conventional FE event study it is not enough by itself: effects from excluded periods can still contaminate a coefficient (Proposition 4, p. 183).
- **Assumption 4 (p. 197), for the asymptotic distribution:** at least two cohorts not treated at `t = 0`; `(E_i, Y_i)` i.i.d. across units; nonzero finite fourth moments of `(B_{i,t}, ε_{i,t})`; the double-demeaned regressor matrix has full rank (the regressors of an empty cohort are discarded).

*Why not the FE event study (Section 3):*
- Under parallel trends its coefficient `μ_g` is a linear combination of `CATT_{e,ℓ}` from its own bin (weights sum to 1), from other included bins (weights sum to 0 per bin) and from excluded periods (weights sum to -1); Proposition 2, with the weights of Proposition 1, which decomposes differences in trends without any assumption.
- Leads can be nonzero under parallel trends and no anticipation (Proposition 3), so they are not a valid pre-trend test without strong assumptions (Section 3.7).

*Target (Equation 26, p. 186):*

```
ν_g = (1/|g|) Σ_{ℓ∈g} Σ_{e∈h^ℓ} CATT_{e,ℓ} · Pr{ E_i = e | E_i ∈ h^ℓ }
```

`h^ℓ` is the set of cohorts with an estimated interaction at `ℓ`: treated, not in the control set `C`, not treated at `t = 0`, and with `e + ℓ` inside the estimation sample. The paper prints the condition as `E_i ∈ [-ℓ, T-ℓ]`, a calendar window that does not express these exclusions. For a single relative period, `g = {ℓ}`, `ν_ℓ` is the average of `CATT_{e,ℓ}` weighted by the population shares of the cohorts. A bin of several relative periods is a **simple** average over `ℓ`.

*Estimator (Section 4.1, p. 186; Definition 4, p. 196):*

1. Estimate the interacted regression, with interactions left out for a set `C` of control cohorts and for `ℓ = -1` (Equation 27):

   ```
   Y_{i,t} = α_i + λ_t + Σ_{e∉C} Σ_{ℓ≠-1} δ_{e,ℓ} (1{E_i = e} · D^ℓ_{i,t}) + ε_{i,t}
   ```

   - With never-treated units: `C = {∞}`, all observations.
   - Without them: `C = {max E_i}`, the last-treated cohort, on `t = 0, ..., max E_i - 1` only.
   - A cohort treated at `t = 0` is excluded.
2. Estimate the weights by the sample shares `N_e / Σ_{e∈h^ℓ} N_e`, where `N_e` counts **units**. The control cohort does not count, even where it is observed at `ℓ`. Table 3 (p. 191) shows this: its estimate of 353 at `ℓ = -2` is the average of 299 (cohort 2, 176 units by Table 2) and 411 (cohort 3, 163 units).
3. Average (Equation 28, with `h^ℓ` as in C.5):

   ```
   ν̂_g = (1/|g|) Σ_{ℓ∈g} Σ_{e∈h^ℓ} δ̂_{e,ℓ} · N_e / Σ_{e∈h^ℓ} N_e
   ```

*What Step 1 estimates (Section 4.2, Definition 2, Equation 29):* `δ̂_{e,ℓ}` is the difference in differences of cohort `e` against `C`, with pre-period `s = e - 1` in calendar time. The controls must be untreated at both dates, `s` and `e + ℓ` (used in the proof, pp. 197-198). It is unbiased and consistent for `CATT_{e,ℓ}` under Assumptions 1 and 2 (Proposition 5). The paper says that without covariates and with never-treated units the approach coincides with Callaway & Sant'Anna (p. 187); for the conditions under which the two estimators of this library agree, see "Relation to Existing diff-diff Estimators".

*Standard errors (Proposition 6, p. 197; proof p. 198),* stated for one relative period `ℓ`. `B_{i,t}` stacks the interactions, `δ` their coefficients, and `vec(f^ℓ)` the shares at the positions of the interactions with relative period `ℓ` (zero elsewhere):

```
√N ( ν̂_ℓ - vec(f^ℓ)'δ )  →_d  N( 0,  δ' Σ_{f^ℓ} δ  +  Σ_ℓ )                          (C.7)

Σ_ℓ   = vec(f^ℓ)' V⁻¹ Var( Σ_t B̈_{i,t} ε̈_{i,t} ) V⁻¹ vec(f^ℓ),   V = Σ_t E[B̈_{i,t} B̈'_{i,t}]   (C.8)
        (sums over the periods of the estimation sample)

Σ_{f^ℓ}[e,e'] (nonzero block, e and e' in h^ℓ) = E[ η_i(e) η_i(e') | E_i ∈ h^ℓ ] / Pr{E_i ∈ h^ℓ},
                η_i(e) = 1{E_i = e} - Pr{E_i = e | E_i ∈ h^ℓ}  on units with E_i ∈ h^ℓ       (C.21)-(C.24)
```

- This is the variance of `√N ν̂_ℓ`; `Var(ν̂_ℓ)` is to first order `1/N` of it. A covariance matrix of `δ̂` from a regression is on the latter scale already.
- **First term: sampling error of the cohort shares.** Second term: the coefficients' variance, clustered by unit so that outcomes may be serially correlated.
- The two terms add without a covariance: the interacted regression is saturated in `E_i` and relative time, so `E[ε̈_{i,t} | E_i] = 0` (argument after Equation C.27).
- The first term has a simple form for one `ℓ`. With `w_e` the share of cohort `e` among the `N_h` units with `E_i ∈ h^ℓ`, its estimated contribution to `Var(ν̂_ℓ)` is

  ```
  (1/N_h) · Σ_e w_e ( δ̂_{e,ℓ} - ν̂_ℓ )²
  ```

  the variance of the effect across cohorts divided by the number of units. *(Derived here from C.21-C.24.)* It is zero when all cohorts in `h^ℓ` have the same estimate and when there is only one.
- Inference is **pointwise** (p. 186). The variance is meant to be estimated directly, without a bootstrap; for simultaneous intervals the paper points to the bootstrap of Callaway & Sant'Anna.
- The result is asymptotic. We found no finite-sample multiplier or degrees of freedom in the paper.

*Edge cases:*
- No never-treated units: the last-treated cohort is the control, and periods from its treatment on are dropped.
- Always-treated cohort: excluded, no pre-period exists.
- Empty cohort: its regressors are discarded (Assumption 4).
- Covariates: the assumptions and Proposition 6 are stated without them. Under parallel trends conditional on covariates, Step 1 can be replaced by an estimator of `CATT_{e,ℓ}` that adjusts for covariates, by inverse propensity weighting, outcome regression or the doubly robust estimator (p. 187). For the conventional FE regression (4), the paper says how to partial covariates out of the weights and leaves their full investigation for future work (pp. 181-182).
- Unbalanced panels, repeated cross-sections, survey designs and clusters above the unit: we found no result for the estimator. Nearest mentions: the application uses a balanced panel, applies no survey weights (p. 189) and clusters on the individual (Table 3).

**Reference implementation(s):**
- **Stata `eventstudyinteract`** (Sun; MIT licence; source read at commit `87d16af`, not run, no Stata available). It **adds the share term**: it regresses the cohort indicators on the relative-time indicators among treated units and adds `δ' Σ_f δ` to the variance from the interacted regression. Its comments say that the scaling matches the paper on balanced panels and is unfinished for unbalanced ones. The help file says that the paper establishes validity only for balanced panels without covariates.
- **R `fixest::sunab`** (GPL-3; run as a black box, version 0.14.2, source not read). It **holds the shares fixed**; see the measurement below.
- **R `did`**: named on p. 187 as a way to form the estimator.

**Requirements checklist** (paper → library):
- [x] Interacted regression with unit and time effects and never-treated controls; reference period `-1`, moved by `anticipation` and with a fallback for cohorts that cannot be normalized there
- [x] Cohort-share weights that sum to one within each relative period
- [x] Exclusion of cohorts without a pre-period, with a warning (an error under a survey design). The coding differs: the paper's always-treated cohort is `E_i = 0`, while `first_treat=0` means never treated in the library
- [x] Coefficient variance `Σ_ℓ`, by default clustered by unit
- [x] Share term `δ' Σ_{f^ℓ} δ` in the analytical variance
- [ ] Last-treated cohort as control when there are no never-treated units (`SunAbraham` raises `ValueError`)

---

## Implementation Notes

### Data Structure Requirements
- Unit id, period, outcome and first-treatment period, absorbing treatment. The paper assumes a balanced panel.

### Computational Considerations
- One OLS fit with absorbed unit and time effects. The share term needs only cohort counts and the estimated `δ̂`.
- **An average over several relative periods needs the covariance between their shares.** The same units enter the shares at different `ℓ`, so these can be correlated. Proposition 6 is stated for one `ℓ`; the paper says that results for `ν_g` "can be derived similarly" (p. 197) and prints no variance formula. Averaging the per-unit influence contributions over `ℓ` before computing the variance covers it, for shares and coefficients alike. In `eventstudyinteract` the cross-period blocks of the share covariance come out as zero, by our reading of its code, since the relative-time indicators of one row never overlap; it is therefore no reference for such averages.

### Tuning Parameters

None. The choices are the control cohorts `C` and the omitted period, `ℓ = -1` in the paper.

### Relation to Existing diff-diff Estimators
- `CallawaySantAnna(control_group="never_treated", base_period="universal")` gives the same event-study estimates when both use the same rows and **every treated cohort has its reference at event time -1**: a balanced panel with consecutive periods in which each treated cohort is observed in the period before its treatment, without weights, covariates or anticipation. It includes the share term in its standard errors, so it is a natural check for the variance as well; finite-sample factors differ. The condition matters because a cohort with another reference period (after a skipped wave, or with treatment only after the last period) enters the `CallawaySantAnna` average at that event time with its zero reference cell, and is left out by `SunAbraham` (REGISTRY, `## CallawaySantAnna`). With the default `base_period="varying"` the leads use other pre-periods and differ.
- The overall ATT of `SunAbraham` averages the relative periods `ℓ ≥ 0`, weighted by their treated observations. That is not `ν_g`, a simple average over `ℓ`; the paper mentions other aggregations (p. 186) without a variance for them. Its weights over `ℓ` are estimated too, so their sampling error belongs in the variance.

---

## Gaps and Uncertainties

**1. What leaving out the first term of Proposition 6 does.** `SunAbraham` did so until issue #979; `cohort_shares="fixed"` still does. One panel of 240 units over 5 periods, cohort drawn per unit, effects 1 and 3, noise SD 0.3 (main at `13f363b6f`), event time 0. All rows have the estimate 1.706440.

| Source | Standard error at event time 0 |
|---|---|
| `SunAbraham(cohort_shares="fixed")` | 0.04075 |
| `SunAbraham()` | 0.08447 |
| `fixest::sunab`, clustered by unit | 0.04075 |
| `√(w'Vw)`, with `V` the `fixest` covariance of the cohort effects | 0.04075 |
| `√(w'Vw + share term of Proposition 6)` | 0.08434 |
| `CallawaySantAnna(base_period="universal")` | 0.08420 |

Over 200 such panels the 95% interval of the overall ATT covered the population value (cohort effects weighted by the population shares of treated observations) in 71% (`cohort_shares="fixed"`) and 95% (`CallawaySantAnna`). With noise SD 1 it was 91% and 93%; with effects 1 and 1.5 and noise SD 1, 93.5% and 94.5%. The gap depends on how much the effects differ between cohorts relative to the noise.

To reproduce, with `r = numpy.random.default_rng(seed)`, `n = 240` units, periods 1 to 5, never-treated units coded 0 and `effect` mapping cohort to effect:

```python
g = r.choice([0, 3, 4], n, p=[0.4, 0.4, 0.2])  # cohort of each unit
a = r.normal(size=n)                           # unit effects
u, t = np.repeat(np.arange(n), 5), np.tile(np.arange(1, 6), n)
G = g[u]
on = (G > 0) & (t >= G)
y = a[u] + np.where(on, np.where(G == 3, effect[3], effect[4]), 0) + r.normal(0, sd, n * 5)
```

The table uses seed 7. The coverage uses seeds 0 to 199, fits with fixed shares and default `CallawaySantAnna` fits, and intervals of ±1.96 standard errors, against the population value `(0.4·3·effect[3] + 0.2·2·effect[4]) / (0.4·3 + 0.2·2)`. The `fixest` rows come from `m <- feols(y ~ sunab(c, t) | u + t, d, cluster = ~u)`, where `c` is the cohort with never-treated units coded 10000: `summary(m, agg = "period")` for the reported standard error and `vcov(summary(m, agg = FALSE))` for `V`.

The term belongs to inference about a population from which the units are drawn (Assumption 4). Our reading of the decomposition, in the paper's setting (saturated regression, independent units): conditional on the realized shares, and for a target that weights the cohort effects by those shares, the second term alone is the first-order variance. Outside that setting `w'Vw` only treats the shares as known constants, and need not be a conditional variance. Example with clusters: type A has one never-treated unit, two early units with effect 2 and one late unit with effect 3; type B has one never-treated unit, one early unit with effect 0 and two late units with effect 3. With 20 clusters and no noise, an early share of 1/2 means ten clusters of each type, so the estimate at event time 0 is always 13/6, while `SunAbraham(cluster=..., cohort_shares="fixed")` reports a standard error of 0.104 (periods 1 to 5, adoption in periods 3 and 4).

**2. What goes beyond the paper,** which prints no variance for it: covariates in the regression, clusters above the unit, survey designs, unbalanced panels (where shares of observations and of units differ), averages over several relative periods, and small-sample degrees of freedom. The covariance between shares and coefficients vanishes in the paper's setting, with units i.i.d. and the regression saturated; that does not carry over to these cases by itself. The choices made are in REGISTRY.md, SunAbraham, "Cohort shares in the standard errors" and the Notes after it.

**3. Printed inconsistencies.** They do not affect the result, but following them literally would. Use `h^ℓ` as defined above, and sum the scores over all periods of the estimation sample within a unit before taking the variance across units:
- `h^ℓ` is printed as `{e : 1-ℓ ≤ e ≤ max E_i - 1 - ℓ}` (p. 196). That is right for `ℓ ≥ 0`, given that the always-treated cohort is excluded, but not for leads: at `ℓ = -2` in the application it leaves out cohort 2 and admits the control cohort 4, while Table 3 averages cohorts 2 and 3.
- (C.8) prints the definition of `V` and that of `Σ_ℓ` on one line without a separator.
- The text after (C.26) writes the middle of `Σ_ℓ` as `Var(Σ_t B̈ ε̈² B̈')`, while (C.8) and (C.25) have `Var(Σ_t B̈ ε̈)`, which is the clustered form.
- The last period of the sums is `max E_i - 1` in (C.8) and `T - 1` in (C.25).
- (C.27) prints a single-period score and a denominator that does not match (C.21)-(C.25); the covariance is zero by the argument that follows it.
- Assumption 4 calls `Y_i = (Y_{i,0}, ..., Y_{i,T})'` a `T × 1` vector; it has `T + 1` entries.
