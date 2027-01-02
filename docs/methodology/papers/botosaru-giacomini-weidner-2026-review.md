# Paper Review: Forecasted Treatment Effects with Short Panels

**Authors:** Irene Botosaru, Raffaella Giacomini, Martin Weidner
**Citation:** Botosaru, I., Giacomini, R., & Weidner, M. (2027). Forecasted treatment effects with short panels. *Journal of Econometrics*, 259, 106358. https://doi.org/10.1016/j.jeconom.2026.106358
**URL:** https://arxiv.org/abs/2309.05639v5
**Source reviewed:** arXiv:2309.05639v5 [econ.EM], 20 December 2026, 94 pages (title page p. 1, main text pp. 2-43, statement on AI use and references pp. 44-48, Appendices A-B pp. 49-54, Online Appendix C pp. 55-92, appendix references pp. 92-94). The journal version (*Journal of Econometrics*, 259, 106358, 23 pages, open access) was compared afterwards: see Gap 10. Bibliographic data come from Crossref. The PDF is not committed to the repository. Page numbers are the printed ones, which equal the PDF pages. Mathematical symbols are transliterated to ASCII.
**Review date:** 2027-01-01

> **Personal verification stamp.** The reviewer read all 94 pages in the text layer, and checked the page images of pp. 12-22 and 53-58 (Equations 8-19 and 35-38, Theorems 1-2, Assumptions 4 and P, Proposition 1, Lemmas 2-3, Appendix B). The following were recomputed numerically: the identity below Equation 16 for `q = 0, ..., 3`, the equivalence of Equations 4, 18 and 19, the `(R + 1)/2` that the linear trend adds to the bias in Table 5, and the differences and standard errors of the DFAT rows in Tables 7 and 8 (they agree up to the rounding of the printed inputs). Passages marked **[Reviewer check - not in paper]** are the reviewer's own derivations.

---

## Methodology Registry Entry

**Status: source review.** FAT with one shared launch date is implemented as `ForecastedTreatmentEffects`; its methodology contract is the section of that name in `docs/methodology/REGISTRY.md`, not the text below. DFAT, staggered dates and the pre-treatment tests are not implemented.

## Forecasted Average Treatment effect, FAT (working title)

**Primary source:** [Botosaru, I., Giacomini, R., & Weidner, M. (2027). Forecasted treatment effects with short panels. *Journal of Econometrics*, 259, 106358.](https://doi.org/10.1016/j.jeconom.2026.106358) Reviewed as [arXiv:2309.05639v5](https://arxiv.org/abs/2309.05639v5).

**Key implementation requirements:**

*Setting and target (Section 2.1, pp. 7-8):*
- Panel of `n` units. In the baseline all units are treated after the same time `tau`, so `tau` is the **last untreated** period and `tau + h`, `h >= 1`, is the `h`-th treated one. Large `n`, fixed number of periods.
- **Convention in this review:** formulas and shortcuts written with `tau` assume one launch date and no anticipation, as the paper's baseline does. With unit-specific dates or anticipation, each unit's window ends at `tau_i - delta_i`, its target is `tau_i + h`, and its forecast is `h + delta_i` steps ahead (Section 2.4); anything that treats units as interchangeable then needs the same calendar window and target for all of them.
- Under SUTVA, `y_it = y_it(0)` for `t <= tau` and `y_it = y_it(1)` after (Equation 1).
- Target (Equation 2), an unweighted average over the units:

        ATT_h = (1/n) sum_i E[ y_{i,tau+h}(1) - y_{i,tau+h}(0) ]

*Estimator (Equation 4, p. 8; Definition 1, Equations 10-11, pp. 12-13):*

    FAT_h = (1/n) sum_i [ y_{i,tau+h} - yhat_{i,tau+h}(0) ]

    yhat_{i,tau+h} = sum_{k=0}^{q_i} chat_ik b_k(tau + h)
    chat_i = argmin_c sum_{t in T_i} ( y_it - sum_{k=0}^{q_i} c_k b_k(t) )^2

where:
- `T_i = {tau - R_i + 1, ..., tau}` = the last `R_i` pre-treatment periods, `R_i in {q_i + 1, ..., tau}`
- `b_k` = basis functions, linearly independent on `T_i`, with `b_0(t) = 1`. The authors recommend polynomials, `b_k(t) = t^k` (p. 16)
- `q_i` = order. `q_i = 0` is a before-after comparison with the mean of the window (p. 13)

*Forecast weights (Lemma 2, p. 13; Equations 32-33, pp. 49-50):* the forecast is a fixed linear combination of the window outcomes, with weights that sum to one and do not depend on the outcomes:

    w_i = H_i (X_i' X_i)^{-1} X_i'

`X_i` is the `R_i x (q_i + 1)` matrix of basis functions on the window, `H_i` the row of basis functions at `tau + h`.

*Assumptions for identification (1) and inference (2):*
- **Assumption 1, average unbiasedness (Equation 5, p. 8):** `(1/n) sum_i E[ yhat_{i,tau+h}(0) - y_{i,tau+h}(0) ] = 0`. This identifies `ATT_h`; forecast accuracy is not required.
- **Assumption 2, CLT (Equation 6, p. 9):** the unit gaps `u_{i,tau+h} = y_{i,tau+h} - yhat_{i,tau+h}(0)` satisfy, after centering at their means, a central limit theorem, with `sup_n sigma_n^2 < infinity` for `sigma_n^2 = Var( n^{-1/2} sum_i u_{i,tau+h} )`.
- **Lemma 1 (p. 10):** under both, `sqrt(n) (FAT_h - ATT_h) / sigma_n => N(0, 1)`.

*When Assumption 1 holds:*
- **Theorem 1 (p. 12), under Assumption 3 (p. 11).** If `y_it(0)` is the sum of a mean-stationary process and a random walk with mean-zero increments (either may be absent), any weighted average of pre-treatment outcomes with **non-random** weights summing to one is unbiased for each unit.
- **Theorem 2 (p. 14), under Assumption 4 (p. 14).** The same plus a deterministic trend in the basis functions used for the regression forecast (Equation 10). If the trend is not zero, `q_i` must be at least its true order `q_0i`.
- The stochastic part needs no specification and may be heterogeneous across units. The trend part must be correct "up to the order" (Remark 4, p. 14).
- In the AR(1) simulation with a non-stationary start, the mean contains a term in `rho^t`, which is not a polynomial. The bias does not vanish as `n` grows with the time dimension fixed (p. 28, Table 1).

*Assumption checks / warnings:*
- **Common shocks after treatment (pp. 9-10).** "Shocks that affect all individuals after the treatment and that are unforecastable can violate Assumptions 1 and 2." A shock with a non-zero mean can bias the forecast. A mean-zero shock may leave it unbiased and still keep the error from averaging out across units, which violates the CLT. The authors consider the assumptions more plausible at high frequency and short horizons (p. 9).
- **The variance estimator cannot see such shocks. [Reviewer check - not in paper]** With the same calendar window, target and `q` for all units, add any series `g_t` to every unit. Each gap moves by the same constant `g_{tau+h} - sum_t w_t g_t`, so `FAT_h` moves by that amount and the estimated variance does not change at all. The reported uncertainty therefore covers the spread between units only. With staggered dates the shift can differ by date; the variance can then react, but it does not measure the shock.
- **Common components that the chosen forecast reproduces** do not by themselves violate either assumption. An order-`q` polynomial forecast reproduces any common polynomial of degree at most `q` (p. 10).
- **Treatment timing must be independent of the untreated path, so that Theorems 1 and 2 apply given the adoption date (Section 2.4, p. 21).** "Independence conditional on the unit's history used for forecasting is not sufficient. If adoption follows unusually high or low outcomes, mean reversion biases the forecast."
- **Missing data.** The observation pattern must preserve average unbiasedness and the sampling conditions for the units observed at each horizon (pp. 8, 21).
- **Non-random weights.** Theorems 1-2 need weights that do not depend on the outcomes, for example because the basis, `q` and `R` are fixed in advance. Choosing `(q, R)` from the same pre-treatment outcomes affects inference (p. 20; Tables 16, 20 and 23).

*Standard errors (Appendix B, pp. 53-54):*
- Default, under **cross-sectional independence**:

        sigma_hat^2 = (1/n) sum_i ( u_{i,tau+h} - ubar_{tau+h} )^2

  The divisor is `n`. This estimates the variance of `sqrt(n) FAT_h`, so the standard error is `sqrt(sigma_hat^2 / n)`.
- Under independence and regularity conditions it is consistent if the dispersion of the means `E u_{i,tau+h}` across units vanishes, and asymptotically conservative if that dispersion has a positive limit (p. 53).
- Clustering: "If dependence is confined to known groups, a clustered variance estimator may be appropriate" (footnote 5, p. 10). No formula is given. Table 10 shows a related check for the finite-difference test only: average the differences within the 12 adoption cohorts first (p. 66).
- Bootstrap: none proposed for FAT. The bootstrap appears for the comparison methods in Appendix C.4 (p. 68).
- Average over several horizons: average each unit's gaps over the horizons first, then apply the formula to those unit averages (notes to Table 7, p. 38, where all units are observed at all horizons).
- DFAT: `( se_T^2 + se_C^2 )^{1/2}` (notes to Tables 7, 8 and 12). This sets the covariance between the two group averages to zero.
- Reference distribution: normal (Lemma 1). The paper does not state the critical value of its intervals. **[Reviewer check - not in paper]** For 10 i.i.d. normal gaps this standard error is 7.7% too small on average, and an interval with 1.96 covers 90%. The calibrated simulation with 10 states reports "about 8%" and 0.91-0.92 (pp. 90-91), which is compatible with the `n` divisor and 1.96 but does not prove it. With the `n - 1` divisor the first figure would be 2.7%.

*Pre-treatment tests (Section 2.3.1, pp. 17-20; polynomial basis and common `(q, R)`):*

Let `m(t) = n^{-1} sum_i E[y_it(0)]`. The bias is the extrapolation error of the forecast applied to `m` (definition: Equation 16, p. 17; bias: p. 18):

    D_{q,R} m(s, k) = m(s + k) - sum_{j=1}^{R} w_j^{(q,R)}(k) m(s - R + j)
    E[FAT_h] - ATT_h = D_{q,R} m(tau, h)

A **placebo FAT** has origin `s` and horizon `k` with `s + k <= tau`. For `R = q + 1` and one step ahead it is a `(q+1)`-th difference: `D_{q,q+1} m(s, 1) = Delta^{q+1} m(s - q)`, with `Delta m(t) = m(t+1) - m(t)`.

- **Assumption P (p. 18).** `m` is a polynomial of degree at most `qbar` on `W = {tau - L + 1, ..., tau + H}`, with integers `qbar >= q`, `H >= 1` and `max(qbar + 1, q + 2) <= L <= tau`. It ties the path before treatment to the path after it.
- **Proposition 1 (p. 18), with `q + 1 <= R <= L`.** (i) Under P, if the `(q+1)`-th differences of `m` are zero over the last `L` pre-treatment periods, FAT is unbiased for every `h <= H`. (ii) Under P, if any of them is not zero, FAT is biased at all but at most `qbar - q - 1` horizons `h <= H`. If `H > qbar - q - 1`, zero differences and unbiasedness at all `H` horizons are therefore equivalent (p. 19). (iii) With or without P, "Pre-treatment placebo tests therefore have no power against changes of `m` after `tau`."
- **Finite-difference test (Equation 17, p. 19).** With `d_i` the `J = L - q - 1` differences of order `q + 1` of unit `i` over the last `L` periods, `dbar` and `S` their sample mean and covariance matrix:

        F = (n - J) / ( J (n - 1) ) * n dbar' S^{-1} dbar,     compared with F_{J, n-J}

  Exact under the null for i.i.d. multivariate normal `d_i`. With independent units, a common mean and regularity conditions, `n dbar' S^{-1} dbar` is asymptotically chi-squared with `J` degrees of freedom under the null; the test is asymptotically conservative if the means of `d_i` differ across units.
- **Curvature test (pp. 19-20).** Under Assumption P with `qbar = q + 1`, a t-test on the cross-sectional mean of the unit coefficients on the `(q+1)`-th orthogonal polynomial over the last `L` periods. With staggered adoption it can use each unit's whole pre-treatment period and its coefficient on event time to the power `q + 1`; it is then valid if each unit's untreated mean path is a polynomial of degree at most `q + 1`. When window lengths differ, a zero average coefficient does not generally imply an unbiased forecast; a zero average within every window-length group is sufficient. **[Reviewer check - not in paper]** That last rule needs every unit in a group to have the same window relative to its target: the same observed periods and the same distance to the target. In general, if each unit's untreated mean path has degree at most `q + 1` with coefficient `kappa_i` on event time to the power `q + 1`, the bias of FAT is the average of `kappa_i * e_i` over the units used at that horizon, where `e_i` is the forecast error that the unit's weights make on event time to the power `q + 1`. Gaps in the window, or different anticipation periods, change `e_i`.
- **Split-sample test (p. 20).** Fit order `q` on the first part of a pre-treatment window, forecast the rest, and test the forecast errors jointly with Hotelling's statistic. Table 6 fits 1875-1896 and forecasts 1897-1918; Table 10 fits event times -5 to -3 and forecasts -2 to 0.
- **Joint placebo test (Tables 10 and 11).** Hotelling's test on several one-step placebo FATs, as if each unit had adopted 1, 2 (and 3) periods earlier.
- **With an untreated group.** Compare the group means of the same unit-level statistics: a two-sample test with unequal covariance matrices (Krishnamoorthy and Yu 2004), and Welch's test for the curvature. Both groups must use the same `(q, R)` (pp. 20, 58).
- **Reporting rule (p. 20).** "we recommend reporting FAT for every order considered and indicating which orders are not rejected by the tests."

*Staggered timing and anticipation (Section 2.4, p. 21):*
- `tau_i` may differ across units; the basis functions then use the time to adoption `t - tau_i`, and the gap at horizon `h` is taken at `tau_i + h`. This works after all units are treated.
- Limited anticipation of `delta_i` periods: end the window at `tau_i - delta_i`, so `T_i = {tau_i - delta_i - R_i + 1, ..., tau_i - delta_i}`, and adjust `h`: the same target `tau_i + h` is then `h + delta_i` steps from the end of the window.
- **[Reviewer check - not in paper]** With anticipation the pre-treatment tests need the same cutoff: every period they use, fitted or forecast, must be at or before `tau_i - delta_i`. Otherwise an anticipation effect looks like a wrong order. If too few periods remain, the order cannot be tested.

*With an untreated group: DFAT (Appendix C.1, pp. 55-58; Equation 37):*

    DFAT_h = (1/n1) sum_{i: D_i=1} ( y_{i,tau+h} - yhat_{i,tau+h}(0) )
           - (1/n0) sum_{i: D_i=0} ( y_{i,tau+h} - yhat_{i,tau+h}(0) )

- Let `D` be the full vector of assignments. Given `D`, DFAT is unbiased for the ATT given `D` if the expected average forecast errors given `D` are equal in the two groups. Each group's forecasts may be biased. Equation 38 states this with each unit's **own** assignment; it is enough if conditioning on `D` adds nothing to conditioning on `D_i`, for example when outcomes and assignments are independent across units (pp. 56, 58).
- **Lemma 3 (p. 58).** With polynomial forecasts, the same `(q, R)` fixed in advance for all units, and complete observations from `tau - R + 1` to `tau + h`, the bias given `D` is `D_{q,R}(m_T - m_C)(tau, h)`, with `m_T`, `m_C` the average untreated mean paths given `D`. Parallel trends over the window and at the target are sufficient, and so is a gap that is a polynomial of degree at most `q` there.
- A non-polynomial common shock is guaranteed to cancel if it is additive, hits both groups equally, and both groups have the same forecast weights on average (p. 57). With different weights it need not cancel (p. 59).
- If shocks that hit one group as a whole do not cancel from the difference, the standard errors may understate the uncertainty (p. 39).
- Staggered version used in Section 5.2: forecast each control unit over the same calendar window and target year as each treated unit, average each control unit's errors over the treated units' dates, then average over the control units. A date shared by several treated units counts once per treated unit (p. 41; notes to Table 8).

*With covariates or lagged outcomes: Parametric-Model FAT (Section 3, pp. 22-25; Equations 20-24):*

    y_it(0) = x_it' beta + sum_{k=0}^{q_i} c_ik t^k + eps_it
    yhat_h(beta_hat, y_i, x_i) = x_{i,tau+h}' beta_hat + sum_{k=0}^{q_i} (tau + h)^k chat_ik(beta_hat)

`chat_ik(beta_hat)` comes from the unit regression of `y_it - x_it' beta_hat` on the trend.
- The error has mean zero given current and past covariates and the past errors listed in Equation 21 (p. 23). Needs a consistent estimator of the common `beta`, for example an IV regression in first differences when `q_i = 0` (footnote 11, p. 23). Covariates observed at `tau + h` can be used directly only if the treatment does not affect them (p. 23).
- Theorem 3 (pp. 23-24) gives asymptotic normality for independent units, if forecasts are unbiased at the true `beta`, `beta_hat` is asymptotically linear (Equation 25), the stated smoothness and moment conditions hold, and the adjusted gaps satisfy a CLT with variance bounded away from zero. The variance must include the estimation of `beta` through its influence function `psi`: use `u*hat_i = y_{i,tau+h} - yhat_h(beta_hat, y_i, x_i) - [ (1/n) sum_j d yhat_h(beta_hat, y_j, x_j) / d beta' ] psi_hat_i` in the formula above. The point estimate still averages the unadjusted gaps (Equation 22). For a method of moments estimator with `sum_i g_i(beta_hat) = 0`, `psi_hat_i = -[ (1/n) sum_j d g_j / d beta' ]^{-1} g_i(beta_hat)` (p. 54).
- With a first lag of the outcome and `h >= 2` the required lags are unobserved counterfactuals. The options given are iterating the model, a local projection, or the baseline FAT (pp. 24-25).
- Section 3.2 (p. 25) covers unit-specific parameters: AR(p) models with stationary initial conditions and symmetric errors, and strictly exogenous covariates under a full-column-rank condition (Equations 27-28, one step ahead).

*Auxiliary variable for common shocks (Remark 6, Equations 13-15, p. 15):* if an additive shock enters the untreated outcome only after `tau`, and a variable `W_it` is hit by the same shock but not by the treatment, an estimate of the shock can be subtracted. The shock could be estimated by PCA on post-treatment values of `W_it`. This needs conditions for estimating the factor consistently and a restriction that puts it on the outcome's scale, for example loadings that average to one. It is a sketch ("It may be possible"), with no variance formula or application.

*Edge cases:*
- **Fewer than `q + 1` pre-treatment periods:** order `q` cannot be estimated (p. 20).
- **Exactly `q + 1` pre-treatment periods in total:** FAT can be computed, but its order cannot be tested, which needs `q + 2` (p. 20). A window of `q + 1` with a longer history can be tested.
- **One pre-treatment period:** only `q = 0`, and the absence of a deterministic trend "remains an untested assumption" (p. 11).
- **`n <= J`, or a singular `S`:** Equation 17 cannot be computed. **[Reviewer check - not in paper]**
- **Units missing at horizon `h`:** average over the units with both a forecast and an outcome at `h` (p. 87); the composition can then change with `h` (Appendix C.4, p. 71, holds the sample fixed as a check). **[Reviewer check - not in paper]** The target is then the average effect over the units used at `h`. It equals `ATT_h` over all units only if the average effect of the units left out is the same, for example if missingness is unrelated to the effects. Unbiased forecasts alone do not give this.
- **Only the averaged series available:** the point estimate can be computed if the underlying panel is balanced with the same `q`, calendar window and target for all units, but not the variance or the tests, "and time-series alternatives require many periods" (p. 22).
- **Unequally spaced periods:** for `q >= 1` the result can depend on the time index. Appendix C.5 uses the election number and reports calendar months in footnote 18 (pp. 74-75).
- **Adoption period partly treated:** the applications in Section 5.2 and Appendix C.4 treat it as the last untreated period, which assumes that any effect in that year does not bias the forecast (p. 63). Ending the window one year earlier leaves the conclusions unchanged in the first; in the second the point estimates with `q = 1` change little up to three years after adoption, but none is significant at 5% (p. 68, footnote 17).

*Algorithm (assembled from Sections 2.1-2.5 and Appendix B; the paper has no numbered algorithm):*
1. For each unit take the last `R_i` untreated periods, moved back by any anticipation, in time to adoption if timing is staggered.
2. Compute the weights (Equation 33) and the forecast for each target `tau_i + h`.
3. Compute the gap of each unit that has a forecast and an outcome at `tau_i + h`. Their unweighted mean is `FAT_h`, for the average effect over these units (see "Units missing at horizon `h`").
4. Compute the variance from the gaps (Appendix B).
5. Repeat for every order considered, run the pre-treatment tests on periods up to `tau_i - delta_i` where enough exist, and report all orders with the test results.

On a balanced panel with the same `q`, calendar window and target for all units (so a common launch date, `R` and anticipation) the point estimate equals the same fit on the cross-sectional averages (Equation 18, p. 22), and the coefficient on the dummy for `tau + h` in a pooled regression over `tau - R + 1, ..., tau + h` with polynomial terms and one dummy for every period after `tau` (Equation 19, p. 22; whether the trends are unit-specific does not matter, footnote 10). On unbalanced panels these shortcuts "may yield inconsistent estimates for ATT" (p. 21).

**Reference implementation(s):**
- R: package `fatEstimator`, https://github.com/LauraZell/FAT_package, named on p. 1. Not run for this review; compared later for the implementation (see REGISTRY).
- Stata: none named in the paper.

**Requirements checklist:**
- [ ] Unit-level outcomes for the variance and the tests; the averaged series gives only the point estimate, on a balanced panel
- [ ] Window counted back from the last untreated period; `R >= q + 1` enforced
- [ ] Gaps averaged with equal weights over the units with a forecast and an outcome at each horizon, with their number reported and the target defined over those units
- [ ] Pre-treatment tests restricted to periods before any anticipation
- [ ] Variance from the unit gaps, with its independence assumption stated in the output
- [ ] A statement that the pre-treatment tests cannot detect a change that starts after treatment, and that the standard error does not account for an unforecastable common shock
- [ ] Results for several orders, each marked as rejected, not rejected or not testable
- [ ] DFAT with the same `(q, R)`, calendar windows and target dates in both groups when common shocks should cancel
- [ ] Timing assumption documented: independent of the untreated path, not only given past outcomes

---

## Empirical Results to Validate Against

**Moser and Voena (2012), patents per subclass and year (Table 7, p. 38).** 336 treated and 6,912 control subclasses, 1875-1939, `tau = 1918`. Outcome: patents granted to U.S. inventors. Averages of annual estimates, standard errors in parentheses. The 1913 origin uses 1899-1913. The DiD row is without the foreign-patent control, clustered by subclass.

| Estimator | `(q, R)` | 1919-1930 | 1931-1939 |
|---|---|---|---|
| FAT, treated | (1, 20), selected | 0.093 (0.041) | 0.847 (0.088) |
| | (1, 10) | 0.045 (0.062) | 0.755 (0.128) |
| | (2, 20) | -0.007 (0.081) | 0.559 (0.201) |
| | (1, 15), origin 1913 | 0.138 (0.033) | 0.916 (0.077) |
| | (1, 44) | 0.168 (0.032) | 0.969 (0.078) |
| | (0, 44) | 0.280 (0.024) | 1.124 (0.063) |
| FAT, controls | (1, 20) | -0.044 (0.013) | 0.180 (0.025) |
| | (1, 15), origin 1913 | 0.066 (0.014) | 0.348 (0.024) |
| DFAT | (1, 20) | 0.137 (0.043) | 0.667 (0.092) |
| | (1, 15), origin 1913 | 0.072 (0.036) | 0.568 (0.080) |
| DiD | subclass and year effects | 0.045 (0.026) | 0.536 (0.064) |

The control subclasses, which were not licensed, show a "FAT" of 0.180 (0.025) for 1931-1939. The authors read this as a level shift after 1930, and the pre-treatment data cannot tell whether the treated subclasses shared it. If they shared between none and all of it, and there is no other source of forecast bias, the effect lies between the means of DFAT (all shared) and FAT (none shared) (p. 39).

**No-fault divorce and female suicide, per million women (Table 8, p. 42).** Age-adjusted suicide rate; 36 treated states (adoption in 1969-1985) and 13 control states, all pre-treatment years from 1964 (windows of 6 to 22 years), adoption year as the last untreated year.

| | `h` | `q = 0` | `q = 1` | `q = 2` |
|---|---|---|---|---|
| FAT, treated | 1 | 1.23 (2.11) | -3.67 (2.25) | -2.93 (1.89) |
| | 2 | 1.88 (2.28) | -4.00 (2.74) | -3.15 (3.04) |
| | 3 | 1.08 (2.22) | -5.78 (1.98) | -4.85 (3.32) |
| | 4 | -0.62 (2.03) | -8.47 (2.19) | -7.46 (3.49) |
| | 5 | -2.25 (1.68) | -11.08 (2.35) | -10.03 (4.79) |
| FAT, control | 1 | 2.89 (1.81) | -1.29 (1.14) | -2.15 (1.78) |
| | 2 | 5.23 (1.96) | 0.29 (1.68) | -1.25 (3.47) |
| | 3 | 2.93 (1.85) | -2.76 (1.64) | -5.10 (4.57) |
| | 4 | 4.09 (2.32) | -2.36 (1.97) | -5.63 (6.34) |
| | 5 | 1.67 (1.86) | -5.54 (2.54) | -9.87 (8.56) |
| DFAT | 1 | -1.66 (2.78) | -2.38 (2.52) | -0.78 (2.60) |
| | 2 | -3.35 (3.00) | -4.29 (3.21) | -1.91 (4.61) |
| | 3 | -1.85 (2.89) | -3.03 (2.56) | 0.25 (5.64) |
| | 4 | -4.71 (3.09) | -6.11 (2.94) | -1.83 (7.24) |
| | 5 | -3.92 (2.51) | -5.55 (3.46) | -0.16 (9.81) |

FAT is significant from the third year with `q = 1` and from the fourth with `q = 2`; DFAT only at `h = 4` with `q = 1` (pp. 40-41). The decline in the untreated states suggests to the authors that "FAT may attribute too much of the decline among treated states to the reform" (p. 41).

**Golden Dawn vote share in September 2015, as a fraction (Table 12, p. 76).** 12 treated and 84 control municipalities, `h = 1`, time index = election number.

| Pre-treatment elections | `q` | FAT, treated | FAT, control | DFAT |
|---|---|---|---|---|
| June 2012, January 2015 | 0 | 0.029 (0.004) | 0.008 (0.001) | 0.021 (0.004) |
| | 1 | 0.044 (0.005) | 0.022 (0.002) | 0.022 (0.005) |
| May 2012, June 2012, January 2015 | 0 | 0.027 (0.003) | 0.006 (0.001) | 0.021 (0.003) |
| | 1 | 0.038 (0.007) | 0.017 (0.002) | 0.021 (0.007) |
| | 2 | 0.053 (0.010) | 0.030 (0.003) | 0.023 (0.010) |

**Medical cannabis laws and the log age-adjusted opioid overdose mortality rate (Appendix C.4, pp. 66-73).** `R = q + 1`; 34, 31, 25 and 11 states at `h = 1, 2, 3, 4`. With `q = 1`: 0.25 (0.10) at `h = 2` and 0.33 (0.16) at `h = 3`. Most other FAT estimates can only be read off Figure 7.

Test p-values are in Tables 6 (p. 37), 8 (p. 42), 10 (p. 66) and 11 (p. 70).

---

## Simulation Results

**Order and window (Table 5, p. 35;** `n = 1000`, `tau = 5`, `h = 1`, 10,000 replications, AR(1) with coefficient 0.2, a stationary start and standard normal errors; random walk started at zero; trend slope 1; see p. 34). Standard deviations of FAT (blank: `R > tau`):

| Process | `q` | `R = q+1` | `q+2` | `q+3` | `q+4` | `q+5` |
|---|---|---|---|---|---|---|
| AR(1), with or without linear trend | 0 | 0.0410 | 0.0378 | 0.0364 | 0.0357 | 0.0352 |
| | 1 | 0.0684 | 0.0541 | 0.0483 | 0.0449 | |
| | 2 | 0.1229 | 0.0855 | 0.0704 | | |
| The same plus a unit root | 0 | 0.0514 | 0.0515 | 0.0534 | 0.0558 | 0.0582 |
| | 1 | 0.0813 | 0.0666 | 0.0614 | 0.0593 | |
| | 2 | 0.1446 | 0.1032 | 0.0870 | | |

Bias is near zero, except with a linear trend and `q = 0`, where the trend adds `(R + 1)/2`. The authors support the lowest order that accommodates the trend and then, generally, the longest window; the exceptions are `q = 0` with a unit root (p. 26) and possibly heterogeneous AR parameters, where precision need not improve steadily with the window (p. 63). In this design a shorter window reduces the bias when the order is too low for the trend (p. 34).

**Extrapolation is expensive (Table 2, p. 31).** With a stationary start, `n = 50` and coefficient 0.2, the RMSE at `h = 3` is 0.6616 for `q = 1`, 2.3436 for `q = 2` and 7.4809 for `q = 3`, each with `R = q + 1`. **[Reviewer check - not in paper]** With outcome errors that are i.i.d. over the window and the target, they contribute `1 + w w'` times their variance to the variance of a unit gap:

| `(q, R)` | `h = 1` | `h = 4` | `h = 8` |
|---|---|---|---|
| (1, 5) | 2.10 | 4.80 | 11.20 |
| (1, 10) | 1.47 | 1.98 | 2.99 |
| (1, 20) | 1.22 | 1.32 | 1.51 |
| (2, 10) | 2.38 | 9.73 | 44.48 |
| (2, 20) | 1.55 | 2.59 | 5.76 |

**Tests and coverage in calibrated designs (Appendix C.7, pp. 76-92; 5% tests, 5,000 replications).**
- *Size.* Where the null holds and units are independent, rejection rates are 2.3-4.5% in the licensing design for tests with `q >= 1` (336 units), 3.9-5.2% in the suicide design (36 states) and 3.4-5.3% in the mortality design (30 or 33 states), except 2.0-2.7% for one curvature test there (pp. 80, 85, 89).
- *Coverage with the correct order* is 0.93-0.95 with 36 states (Table 19) and 0.93-0.94 with 24 to 33 states, but 0.91-0.92 with 10 (Table 22, p. 91).
- *Shift after treatment.* In the licensing design, a shift of the size seen in the controls leaves the rejection rates as they were, up to simulation noise, while coverage of `(1, 20)` for 1931-1939 is 0.08 among the replications that pass the finite-difference test (S3, design P, Tables 14-15). In the suicide design, coverage at `h = 5` with `q = 1` falls to 0.27 (S3, Table 19).
- *Curvature the tests miss.* In the suicide design, curvature that biases `q = 1` at `h = 4` by one or two standard errors is detected by the tests of `q = 1` with power below 0.11, and coverage of FAT with `q = 1` at `h = 5` is 0.72 and 0.27. With `q = 2` it stays at 0.93-0.94, although a small bias remains (pp. 65-66, 85-86).
- *Passing a test does not certify the specification.* In S5 (local curvature) of the licensing design, design P, `(1, 20)` passes the finite-difference test in 95% of replications and then covers the two period averages in 58% and 27% (p. 80).
- *Choosing `(q, R)` by test.* Of four rules in the licensing design, Rule A (the first of `q = 0, 1, 2` and, within it, of `R = 44, 20, 10` that the finite-difference test does not reject) has coverage of 0.02-0.34. Rule D (start at `q = 1`, and use the whole window only if the split-sample test also passes) does best in the data-like scenario S2, with 0.91 and 0.95. "No rule protects against S3 or S5" (pp. 81-82, Table 16). In the other two designs selection lowers coverage in some scenarios and raises it in others, relative to fixed `q = 1` (Tables 19-20 and 22-23).
- *Shocks shared by the controls only.* DFAT stays unbiased, but its nominal 95% intervals cover the 1919-1930 effect in about 85% of replications, and the treated-minus-control finite-difference test on 20 years rejects in 87.3%, against 3.6% without such shocks. Its null holds for the unconditional mean paths, not given the realized shocks (S1, p. 83, Table 17).

---

## Implementation Notes

### Data Structure Requirements
- Unit by period outcomes, with all `R >= q + 1` periods of each unit's window observed and untreated, and an outcome at the target period; the same for the untreated units in DFAT.
- The last untreated period `tau_i` of each unit. If the data record the **first treated** period, `tau_i` is the period before it.
- Many units. Inference comes from the cross-section, and the paper calls its application with 12 treated units a possible "worst-case" scenario (p. 74).

### Computational Considerations
- Units with the same basis values on the window and at the target share one weight vector. For polynomials in event time on equally spaced, complete windows that is one vector per `(q, R, h + delta_i)`. **[Reviewer check - not in paper]** Example: with `q = 1`, `R = 2` and `h = 1` the weights are `(-1, 2)` without anticipation and `(-2, 3)` with one period of it. For `y_t = t` and `tau = 4` both forecast 5; using the first vector for the second unit would forecast 4.
- Center and scale time before the fit: raw powers of calendar years are badly conditioned, while shifting and rescaling time leaves a polynomial forecast unchanged. **[Reviewer check - not in paper]**

### Tuning Parameters

| Parameter | Type | Default in paper | Selection method in paper |
|-----------|------|------------------|---------------------------|
| Order `q` | integer, `0` to `tau - 1` | None; report a small range, "e.g., 0, 1, 2, 3" (p. 17) | Tests of Section 2.3.1 as a guide; report every order considered |
| Window `R` | integer, `q + 1` to `tau` | None | Longer generally lowers variance, shorter guards against instability (p. 15). Possible exceptions for variance: `q = 0` with a unit root, and heterogeneous AR parameters (pp. 26, 63). Tests on several windows when the history is long |
| Basis | functions with `b_0 = 1` | Polynomials | "periodicity could be captured by Fourier basis functions" (p. 16); not used in the simulations or applications |
| Anticipation `delta_i` | integer `>= 0` | None; optional | Judgment (p. 21) |
| Test window `L` | integer, `q + 2` to `tau`; Proposition 1 also needs `L >= qbar + 1` and `L >= R` | None | 6 to 44 years, or each unit's whole history, in the applications. A rejection on a long window is not by itself evidence against a forecast from the minimal one (p. 89) |

Standard cross-validation targets accuracy, not unbiasedness. A version that targets bias is called promising, but needs long histories, so for short panels the authors recommend reporting a small range of orders (p. 17).

### Relation to Existing diff-diff Estimators

*This section is not sourced from the paper.*
- `HeterogeneousAdoptionDiD` also covers designs in which no unit remains untreated, but it identifies the effect from differences in dose. FAT needs no variation in dose.
- With an untreated group, DFAT with common `(q, R)` is a difference-in-differences of forecast errors. With `q = 0` it compares each period with the mean of the window.
- `HonestDiD` with `method="smoothness"` bounds the change in slope of the trend violation. The paper relates its own Assumption P with `qbar = 1`, applied to `m_T - m_C`, to the Rambachan and Roth restriction with `M = 0` (p. 20).
- `load_divorce_laws` returns synthetic data, so it cannot reproduce Table 8.
- Inference fields would go through `safe_inference()`.

---

## Gaps and Uncertainties

1. **No interval for unforecastable common shocks.** The paper states the problem (pp. 9-10) and offers an untreated group (Appendix C.1) or an auxiliary variable (Remark 6, no interval formula). For FAT alone it gives no interval that accounts for such shocks. It notes that with only the averaged series, time-series alternatives "require many periods" (p. 22). Any such interval in the library would be an addition to the paper.
2. **The tests answer a narrower question than users may expect.** By Proposition 1(iii) they have no power against a change that starts after treatment. Pre-treatment data can reject a polynomial path before treatment, but cannot verify its continuation, which Assumption P requires.
3. **Seasonality.** Fourier terms are allowed by Definition 1 and named once (p. 16). There is no guidance on how many, and the finite-difference and curvature tests are written for polynomials. **[Reviewer check - not in paper]** Theorem 2 covers a fixed seasonal pattern if its terms are in the basis and the whole basis, including the intercept, is linearly independent on the window.
4. **Small-sample inference.** For FAT intervals the paper uses the `n` divisor and a normal approximation; no small-sample adjustment or numerical critical value is stated. Table 12 uses 12 treated units with "a large-sample approximation" (p. 73).
5. **Clustered and staggered dependence.** Clustering is mentioned without a formula. In the staggered applications, states that adopt in the same year may be dependent. The notes to Table 10 average within cohorts for the finite-difference test (p = 0.85, 0.90 and 0.78 for `q = 0, 1, 2`) and say that calendar shocks can still link cohorts. No such adjustment is reported for FAT itself.
6. **DFAT theory.** For a common shock, consistency and asymptotic normality are described as something it "is possible to show" (p. 57), without a theorem. The formula for the standard error appears only in table notes and sets the covariance between groups to zero.
7. **Formulas that need another source.** The two-sample test with unequal covariance matrices is cited (Krishnamoorthy and Yu 2004), not written out. The curvature test is described in words (with Welch's version for two groups); the degrees of freedom of its t-test are not stated.
8. **Gaps inside the window.** Definition 1 uses the last `R_i` consecutive periods before treatment. In Appendix C.4, FAT uses a state at a horizon when its forecast and outcome are available (p. 87). The paper allows unbalanced panels but does not say whether a unit with a missing period in the window should use fewer periods, reach further back, or be dropped. Table 11 restricts the fixed-window tests to units observed in every year of the window, and uses each state's observed years for the whole-history curvature test.
9. **Extrapolation bias with a wrong trend.** Footnote 9 (p. 16) notes that approximating the trend by a polynomial before treatment does not bound the forecast bias after it. No general bound on its size is offered.
10. **Journal version: no difference in the formulas used.** Equations 4 and 10-11, Assumptions 1-4, Theorems 1-2, Lemma 2 and Appendix B (divisor `n`) are the same in both versions. Only numbering differs: Equations 32-33 are A.2-A.3 in the journal. The journal prints Appendices A-B and puts Online Appendix C in its supplementary material, which was not compared.
