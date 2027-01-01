# Paper Review: Real-time Program Evaluation using Anytime-valid Rank Tests

**Authors:** Sam van Meer, Nick Koning
**Citation:** van Meer, S., & Koning, N. (2025). Real-time Program Evaluation using Anytime-valid Rank Tests. arXiv:2504.21595v1 [econ.EM], 30 April 2025. Preprint.
**URL:** https://arxiv.org/abs/2504.21595v1
**Source reviewed:** arXiv v1, 55 pages (main text pp. 1-38, references pp. 38-41, appendices A-E pp. 42-55). v1 was the only version on arXiv on the review date. The PDF is not committed to the repository. Page numbers below are the printed ones, which equal the PDF pages. Greek letters and mathematical symbols inside quoted passages are transliterated to ASCII.
**Review date:** 2026-12-31

> **Personal verification stamp.** The reviewer read all 55 pages in the text layer, and checked the page images of pp. 20, 28, 31, 34, 35, 50 and 51 (Equations 18-19 and 48, Figures 2, 4 and 5, Table 1, Algorithm 1). The cells of Tables 1 and 2 were copied from the text layer by script, not by hand. Passages marked **[Reviewer check - not in paper]** are the reviewer's own derivations.

---

## Methodology Registry Entry

**Status: proposed text for a future REGISTRY section.** No such section exists in `docs/methodology/REGISTRY.md` today, and nothing below is a methodology contract until one is written. The name of any library surface is undecided.

## Anytime-valid rank tests for DiD and synthetic control (working title)

**Primary source:** [van Meer, S., & Koning, N. (2025). Real-time Program Evaluation using Anytime-valid Rank Tests. arXiv:2504.21595v1.](https://arxiv.org/abs/2504.21595v1)

**Key implementation requirements:**

*Setting (Sections 1, 1.2, 5.1; pp. 3-7, 23-24):*
- The rank procedure takes one ordered series, observed directly or built from treatment estimates (p. 3). Post-treatment values arrive one period at a time, up to a possibly infinite final time `T`. The DiD and synthetic control illustrations use one treated unit, treated after `T0`, and never-treated control units.
- The input is a series `Y_1, ..., Y_T0, ..., Y_T`, "appropriately de-meaned or otherwise transformed so that they are exchangeable in absence of a treatment effect" (p. 13).
- Null hypothesis (Equation 1, p. 4): `Y_1, ..., Y_T` are exchangeable, that is, for any finite `t <= T` the distribution of `Y_1, ..., Y_t` is invariant under re-ordering.
- Error guarantee (Equation 3, p. 5), against the pre-specified-`T` guarantee of Equation 2 (p. 4):

        P^H0( inf_{T > T0} p_T <= alpha ) <= alpha

*Two alternatives (Equations 4-5, p. 5):*
- **Post-exchangeable:** the full series is not exchangeable, but the post-treatment observations are exchangeable among themselves. Read as a shift to "some new stable equilibrium".
- **Generic:** the full series is not exchangeable. It nests the first and suits an effect that "fluctuates or continues to grow over time" (p. 6). Tests against it are "generally expected to be less powerful" against the narrower alternative.

*Assumption checks / warnings:*
- **DiD (Proposition 1, p. 25).** Under the interactive fixed effects model (Equation 21), parallel trends (Equation 23: no covariates, and the same loadings for all units on the time-varying factors, with a unit-specific intercept) and no treatment effect, the DiD gaps are exchangeable over blank and post periods if the error vector `eps_t = [eps_1t, ..., eps_{N+1,t}]'` is exchangeable over `t = 1, ..., T`.
- **Synthetic control (Proposition 2, p. 26; the paper says it restates Theorem 2 of Abadie and Zhao 2021).** Under the same model and no treatment effect, the paper states that the gaps are exchangeable if the pairs `{(lambda_t, theta_t)}` are exchangeable over blank and post periods and independent of the errors over those periods, and the errors are exchangeable over those periods. The exchangeability assumption on `theta_t` can be dropped with perfect pre-treatment fit of the covariates, `Z_1 = sum_{i=2}^{N+1} w_hat_i Z_i`.
- **[Reviewer check - not in paper] Proposition 2's conditions do not suffice when the weights are estimated.** The training data can carry information about the order of the tested periods. Example: in every tested period two donors give the gaps `U` and `-U`, with `U` i.i.d., continuous and symmetric, and a training outcome reveals which donor has the lower maximum gap over 19 blank periods, so that the fit selects it. The first post-treatment gap then exceeds all blank gaps with probability 7.5% (simulated), not the 5% of Equation 14. A sufficient condition is that the factors and errors of the tested periods are jointly exchangeable given everything used to fit the weights and select the units, for example when they are i.i.d. and independent of all of that information. Independence from the training periods alone is not enough if the blank periods were used to choose donors or treated units. Serial dependence across the split can break the condition.
- "in finite samples, the SCM does not exactly reconstruct the factor loadings and hence we require stronger assumptions for exchangeability than just the exchangeable error term assumption of DiD" (p. 26).
- Serial dependence can violate the condition, as the autoregressive designs of Section 6.2.1 do. See "Blocks" and Tables 1-2. Exchangeable data can still be dependent (footnote 4, p. 22, has a correlated exchangeable case).
- Treatment selection may be endogenous, and no new random assignment is needed in each period (p. 8). The general rule below limits this.
- **General rule: no design or tuning choice may be made from the outcomes of the tested periods. [Reviewer check - not in paper]** The null rank probabilities must hold given all the information used to choose the treated unit, donors, weights, start date, block length and effect sizes. Choices fixed in advance, or made on training periods that are independent of the blank and post periods, satisfy this; choices made on blank-period outcomes in general do not, even before the first look. Example: with 20 i.i.d. standard normal blank gaps, take a large positive or a large negative effect size according to which outer slot is more likely given the blank minimum and maximum. The first post-treatment gap lands in that slot with probability 1/14 (7.1%), not 1/21, and a 5% test rejects. Updates during the test that use only past ranks, such as the adaptive mixture weights and the plug-in, are allowed.

*Gap series (Equations 21-26, pp. 23-25):*

Pre-treatment periods are split into blank periods `B = {1, ..., T_B}` and training periods `E = {1, ..., T0} \ B`, following Abadie and Zhao (2021). Training periods estimate the pre-treatment means (DiD) or the weights (synthetic control). Blank periods are compared with the post-treatment periods.

    Y_it = mu_i' lambda_t + theta_t' Z_i + I[i = 1 and t > T0] tau_t + eps_it              (Equation 21)

    DiD:   tau_hat_t = (Y_1t - Ybar_t) - (Ybar_1 - Ybar),     t in B or t = T0+1, ..., T   (Equation 24)
    SCM:   tau_hat_t = Y_1t - sum_{i=2}^{N+1} w_hat_i Y_it,   t in B or t = T0+1, ..., T   (Equation 26)

where:
- `Ybar_t` = mean outcome of the control units at time `t`
- `Ybar_1`, `Ybar` = means of the treated unit and of all controls over the training periods `E`
- `w_hat` = weights on the simplex, fitted on the training periods by minimizing `(X_1 - X_0 w)' V (X_1 - X_0 w)` (p. 25). `X_1` holds `K` pre-treatment characteristics of the treated unit, `X_0` (`K x N`) the same for the controls, and `V` is a non-negative diagonal matrix; footnote 5 points to Abadie et al. (2010) for a data-driven `V`
- `eps_it` = mean-zero noise

The tested hypothesis is that `tau_hat_t` is exchangeable over the blank and post periods (p. 24). Sections 3-4 and Appendix C write the comparison set as `1, ..., T0`. With a blank/training split the comparison set is `B`, so `T0` in the formulas below becomes `T_B`, and `t` counts comparison plus post observations. **[Reviewer check - not in paper]**

*Sequential ranks, generic alternative (Section 3.2, pp. 15-16):*

`R_t` is the rank of `Y_t` among the observations up to and including `t`. Under the null the ranks are independent and `R_t ~ Unif{1, ..., t}` for `t > T0` (Equation 10). For any non-negative statistic `S_t` that is independent of `R_t` given the past ranks,

    e_t = S_t(R_t) / [ (1/t) sum_{i=1}^{t} S_t(i) ]                                        (Theorem 1, Equation 12; 0/0 = 1)

is a sequential e-value.

*Reduced sequential ranks, post-exchangeable alternative (Section 3.3, pp. 16-17):*

`Rtilde_t` is the rank of `Y_t`, `t > T0`, among the pre-treatment observations only, with values in `{1, ..., T0 + 1}` (Definition 3). Under the null it is categorical given the past sequential ranks (Equation 13), with probabilities

    q_t^i = (1/t) ( 1 + sum_{j=T0+1}^{t-1} I[Rtilde_j = i] ),     t > T0                  (Equation 14)

This is uniform at `t = T0 + 1` and generally not afterwards. For any non-negative `Stilde_t` that is independent of `Rtilde_t` given the past sequential ranks,

    etilde_t = ( Stilde_t(Rtilde_t) / q_t^{Rtilde_t} ) / sum_{i=1}^{T0+1} Stilde_t(i)      (Theorem 2, Equation 16; 0/0 = 1)

is a sequential e-value, stated for both the reduced-rank and the sequential-rank filtration. **[Reviewer check - not in paper]** For the Gaussian statistic the reduced-rank history is enough. The plug-in below also uses past sequential ranks and their noise, so its running product is a test martingale for that larger history, not for the reduced ranks alone.

*Condition on the statistic. [Reviewer check - not in paper]* Theorems 1-2 ask that the statistic is independent of the current rank given the past ranks. For the running product that is not enough. The null rank probabilities used in Equations 12 and 16 must hold given one common history that contains the past ranks, the earlier statistics and e-values, **and the current statistic `S_t` itself** (all its values, before the current rank is seen). Counterexample with one comparison value `X` and two post-treatment values, all i.i.d. uniform:
- First look: a fair coin picks the slot to bet on.
- Second look: bet on the coin's slot again, but switch if the first observed slot was not the more likely slot given `X`.
- Each bet alone satisfies the stated independence condition, because the coin is fair. After a won first bet, though, the second bet is always on the more likely slot. Both bets win with probability 3/8, and `W` is then at least 3, so a test at level 1/3 rejects a true null 37.5% of the time.
- Where it fails: after an upper first bet and an upper first rank, the upper slot has probability 2/3 at the second look, as Equation 14 says. If the second bet is also on the upper slot, that reveals `X < 1/2`, and the probability is 7/9. The earlier bet and e-value alone do not show the problem; the current bet does.

It is sufficient that every statistic is a function of past ranks and of randomness drawn independently of the data. The Gaussian statistic with fixed effect sizes and the plug-in with independent `u_t` satisfy this.

*Test martingale and p-value (Sections 2.1-2.2, pp. 10-11):*

    W_t = product_{s=0}^{t} e_s,  e_0 = 1        (here: W = 1 before the first post-treatment look)
    p_t = 1 / W_t
    P( inf_{t>=0} p_t <= alpha ) = P( sup_{t>=0} W_t >= 1/alpha ) <= alpha,  all alpha > 0  (Equation 8, Ville's inequality, under the null)

Reject the first time `W_t >= 1/alpha`. The raw reciprocal can exceed 1. The discussion (p. 38) names two optional refinements without formulas: capping the statistic so that the martingale never exceeds `1/alpha`, and a randomized Markov inequality at a final look.

*Optimal choice (Theorems 1-2):* for a simple alternative, the log-optimal test martingale takes the statistic proportional to the conditional density of the rank under that alternative: given the past sequential ranks in Theorem 1, given the past reduced ranks in Theorem 2.

*Statistic 1 - Gaussian (Section 4.2, pp. 21-23; Appendix C, pp. 50-51):*
- Alternative: outcomes independently `N(mu_t, sigma^2)` with a shift after treatment. Mean and variance need not be given separately, because the ranks do not depend on location or scale.
- Sequential-rank version: needs the whole standardized path `(mu_t - mu_pre) / sigma` over the post-treatment period; the joint probability of the observed ranks and each candidate rank, divided by that of the observed ranks, is simulated by Monte Carlo (p. 22).
- Reduced-rank version: a constant post-treatment mean, so one effect size `(mu_post - mu_pre) / sigma`. Slot probabilities given standard normal pre-treatment draws `X^m`, as computed in Algorithm 1 (p. 51):

        g_t(r | X^m) = Phi( X^m_[r] - (mu_post - mu_pre)/sigma ) - Phi( X^m_[r-1] - (mu_post - mu_pre)/sigma )
        X^m_[0] = -inf,  X^m_[T0+1] = +inf

  Equation 48 (p. 50) prints `Phi(Y^pre_[r] - mu_post/sigma) - Phi(Y^pre_[r-1] - mu_post/sigma)`. **[Reviewer check - not in paper]** This agrees with Algorithm 1 when the pre-treatment outcomes have mean 0 and variance 1. For raw outcomes the arguments are `(Y^pre_[r] - mu_post)/sigma`. Implement the Algorithm 1 form.

*Algorithm (Algorithm 1 in paper, p. 51):* computes the reduced-rank Gaussian statistic at time `t`.
1. Draw `X_1^m, ..., X_T0^m` i.i.d. `N(0, 1)` for `m = 1, ..., M`.
2. For every slot `r = 1, ..., T0 + 1` and every `m`, compute `g_t(r | X^m)` from the sorted draw (the formula above).
3. For every candidate `r_t`, average the likelihood of all reduced ranks so far, including the candidate (the paper prints the outer sum over `i`; the draws are indexed by `m`):

        Stilde_t(r_t) = (1/M) sum_{m=1}^{M}  prod_{j=1}^{T0+1}  g_t(j | X^m)^{ #{ i in {T0+1, ..., t} : r_i = j } }

*Statistic 2 - plug-in (Section 4.1, pp. 19-21):*
- Smoothed ranks `V_t = (R_t - u_t) / t` with independent `u_t ~ U(0, 1)` (Equation 17). Both versions fit the kernel to the past **sequential** ranks, so those must be kept even when the test itself uses reduced ranks. `V_t` is uniform on `[0, 1]` under the null.
- Kernel density `f_hat_t` on the reflected sample `{-V_s, V_s, 2 - V_s}`, `s = T0+1, ..., t-1`, normalized to integrate to 1 on `[0, 1]`. `S_t^plug-in(R_t) = f_hat_t(V_t(R_t))` for `t > T0` (Equation 18); footnote 3 allows the denominator of Equation 12 to be set to 1 here.
- At `t = T0 + 1` there is no past sample. Section 6.1 starts the plug-in from the optimal Gaussian statistic, with an effect size it calls correctly specified (p. 27; for the null runs see Gaps, item 6). No general rule is given.
- Reduced-rank version: the difference of the kernel CDF at the two cumulative-`q` points that bound the slot,

        Stilde_t^plug-in(Rtilde_t) = F_hat( sum_{i=1}^{Rtilde_t} q_t^i ) - F_hat( sum_{i=1}^{Rtilde_t - 1} q_t^i )        (Equation 19)

- Theorem 3 (p. 21): with the same kernel and under the post-exchangeable alternative, the expected log of the reduced-rank e-value given the past sequential ranks is at least that of the sequential-rank e-value. The proof (pp. 44-45) shows that the plug-in e-values need no normalization: `e_t = S_t(R_t)` and `etilde_t = Stilde_t(Rtilde_t) / q_t^{Rtilde_t}`.
- **[Reviewer check - not in paper]** Step 2 of that proof (pp. 45-46) needs the post-treatment observations to be exchangeable with the pre-treatment observations held fixed. Equation 4 only asks that they are exchangeable among themselves, which is weaker: with `Y_2, Y_3` independent uniform and `Y_1 = Y_2 / 2` as the only pre-treatment value, `Y_3` falls below `Y_2` with probability 1/3, not 1/2, given that it is above `Y_1`. A constant shift with independent observations satisfies the stronger condition.

*Unknown effect size - mixtures (Sections 4.2 and 6.2.2, Appendix B; pp. 22-23, 33-35, 48-49):*
- **Adaptive mixture:** the simple average of the candidates' test martingales, `W_t = (1/k) sum_j W_t^j`, for candidates that are test martingales for the same null and filtration. It is a test martingale, and `max_j log W_t^j - log W_t <= log k` at every `t` (Proposition 3, Equation 47). `log k` is also the smallest minimax regret bound among running products of convex combinations with weights known at `t - 1`.
- **Average mixture:** at every step average the candidates' e-values with equal weights, then take the running product.
- Simulated candidates in the constant-effect experiment: `C = {0.25, 0.5, 1, 2, 4}`. **These are factors of the true standardized effect size** (p. 34), not effect sizes themselves. The paper gives no numerical default for an application.

*Blocks for serial dependence (Section 5.3, pp. 26-27):*
1. Partition the blank periods and the post-treatment periods into blocks of `B` observations (the paper assumes that `T_B` is divisible by `B`).
2. Take the block means of the treatment estimates.
3. Run the procedure on the block means. The comparison count in the rank formulas is then the number of blank blocks, `T_B / B`.

"we now can only evaluate our test statistic after every B observations" (p. 27). The paper says blocks "can reduce some of this dependence" (p. 26); it does not claim exact validity for them when periods are serially dependent. No rule is given for a remainder when `T_B` is not divisible.

*Standard errors:* none. The method is a test. It comes with no standard error, confidence interval or confidence sequence for the effect.

*Edge cases:*
- `0/0` in an e-value: set to 1 (Theorems 1-2).
- An e-value of zero is absorbing: the martingale "will equal zero and can never grow again" (p. 12).
- Ties: no rule. The rank laws in Equations 10 and 13-14 need distinct values, and footnote 1 (p. 15) states the link between ranks and permutations for the case "if there are no ties". The noise in Equation 17 is added after ranking and does not break ties. An implementation has to refuse ties or break them at random, with one random key per observation that is kept across looks **[Reviewer check - not in paper]**.
- Missing periods: not discussed in paper.
- Covariates: `Z_i` in Equation 21 are unit-level with time-varying coefficients. Proposition 1 has none. Time-varying covariates `Z_it` do not appear.

**Reference implementation(s):** none named. The words "software", "package" and "code" do not occur in the text.

**Requirements checklist:**
- [ ] For synthetic control, consider training-period outcomes among the matching characteristics: the asymptotic recovery of the factor loadings cited on p. 26 relies on them, Proposition 2 does not list them
- [ ] Gap series from Equation 24 (DiD) or 26 (synthetic control), with means or weights fixed on the training periods
- [ ] Comparison set = blank periods; reduced ranks; null probabilities from Equation 14
- [ ] Gaussian statistic by Algorithm 1, normalized as in Equation 16
- [ ] Unit, donors, dates, block length and effect sizes chosen without the blank-period or post-treatment outcomes (general rule above)
- [ ] Adaptive mixture over that fixed set of effect sizes
- [ ] When days are correlated: block means over blank and post periods, one look per completed block. The error guarantee then needs exchangeable block means; Table 1 has blocked designs with 9% size at a nominal 5%
- [ ] `p_t = 1/W_t`, not stored in a field that promises an ordinary p-value
- [ ] For the reduced-rank Gaussian test and its adaptive mixture, with one fixed set of Monte Carlo draws for all looks and slots: a refusal when the number of comparison blocks makes rejection impossible within the planned number of post-treatment blocks (Gaps, item 2)

*End of the registry-candidate text.*

---

## Simulation Results

### DiD, exactly exchangeable errors (Section 6.1, pp. 27-31)

Design: no factors or covariates, i.i.d. standard normal errors, `T0 = 50`, `T_B = 25`, `N = 20`, `B = 1`, alpha 0.05, 2,000 simulations. The effect of 1.5 is in outcome units; the gap has standard deviation `sqrt(1 + 1/20)` around its training-period baseline **[Reviewer check - not in paper]**. Both anytime-valid tests use reduced ranks. The paper says the Gaussian effect size is correctly specified and the plug-in is started from the optimal Gaussian statistic. The effect size used in the null runs is unresolved (Gaps, item 6). The paper calls its fixed-`T` comparison, the test of Abadie and Zhao (2021), one-sided; which statistic with a direction was used, if any, is not specified (see the benchmark below).

- Applying the fixed-`T` test at every period gives a size distortion "reaching up to 20%" (p. 28). In Figure 2a the curve ends somewhat above 0.20 at 30 observations.
- Both anytime-valid tests keep their size. With up to 1000 post-treatment observations, their size "remained below alpha = 0.05" (p. 28).
- At an effect of 1.5, the Gaussian test has more power than the plug-in, and a single fixed-`T` test planned for the same look has more than both (Figure 2b, pp. 28-29).
- With discounted utility (Equation 27), the Gaussian test dominates every fixed-`T` test shown (1 to 30 observations) for discount factors of at least 0.8 (Figure 4a). The plug-in is beaten by "a substantial range of fixed-T tests for all values of delta" (p. 31).

### Size under serial dependence (Section 6.2.1 and Appendix D.1, pp. 32-34, 52-53)

Design: synthetic control, three factors, VAR(1) factors and errors with autoregressive parameters `rho_lambda` and `rho_eps` (Equations 28-29), `sigma^2 = 1`, `T_B = T0/2`, 2,000 repetitions. The anytime-valid tests run over 30 post-treatment observations and the fixed-`T` test uses 12. **With `B = 3` the pre- and post-treatment lengths are multiplied by `B`** (footnote 6, pp. 32-33), so in Table 1 the fixed-`T` test uses 36 and the anytime-valid tests 90 post-treatment periods. By the same rule the columns `T0 = 20, 50, 100` stand for 60, 150 and 300 raw pre-treatment periods there. Both anytime-valid tests are the reduced-rank versions.

**Table 1 (p. 34): rejection rates under the null, alpha 0.05, `B = 3`**

| rho_eps | rho_lambda | N | Fixed-T, T0=20 | Fixed-T, T0=50 | Fixed-T, T0=100 | Gaussian, T0=20 | Gaussian, T0=50 | Gaussian, T0=100 | Plug-in, T0=20 | Plug-in, T0=50 | Plug-in, T0=100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 20 | 0.06 | 0.06 | 0.05 | 0.02 | 0.03 | 0.02 | 0.02 | 0.02 | 0.02 |
| 0 | 0 | 50 | 0.05 | 0.05 | 0.05 | 0.02 | 0.04 | 0.02 | 0.02 | 0.02 | 0.02 |
| 0 | 0.25 | 20 | 0.06 | 0.06 | 0.06 | 0.03 | 0.03 | 0.02 | 0.02 | 0.02 | 0.02 |
| 0 | 0.25 | 50 | 0.06 | 0.05 | 0.05 | 0.02 | 0.04 | 0.02 | 0.02 | 0.03 | 0.02 |
| 0 | 0.5 | 20 | 0.07 | 0.06 | 0.06 | 0.04 | 0.04 | 0.03 | 0.04 | 0.03 | 0.03 |
| 0 | 0.5 | 50 | 0.06 | 0.06 | 0.05 | 0.03 | 0.03 | 0.02 | 0.03 | 0.03 | 0.03 |
| 0 | 0.75 | 20 | 0.10 | 0.10 | 0.09 | 0.05 | 0.05 | 0.03 | 0.10 | 0.07 | 0.06 |
| 0 | 0.75 | 50 | 0.08 | 0.08 | 0.08 | 0.05 | 0.05 | 0.03 | 0.07 | 0.05 | 0.05 |
| 0.25 | 0 | 20 | 0.06 | 0.07 | 0.07 | 0.03 | 0.04 | 0.03 | 0.03 | 0.04 | 0.05 |
| 0.25 | 0 | 50 | 0.07 | 0.06 | 0.07 | 0.03 | 0.05 | 0.02 | 0.03 | 0.03 | 0.03 |
| 0.25 | 0.25 | 20 | 0.07 | 0.07 | 0.06 | 0.04 | 0.04 | 0.03 | 0.04 | 0.04 | 0.03 |
| 0.25 | 0.25 | 50 | 0.07 | 0.08 | 0.08 | 0.03 | 0.04 | 0.03 | 0.04 | 0.03 | 0.04 |
| 0.25 | 0.5 | 20 | 0.08 | 0.08 | 0.07 | 0.04 | 0.04 | 0.03 | 0.05 | 0.04 | 0.04 |
| 0.25 | 0.5 | 50 | 0.08 | 0.07 | 0.06 | 0.03 | 0.04 | 0.03 | 0.05 | 0.04 | 0.04 |
| 0.25 | 0.75 | 20 | 0.13 | 0.11 | 0.10 | 0.07 | 0.05 | 0.04 | 0.10 | 0.08 | 0.08 |
| 0.25 | 0.75 | 50 | 0.10 | 0.09 | 0.08 | 0.06 | 0.05 | 0.03 | 0.07 | 0.07 | 0.06 |
| 0.5 | 0 | 20 | 0.10 | 0.10 | 0.09 | 0.05 | 0.04 | 0.03 | 0.06 | 0.06 | 0.07 |
| 0.5 | 0 | 50 | 0.11 | 0.10 | 0.09 | 0.05 | 0.05 | 0.03 | 0.06 | 0.07 | 0.06 |
| 0.5 | 0.25 | 20 | 0.09 | 0.10 | 0.09 | 0.05 | 0.05 | 0.03 | 0.08 | 0.06 | 0.07 |
| 0.5 | 0.25 | 50 | 0.10 | 0.10 | 0.10 | 0.04 | 0.05 | 0.03 | 0.07 | 0.07 | 0.07 |
| 0.5 | 0.5 | 20 | 0.10 | 0.09 | 0.09 | 0.05 | 0.04 | 0.04 | 0.07 | 0.07 | 0.07 |
| 0.5 | 0.5 | 50 | 0.10 | 0.11 | 0.10 | 0.05 | 0.04 | 0.03 | 0.06 | 0.07 | 0.08 |
| 0.5 | 0.75 | 20 | 0.12 | 0.13 | 0.11 | 0.09 | 0.06 | 0.05 | 0.13 | 0.10 | 0.11 |
| 0.5 | 0.75 | 50 | 0.12 | 0.11 | 0.11 | 0.06 | 0.06 | 0.04 | 0.10 | 0.10 | 0.10 |

**Table 2 (p. 53): rejection rates under the null, alpha 0.05, `B = 1`**

| rho_eps | rho_lambda | N | Fixed-T, T0=20 | Fixed-T, T0=50 | Fixed-T, T0=100 | Gaussian, T0=20 | Gaussian, T0=50 | Gaussian, T0=100 | Plug-in, T0=20 | Plug-in, T0=50 | Plug-in, T0=100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 20 | 0.06 | 0.06 | 0.05 | 0.03 | 0.03 | 0.02 | 0.02 | 0.03 | 0.02 |
| 0 | 0 | 50 | 0.05 | 0.05 | 0.04 | 0.03 | 0.03 | 0.02 | 0.02 | 0.03 | 0.02 |
| 0 | 0.25 | 20 | 0.06 | 0.06 | 0.06 | 0.05 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 |
| 0 | 0.25 | 50 | 0.07 | 0.07 | 0.07 | 0.05 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 |
| 0 | 0.5 | 20 | 0.09 | 0.09 | 0.08 | 0.07 | 0.06 | 0.05 | 0.06 | 0.06 | 0.04 |
| 0 | 0.5 | 50 | 0.09 | 0.07 | 0.08 | 0.07 | 0.04 | 0.03 | 0.06 | 0.03 | 0.05 |
| 0 | 0.75 | 20 | 0.13 | 0.12 | 0.12 | 0.12 | 0.10 | 0.08 | 0.14 | 0.13 | 0.11 |
| 0 | 0.75 | 50 | 0.13 | 0.11 | 0.09 | 0.12 | 0.07 | 0.05 | 0.12 | 0.08 | 0.07 |
| 0.25 | 0 | 20 | 0.09 | 0.10 | 0.09 | 0.06 | 0.07 | 0.05 | 0.04 | 0.06 | 0.05 |
| 0.25 | 0 | 50 | 0.08 | 0.09 | 0.09 | 0.06 | 0.06 | 0.05 | 0.04 | 0.05 | 0.06 |
| 0.25 | 0.25 | 20 | 0.10 | 0.10 | 0.11 | 0.08 | 0.07 | 0.07 | 0.07 | 0.07 | 0.06 |
| 0.25 | 0.25 | 50 | 0.10 | 0.10 | 0.12 | 0.08 | 0.06 | 0.05 | 0.07 | 0.06 | 0.06 |
| 0.25 | 0.5 | 20 | 0.13 | 0.13 | 0.11 | 0.12 | 0.10 | 0.07 | 0.11 | 0.10 | 0.08 |
| 0.25 | 0.5 | 50 | 0.11 | 0.11 | 0.11 | 0.11 | 0.07 | 0.06 | 0.10 | 0.08 | 0.08 |
| 0.25 | 0.75 | 20 | 0.17 | 0.15 | 0.15 | 0.17 | 0.12 | 0.11 | 0.18 | 0.16 | 0.16 |
| 0.25 | 0.75 | 50 | 0.16 | 0.14 | 0.14 | 0.15 | 0.11 | 0.10 | 0.17 | 0.15 | 0.12 |
| 0.5 | 0 | 20 | 0.13 | 0.15 | 0.16 | 0.11 | 0.13 | 0.11 | 0.10 | 0.13 | 0.14 |
| 0.5 | 0 | 50 | 0.14 | 0.14 | 0.16 | 0.12 | 0.10 | 0.09 | 0.11 | 0.12 | 0.14 |
| 0.5 | 0.25 | 20 | 0.15 | 0.15 | 0.14 | 0.13 | 0.13 | 0.11 | 0.13 | 0.15 | 0.15 |
| 0.5 | 0.25 | 50 | 0.16 | 0.16 | 0.15 | 0.15 | 0.13 | 0.10 | 0.14 | 0.15 | 0.14 |
| 0.5 | 0.5 | 20 | 0.17 | 0.16 | 0.16 | 0.15 | 0.14 | 0.13 | 0.17 | 0.19 | 0.18 |
| 0.5 | 0.5 | 50 | 0.16 | 0.16 | 0.17 | 0.15 | 0.13 | 0.12 | 0.17 | 0.18 | 0.17 |
| 0.5 | 0.75 | 20 | 0.20 | 0.21 | 0.19 | 0.20 | 0.19 | 0.15 | 0.25 | 0.26 | 0.24 |
| 0.5 | 0.75 | 50 | 0.19 | 0.19 | 0.18 | 0.19 | 0.18 | 0.13 | 0.25 | 0.24 | 0.21 |

What the paper concludes:
- In the "least exchangeable" setting (`rho_lambda = 0.75`, `rho_eps = 0.5`, `T0 = 20`, `N = 20`) the Gaussian test's size is 20% with `B = 1` and 9% with `B = 3` (p. 52).
- "the plug-in method appears less robust than the Gaussian alternative" (p. 33). The explanation offered is that it learns how exchangeability is violated and exploits it.
- As an overall pattern, serial correlation in the unit-specific errors raises the size "regardless of the dimension of the pre-treatment sample" (p. 33), because synthetic control only removes variation shared across units.
- Overall, size distortions "do not differ substantially" between the fixed-`T` and the anytime-valid tests (p. 33).

### Power with a misspecified or growing effect (Sections 6.2.2-6.2.3, pp. 33-37)

Design: synthetic control, `rho_lambda = rho_eps = 0`, standard normal noise, `T0 = 50`, `T_B = 25`, `N = 20`, 2,000 simulations.

- Constant effect of 2 (Figure 5): candidates that are too large reject more often at first and gain power more slowly later; candidates that are too small start slowly and later pass some of the oversized ones. After 10 observations the adaptive mixture is ahead of the average mixture and approaches the log-optimal test.
- Linearly growing effect, `tau_t = 1 + (t - T0)/15` (Figure 6): the adaptive mixture of reduced-rank Gaussian tests is preferred over almost all fixed-`T` tests for discount factors above 0.9. The plug-in on sequential ranks "seems to perform less well" (p. 36). The same `C` is used, without saying which effect its factors refer to when the effect grows.

### Fixed-`T` benchmark (Appendix E, pp. 54-55)

The permutation test of Abadie and Zhao (2021). The statistic, attributed to Abadie and Gardeazabal (2003), is the sum of absolute gaps over the post-treatment periods. The p-value is the share of all subsets of size `T - T0` of the blank and post-treatment periods, the actual post-treatment subset included, whose statistic is at least as large as the observed one. More general `L_p` norms are mentioned, and for "one-sided tests" the absolute value "can be put outside of the summation" (p. 55). Section 6.1 calls its benchmark one-sided. **[Reviewer check - not in paper]** That statistic, `|sum of gaps|`, treats a large positive and a large negative total alike, so it is not directional.

---

## Implementation Notes

### Data Structure Requirements
- For the paper's DiD and synthetic control uses: one treated unit and never-treated controls, outcomes for all of them in every tested period, one start date, and enough pre-treatment periods to serve as comparison blocks after any training split.
- Outcomes added in time order. A revision of an already counted period would change evidence already used; the paper does not discuss revisions.

### Computational Considerations
- Algorithm 1 needs `M` sorted draws, `O(M * T0 * log T0)`, and `O(M * T0)` slot probabilities. If the running likelihood of each draw is kept, a look costs `O(M * T0)`. The draws and the slot probabilities do not depend on `t`, so they can be reused across looks, and should be: the telescoping below and the bound in Gaps, item 2, need it. **[Reviewer check - not in paper]**
- Compute the slot probabilities on the log scale from whichever normal tail is smaller (`logdiffexp(logcdf(hi), logcdf(lo))` or `logdiffexp(logsf(lo), logsf(hi))`), because `1 - Phi(x)` rounds to zero for large `x`. Accumulate the likelihood of each draw on the log scale and average with log-sum-exp. The products underflow to zero on long series, and the neutral `0/0 = 1` update would then hide real evidence. **[Reviewer check - not in paper]**
- The paper identifies the exact process as a product of conditional likelihood ratios (pp. 12, 43). It telescopes: `W_t` equals the likelihood of the observed reduced ranks under the alternative divided by their likelihood under the null, so the current slot counts determine the current `W_t`. Whether an earlier look crossed the threshold has to be stored separately. Using the same `M` draws for every look and every slot keeps this identity exact for the Monte Carlo version too, because the average over a fixed set of draws is itself a probability distribution over rank sequences. **[Reviewer check - not in paper]**

### Tuning Parameters

| Parameter | Type | Default in paper | Selection method in paper |
|-----------|------|------------------|---------------------------|
| Blank/training split | integer `T_B` | `T_B = T0/2` in the simulations | None given |
| Block length `B` | integer | 1 and 3 simulated | None given |
| Effect sizes of the mixture | set | `{0.25, 0.5, 1, 2, 4}` times the true effect | A mixture over "plausible" sizes (p. 33); informative priors or continuous mixtures are mentioned (pp. 22-23). No numerical rule |
| Monte Carlo draws `M` | integer | Not stated | None given |
| Kernel family and bandwidth (plug-in) | - | Not stated | None given (jitter, reflection and normalization are specified, pp. 19-20) |

### Relation to Existing diff-diff Estimators

*This section is not sourced from the paper.*
- `chernozhukov-wuthrich-zhu-2021-review.md` and `abadie-zhao-2026-review.md` cover the fixed-`T` tests this paper builds on. The conformal tests on `SyntheticControlResults` implement the first; they fit weights on all periods under the null, while this paper fits them on training periods only.
- `abadie-zhao-2026-review.md` records a reviewer objection to the step from exchangeable factors and errors to exchangeable gaps when the weights are estimated. Proposition 2 here restates that theorem, and the example next to Proposition 2 above shows the same problem, so synthetic control should not be called exactly valid on these conditions.
- The simplex weight solver `diff_diff.utils._sc_weight_nnls` could fit training-period weights.

---

## Gaps and Uncertainties

1. **What the paper does not provide.** No procedure or evidence for:
   - a confidence interval or sequence for the effect from its own method (page 8 cites asymptotic anytime-valid intervals by Ham et al. 2022);
   - staggered adoption (no occurrence of "stagger" or "cohort");
   - several treated units combined into one series (page 8 mentions the multiple-treated-units framework of Maharaj et al. 2023 and the selection of treatment units in synthetic designs);
   - weekday or seasonal patterns (no occurrence of "week" or "season") or slow drift specific to one unit ("drift" does not occur). Common trends drop out of DiD under parallel trends, autoregressive factors and errors are simulated, and the growing series in Section 6.2.3 is a treatment effect;
   - a rule for the block length;
   - a worked two-sided anytime-valid test. The hypotheses have no direction and the Gaussian effect size may have either sign, but the simulated effects are positive;
   - real data (there is no empirical application).

   Changing effects are treated in part: they motivate the generic alternative (p. 6), the sequential-rank Gaussian version accepts a mean path (p. 22), one linear path is simulated (Section 6.2.3), and learning them is named as future work (p. 37).

2. **Smallest attainable p-value. [Reviewer check - not in paper]** With `n` comparison blocks and `k` post-treatment blocks, multiply Equation 14 over the `k` steps. A path with slot counts `c_1, ..., c_{n+1}` has null probability `prod_j c_j! * n! / (n + k)!`. If the statistic is one exchangeable alternative, or an adaptive mixture of them, its probability of the path is at most `prod_j c_j! / k!`, because the path fixes which post-treatment values lie in which slot and therefore how those groups are ordered. Hence `W_t <= (n + k)! / (n! k!)` and

        p_t >= 1 / C(n + k, k)        on every path.

   With a planned maximum of `K` post-treatment blocks, rejection is therefore impossible when `1 / C(n + K, K) > alpha`; without a planned maximum the bound never rules rejection out for `n >= 1`. For a mixture that is exactly symmetric in positive and negative effects (with Monte Carlo draws, use mirrored draws) the bound is `2 / C(n + k, k)`, except on paths whose slot counts equal their own mirror image. The bound does not hold on every path for statistics that depend on the order of the post-treatment ranks (the plug-in, the average mixture); on the path where every post-treatment block exceeds every comparison block it holds for any reduced-rank statistic normalized as in Equation 16. It does not hold for the full sequential ranks of Equation 12. With Monte Carlo slot probabilities the bound holds when the same draws serve every look and slot; fresh draws at each look can go below it (one blank block, two looks, slot probabilities of 0.99 each give `p = 0.17`, below 1/3). Passing this check says nothing about power: the bound is approached only for very large effects.

3. **In DiD without covariates the training periods cancel. [Reviewer check - not in paper]** `Ybar_1 - Ybar` in Equation 24 is the same constant for every tested period, so it changes no rank. The reduced-rank test on `tau_hat_t` is the test on `Y_1t - Ybar_t`. All pre-treatment periods can therefore serve as comparison periods when the errors are exchangeable over all of them, which Proposition 1 assumes. The split matters when the fitted quantity changes the gaps by different amounts in different periods, as synthetic control weights do. (The paper's DiD has no covariates. A fitted covariate adjustment would matter in the same way when it varies across periods.)

4. **Blocks can leave dependence behind. [Reviewer check - not in paper]** For a stationary first-order autoregressive gap with parameter 0.5, neighboring means of 3 periods still have correlation 0.28 (`0.5 * 1.75^2 / 5.5`). The `B = 3` columns also use three times the data, so Tables 1 and 2 do not show what blocking does to a series of fixed length.

5. **Coarsened information and stopping.** Section 3.1 (p. 14) says that "we are only allowed to base our decision to stop or continue testing on some statistic of the data; not the underlying data itself". **[Reviewer check - not in paper]** The rule "reject if `W_t` has reached `1/alpha`" keeps its error bound for any stopping time, including one based on the raw outcomes, because Equation 8 bounds the probability that `W_t` ever reaches `1/alpha`. The choice of the statistic is what has to be restricted, and more tightly than Theorems 1-2 say: the bound needs a running product whose rank probabilities hold given the history and the current statistic (see "Condition on the statistic" above). Past ranks and randomness or information independent of the data are safe; effect sizes re-chosen after looking at the outcomes would need their own argument.

6. **The effect size behind the null simulations (Figures 2a and 7a, Tables 1-2) is not stated.** Page 33 says that "In the previous simulations, we used the true effect size for the Gaussian anytime-valid method". Tables 1-2 are simulated under the null, where the true effect is zero. **[Reviewer check - not in paper]** With an effect size of zero and exact rank probabilities every e-value is 1 and the test never rejects, so the reported rates need another explanation: a non-zero working effect size, or Monte Carlo error in the rank probabilities, which can produce rejections even at zero. The paper gives neither the value used nor the number of draws, so this stays open.

7. **Apparent typos, as printed.**
   - p. 9: the Markov step reads `P(e >= 1/alpha) <= alpha E[e] <= 1`; the last bound should be `alpha`.
   - p. 17: the text before Equation 14 says "previous sequential ranks"; the equation counts reduced sequential ranks.
   - p. 51: the sum in Algorithm 1 runs over `i`, while the draws are indexed by `m`.
   - p. 25: the characteristics are "based on the pre-treatment data in" a set printed as a calligraphic T; the training periods are called `E` elsewhere.
   - p. 24: Equation 23 gives the unit range as `1, ..., N`; Equation 21 has `N + 1` units.
   - p. 50: the sentence after Equation 48 writes the two infinite endpoints with the superscript `prev` instead of `pre`.
   - Equation 19 writes `F_hat` without the subscript `t` that the preceding text uses.

8. **Preprint.** The results are from arXiv v1. Check for a published or revised version before a REGISTRY section cites theorem or equation numbers.
