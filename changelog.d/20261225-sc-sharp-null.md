### Behavioral Changes
- **`SyntheticControlResults.test_sharp_null()` and `confidence_set()` use the
  placebo unit's own null-imputed outcome** (#1142): p-values of nonzero effects
  and all confidence sets change, and most sets become much narrower. The test
  compared the treated unit with placebos whose outcomes did not carry the
  hypothesized effect, although it is part of the sharp null for every unit
  (Firpo & Possebom 2018, Eq. 11). If every unit is equally likely to be the
  treated one and every placebo refit is in the reference set, the p-values of the
  true effect over all assignments are now, in exact arithmetic,
  `1/(J+1), 2/(J+1), ..., 1`, or larger where statistics tie; rounding can break a
  tie and make one too small. On 12 simulated
  10-unit panels with normal errors, each unit treated in turn, the 90% set
  (`p > 0.1`) left out a true effect of 1 in 2.5% of the assignments and a true
  effect of 3 in none, and now leaves out either in 10%; the 80% set was unbounded
  in 76% of them and now in none. In tutorial 25 the 90% set for a constant effect
  goes from [3.39, 31.50] to [5.68, 7.70]. `test_sharp_null(0)`,
  `placebo_p_value`, the estimate and the conformal methods are unchanged.

### Fixed
- **`SyntheticControlResults.confidence_set()` on outcomes with small values**: the
  exact inversion used absolute numerical tolerances. For an outcome whose noise is
  around 0.001 (a rate, for example) it could add isolated points to the set and
  report it as non-contiguous, and at still smaller scales it could return wrong
  endpoints. The set is now computed in exact arithmetic from the stored gaps,
  weights and denominators. (The documented floor of the pre-period error,
  `1e-8 * max(|outcome|, 1)^2`, still depends on the outcome's units.)
