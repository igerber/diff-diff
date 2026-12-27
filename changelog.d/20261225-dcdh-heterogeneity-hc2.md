### Fixed
- **`ChaisemartinDHaultfoeuille.fit(heterogeneity=...)` uses HC2 standard errors**, as R
  `DIDmultiplegtDYN` does by default. The HC1 standard errors used before were far too small
  when a few switchers determine the coefficient. The standard error, t-statistic, p-value
  and confidence interval of fits without a survey design change (by 1.5-2.5% in the R parity
  scenario); coefficients do not. With few such switchers the intervals still cover less than
  they should: 0.80 instead of 0.95 with two of 20 switchers exposed (0.76 before).
- **`ChaisemartinDHaultfoeuille.fit(heterogeneity=..., survey_design=...)` returns NaN
  inference with a warning when the switchers of one PSU alone identify the coefficient**
  (Taylor linearization, `SurveyDesign(psu=...)`); the standard error left out most or all
  of the variance of that PSU. A PSU that has no sampling variance by design (in a fully
  sampled stratum, say) does not count. Replicate-weight designs are not covered: their
  standard error is still too small in that case (#1187).
