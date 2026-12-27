### Changed
- **`PowerResults.summary()`** labels `sigma` "Outcome SD" instead of "Residual SD", and the
  error for an invalid `sigma` says the same. No number changes.

### Documentation
- **New tutorial 37, TWFE Weights**: lists the weight a two-way fixed effects regression puts
  on every group-time effect with `attgt_weights`, `decompose_twfe_weights` and
  `plot_twfe_weights`, on a simulated panel where negative weights halve the estimate and on
  `mpdta`, where a quarter of the estimate comes from the periods before adoption.
- **Power analysis**: the docstrings say what `sigma` is. In the closed-form functions it is the
  SD of the outcome around its group-by-period mean, unit differences included; in the
  simulation functions it is the noise per observation. They also say that `seed=` seeds the
  simulated data only, not an estimator that draws random numbers itself. Tutorial 06 says how
  to estimate the noise SD from data before treatment and that the closed form assumes equal
  variances.
- **Methodology notes**: the notes on the `ChaisemartinDHaultfoeuille` heterogeneity test say
  HC2 where they still said HC1, and the statements that `nprobust` has no weight argument are
  limited to version 0.5.0.
