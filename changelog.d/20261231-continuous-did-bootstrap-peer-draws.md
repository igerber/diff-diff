### Behavioral Changes
- For treated units the dose regression fits exactly, the `ContinuousDiD` multiplier bootstrap
  draws a reflected, standardized peer residual plus a normal term for the error in the peers'
  mean and rescales to variance one. The bootstrap keeps the original normal draw for unusable
  pools, and for overall and dose targets that combine several post-treatment cells of the unit.
  Peers must share the unit's error distribution. With few peers and a rare event (such as
  5% with 25 peers), coverage can stay low, as with normal draws. For targets using peer draws,
  the two-sided p-value doubles the smaller tail probability at zero, with the usual finite-draw
  floor. Seeded intervals, standard errors, and p-values can change for affected targets.
