### Behavioral Changes
- **`HonestDiD(method="combined")` is the Delta^SDRM restriction of Rambachan & Roth (2023)**:
  post-treatment second differences of the violation are at most `M` times the largest pre-treatment
  one. The method used to intersect the smoothness and relative-magnitudes bounds at the same `M`,
  which is not a restriction of the paper: the two sets could be disjoint, in which case the
  original estimate was reported, or empty at a small `M`, in which case the breakdown value was 0
  and the reports called the effect fragile. Both cases and their warnings are gone. The interval is now the
  conditional least-favorable hybrid set (`ci_method="C-LF"`), as for relative magnitudes, and has
  the coverage guarantee of the paper, which needs the joint covariance of the event study
  (`ChaisemartinDHaultfoeuille` has only its diagonal; with finite degrees of freedom it is an
  approximation based on the t distribution, as for relative magnitudes); the warning that it had
  none is gone too. `lb`, `ub`, `ci_lb`, `ci_ub`,
  significance, breakdown values and the reports that quote them change at every `M`. At least two
  pre-periods besides the reference are needed; with one, `fit` raises `ValueError`. `M` in
  `DeltaSDRM` is no longer part of the restriction. Fixes #1055.

### Added
- **`HonestDiD.power_by_M` plans `method="combined"`**, which it refused while the interval had no
  coverage guarantee.
