### Fixed
- **`compute_replicate_if_variance()`: normalize replicate weight scale relative to full weights**:
  IF-based replicate variance used raw `w_r / w_full` ratios (or raw `w_r` when
  `combined_weights=False`), so scaling all replicate weights (or normalizing only
  the full weights) silently multiplied the standard errors of `CallawaySantAnna`,
  `EfficientDiD`, `DMLDiD`, `TripleDifference`, `ChaisemartinDHaultfoeuille`, and
  `aggregate_survey` by that factor. Replicate weights are now divided by their
  average total weight relative to the full weights over the replicates that enter
  the variance (matching `ContinuousDiD`). The factor is 1 for JK1, JKn, and
  balanced BRR weights already on the full-weight scale, so those fits do not
  change. If you previously used `replicate_scale` to compensate for a scale
  mismatch, remove that adjustment; a warning is emitted under JK1/JKn when
  `replicate_scale` is set and the average total ratio differs from 1 by more
  than 10%. (#1454)
