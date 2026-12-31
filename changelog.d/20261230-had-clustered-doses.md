### Behavioral Changes
- **`HeterogeneousAdoptionDiD` on the continuous designs: larger standard errors with `cluster=` or
  `psu=` when units of a cluster have similar doses**: the residuals compared each unit with the three
  closest units, often of its own cluster, so the standard error was far too small, and about 1e-17
  when all units of a cluster had one dose. Each unit is now compared with the three closest other
  clusters. In simulation with 50 clusters and similar doses, 95% intervals cover 90% instead of 60%.
  - With doses unrelated to the clusters, standard errors change by about 1% at the median.
  - `cluster=` also uses the new residuals to select the bandwidth, so its estimate can change. A
    survey fit keeps its estimate. Fits without a cluster or PSU are unchanged.
  - `bias_corrected_local_linear(cluster=...)` follows the same rule and no longer equals R `nprobust`.
  - With one dose per cluster and very unequal cluster sizes, the standard error can be too large
    (#1433).
  - If only one cluster or PSU has units within the bandwidth, the standard error is NaN and the fit
    warns.
  - Name the cluster when units share a source of the dose; the default fit cannot detect it.
