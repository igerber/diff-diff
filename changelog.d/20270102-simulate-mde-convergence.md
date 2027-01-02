### Fixed
- **`simulate_mde` could stop too early and return an effect far above the minimum detectable one**
  (for example 2.0 with power 1.00, where about 1.06 has power 0.81). The search stopped as soon as an
  effect it tried had power within `tol` of the target. It now stops when the search range is narrower than
  `tol` times the effect, which can take a few more steps. The fixed smallest width of 1e-6, too wide for
  outcomes in very small units, is gone, and a search that runs out of `max_steps` warns. (#1493)
