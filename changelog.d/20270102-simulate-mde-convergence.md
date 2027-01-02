### Fixed
- **`simulate_mde` could stop too early and return an effect far above the minimum detectable one**
  (for example 2.0 with power 1.00, where about 1.06 has power 0.81). The search now stops on the
  power of the effect it returns, not of the last one it tried. The smallest search width is relative
  to the effect instead of a fixed 1e-6, which was too wide for outcomes in very small units. (#1493)
