### Fixed
- **simulate_mde convergence**: stop on the power of the effect that will actually be
  returned, rather than on a below-target trial power, and make the minimum search
  width relative to the outcome scale instead of a fixed 1e-6. This avoids returning
  an MDE far above the target (e.g. 2.0 with power 1.00 where about 1.06 has power
  0.80) and stops early on outcomes in very small units.
