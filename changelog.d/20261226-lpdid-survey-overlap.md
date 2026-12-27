### Fixed
- **`LPDiD` could report an effect when all clean controls had zero survey
  weight.** The fit now names event periods without a positive-weight
  comparison and returns `NaN` if none remain. Fixes #1252.
