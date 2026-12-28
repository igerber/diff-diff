### Fixed
- **`LPDiD` could report an effect when all clean controls had zero survey
  weight.** The fit now names the event periods whose treated entries have no
  clean control of positive weight, leaves those entries out, and returns `NaN`
  if none remain. Fixes #1252.
