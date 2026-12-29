### Fixed
- **`DiagnosticReport` and `BusinessReport` now name PT-All when the Hausman
  pretest does not reject it.** This clarifies what the test checks when an
  `EfficientDiD` fit assumes only PT-Post. The p-value and verdict are unchanged.
