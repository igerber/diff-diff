### Fixed
- **`DiagnosticReport` and `BusinessReport` on EfficientDiD: a rejected Hausman pretest is now
  reported as evidence against PT-All**, not against parallel trends in general. A fit with
  `pt_assumption="post"` is no longer called tentative because of it, since the test does not
  question PT-Post. The full business report names PT-All next to the verdict.
  Estimates and verdicts do not change. The parallel-trends block of both
  report schemas gains a `pt_assumption` key for this check.
