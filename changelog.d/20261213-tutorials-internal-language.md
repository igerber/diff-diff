### Documentation
- **Tutorials describe current behaviour only.** Tutorials 16 (survey DiD), 18, 19, 21,
  22, 23, 27, 31, 32 and 33 no longer refer to internal milestone names, PR numbers,
  release history, source line numbers, unpublished tracking files and pages, or test
  files. Their Methodology Registry references now link to the published Registry page,
  and limits that were described as deferred work are stated as current limits (for
  example, the QUG pre-test is not available under survey designs). Tutorial 16 shows how
  to run staggered triple difference today instead of a migration note.
- `benchmarks.rst` records the move from `MultiPeriodDiD` to the `TwoWayFixedEffects`
  event-study mode in `versionchanged` boxes, and `choosing_estimator.rst` drops a
  removal aside.

### Testing
- The internal-language guard flags removal history ("removed in 4.0"), the
  "default as of 3.7.0 is ..." form, release history written with single backticks,
  and "the 4.0 default" (on the `.rst` pages), and it now applies its patterns for
  tracking files, unpublished pages and release history to the tutorial notebooks too.
  The notebooks repaired here leave the tutorial-conventions ratchet.
