### Behavioral Changes

- **`DifferenceInDifferences.fit` raises `ValueError` if `unit=` names a missing column.**
  A misspelling could silently skip the check for a single treated or comparison unit
  and produce a standard error based on repeated observations of that unit. Check the
  column name before refitting (#1287).
