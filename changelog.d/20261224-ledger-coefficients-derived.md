### Added
- **`FitLedger` records each coefficient of an event study**: an entry for an
  event-study result (`EventStudyResults`, the TWFE event-study mode,
  `HeterogeneousAdoptionDiDEventStudyResults`, LPDiD with only its event-study
  table) now holds `result["coefficients"]`: lists `key` (the event time),
  `estimate`, `se`, `p_value`, `conf_int_lower` and `conf_int_upper`, every row
  kept. For another result whose `att` is an array, `key` is the position and
  only `estimate` (and a matching `se`) are recorded. Calendar-time labels are
  stored as they are in the time column. An `event_study()` entry adds the
  coefficients of the table it returned. `LinearRegression` entries hold the
  estimate and standard error of the first 200 coefficients, keyed by position
  (not their p-values or intervals). `to_dataframe()` has a new `coefficients`
  column. Direct `CallawaySantAnna`, `SunAbraham` and `ImputationDiD` fits keep
  their scalar headline.
- **`FitLedger` links a result from `aggregate()` to the fit it came from**: a
  result computed by `results.aggregate(...)` and passed to a later fit is
  recorded with its digest and `derived_from`: the source entry (`$from_entry`,
  in a project also `run`) and the `aggregate` step with its `type`, `weights`
  and `balance_e`, also when the source result is gone by then (the source
  must have been recorded before `aggregate` ran). `aggregate`
  calls made while nothing records are not traced. Where `fit` is wrapped
  (Python 3.9-3.11), the shared `aggregate` method is wrapped too, with the
  same warning-attribution caveat. The record format is now schema 1.1;
  diff-diff 4.2.x reads 1.1 files, but its `verify()` does not check the files
  that a `derived_from` reference names.
- **`FitLedger` no longer names a changed `WooldridgeDiDResults` by an entry
  that recorded other content**: `WooldridgeDiDResults.aggregate` changes the
  result in place. Such a result is now named by the latest entry that recorded
  it only while its content is as that entry recorded it; once anything changed
  it, it is recorded by its class and digest.
