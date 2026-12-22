### Fixed

- `TROP(method="global")` no longer refuses a fit whose control kernel weights are all positive but tiny, as happens when outcomes are on a large scale. The solver refused weights summing below an absolute `1e-10`; it now refuses only an all-zero weight vector and scales the weights to a maximum of 1, which leaves the fit unchanged. The tuning search and the bootstrap (Python and Rust) follow the same rule, so they no longer fail every candidate and fall back to defaults on such data.
- The `TROP` Rao-Wu survey bootstrap (both methods) no longer raises `KeyError` when a survey field names the unit column, such as `SurveyDesign(psu="unit")` with `unit="unit"`; it gives the fit of a separate column with the same labels.
