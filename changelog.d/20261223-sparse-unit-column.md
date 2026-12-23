### Fixed

- A unit column stored as a pandas Sparse column is now refused with a `TypeError` that explains why and what to do, in every estimator that uses the unit column (`DifferenceInDifferences` only with `vcov_type="conley"`); `event_study()` converts it itself. Before, `LPDiD` could silently give a never-treated unit whose ID equals the column's fill value a treatment date (ATT 1.921 instead of 1.912 on one panel), because a lookup in a Sparse column returns the fill value instead of a missing value. Other Sparse columns, such as a time column, are read as before.
