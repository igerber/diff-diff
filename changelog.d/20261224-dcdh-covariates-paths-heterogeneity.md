### Fixed
- **`ChaisemartinDHaultfoeuille(by_path=...)` ranks and estimates paths over switchers that
  have an observed comparison group at every horizon**, as R `DIDmultiplegtDYN` does. A
  path without comparison groups could be selected and return only NaN, and a path with
  some such groups averaged different groups at each horizon. The same applies to
  `paths_of_interest`. The warning about uneven paths is gone.
