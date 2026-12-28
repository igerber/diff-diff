### Fixed
- `SpilloverDiD(event_study=True)` and `LWDiD` event studies now mark the last
  pre-treatment event time that occurs in the data as the reference. With
  periods two apart, `SpilloverDiD` added an empty reference row at -1 and
  `LWDiD` marked no reference. Yearly panels are unchanged.
