### Fixed
- **`PreTrendsPower` refuses an event study whose survey degrees of freedom are
  undefined.** With replicate weights of rank one every p-value of the event
  study is NaN, but its standard errors were still read and gave a finite,
  meaningless minimum detectable violation. It now raises a `ValueError` that
  names the reason, for `CallawaySantAnna`, `DMLDiD` and `SunAbraham` event
  studies. Fixes #1086.
