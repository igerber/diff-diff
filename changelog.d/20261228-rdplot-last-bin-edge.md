### Fixed
- **`RDPlot` leaves out units at the maximum of the running variable** (#1274). For some
  numbers of bins, such as 49 on a range of 1, the last bin edge rounded to just below the
  maximum. Units at the maximum then went to an extra bin without a position, which the plot
  does not show. The last bin now ends at the maximum. This differs from R's `rdplot` only
  where the rounding occurs.
