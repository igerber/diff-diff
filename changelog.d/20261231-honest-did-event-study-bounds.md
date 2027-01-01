### Added
- `HonestDiD.fit()` and `compute_honest_did()` accept `event_study=True` to compute
  pointwise bounds for each retained post-treatment period. The result stores
  them in `event_study_bounds` for the summary and event-study plot.
### Fixed
- `plot_honest_event_study(backend="plotly")` draws bounds per period at equally spaced
  positions in the order of the periods, as matplotlib does. Before, text labels could be
  out of order and `pd.Period` labels could not be displayed.
