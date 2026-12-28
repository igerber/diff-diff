### Fixed
- **`HeterogeneousAdoptionDiD.fit(survey_design=...)` with units at weight 0**: a unit outside the
  subpopulation could stop a valid fit. A later adoption date gave "Staggered-timing panel
  detected" or "All weights are zero". A dose that changed after adoption, or a dose in the first
  period, was also rejected. Weight-0 units no longer decide dates or doses. They stay in the
  survey design. The warning about a large share of units with zero dose counts only units with
  positive weight.
