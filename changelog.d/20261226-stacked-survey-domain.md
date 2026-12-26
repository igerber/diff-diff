### Fixed
- **`StackedDiD` with `survey_design=`: units outside the stack stay in the survey design**: the design
  was resolved on the stacked rows, so the PSUs and strata of units in no sub-experiment (a cohort whose
  window does not fit and that is no one's control) left the standard error and `df_survey` with no
  warning. They now stay in the design with zero scores, as in `SurveyDesign.subpopulation()`. Estimates
  are unchanged; standard errors, degrees of freedom, p-values and intervals change when some units are
  outside the stack. On a panel with 120 sampled units in 3 strata and 44 of them outside the stack, the SE goes
  from 0.2213 to 0.2230 and the df from 73 to 117; with a finite population correction the SE goes from
  0.181 to 0.151. Replicate-weight fits that already ran, fits in which every unit is in the stack, and
  fits without a design are unchanged, apart from the one-PSU rule below.
- **`StackedDiD` with `survey_design=` and the cohort column as `strata` or `psu`**: never-treated codes
  `0` and `inf` were merged into one stratum or PSU when both occur. They now stay apart, as in a copy of
  the column.

- **`StackedDiD` with `survey_design=` (Taylor linearization) when all treated units, or all clean
  controls, in the stack are in one sampled PSU**: standard errors, p-values and confidence intervals
  are now NaN with a warning; the estimates are kept. The standard error was several times too small,
  since the data do not show how that side varies between PSUs. PSUs of fully sampled strata do not
  count. Replicate-weight designs do not name their PSUs and are not checked.

### Added
- **`StackedDiD` with `survey_design=` accepts panels it used to refuse** (`NotImplementedError`): units
  not observed at every event time of their window, adoption events left without complete units, and
  later cohorts that the `anticipation` cutoff keeps out of every sub-experiment. The same units leave
  the regression as without a survey design, with the same warnings.
