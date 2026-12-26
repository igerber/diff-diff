### Fixed
- **SurveyDesign(nest=True)** now numbers PSU and cluster labels by value
  before nesting them within strata. A float label stored as both `0.0`
  and `-0.0` counted as two PSUs, which changed the survey standard
  error (#1017).
