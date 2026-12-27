### Added
- **Recent gap of declared treated units** (experimental): `diagnose_design(treated_units=...)` reports the
  declared units' average minus the other units', over the last `n_pre` periods and over the periods before.
  Units chosen for recent results partly revert, which moves the estimate although both size checks can
  pass. It is a plain description: no test, no warning, and no other number changes.
  - `DesignDiagnosisResults` and `DesignLock` gain `recent_gap`, shown in both summaries.
  - The lock file schema is 1.3; files of 1.0 to 1.2 load unchanged.
  - Two simulation studies and a replay on two real panels (Iowa liquor sales, U.S. state unemployment
    claims) show what common ways of choosing markets can cost (Methodology Registry, `Note (recent gap of
    declared units)`).

### Changed
- The advice for declared units chosen on the same history now says which part to use for what: choose on the
  earlier part and diagnose on the later part, up to the launch.
