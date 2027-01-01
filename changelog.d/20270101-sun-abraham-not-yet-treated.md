### Fixed
- **`SunAbraham(control_group="not_yet_treated")` raises `ValueError`.** It was accepted without a
  warning but gave the estimates of `"never_treated"`. `CallawaySantAnna(control_group="not_yet_treated")`
  and `WooldridgeDiD` compare with not-yet-treated units. To keep the same numbers, leave
  `control_group` out.
