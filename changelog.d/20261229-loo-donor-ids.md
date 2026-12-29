### Fixed
- **`SyntheticControlResults.leave_one_out()` names the right donor when integer unit ids are above
  2^53** (#1345). The column `dropped_unit` was stored as floats, so neighbouring ids became the same
  number and the table could name the wrong donor, or the same donor twice. The column now has dtype
  `object` and keeps the ids as they are, so small integer ids are no longer shown as `3.0`. The
  effects do not change.
