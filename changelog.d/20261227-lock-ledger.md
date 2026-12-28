### Added
- **`FitLedger.report(lock=...)`** and `python -m diff_diff ledger report --lock FILE` compare the recorded
  fits with a `DesignLock`: which fit is the locked analysis, which have its settings but were made outside
  the lock, how many others were recorded before and after the lock, and in which settings a presented fit
  differs. The order of the records does not prove when the design was fixed, and the section says so.
- `diagnose_design()` and `DesignDiagnosisResults.lock()` leave one entry each while a `FitLedger` records,
  listed under "Design steps". The recorder does not read the panel. The entry of `DesignLock.fit` names its
  lock and the status. The ledger schema is 1.3; older ledgers load unchanged.
- `DesignDiagnosisResults.lock(estimand="...")` stores one sentence on the effect to estimate. It is printed
  as stated and not checked. The lock file schema is 1.4; files of 1.0 to 1.3 load unchanged.
