### Added
- **`FitLedger`: an opt-in, in-memory record of the fits made in a block.**
  `with FitLedger() as ledger:` records one entry per estimator or diagnostic
  `fit()` that your code calls inside the block: the class, its parameters, a
  fingerprint of the data, the other arguments, the headline estimate (or, for
  event-study results, the number of coefficients) and whether the call
  succeeded. `compute_honest_did`, `compute_pretrends_power`, `compute_mdv` and
  `DesignLock.fit` record one entry each; fits the library makes on its own
  (bootstrap and jackknife refits, `diagnose_design` and `simulate_power`
  replicates, sensitivity grids, placebo helpers, report diagnostics) are not
  recorded. Entries are hash-chained, and `verify()` reports an edited,
  deleted, reordered or truncated entry. `to_json()` / `from_json()`,
  `to_dataframe()`, `entry_for(results)` and `summary()` read it back.
  - Off unless a ledger is entered: no class is changed until then, and the
    originals are restored when the last ledger closes. Nothing is written to
    disk and nothing leaves the process.

### Testing
- **No-network guard** (`tests/test_no_network.py`): library modules other than
  `datasets.py` may not import networking modules, and `rust/Cargo.toml` may not
  depend on networking crates.
