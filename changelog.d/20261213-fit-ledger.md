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
    originals are restored when the last ledger closes. A `with` ledger writes
    nothing to disk, and nothing leaves the machine.
  - On Python 3.12 and later the ledger watches `fit` through `sys.monitoring`
    (PEP 669): library classes are not modified, and warnings are attributed
    as without a ledger except where a class falls back to wrapping. A user
    subclass whose
    `fit` is decorated (it has `__wrapped__`, as `functools.wraps` sets, or the
    decorator returns a function defined inside it), or defined inside a
    function rather than in a class at module level, is wrapped instead, and if
    `sys.monitoring` tool ids 3 and 4 are both taken every `fit` that is a
    plain function is wrapped. A `fit` that is not a plain function (a
    classmethod, staticmethod, `functools.lru_cache` or `partialmethod`) is
    not watched itself.
    On Python 3.9-3.11 every plain-function `fit` is wrapped while a ledger is
    open, and opening the first ledger warns once that this is so. A wrapped
    `fit` is called through extra frames in `diff_diff/fit_ledger.py` (two
    while the call is recorded, one otherwise), so a warning whose
    `stacklevel` count crosses them lands that many frames short: on
    `diff_diff/fit_ledger.py` when the count ends there (most often
    `stacklevel=2` in a wrapped `fit`, a library `fit` called through
    `super().fit(...)` included), on a frame below the usual one when it
    passes them. A count that stays inside the wrapped `fit`, such as the
    default `stacklevel=1`, is unaffected. A user subclass wrapped on its own
    on 3.12 and later follows the same rule, with no notice.
  - `arguments` records every `fit()` parameter with its default filled in
    (for a `fit` decorated with `functools.wraps`, the arguments that were
    passed).

### Testing
- **No-network guard** (`tests/test_no_network.py`): library modules other than
  `datasets.py` may not import networking modules, and `rust/Cargo.toml` may not
  depend on networking crates.
