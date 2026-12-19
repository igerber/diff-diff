### Internal
- **Evaluation harness for `FitLedger`** (`tools/ledger-eval/`, not in the wheel): runs
  isolated AI agents on one empirical task and measures how much of their estimation the
  ledger records and how much their reports mention. `PROTOCOL.md` there fixes the
  measures before the first counted run, and `RESULTS.md` gives the findings of the first
  60 runs. No change to the library.
