### Fixed
- **Integer time and cohort labels of any width fit like `int64` labels (input
  contract IC-10)**: the shared entry check converts integer time and cohort
  columns (signed or unsigned, numpy, nullable or Arrow, in either byte order)
  to `int64` before the fit reads them, on every fit path that does arithmetic
  on labels. Before this, unsigned subtraction wrapped around:
  - `CallawaySantAnna` on `uint8`, `uint16`, `uint32`, `uint64` or `UInt8`
    labels reported its pre-treatment event times (-4 to -1) as large positive
    numbers (252 to 255 on `uint8`), or dropped them, with no warning;
  - `LPDiD` (time) and `LWDiD` (cohort, including its `pd.NA` never-treated
    marker in a `UInt8` column) raised `OverflowError`;
  - `StackedDiD` and `SunAbraham` raised misleading "no treated / no
    pre-period observation" errors on unsigned labels, and `StackedDiD` raised
    `TypeError` on a nullable integer cohort.

  Arrow integer labels failed in `CallawaySantAnna` and `StackedDiD`, and
  byte-swapped integer labels failed in `CallawaySantAnna`, `ChainedDiD`,
  `DurationDiD`, `LPDiD` and `SpilloverDiD`, and a byte-swapped cohort column
  failed in `EfficientDiD.hausman_pretest` (and so in `DiagnosticReport`'s
  parallel-trends check on an `EfficientDiD` fit).
- **Duplicate unit-time rows are refused with one message (input contract
  IC-09)**: on fit paths whose method needs one row per unit and period, a
  (unit, time) pair on more than one row raises `ValueError` naming the
  estimator and an example pair. `ContinuousDiD` fitted such rows silently and
  `BaconDecomposition` (also through `TwoWayFixedEffects.decompose()` and
  `DiagnosticReport`) with only an "unbalanced panel" warning;
  `CallawaySantAnna`, `SyntheticDiD` and `TROP` raised a pandas reshape error.
  The other covered estimators (`ChainedDiD`, `DMLDiD`, `DurationDiD`,
  `EfficientDiD`, `HeterogeneousAdoptionDiD`, `LPDiD`, `LWDiD`,
  `SpilloverDiD`, `StackedDiD`, `SyntheticControl`, staggered
  `TripleDifference`) already refused them with their own messages.

### Behavioral Changes
- **IC-09 checks every row with both keys present**, before the outcome
  checks, so a duplicate whose copy has a missing outcome is refused as a
  duplicate. Three inputs that fitted before are now refused: such a
  duplicate on `CallawaySantAnna(allow_unbalanced_panel=True)` when it reads
  an unbalanced panel as repeated cross-sections; a duplicate on an earlier
  cohort `HeterogeneousAdoptionDiD` drops; and a duplicate on a zero-dose
  treated unit `ContinuousDiD` drops. Units `SyntheticControl` leaves out are
  not checked. Not covered: post-indicator fits, `TwoWayFixedEffects` and
  `DifferenceInDifferences`, `ChaisemartinDHaultfoeuille`, repeated
  cross-section modes (`panel=False`), and, pending a decision on repeated
  cross-sections with a group-level unit, `ImputationDiD`, `SunAbraham`,
  `TwoStageDiD` and `WooldridgeDiD`.
- **Results keyed by time or cohort labels match the `int64`-label fit**
  whatever integer width the input used; keys had followed the input dtype
  (for example `TripleDifference.comparison_group_counts`).
