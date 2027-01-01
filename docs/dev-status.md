# Development Status & Monitoring

Current-state notes, monitoring, and platform quirks — not a backlog. New backlog items
are GitHub issues labeled `backlog`; the remaining rows are in [TODO.md](../TODO.md), and
blocked / parked work and decisions on the record in [DEFERRED.md](../DEFERRED.md). This file is repo-internal (excluded from the RTD build).

## Large Module Files

Target: ideally < 1000 lines per module; modules ≥3000 lines are candidates for splitting,
2000-3000 are monitored, 1000-2000 are accepted as a cohesion / scope trade-off. Updated
2026-07-19.

| File | Lines | Action |
|------|-------|--------|
| `chaisemartin_dhaultfoeuille.py` | 8812 | Consider splitting (per-path / placebos / survey IF / aggregation) |
| `linalg.py` | 5424 | Consider splitting (vcov surfaces) only if cohesion preserved — unified backend; vcov / solver paths tightly coupled |
| `staggered.py` | 4992 | Consider splitting — grew through survey + aggregation features |
| `had.py` | 4906 | Consider splitting (continuous / mass-point / event-study / survey paths) |
| `had_pretests.py` | 4769 | Consider splitting (Stute / Yatchew / QUG / joint pretests) |
| `diagnostic_report.py` | 4135 | Consider splitting (per-method renderers + provenance) |
| `lwdid.py` | 3925 | Consider splitting (PR #588 fix wave; validation + transforms + 4 cross-sectional estimators + bootstrap orchestration — the transform contracts and estimator dispatch are the natural seams) |
| `spillover.py` | 3655 | Consider splitting |
| `two_stage.py` | 2430 | Monitor — exited the splitting band when the M-022 aggregate() migration extracted the Stage-2/GMM engine into `two_stage_aggregation.py` |
| `power.py` | 3488 | Consider splitting (power analysis + MDE + sample size) |
| `utils.py` | 3483 | Consider splitting |
| `synthetic_control_results.py` | 3294 | Consider splitting |
| `honest_did.py` | 3068 | Consider splitting |
| `imputation.py` | 1491 | Acceptable — dropped below 2000 when the M-021 aggregate() migration extracted the Theorem-3 engine into `imputation_aggregation.py` |
| `imputation_aggregation.py` | 1858 | Acceptable — verbatim-moved Theorem-3 aggregation/variance engine (M-021/M-118) |
| `two_stage_aggregation.py` | 1555 | Acceptable — verbatim-moved Stage-2/GMM aggregation engine (M-022/M-119) |
| `synthetic_did.py` | 2826 | Monitor — variance methods + survey paths |
| `business_report.py` | 2728 | Monitor — per-method narrative renderers |
| `survey.py` | 2681 | Monitor — grew with Phase 6 features |
| `synthetic_control.py` | 2526 | Monitor |
| `prep_dgp.py` | 2524 | Monitor |
| `estimators.py` | 2441 | Monitor |
| `continuous_did.py` | 2459 | Monitor |
| `sun_abraham.py` | 2314 | Monitor |
| `triple_diff.py` | 2533 | Monitor — grew with the phase-3(b) DDD facade (merged constructor + dispatch + staggered branch) |
| `wooldridge.py` | 2192 | Monitor |
| `practitioner.py` | 2113 | Monitor — grew with per-estimator handlers (was 1511 on 2026-07-13) |
| `efficient_did.py` | 1729 | Acceptable — dropped below 2000 when the M-023 aggregate() migration extracted the aggregation mixin into `efficient_did_aggregation.py` (~520 lines, below this table's floor) |
| `chaisemartin_dhaultfoeuille_results.py` | 2004 | Monitor |
| `results.py` | 1948 | Acceptable |
| `_rdrobust_port.py` | 1913 | Acceptable |
| `pretrends.py` | 1879 | Acceptable |
| `prep.py` | 1878 | Acceptable |
| `efficient_did_covariates.py` | 1818 | Acceptable |
| `_staggered_triple_diff_engine.py` | 1635 | Acceptable — the shared staggered DDD engine, relocated here in phase 3(b) (row M-013) |
| `trop_local.py` | 1662 | Acceptable |
| `lpdid.py` | 1607 | Acceptable |
| `stacked_did.py` | 1589 | Acceptable |
| `changes_in_changes.py` | 1429 | Acceptable |
| `_nprobust_port.py` | 1425 | Acceptable |
| `bacon.py` | 1376 | Acceptable |
| `local_linear.py` | 1325 | Acceptable |
| `duration_did.py` | 1313 | Acceptable — validation + numerical core + bootstrap + inference assembly in one module (results split into `duration_did_results.py`) |
| `trop_global.py` | 1298 | Acceptable |
| `datasets.py` | 1224 | Acceptable |
| `rdd.py` | 1218 | Acceptable |
| `staggered_aggregation.py` | 1204 | Acceptable |
| `chaisemartin_dhaultfoeuille_bootstrap.py` | 1175 | Acceptable |
| `conley.py` | 1140 | Acceptable |
| `rdplot.py` | 1135 | Acceptable |
| `trop.py` | 1026 | Acceptable |
| `profile.py` | 1001 | Acceptable |

## Standard Error Consistency

`vcov_type` has subsumed the previously-proposed `se_type` knob. `DifferenceInDifferences`
and `TwoWayFixedEffects` accept `vcov_type ∈ {classical, hc1, hc2, hc2_bm, hc3, conley}`
(the validated set in `linalg.py::_VALID_VCOV_TYPES`); `hc3` is one-way only (it cannot
be combined with `cluster=`) and applies the jackknife-style leverage correction matching
`sandwich::vcovHC(type = "HC3")`; cluster-robust variance comes from
`cluster=` alongside the heteroscedasticity kind (`hc1+cluster` ⇒ CR1 Liang-Zeger;
`hc2_bm+cluster` ⇒ CR2 Bell-McCaffrey, including the weighted WLS-CR2 port; the N>1
absorbed-FE + weights composition is supported via iterative alternating-projection demeaning, #586);
wild cluster bootstrap is the separate `inference="wild_bootstrap"` path. Threading
`vcov_type` through the 8 standalone estimators is **complete** (Phase 1b); four
(`CallawaySantAnna`, `TripleDifference`, `ImputationDiD`, `EfficientDiD`) are permanently
narrow to `{hc1}` per their influence-function variance, and `TwoStageDiD` is likewise
narrow (Gardner GMM meat has no single cross-stage hat matrix). The per-estimator
`vcov_type="conley"` extensions: SunAbraham + WooldridgeDiD-OLS are **shipped**; the
IF/GMM estimators are tracked in
[DEFERRED.md → Paper-gated](../DEFERRED.md#paper-gated--needs-methodology-derivation).

## Type Annotations

`mypy diff_diff` is **enforced at zero errors** by the Lint CI workflow's Mypy job at the
mypy version pinned in `.github/workflows/lint.yml` (every PR push, without a label; on fork PRs once a maintainer approves the run; pins synced with the `dev` extra via
`TestLintWorkflowPinSync`). `[tool.mypy] python_version` targets `"3.11"`, the library
floor. Zero is reached with documented suppressions — tightening them
is tracked in [TODO.md](../TODO.md) → Testing / docs:

- Global `disable_error_code = ["arg-type", "return-value", "var-annotated", "assignment"]`
  (numpy-stub compatibility, long-standing).
- Per-module override: `diff_diff.prep_dgp` disables `[index]` (seeded-DGP Optional
  covariate arrays; see the comment in `pyproject.toml`).
- `matplotlib.*` / `plotly.*` use `follow_imports = "skip"` so local and CI runs see
  identical `Any` surfaces regardless of what plotting stubs are installed.
- A handful of reasoned inline `# type: ignore[code]` comments, each with a why-comment;
  `warn_unused_ignores = true` prevents them from going stale.

Mixin cross-class attribute access uses `TYPE_CHECKING`-guarded attribute/method stubs in
the bootstrap mixin classes; keep stubs in sync with implementations (stub drift shows up
as `[misc]` unpack-arity errors).

**Local `mypy` can fail for an environment reason that is NOT a code defect** (observed
2026-08). `lint.yml` installs the runtime deps at exact pins precisely to freeze stub drift, but those pins live only in the workflow —
they are not in the `dev` extra, so `pip install -e ".[dev]"` does not reproduce them and a
local numpy drifts freely. With numpy 2.5.1 and the earlier `python_version = "3.10"`,
mypy aborted inside numpy's own `__init__.pyi`:

```
numpy/__init__.pyi:737: error: Type statement is only supported in Python 3.12 and greater  [syntax]
Found 1 error in 1 file (errors prevented further checking)
```

Checking **stopped** there, so it looked like "one error" while verifying nothing. With
numpy 2.5.5 and `python_version = "3.11"` (2026-12) mypy runs through but reports 7
errors in 5 files that the pinned numpy does not produce. CI is unaffected (it installs the
pins on a clean runner). To reproduce the real gate locally,
build a throwaway venv at the workflow's pins rather than debugging the error:

```bash
python3 -m venv /tmp/mypyenv
# the exact pins from lint.yml's "Install mypy + runtime deps" step
/tmp/mypyenv/bin/pip install $(sed -n 's/^ *run: pip install \(mypy==.*\)$/\1/p' .github/workflows/lint.yml)
/tmp/mypyenv/bin/mypy diff_diff
```

Folding the runtime pins into the `dev` extra would remove the divergence, but it would also
pin every contributor's numpy for ordinary test runs — deliberately not done; re-evaluate if
the drift starts costing more than the workaround.

## Stale simulation evidence

`benchmarks/data/design_lock_rerun.json` (read as static evidence by
`tests/test_methodology_design.py::TestLockRerunEvidence` and quoted in the
REGISTRY `Note (lock rerun)`) was generated by
`benchmarks/python/design_lock_rerun.py` with `EfficientDiD()` among the
candidates, before the 2026-11 EfficientDiD corrections (one never-treated
moment under PT-All; covariate-path score centring). The stored power figures
for that candidate predate them. Nothing fails, and that candidate was never
selected in the stored runs. Scenario S5 (500 replicates) was regenerated in
2026-12 for the size check's floor of 1.5 x alpha (`meta.reruns` records its
commit); S1-S4 still predate the EfficientDiD corrections, and S2 also predates the variance of the
cohort shares in `SunAbraham` (2026-12-31), which was selected in 7 of its 400 comparisons. Regenerate them the
next time the script is run for another reason.

## Test Coverage

Visualization tests skip when matplotlib / plotly are not installed (see
`pytest.importorskip` markers in `tests/test_visualization*.py`).

## RuntimeWarnings — Apple Silicon M4 BLAS bug (numpy < 2.3)

Spurious RuntimeWarnings ("divide by zero", "overflow", "invalid value") are emitted by
`np.matmul`/`@` on Apple Silicon M4 + macOS Sequoia with numpy < 2.3, for matrices with
≥260 rows. They **do not affect correctness** (coefficients/fitted values are valid, designs
full rank). Root cause: Apple's BLAS SME kernels corrupt the FP status register
([numpy#28687](https://github.com/numpy/numpy/issues/28687),
[#29820](https://github.com/numpy/numpy/issues/29820); fixed in numpy ≥ 2.3 via
[PR #29223](https://github.com/numpy/numpy/pull/29223)). Not reproducible on M3, Intel, or
Linux.

- `linalg.py:162` — warnings in fitted-value computation (`X @ coefficients`); seen in
  `test_prep.py` during treatment-effect recovery (n > 260).
- `triple_diff.py:307,323` — warnings in propensity-score computation (IPW/DR with
  covariates); logistic-regression overflow in edge cases (separate from the BLAS bug).
- **Long-term:** revert to the `@` operator when numpy ≥ 2.3 becomes the minimum supported
  version.

## pandas < 3 with python-dateutil 3 or later (dateutil time zones)

pandas releases before 3 cannot localize timestamps in a `dateutil/...` time zone when
python-dateutil 3.0 or later is installed: pandas' own conversion code raises
`AttributeError` inside `get_dst_info` and returns naive timestamps, so a native
`datetime64[ns, dateutil/...]` time column gives TWFE event studies NaN effects with a
rank-deficiency warning. Observed with pandas 1.5.3 + python-dateutil 4.0.0 and pandas
2.3.3 + python-dateutil 3.0.0; pandas 3.1 with python-dateutil 3 or 4 works, as does python-dateutil
2.9.0.post0 with older pandas. pandas itself is broken in those pairs, not this library, and
the input contract leaves them out. The tests that use `dateutil/...` zones skip when a probe
finds the installed pair broken; the pandas 1.5.3 test runs pin
`python-dateutil==2.9.0.post0`. Revisit when pandas 3 becomes the minimum.

## FitLedger recording mechanism by Python version

`FitLedger` (`diff_diff/fit_ledger.py`) records fits through `sys.monitoring`
(PEP 669) on Python 3.12 and later, so warnings raised inside `fit` keep their
attribution and no warning is shown. (A process that records to a project prints one
line on stderr on every version.) Two cases fall back to wrapping `fit` and
show the opening notice. There, a wrapped `fit` is called through extra frames
in `diff_diff/fit_ledger.py` (two while the call is recorded or counted past the entry limit, one otherwise),
and the shared `aggregate` method of the staggered results is wrapped too (one frame),
so a warning whose `stacklevel` count crosses them lands that many frames
short: on `diff_diff/fit_ledger.py` when the count ends there (most often
`stacklevel=2` in a wrapped `fit` or `aggregate`), on a frame below the usual one when it
passes them. The API page states the rule in full:

- Python 3.11, which has no `sys.monitoring`. This lasts until the
  library's minimum Python is 3.12.
- Python 3.12 and later when `sys.monitoring` tool ids 3 and 4 are both held by
  other tools (ids 0-2 and 5 are reserved for debuggers, coverage, profilers and
  optimizers; 3 and 4 are unassigned).

On 3.12 and later a user subclass whose plain-function `fit` monitoring cannot
target (decorated, defined inside a function, and the other cases on the API
page) is wrapped on its own, with no notice; a `fit` that is not a plain function
(a classmethod, staticmethod, `functools.lru_cache`) is not watched at all. The
API page (`docs/api/fit_ledger.rst`) lists both.

Tests run the recording tests under both mechanisms (the `mechanism` fixture
in `tests/test_fit_ledger.py`). In CI an ordinary PR runs the monitoring path on 3.15
only (Linux x64, Linux ARM, Windows and macOS); a PR on the full matrix and the nightly run
it on 3.12-3.15.

## Releases are cut on a branch

`/bump-version` releases from a branch `release-X.Y.Z`, so pull requests keep merging to main
while the release is tested. Until 4.3.0 the version bump merged to main first and the full
checks ran on the merge commit. Main was held for the whole release: 6.5 hours for 4.3.0, of
which about 4.5 were three test runs one after another.

- The tag points at the tested commit of the branch. The branch then merges into main with a
  merge commit (not a squash), so that main's history contains the tag. Until that merge,
  main has the previous version number.
- What merges to main after the cut, and its note in `changelog.d/`, belongs to the next
  release. The merge back brings the compiled notes and leaves newer fragments alone.
- `docs-tests.yml` and `notebooks.yml` have a manual trigger so that they can run on the
  release branch. `.claude/scripts/release.py` names every workflow that must pass there.

## What the test workflow runs, and when

`rust-test.yml` picks its jobs per event. The list is one table in its `select` job:

| Run | Python test jobs | Slow-marked tests | Fallback | Rust unit tests |
|---|---|---|---|---|
| Merge to main | Linux x64 3.15 | in that job | 2 halves | none |
| PR labeled `ready-for-ci` | Linux x64, Linux ARM and Windows 3.11 + 3.15, macOS 3.15 | 1 extra job, Linux x64 3.15 | 2 halves | 4 |
| PR that changes `rust/`, `pyproject.toml` or `rust-test.yml` | all 17 | in every job | 2 halves | 4 |
| PR that changes tooling only | none (see `tooling-tests.yml` below) | none | none | none |
| Nightly | all 17 | in every job | 2 halves, balance report | 4 |
| By hand (`gh workflow run rust-test.yml --ref <branch>`) | all 17 | in every job | 2 halves, balance report | 4 |
| By hand with `-f lane=pr` | as a labeled PR | as a labeled PR | 2 halves | 4 |

A run started by hand shows its lane in its title, such as `Rust Backend Tests (lane full)`;
`.claude/scripts/release.py` reads it when it checks a release.

- Tooling means the files that never ship: `.claude/`, `tools/`, `.github/`, `CLAUDE.md` and
  the tests that cover only those, listed in `.github/tooling-tests.txt`. `tooling-tests.yml`
  runs that list in one Linux job on the floor Python, a few minutes in all. Before this, on
  2026-12-24, five PRs without library changes used about 106 of the day's 228 job-hours of
  PR tests while library PRs waited up to 93 minutes for a macOS runner.
- A PR that changes tooling files outside `tests/` does not start `rust-test.yml` at all. One
  that also changes tests starts it, and `select` skips the jobs when every changed file is on
  the list or is a known tooling or docs path. Anything else keeps the PR's jobs, and so does
  a failed lookup of the list. Changes to `rust-test.yml`, `pyproject.toml`, the reference
  values in `benchmarks/data/` and the two scripts its jobs run (`tools/min_deps_smoke.py`,
  `tools/ci_fallback_balance.py`) still start the matrix.
- The cost: on such a PR the tooling suites run on Linux 3.11 only. The fallback also runs
  them on Linux 3.15 for library PRs, for merges that touch `tests/` or the library, and in
  the nightly. The macOS-only tests of the session-model evaluation run in
  `model-eval-tests.yml` when the evaluation changes, and in the macOS 3.11 job of
  `rust-test.yml`, which runs in full runs only.
- Every job installs the latest numpy, pandas and scipy. The Linux x64 3.11 job then also
  installs the minimums from `pyproject.toml` and runs `tools/min_deps_smoke.py` (Rust
  backend loaded, a known-effect fit, no warning).
- A labeled PR runs the oldest and newest Python on each OS except macOS (next item). Over
  the 90 days before 2026-12-22 the oldest and newest on every OS would have missed 3 of 40
  failed runs, all of them runner setup problems; when an OS broke, every Python version on
  it broke together. The versions in between run in the nightly.
- On macOS a labeled PR runs only the newest Python, without the slow-marked tests. GitHub
  runs at most 5 macOS jobs at once, and at three Python jobs of about 30 minutes per PR those five
  cleared about three PRs an hour: on 2026-12-26, with seven PRs labeled, 16 macOS jobs were
  waiting, the oldest for an hour. Of the 26 failed runs between 2026-12-05 and 2026-12-26
  whose jobs GitHub still listed, none failed on macOS alone. The cost: a problem that shows
  only on macOS with an older Python, or only in a slow test there (except those in
  `tests/test_rust_backend.py`, see below), surfaces in the nightly, after the merge. A PR that changes `rust/`, `pyproject.toml` or
  `rust-test.yml` still runs every macOS job.
- On a PR the regular jobs skip the slow-marked tests (1.3% of the tests, about half of the
  test time) and one extra job runs only those. `tests/test_rust_backend.py` is the
  exception: its own step runs the whole file, slow tests included, in every regular job.
- A PR that changes the Rust code, the build settings (any `pyproject.toml` change,
  Dependabot's included) or this workflow gets the full matrix. The files come from the
  event's own base and head commits, so the choice matches the commit under test. If the
  lookup fails, or GitHub lists its maximum of 300 changed files, the run takes the full
  matrix and says why. The trigger's `paths` filter sees only the first 3,000 files, so a
  larger PR whose first 3,000 match none of its paths does not start the workflow (#1027).
  Any other PR can get it by hand: `gh workflow run rust-test.yml --ref <branch>`.
- The fallback runs in two halves side by side. `tests/conftest.py` assigns each test to
  a half by a hash of its name (`DIFF_DIFF_TEST_SHARD=k/n`), so new tests spread over
  both. The "Fallback balance" job runs in the nightly and in full runs started by hand, not
  on PRs. It warns when one half takes more than 65% of the time, and lists the heaviest tests. An uneven share does not fail it (missing or
  unreadable timings do, on the nightly): the halves run on different machines, and in 56
  runs on 2026-12-27 and 28 the same half took from 24 to 60 minutes (the other 28 to 73).
  At equal speed the split was about 45/55, yet 10 of the 56 runs were over the limit. When
  the same half is over it in most runs, compare halves that ran at similar speed; if the
  split itself is uneven, the fix is a new `_SHARD_SALT` in `tests/conftest.py`, or
  shortening the heavy tests.
  Limiting OpenBLAS to one thread per test process does not help: on one runner on
  2026-12-28 the heaviest tests took 972 and 982 s without the limit, 910 and 982 s with it.
  Marking a test slow takes it out of the fallback, which is the only job with the
  checkout's reference data (`benchmarks/data`), so do that only when another job still
  runs it.

- The main run is light because GitHub runs at most 5 macOS jobs at once, and full runs on
  main made PRs wait for them. A problem that only shows on another platform or Python
  version, caused by two PRs merging together, surfaces in the nightly.
- The fallback stays on main because it runs in the checkout. The other Python jobs copy
  only `tests/` out of it, so the comparisons with R and Stata reference values
  (`benchmarks/data`) and the repo-tooling suites skip there.
- The nightly is skipped when the last one passed on the same commit. After a failed
  nightly, or when someone re-runs it, it runs even if main has not changed.
- A failed nightly is reported only by GitHub's email to whoever last edited the cron line.
  Nothing reports a night on which GitHub never starts the run.
- GitHub starts this repository's scheduled runs late: a median of 5 hours and up to 15.7
  over the 100 runs before 2026-12-20. The cron time allows for that.
- A push to a labeled PR cancels its running tests. Removing `ready-for-ci` does not. A run
  re-run by hand cancels nothing, and a later push does not cancel it.

## GitHub-hosted runners pinned to `ubuntu-24.04`

Every workflow's Linux job uses `runs-on: ubuntu-24.04`, not `ubuntu-latest` (pinned
2026-10-25). GitHub is migrating `ubuntu-latest` to Ubuntu 26.04 gradually (2026-10-19 to
2026-11-19); this repository's runs flipped on 2026-10-24 (#867's review ran on 24.04 on
10-23, #868's on 26.04 on 10-24) and two things broke on the new image:

- `openai/codex-action`'s `drop-sudo` safety strategy fails before codex starts (`runner is
  not a member of the sudo group` / `Could not restrict access to
  /run/dbus/system_bus_socket`; upstream
  [codex-action#188](https://github.com/openai/codex-action/issues/188)), so the AI PR
  review job died in under a second and posted nothing. Upstream fixed this in
  codex-action v1.14 (pinned here since #900); the fix has not been exercised on a 26.04
  runner in this repository.
- `actions/python-versions` shipped Python 3.9 builds for Ubuntu 22.04 and 24.04 only, so
  the 3.9 floor leg of the test matrix could not set up on 26.04. Resolved by the 3.11 floor
  (4.3.0).

Un-pin only after the codex-action fix is verified on a 26.04 runner on a throwaway
branch. The ARM
matrix entries already used the GitHub-hosted `ubuntu-24.04-arm` label and are unchanged.

## macOS wheel runner pinned to `macos-15`

`build-wheels.yml`'s macOS ARM64 job uses `runs-on: macos-15` (changed from `macos-14` on
2026-11-11). GitHub retired the macOS 14 images from GitHub Actions on 2026-11-02
([runner-images#13518](https://github.com/actions/runner-images/issues/13518)); after that
date every `macos-14` job is rejected before it starts (`The configuration
'macos-14-arm64-us-default' is not supported`), and because `publish.yml`'s upload job
`needs` the whole wheel matrix, a release could not publish at all.

- The job only runs at release time and on a manual `release-build-check.yml` dispatch
  (the PR-triggered run is `linux_only`), so a retired label is invisible to PR CI. Run
  `gh workflow run release-build-check.yml --ref <branch>` after any runner-label change.
- The label is pinned rather than `macos-latest` so an image rollover cannot change the
  release build unannounced. When GitHub announces the macOS 15 retirement, move the pin
  and re-run the full-matrix rehearsal, checking that the wheels keep the
  `macosx_11_0_arm64` platform tag.
- `rust-test.yml`'s test matrix intentionally stays on `macos-latest`. PRs run 3.15
  there; 3.11, 3.13, 3.14 and most slow-marked tests run nightly.

## maturin pinned to 1.16.0

`rust-test.yml` and every job in `build-wheels.yml` install `maturin==1.16.0` (since
2026-12-22, #997). maturin 1.17.0, released that day, writes a Linux x86_64 extension
that crashes the dynamic loader on `import diff_diff`: when it repairs the wheel it copies
the system OpenBLAS in and rewrites the extension to point at the copy, and the rewritten
file is unreadable even to `ldd`. A 1.16.0 build of the same commit on the same runner
imports fine.

- `build-wheels.yml`'s Linux jobs now load the extension from every wheel they build, in the
  build container with the system OpenBLAS removed, so a wheel whose extension cannot be
  loaded fails the release build instead of shipping. Other libraries of the build image
  stay installed, so this does not prove the wheel loads on a minimal system.
- To move the pin, build with the new version on a throwaway branch and check that
  `rust-test.yml`'s ubuntu-24.04 jobs pass and that a manual
  `gh workflow run release-build-check.yml --ref <branch>` (the full matrix, macOS, Windows
  and sdist included) passes with its load check.
- `pyproject.toml` still allows `maturin>=1.4,<2.0` for builds from source; whether
  1.17.0 breaks those is not yet checked.

## MMM tutorial environments (notebooks 29 / 30)

The two executed MMM calibration tutorials need frameworks that CANNOT share one
environment: pymc-marketing 1.0 requires `arviz>=1.2,<2.0` while google-meridian
requires `arviz<0.20`. Each notebook therefore has its own Python 3.12 venv and
Jupyter kernel (TensorFlow does not support the 3.14 dev environment):

- `~/.venvs/diffdiff-mmm-pymc` -> kernel `diffdiff-mmm-pymc`
  (`pymc-marketing==1.0.0` + matplotlib/ipykernel/jupyter/nbconvert/pytest)
- `~/.venvs/diffdiff-mmm-meridian` -> kernel `diffdiff-mmm-meridian`
  (`google-meridian==1.8.0` + the same tooling)

Both use the CI jobs' `diff_diff_dev.pth` shim (the repo root written into
site-packages) instead of `pip install -e .` (the maturin build backend would
demand a Rust build). Committed notebooks carry either no kernelspec or the
plain `python3` one (10 of 33 carry it; the t31/t32 drift tests pin `python3`
where present) - never a machine-local venv kernel name; every local
execution names the kernel explicitly (`--nbmake-kernel=...` /
`nbconvert --ExecutePreprocessor.kernel_name=...`) - never the default
`python3` kernel. Fragile edge: google-meridian pins an exact `tfp-nightly`
build; the response protocol lives in `.github/workflows/mmm-interop.yml`'s
header comment.
