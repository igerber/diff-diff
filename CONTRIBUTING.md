# Contributing to diff-diff

Thanks for your interest! Bug fixes, documentation and tests are welcome from everyone. For a new
estimator or a new parameter, please open an issue first, so that we agree on the method and the API
before you write code.

**Start here:** [Contributing a fix](#contributing-a-fix) - [Development setup](#development-setup) -
[Linting and formatting](#linting-and-formatting) - [For bug fixes](#for-bug-fixes-or-minor-enhancements)

**Reference:** [Documentation](#documentation-requirements) - [Tutorials](#tutorial-conventions) -
[Tests](#test-writing-guidelines) - [Implementation](#implementation-guidelines) -
[What blocks a merge](#ai-review-what-blocks-a-merge) - [Backlog issues](#backlog-issues)

## Contributing a fix

1. **Pick an issue.** Open work has the label
   [`backlog`](https://github.com/igerber/diff-diff/issues?q=is%3Aissue%20state%3Aopen%20label%3Abacklog%20no%3Aassignee);
   [`good first issue`](https://github.com/igerber/diff-diff/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
   marks the small, well-described ones. Found something new? Open a bug report first.
2. **Claim it** with a comment that says only `/claim`. You are then assigned, and nobody else starts on
   it. One claim at a time. Issues labeled `blocked` or `priority: high` cannot be claimed: the first
   wait for something else, maintainers fix the second themselves, before other work. Without a pull request
   after two weeks a maintainer may release the claim; if you need longer, say so on the issue.
   `/unclaim` gives it back. A small fix without a claim is fine too, but look for an open pull request
   on the same issue first.
3. **Reproduce it** on the current `main`, then write a test that fails, then the fix. If the same
   pattern appears elsewhere, fix every place ([why](#fixing-a-pattern-that-appears-in-more-than-one-place)).
   Two pages tell you what is right: `docs/methodology/REGISTRY.md` (what each estimator computes) and
   `docs/input-contract.md` (which input data the library answers for).
4. **Add what belongs to it:** a [changelog fragment](#changelog-fragments-ci-enforced-by-teststest_changelog_fragmentspy),
   and the documentation that `docs/doc-deps.yaml` lists for the file you changed.
5. **Open the pull request** against `main`.
   - Write `Fixes #123` in the description, or `Part of #123` if something is left.
   - Say what you ran and what came out: numbers before and after for anything numerical.
   - Leave "Allow edits by maintainers" on.
   - AI tools are welcome. You are responsible for the result: understand the change, and quote only
     numbers that come from code you ran.

**What happens next**

- A maintainer usually replies within a week. If two weeks pass, a friendly ping is welcome.
- **Checks look stuck at first.** On a pull request from a fork, every check, linting included, waits
  until a maintainer has looked at the change and approves the run, again after each push. The tests
  also wait for the label `ready-for-ci`, which a maintainer adds after the review. `CI Gate` is red
  until then. None of this needs anything from you.
- The review covers correctness first: we reproduce the bug and check the fix on our own. AI tools help
  with the review; a maintainer decides ([what blocks a merge](#ai-review-what-blocks-a-merge)). An
  automated review may appear as a comment on your pull request. You do not need to act on it: a
  maintainer will tell you what matters.
- **Maintainers may push commits to your branch** to finish small things, instead of asking you for
  another round. Run `git pull` before you continue. Your commits stay yours, and it is your pull
  request that gets merged.
- New estimators and changes of method take longer. We first review the paper and the API, and then give
  you one clear target instead of changing requests.

## Development setup

You need a Python version listed in the `pyproject.toml` classifiers (currently 3.11-3.15)
and a [Rust toolchain](https://rustup.rs), because the install compiles the Rust backend.

Supported Python versions: a version is dropped in the first minor release after its
upstream end of life. `requires-python` in `pyproject.toml` has a floor and no upper bound
(a cap makes pip on a newer Python fall back to an old release). A new Python is added to
the classifiers, to the wheel lists in `.github/workflows/build-wheels.yml`, to the venv
range and candidate list in `.claude/commands/worktree-new.md` (all three kept in step by
`tests/test_command_contract.py`), and to the test lanes in `.github/workflows/rust-test.yml` (with the expected rows in
`TestRustTestLanes`, `tests/test_openai_review.py`). A new floor also changes the Python version in
`.github/workflows/tooling-tests.yml` and `model-eval-tests.yml` (checked by the same file).

Tests of the repository's own tooling (`.claude/`, `tools/`, `.github/`) are listed in
`.github/tooling-tests.txt`. Add a new one there: `tooling-tests.yml` then runs it, and a PR that changes
only tooling skips the test matrix.

```bash
git clone https://github.com/<you>/diff-diff.git
cd diff-diff
git remote add upstream https://github.com/igerber/diff-diff.git
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest tests/test_estimators.py     # the tests of the area you changed
```

Run the tests of the files you touched; the whole suite takes long, and CI runs it. Tests marked `slow`
are left out unless you add `-m ''`. `DIFF_DIFF_BACKEND=python pytest ...` runs without the Rust backend.
Results must agree between the two.

Without Rust, install only the Python packages and run from the repository root:

```bash
pip install numpy pandas scipy scikit-learn pytest pytest-xdist
PYTHONPATH=. DIFF_DIFF_BACKEND=python pytest tests/test_estimators.py
```

## Linting and Formatting

Run before pushing. The `Lint` workflow enforces these on every pull request (on one from a fork, once a
maintainer has approved the run), and its `Lint Gate` job is a required status check:

```bash
ruff check diff_diff tests
black diff_diff tests
mypy diff_diff
```

- Tool versions are **pinned exactly** in the `dev` extra of `pyproject.toml`
  (`black`, `ruff`, `mypy`) and mirrored in `.github/workflows/lint.yml`
  (all three; the sync is enforced by `TestLintWorkflowPinSync`). `mypy
  diff_diff` is enforced at zero errors by the Lint workflow's Mypy job.
  A version bump is a deliberate PR updating both surfaces together.
  Refresh with `pip install -e ".[dev]"` (Python 3.11-3.15). If `mypy` stops with an error inside numpy's own files, your numpy
  is newer than CI's: see "Type Annotations" in `docs/dev-status.md`.
- `[tool.ruff.lint] select = ["E", "F", "I", "W"]` is deliberately explicit and
  is **load-bearing**, not a restatement of ruff's defaults. Ruff 0.16.0 expanded
  its default selection from 59 rules to 413 across 38 linter families; the
  explicit `select` is what keeps a ruff upgrade from silently enabling hundreds
  of new rules. Do not drop it to inherit the defaults. Widening the rule set is
  a deliberate PR of its own.
- `[tool.ruff.lint.per-file-ignores]` entries are deliberate (trop
  logger-before-imports E402, honest_did math-notation `l` E741, `__init__`
  re-export F401, conftest import ordering E402). Do not "fix" those patterns
  or remove the ignores.
- The 2026-07 repo-wide normalization commits are listed in
  `.git-blame-ignore-revs`; run
  `git config blame.ignoreRevsFile .git-blame-ignore-revs` once so
  `git blame` attributes lines to their real authors.

## Documentation Requirements

When implementing new functionality, **always include accompanying documentation updates**.

### README is a landing page, not the docs

`README.md` is the GitHub/PyPI first-impression surface. Keep it lean (~190 lines). Most new content does NOT belong here.

**Only edit `README.md` when**:
- A new estimator is added (one line in the `## Estimators` flat catalog)
- A new top-level capability lands (one paragraph in `## Diagnostics & Sensitivity` or `## Survey Support`)
- Hero image, badges, or top-of-fold value-prop changes
- Documentation links rot

If you find yourself adding a usage example, a parameter table, or a multi-paragraph explanation to the README, you are in the wrong file - those belong on RTD or in `diff_diff/guides/llms.txt`.

### For New Estimators or Major Features

1. **`diff_diff/guides/llms.txt`** (AI-agent source of truth) - Add:
   - One-line catalog entry in the `## Estimators` section with paper citation + RTD link
   - One-line entry in `## Diagnostics and Sensitivity Analysis` if applicable
   - This file is published on RTD via `docs/conf.py` `html_extra_path` and bundled in the wheel via `get_llm_guide()` - it is the canonical machine-readable contract

2. **`docs/api/*.rst`** (technical source of truth) - Add:
   - RST documentation with `autoclass` directives
   - Method summaries
   - References to academic papers

3. **`docs/tutorials/*.ipynb`** - Update relevant tutorial or create new one:
   - Working code examples
   - Explanation of when/why to use the feature
   - Follow the "Tutorial conventions" section below (CI-enforced by
     `tests/test_tutorial_conventions.py`), including a drift test for a new notebook
   - New notebooks are registered in `docs/tutorials/index.rst` (NOT `docs/index.rst`):
     add a toctree entry with a short display label to the matching group
     (Business Applications / Fundamentals / Advanced Methods / Study Design)
     plus a `grid-item-card` in that group's card grid

4. **`docs/references.rst`** (bibliography source of truth) - Add:
   - Full citation under the appropriate sub-section (use the headings already in that file)
   - Use the RST format: `**Author (Year).** "Title." *Journal*, vol(num), pages. <https://doi.org/X>`

5. **`README.md`** - Add ONLY:
   - One line in the `## Estimators` catalog with the paper citation and RTD link

6. **`changelog.d/`** - Add a release-note fragment `changelog.d/YYYYMMDD-<slug>.md`
   (see `changelog.d/README.md` for the format). NEVER edit `CHANGELOG.md`'s
   `## [Unreleased]` section directly - it is pointer-only and CI-enforced.

7. **`CLAUDE.md`** - Update only if adding new critical rules or design patterns.

8. **`ROADMAP.md`** - Update only if shipping moves an item from planned to current.

9. **`docs/doc-deps.yaml`** - Add source-to-doc mappings for the new module.

### Docs IA invariants (CI-enforced by `tests/test_docs_ia.py`)

The documentation site's information architecture is machine-enforced; a red
`docs-tests` check means one of these was violated:

1. The root `docs/index.rst` toctree lists ONLY the 5 section landing pages
   (Getting Started / Practitioner Guide / Tutorials / User Guide / API
   Reference). New top-level pages join a section landing page, never the root -
   every root entry becomes a navbar item and past 5 the theme regrows an
   unusable "More" dropdown.
2. Every tutorial notebook has BOTH a short-labeled toctree entry (<= 40 chars)
   and a `grid-item-card`, in the SAME group of `docs/tutorials/index.rst`.
3. The homepage "Supported Estimators" table stays 1:1 with the
   `docs/api/index.rst` Estimators autosummary - new estimators need both.
4. A class documented with `:no-index:` on a module page must keep a canonical
   autosummary entry in `docs/api/index.rst`, else `:class:` cross-references
   to it render as dead text.

The chart at the top of the homepage is `docs/_homepage/chart.html` (markup),
`docs/_static/homepage.js` and `docs/_static/homepage.css`, loaded on that page only
(`docs/conf.py`). The markup holds a generated static copy of the first picture for
visitors without JavaScript. After a change to the script's defaults, texts or
drawing, regenerate it (the docs workflow fails on a stale copy):

```bash
npm ci --prefix .github/scripts --ignore-scripts
node .github/scripts/homepage_chart.mjs --write
```

`tests/test_homepage_chart.py` checks the numbers shown against
`DifferenceInDifferences`, and the example's output against what it prints.

Published `.rst` pages describe current behaviour only: no plan ledger ids,
milestone or PR names, pointers to unpublished files (`TODO.md`, `DEFERRED.md`,
paper reviews) or "queued / follow-up" promises; version history a reader needs
goes in a `.. versionchanged::` box (CI-enforced by
`tests/test_docs_internal_language.py` on the `.rst` source; patterns in
`tests/_internal_language.py`). The same rule holds for the docstrings and `#:`
attribute comments that autodoc and `help()` publish, enforced by
`tests/test_docstring_internal_language.py` (public names in public modules,
objects re-exported through `__all__`, and members inherited from private base
classes, including definitions inside module- or class-level control flow).
The AI-agent guides (`diff_diff/guides/*.txt`, the repo-root `llms.txt`) and
`README.md` follow it too; `tests/test_docs_internal_language.py` scans them
for the known internal-language wordings, and review covers the rest. Agents
trained on 3.x code call removed names, so the guides keep a one-sentence upgrade
note where a 3.x name or default would break a call or change results, in one
form: "`X` was removed in 4.0 - use `Y`" (or "the default changed in 4.0 from
`A`"). Write no other release narration; the guard flags the common forms of it.

### Changelog fragments (CI-enforced by `tests/test_changelog_fragments.py`)

Release notes are per-PR fragment files under `changelog.d/` so that parallel
PRs never conflict on `CHANGELOG.md`:

1. Write your entry as `changelog.d/YYYYMMDD-<slug>.md` - one file per PR,
   `### <Category>` blocks with the bullets exactly as they should appear in
   the changelog. Format spec: `changelog.d/README.md`.
2. `CHANGELOG.md`'s `## [Unreleased]` section stays pointer-only between
   releases; any direct edit fails the docs-tests lane.
3. At release, `/bump-version` runs
   `.claude/scripts/changelog_compile.py compile`, which merges the fragments
   into the new version section (oldest-first within each category) and
   deletes them. It does so on a release branch, so main stays open: a fragment
   that merges after the branch was cut belongs to the next release.

### For Bug Fixes or Minor Enhancements

- Update relevant docstrings
- Add/update tests
- Add a `changelog.d/YYYYMMDD-<slug>.md` fragment (never edit `## [Unreleased]` directly)
- **If methodology-related**: Update `docs/methodology/REGISTRY.md` edge cases section
- **README is almost never the right place** - skip it unless the bug was in a README claim

### Scholarly References

For methods based on academic papers, always include:
- Full citation in **`docs/references.rst`** under the appropriate heading (NOT in README)
- Reference in RST API docs with paper details
- Citation in tutorial summary
- Optional: methodology reference in `docs/methodology/REGISTRY.md` for non-trivial design choices

Example format (RST):
```
- **Sun, L., & Abraham, S. (2021).** "Estimating Dynamic Treatment Effects in Event Studies with Heterogeneous Treatment Effects." *Journal of Econometrics*, 225(2), 175-199. https://doi.org/10.1016/j.jeconom.2020.09.006
```

## Tutorial conventions

The notebooks in `docs/tutorials/` are teaching material: a reader should meet
the same idea the same way wherever it comes up. These conventions apply to
every new notebook and to any notebook you edit. The mechanical ones are
CI-enforced by `tests/test_tutorial_conventions.py`; that guard carries a
shrinking allowlist of pre-existing violations (`KNOWN_VIOLATIONS`) - when you
repair a notebook, delete its entries; never add one.

### Teaching

1. **Opening.** An H1 that matches the notebook's card label in
   `docs/tutorials/index.rst`; one paragraph stating the question the notebook
   answers; a short "What you'll learn" list; a prerequisites line linking the
   tutorials it builds on.
2. **Estimand and assumptions before the first fit.** Name the target
   parameter, state the identifying assumptions in plain words, and say what
   would violate them.
3. **Check against the truth on synthetic data.** State the true effect as a
   named constant where the data is built, and pass every generator argument
   that determines the truth explicitly, even at its default value
   (`generate_staggered_data` defaults to `dynamic_effects=True`, so the true
   average effect is not `treatment_effect`). Compare the estimate and its
   interval to the truth in the output; if the interval misses, say why. Real
   data comes from a `load_*` loader where one exists. No data files are added
   under `docs/tutorials/`.
4. **Inference.** Cluster panel fits at the unit. `DifferenceInDifferences`
   does not auto-cluster, so pass `cluster=`; the estimators that cluster at
   the unit by default need nothing extra. Tutorial 01 explains why; elsewhere
   one line is enough, and any other choice is justified in prose. Bootstraps
   use `n_bootstrap=999` and a fixed seed (fewer only for runtime, and say so).
   When prose discusses a p-value, name the inference that produced it and
   check it against the estimator's REGISTRY section, because the count-based
   p-values differ. With `B` valid draws of which `c` are at least as extreme
   as the estimate: the permutation test reports `(c + 1) / (B + 1)` (steps of
   `1/(B+1)`, smallest value `1/(B+1)`); the SyntheticDiD placebo reports
   `max(c / B, 1/(B+1))` (steps of `1/B`, same floor). A p-value computed
   analytically from a resampled standard error (SyntheticDiD bootstrap and
   jackknife, ChangesInChanges) is not count-based and has no floor.
5. **Pre-trend tests are not pass/fail.** A non-rejection is not evidence that
   parallel trends holds. Say so, and link the sensitivity tutorial
   (`05_honest_did`) and the pre-test power tutorial (`07_pretrends_power`).
6. **Control groups.** Never-treated and not-yet-treated comparisons rest on
   different identifying assumptions. Say what each restricts, as Callaway and
   Sant'Anna (2021, Assumptions 4 and 5) do: the not-yet-treated version also
   restricts pre-treatment trends across cohorts (later cohorts' untreated
   trends must match too), in exchange for a larger comparison group; the
   never-treated version does not. They suggest never-treated when that group
   is sizeable and not-yet-treated when it is missing or too small. Do not
   rank the two as "weaker" and "stronger": the paper does not.
7. **Event studies: one idiom.**

   ```python
   es = results.aggregate("event_study")   # if the results class has aggregate()
   es = results                            # otherwise (SunAbraham, a TWFE event_study=True fit)
   plot_event_study(es)
   ```

   Read the table with `es.to_dataframe()` when `es` is an `EventStudyResults`
   container, and with `results.to_dataframe(level="event_study")` otherwise
   (SunAbraham, WooldridgeDiD). Do not read raw `event_study_effects` dicts,
   rename the unified columns, or hand-draw a single estimator's event study in
   matplotlib; build multi-estimator overlays from the unified frames. Event
   time 0 is the first treated period - an estimator with a different native
   index states the mapping. The idiom is pinned on every event-study producer
   by `tests/test_visualization.py::TestEventStudyIdiomContract`.
8. **Warnings.** No unqualified `warnings.filterwarnings("ignore")` or
   `simplefilter("ignore")`. A warning that appears in committed output is
   either removed by fixing the call or explained in the next markdown cell.
   Three narrow exceptions: a scoped `warnings.catch_warnings()` with `category=`
   and `message=` for documented platform noise, a category-qualified
   filter with a comment for a third-party framework's deprecation noise, and a
   filter with `category=` and `message=` that hides repeats of a library
   reminder the notebook has already explained.
9. **Closing.** "Summary" (three to five bullets), "When to use it and when not
   to", "Next steps" linking other tutorials, and references. Business-track
   notebooks also keep their stakeholder-summary section.

### Mechanics

10. **Code style.** Import from top-level `diff_diff` (a submodule import only
    for a symbol that is not exported there). Use full class names, not the
    short aliases. Import matplotlib plainly - no `HAS_MATPLOTLIB` guard. Print
    results with `print(results.summary())` and read them as `results.att`,
    `.se`, `.conf_int`, `.p_value`.
11. **Reader voice.** No version or migration narration, deprecation-ledger
    ids, PR numbers, internal phase or wave names, internal paths, or
    `file:line` references - the migration guide and the changelog own that
    history. Hyphens, not em dashes, in cell sources. Sentence-case,
    unnumbered section headings.
12. **Committed outputs.** Every notebook is committed executed: all code
    cells run top to bottom in one pass (execution counts `1..n`), no error
    outputs, no stray empty figures. `nbsphinx_execute = "never"`, so the
    committed outputs are what Read the Docs shows.
13. **Drift test.** Every notebook has a `tests/test_t<NN>_<slug>_drift.py`
    that re-derives the numbers its prose quotes and asserts they appear in the
    rendered notebook (helpers in `tests/_tutorial_drift.py`). Prose that would
    need an unpinned number should point at the output instead.
14. **Numbering.** The number in a filename is a stable id, not a reading
    order (two notebooks are numbered 16). Reading order is the group order in
    `docs/tutorials/index.rst`.

Three notebooks keep documented exceptions: `16_survey_did` reads NHANES from
the tracked benchmark CSV (there is no loader for it), with a CDC download
only as the fallback; `29_mmm_calibration_pymc` and
`30_mmm_calibration_meridian` have frozen code cells, because their committed
outputs come from long MCMC runs in framework-specific environments.

### Re-executing a notebook

Committed outputs come from the Rust backend. Kernels are bound to a virtual
environment, so register one for the checkout you are working in:

```bash
python -m ipykernel install --user --name my-diffdiff-kernel
```

Execute into a scratch directory, compare with what is committed, then copy
the executed file back (never execute in place, and never pipe the run through
`tail`):

```bash
DIFF_DIFF_BACKEND=rust python - <<'PY'
from pathlib import Path

import nbformat
from nbclient import NotebookClient

out = Path("/tmp/executed")
out.mkdir(parents=True, exist_ok=True)   # before the (possibly long) run
nb = nbformat.read("docs/tutorials/01_basic_did.ipynb", as_version=4)
NotebookClient(nb, timeout=3000, kernel_name="my-diffdiff-kernel",
               resources={"metadata": {"path": "docs/tutorials"}}).execute()
nbformat.write(nb, out / "01_basic_did.ipynb")
PY
```

Read every changed output against the prose around it, then update the
notebook's drift test (and, for `31`-`33`, its code-cell hash pins). Before
opening the PR, mirror CI with
`DIFF_DIFF_BACKEND=python pytest --nbmake docs/tutorials/<notebook>.ipynb`.

## Test Writing Guidelines

### For Fallback/Error Handling Paths

- Don't just test that code runs without exception
- Assert the expected behavior actually occurred
- Bad: `result = func(bad_input)` (only tests no crash)
- Good: `result = func(bad_input); assert np.isnan(result.coef)` (tests behavior)

### For New Parameters

- Test parameter appears in `get_params()` output
- Test `set_params()` modifies the attribute
- Test parameter actually affects behavior (not just stored)

### For Warnings

- Capture warnings with `warnings.catch_warnings(record=True)`
- Assert warning message was emitted
- Assert the warned-about behavior occurred

### For NaN Inference Tests

Use `assert_nan_inference()` from conftest.py to validate ALL inference fields are
NaN-consistent. Don't check individual fields separately.

## Implementation Guidelines

### Adding an estimator parameter

Storing a parameter is the easy half. Before implementing, grep for every place it
will have to be honoured:

```bash
grep -rn "self\.<param>" diff_diff/<module>.py
```

A new parameter is only complete when it is:

- stored on `self` under its own name — `get_params()`/`set_params()` then
  cover it automatically (the shared `BaseEstimator` mixin introspects the
  `__init__` signature; a param stored under a DIFFERENT attribute name needs
  a `_PARAM_ATTR_ALIASES` entry, and constructor-derived state a
  `_DERIVED_CONFIG_ATTRS` entry — see `diff_diff/_base.py` and the
  inheritance map in `CLAUDE.md`)
- applied in **every** parameter-applying aggregation mode — `simple`, `event_study`, and `group`. `total` accepts no independent aggregation parameters, but every parameter that changes the overall keeper set or aggregation mass (e.g. `anticipation`) must also be reflected — and tested — in `total`'s mass
- applied in the **bootstrap/inference** paths, not just the analytical one
- reflected on the result object, so `to_dict()`/`summary()` do not misreport it
- propagated to the estimators that inherit it: `TwoWayFixedEffects` defines
  no `__init__` of its own, so it inherits a new `DifferenceInDifferences`
  constructor parameter automatically;
  `SyntheticDiD` defines its OWN signature (it forwards only `alpha` to
  `super().__init__`, pinning `cluster=None`), so a new parent
  parameter must be explicitly mirrored — or explicitly rejected, like its
  `vcov_type`/`conley_*` guards — there, and `BaseEstimator` introspects the
  concrete signature, so an unmirrored parent param simply won't appear in
  `SyntheticDiD.get_params()`

The recurring bug is a parameter that works in the default aggregation and is
silently ignored in one of the others. The same trace applies when adding a new
*mode* or code path: follow it through aggregation, bootstrap, and results before
declaring it done.

### Control/comparison-group composition on new code paths

When you add a new mode or code path (e.g. `base_period="varying"`, a new
control-selection rule), **verify the control/comparison group is composed correctly
for that path**, not just the default. In staggered designs especially, confirm the
"not-yet-treated" comparison group excludes the treatment cohort itself, and that
parameter interactions (new mode × each aggregation method) select the intended
group. A silently mis-composed comparison group produces a plausible but wrong effect
with no error.

### Protecting arithmetic

Wrap **all** related operations in `np.errstate()`, not just the one that raised.
A guard around the final division still lets an upstream matrix multiply or
subtraction emit the warning. Include division, matrix multiplication, and any
operation that can overflow or underflow.

### Fixing a pattern that appears in more than one place

Grep for every occurrence **before** fixing any of them, and fix them all in the
same PR. Incremental fixes across review rounds are how a pattern bug survives:
each round looks resolved, and the next reviewer finds the sibling you missed.
If the same class of finding comes back a third time, stop patching sites and
name the invariant instead.

## AI review: what blocks a merge

The AI reviewer's overall verdict is not the gate. Every P0 and P1 finding gets a ruling:

1. **Verify it.** A claimed wrong result is reproduced by running it. A finding that does
   not reproduce is closed with the evidence.
2. **Tracked and loud:** a P1 does not block, whether the PR causes it or it is
   pre-existing, when the affected path warns or raises and a `TODO.md` row with
   Priority `High`, or an open backlog issue with the label `priority: high`, names the
   location and the condition. The message names the condition and says the result may be
   wrong or is not computed; it fires on the affected inputs; a test asserts it. That test
   runs in the default CI suite (not marked `slow`, not skipped), and the ruling checks
   that it passed on the PR head. Never for a P0, data corruption or a security issue;
   adding the warning or error and the tracking is often the cheapest fix of a P1.
3. **Otherwise, caused, worsened, relied on, taught or pinned by the PR:** fixed in the
   PR. This rule comes before 4 and 5. It covers a PR that turns an error into a silent
   wrong answer, adds support for an input and gets it wrong, or documents something as
   handled that is not, whatever the input contract says about that input.
4. **Otherwise, input the contract refuses, leaves out or does not name, or a small
   discrepancy that needs a constructed input:** does not block. Fixed if cheap. If not,
   [What deserves an issue](#what-deserves-an-issue) decides between an issue and a line in
   the PR.
5. **Otherwise, pre-existing** (reproduces on main; the PR does not touch it): does not
   block. Before the merge it gets what [What deserves an issue](#what-deserves-an-issue) says:
   a backlog issue (unless a `TODO.md` row has it), or a line in the PR.
6. **Unclear which applies:** the maintainer decides.

A backlog issue is an open issue with the label `backlog` that the maintainer wrote. File it
before the push: the review reads the list once, when it starts. The same PR must not close it
(`Fixes #12`): what that PR leaves undone needs its own issue. A row that a PR adds to `TODO.md`
does not count: CI fails it. When a review marks a finding "tracking not checked", it could not
see the issue list, or not all of an issue. The ruling then looks the item up with
`backlog.py list` (below) and checks that the PR does not close the issue: no closing keyword, and
no link in the PR's Development sidebar.

A PR is ready when every P0/P1 finding has a ruling and none under 3 is open. How the
reviewer grades a diff is in `.github/codex/prompts/pr_review.md`; which input the
library answers for is in `docs/input-contract.md`.

## Backlog issues

New backlog items are GitHub issues. `TODO.md` and the blocked-work tables of `DEFERRED.md`
only lose rows: a fixed item's row is deleted, and a row that needs rewording moves to an
issue. The `Backlog rows` job of Lint Gate fails a PR that adds, copies or rewords a row: in
`TODO.md` and `DEFERRED.md`, lines may only leave, except new rows of the Decision record. The
intro text of the two files is locked too; a PR that has to change it needs the maintainer to
override the check.
Decisions still go to `DEFERRED.md` (Decision record) or `REGISTRY.md`, and lifecycle items to
`docs/v4-deprecations.yaml`.

### What deserves an issue

This is the one place for this rule. It applies to what maintainers and their AI sessions file.
Users and contributors do not have to judge it: report what you found, and a maintainer decides.

| Confirmed finding | What happens |
|---|---|
| Wrong result, or a supported fit that fails, on ordinary data | Issue, `priority: high` |
| Real problem on supported but unusual data, or documentation that misleads users | Issue, `priority: medium` or `low` |
| Real problem that takes extreme data | Issue, `priority: low` |
| Constructed data: nobody can say how a user would get it | No issue |
| Input that `docs/input-contract.md` refuses or leaves out | No issue; cite the clause (for example IC-23 for magnitudes outside about `1e-150` to `1e150`) |
| Input the contract does not name | One issue, `priority: low`, to decide what the contract says; a wrong result on ordinary data stays `high` |
| Internal tooling (CI, scripts, review and release process) | Issue only if it has already cost time, or could let a bad release, a leaked secret or untested code through |
| Improvement; nothing is wrong today | Issue, `priority: low`, label `enhancement` |

- **How would a user get here?** Every issue about a result or a failure answers this in one
  sentence. Real data counts, and so do common data errors (a typo, wrong units, `-999` for a missing
  value, duplicate rows, a constant column) and ordinary simulations, such as one without noise.
  Numbers chosen to break a formula do not: that is constructed data.
- **Already covered by an open issue:** nothing to file.
- **A new case with the same cause and same fix as an open issue:** add it to the body of that
  issue (searches and reviews do not read comments) instead of filing another. If somebody is working on that issue (an assignee or an open pull request), leave it
  alone, file the case and link the two.
- **A contract clause that does not hold** (input that should be refused gets a result) is a real
  problem, not out-of-contract input.
- **No issue:** one line in the PR description says what was found and why it is not filed.
- This decides only what is filed. Whether a finding blocks the PR is decided
  [above](#ai-review-what-blocks-a-merge): a defect that rule 3 covers is fixed in the PR, and
  rule 2 always needs its `priority: high` tracking.

### Filing one

1. Look for a duplicate among the rows and the open issues:
   `python3 .claude/scripts/backlog.py list --repo igerber/diff-diff --find "<words>"`. If it
   exits 1, the issues could not be read: file nothing until it succeeds.
2. Check that it [deserves an issue](#what-deserves-an-issue).
3. `gh issue create --repo igerber/diff-diff`, always with the repository, with the body of
   `.github/ISSUE_TEMPLATE/backlog_item.md`. Users read these issues: a plain title naming the
   estimator or function and what goes wrong, then who is affected, how a user gets there and any
   workaround, then the reproduction. Nothing private.
4. Labels: `backlog`, one `priority: …`, one `effort: …`, one `area: …`; `blocked` when it waits
   on something outside the repository; `bug` when a result is wrong; `enhancement` for an improvement.

Only issues the maintainer wrote count as tracking. A user's report stays theirs; when a review
must rely on it, the maintainer files a backlog issue that links to it. Contributors describe
the item in their PR and the maintainer files it.

A PR that fully resolves an issue says `Fixes #N` in its body; one that resolves part of it says
`Part of #N`.

Two lists, for two questions:

- **Is it already filed?** `backlog.py list` prints all rows and open issues, as in step 1 above.
- **What is next?** `python3 .claude/scripts/backlog.py list --repo igerber/diff-diff --available`
  (`--priority high` for the urgent ones) leaves out what is blocked, assigned, kept for contributors
  (`good first issue`, `help wanted`) or already has an open pull request, and says why. Automated
  sessions choose only from this one.

`backlog.py claims` prints the issues that contributors hold; a maintainer releases stale ones by
hand.
