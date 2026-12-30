"""Re-baseline the point estimates of the ImputationDiD and TwoStageDiD arms of
``tests/fixtures/v4_aggregate_oracles.json``.

Why this exists. The first stage of both estimators now iterates further (see "first-stage
stop" in ``docs/methodology/REGISTRY.md``), which moves point estimates by about 1e-11,
towards the exact least-squares solution. Standard errors computed from such estimates
(replicate weights, bootstrap, the imputed effects in ImputationDiD's variance) move as
little. The aggregation layer that the fixture pins does not change.

What it does. Every arm is refitted with the panels and fit helpers of the contract tests.

* ``--check`` compares the estimate, SE, t, p and interval of every estimated row and of the
  headline with the fixture at the contract tolerances, and the labels. On the tree before the
  change it must reproduce the fixture. Counts, degrees of freedom and the event-study
  covariance are neither compared nor written here; the contract tests compare them.
* ``--write`` replaces the leaves that miss their tolerance: point estimates, standard
  errors, t-statistics, and p-values of analytical fits. It refuses if
  another leaf misses its tolerance, if a null appears or goes away, or if a point estimate
  or standard error moves by more than ``MAX_MOVE``. The bootstrap section is stored per
  backend, so it runs once per backend::

    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_imputation_oracles.py --write
    DIFF_DIFF_BACKEND=rust   python tests/_recapture_v4_imputation_oracles.py --write
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "helpers"))

import test_aggregate_contract as T  # noqa: E402  (panels, fit helpers, tolerances)
from _capture_v4_aggregate_oracles import dump_fixture  # noqa: E402
from _recapture_v4_edid_oracles import _git, _overall, _rows  # noqa: E402
from legacy_surface import es_dict, group_dict  # noqa: E402

from diff_diff import two_stage_bootstrap  # noqa: E402
from diff_diff.bootstrap_chunking import effective_weight_backend  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "v4_aggregate_oracles.json")
RECORD = "first_stage_stop"
MAX_MOVE = 1e-10
RESIDUAL = {"pretrends": True, "df_convention": "residual"}


@contextlib.contextmanager
def _negated_draws() -> Iterator[None]:
    draw = two_stage_bootstrap._generate_bootstrap_weights_batch
    flipped = lambda *args, **kwargs: -draw(*args, **kwargs)  # noqa: E731
    with mock.patch.object(two_stage_bootstrap, "_generate_bootstrap_weights_batch", flipped):
        yield


def _event_study(res: Any, **kwargs: Any) -> Dict[str, Any]:
    """The estimated rows, and the labels of the reference rows."""
    table = es_dict(res, **kwargs)
    reference = {label for label, row in table.items() if row.get("is_reference")}
    estimated = {label: row for label, row in table.items() if label not in reference}
    return {"ref_labels": sorted(map(T._oracle_key, reference)), "es": _rows(estimated)}


def _surface(res: Any, arm: str) -> Dict[str, Any]:
    """The parts of a fit that the arm stores."""
    if arm.endswith("plain_overall"):
        return {"overall": _overall(res)}
    if arm.endswith("balance_e1"):
        return _event_study(res, balance_e=1)
    out = {"overall": _overall(res)}
    if not arm.endswith("_group"):
        out.update(_event_study(res))
    if not arm.endswith("_event_study"):
        out["group"] = _rows(group_dict(res))
    return out


def _fits(name: str) -> Iterator[Tuple[bool, str, Any]]:
    """(bootstrap, arm, fit) for every stored arm of one estimator."""
    if name == "ImputationDiD":
        fit, panel, clustered = (
            T._fit_imputation,
            T._imputation_panel,
            T._imputation_clustered_panel,
        )
        survey, design, boot = (
            T._imputation_survey_panel,
            T._imputation_survey_design,
            T._IM_BOOT_KW,
        )
        leads = RESIDUAL
    else:
        fit, panel, clustered = T._fit_twostage, T._twostage_panel, T._twostage_clustered_panel
        survey, design, boot = T._twostage_survey_panel, T._twostage_survey_design, T._TS_BOOT_KW
        leads = {"pretrends": True}
    plain, weighted = fit(panel()), survey()[0]
    yield False, "default_all", plain
    yield False, "default_balance_e1", plain
    yield False, "pretrends_all", fit(panel(), est_kw=leads)
    yield False, "clustered_all", fit(clustered(), est_kw={"cluster": "cl"})
    yield False, "survey_tsl_all", fit(weighted, survey_design=design())
    for degenerate in (None, "dropped", "undefined"):  # the tests do not read "cohort_zero"
        data, columns = survey(replicate=True, degenerate=degenerate)
        res = fit(data, survey_design=design(columns))
        yield False, f"replicate_{degenerate or 'none'}_event_study", res
        yield False, f"replicate_{degenerate or 'none'}_group", res
    data = panel(seed=23).copy()
    data["x1"] = np.random.default_rng(23).normal(size=len(data)) + 0.1 * data["period"]
    yield False, "covariates_all", fit(data, covariates=["x1"])

    arms = [("default", panel(), {}, {}), ("pretrends", panel(), leads, {})]
    if name == "ImputationDiD":
        arms.append(("survey_tsl", weighted, {}, {"survey_design": design()}))
    else:
        yield False, "prop5_all", fit(T._twostage_prop5_panel())
        yield False, "survey_psu_all", fit(weighted, survey_design=design(psu=True))
        always = T._twostage_always_treated_panel()
        yield False, "always_treated_survey_all", fit(always, survey_design=design())
        yield False, "always_treated_survey_psu_all", fit(always, survey_design=design(psu=True))
        arms.append(("prop5", T._twostage_prop5_panel(), {}, {}))
    for arm, data, est_kw, fit_kw in arms:
        negated = name == "TwoStageDiD" and arm == "pretrends"  # as in its contract test
        with _negated_draws() if negated else contextlib.nullcontext():
            res = fit(data, est_kw={**boot, **est_kw}, **fit_kw)
        yield True, f"{arm}_all", res
        yield True, f"{arm}_plain_overall", res


def _leaves(
    stored: Dict[str, Any], fresh: Dict[str, Any]
) -> Iterator[Tuple[str, Dict[str, Any], str, Optional[float]]]:
    """(path, stored container, key, fresh value); reference rows are left out."""
    for part, new in fresh.items():
        if part == "overall":
            old = stored.get("overall", stored)
            if "att" in old:  # event-study arms store no overall record
                yield from ((f"overall.{k}", old, k, v) for k, v in new.items())
            continue
        if part == "ref_labels":
            if sorted(stored[part]) != new:
                raise SystemExit(f"reference rows: stored {stored[part]}, fresh {new}")
            continue
        reference = set(fresh["ref_labels"]) if part == "es" else set()
        keep = set(stored[part]) - reference
        if set(new) != keep:
            raise SystemExit(f"{part}: stored labels {sorted(keep)}, fresh {sorted(new)}")
        for label in sorted(keep):
            row = stored[part][label]
            yield from ((f"{part}[{label}].{k}", row, k, v) for k, v in new[label].items())


def _tolerance(name: str, arm: str, path: str, key: str, boot: bool) -> Tuple[float, float]:
    """(rtol, atol) of the contract test that reads this leaf."""
    leads = name == "ImputationDiD" and arm == "pretrends_all" and path.startswith("es")
    tol = T._IM_LEAD_TOL if leads else T.BOOT_TOL if boot else T.ANALYTIC_TOL
    rtol, atol = tol["rtol"], tol["atol"]
    if key in ("ci_lo", "ci_hi"):
        rtol = max(rtol, T.CI_RTOL)
    elif key == "t_stat":
        rtol = T._t_rtol(rtol)
    elif key == "p_value" and boot:
        atol = T._IM_P_ATOL
    return rtol, atol


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Re-baseline imputation point estimates.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare, write nothing")
    mode.add_argument("--write", action="store_true", help="replace the point estimates")
    parser.add_argument("--reason", default="", help="recorded in provenance")
    parser.add_argument("--pre-fix-check", default="", help="result of --check before the change")
    args = parser.parse_args(argv)

    with open(FIXTURE) as fh:
        raw = fh.read()
    fixture = json.loads(raw)
    if dump_fixture(fixture) != raw:
        raise SystemExit("fixture does not round-trip through dump_fixture; refusing to continue")
    backend = effective_weight_backend()
    failures: List[str] = []
    refused: List[str] = []
    largest = 0.0
    compared = 0
    for name in ("ImputationDiD", "TwoStageDiD"):
        for boot, arm, res in _fits(name):
            section = fixture["boot"][backend] if boot else fixture["analytic"]
            if arm not in section[name]:
                continue
            stored = section[name][arm]
            if boot and name == "TwoStageDiD" and arm != "pretrends_all":
                # The tests mirror these intervals; the reflection is its own inverse.
                reference = T._mirror_intervals(stored)
            else:
                reference = stored
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fresh = _surface(res, arm)
            pairs = zip(_leaves(stored, fresh), _leaves(reference, fresh))
            for (path, row, key, new), (_, seen, _, _) in list(pairs):
                where, old = f"{backend}.{name}.{arm}.{path}", seen[key]
                compared += 1
                if old is None or new is None:
                    if old is not new:
                        refused.append(f"{where}: null pattern {old!r} -> {new!r}")
                        failures.append(refused[-1])
                    continue
                move = abs(new - old)
                rtol, atol = _tolerance(name, arm, path, key, boot)
                failed = move > atol + rtol * abs(old)
                if failed:
                    failures.append(f"{where}: stored {old!r}, fresh {new!r}")
                if key in ("effect", "att", "se"):
                    largest = max(largest, move)
                    if move > MAX_MOVE:
                        refused.append(f"{where}: moved by {move:.1e}")
                elif failed and key != "t_stat" and (boot or key != "p_value"):
                    refused.append(f"{where}: {old!r} -> {new!r}")
                if failed and args.write:
                    row[key] = new
    print(f"{backend}: {compared} leaves, largest move of an estimate or SE {largest:.2e}")
    if args.check:
        print("\n".join(failures[:40]))
        print(f"{len(failures)} mismatch(es) at the contract tolerances")
        return int(bool(failures))
    if refused:
        print("\n".join(refused[:40]))
        raise SystemExit("refusing to write")
    record = fixture["provenance"]["rebaselines"].setdefault(RECORD, {})
    record.update(
        {
            "script": "tests/_recapture_v4_imputation_oracles.py",
            "reason": args.reason or record.get("reason", ""),
            "pre_fix_check": args.pre_fix_check or record.get("pre_fix_check", ""),
            "rebaselined_at_head": _git("rev-parse", "HEAD"),
            "boot_backends_written": sorted({*record.get("boot_backends_written", []), backend}),
        }
    )
    with open(FIXTURE, "w") as fh:
        fh.write(dump_fixture(fixture))
    print(f"wrote {len(failures)} leaves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
