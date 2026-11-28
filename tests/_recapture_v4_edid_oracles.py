"""Re-baseline the EfficientDiD arms of ``tests/fixtures/v4_aggregate_oracles.json``.

Why this exists. The fixture was captured by ``tests/_capture_v4_aggregate_oracles.py``
against the removed fit-time ``aggregate=`` route, so that script only runs at the
fixture's ``provenance.captured_at_head``. A deliberate change to the EfficientDiD
ESTIMATOR (not to the aggregation layer the fixture exists to pin) moves the numbers
stored for its arms, and they have to be re-baselined from the current public API:
``fit()`` plus ``results.aggregate()``.

What it does. A structure-preserving numeric splice of the EfficientDiD arms only:

* every arm is refitted with the SAME panels and fit helpers the contract tests use
  (imported from ``tests/test_aggregate_contract.py``);
* only numeric leaves are compared or written: ``effect / se / t_stat / p_value /
  ci_lo / ci_hi`` of each event-study and group row, and the six ``overall`` leaves;
* everything else is carried over verbatim and never re-derived: the row label sets
  (asserted equal to the fresh fit's), ``ref_labels``, the count and ``df_used``
  leaves, ``event_study_df`` (fresh fits no longer store it), the vcov and band
  fields, and every other estimator's subtree;
* the analytic section is stored once (it is backend-independent); the bootstrap
  section is per weight backend, so this is run ONCE PER BACKEND.

Usage::

    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_edid_oracles.py --check
    DIFF_DIFF_BACKEND=rust   python tests/_recapture_v4_edid_oracles.py --check

    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_edid_oracles.py --write \\
        --reason "..." --pre-fix-check "..."
    DIFF_DIFF_BACKEND=rust   python tests/_recapture_v4_edid_oracles.py --write \\
        --reason "..." --pre-fix-check "..."

``--check`` compares every leaf it would write with the fixture at the contract
tests' tolerances and prints the largest deviation per arm; it exits non-zero on a
mismatch. Run it on the tree BEFORE an estimator change: reproducing the fixture
there is the proof that this routine captures the same quantities the original
oracle did. ``--write`` rewrites the EfficientDiD numeric leaves in place and
records the re-baseline under ``provenance.rebaselines.EfficientDiD``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "helpers"))

import test_aggregate_contract as T  # noqa: E402  (panels, fit helpers, tolerances)
from _capture_v4_aggregate_oracles import dump_fixture  # noqa: E402
from legacy_surface import es_dict, group_dict  # noqa: E402

from diff_diff.bootstrap_chunking import effective_weight_backend  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "v4_aggregate_oracles.json")
ROW_LEAVES = ("effect", "se", "t_stat", "p_value", "ci_lo", "ci_hi")
OVERALL_LEAVES = ("att", "se", "t_stat", "p_value", "ci_lo", "ci_hi")


# --------------------------------------------------------------------------- #
# fresh surfaces, in the fixture's leaf vocabulary
# --------------------------------------------------------------------------- #
def _f(x: Any) -> Optional[float]:
    v = float(x)
    return None if math.isnan(v) else v


def _rows(surface: Dict[Any, Dict[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for label, row in surface.items():
        lo, hi = row["conf_int"]
        out[T._oracle_key(label)] = {
            "effect": _f(row["effect"]),
            "se": _f(row["se"]),
            "t_stat": _f(row["t_stat"]),
            "p_value": _f(row["p_value"]),
            "ci_lo": _f(lo),
            "ci_hi": _f(hi),
        }
    return out


def _overall(res: Any) -> Dict[str, Optional[float]]:
    lo, hi = res.conf_int
    return {
        "att": _f(res.att),
        "se": _f(res.se),
        "t_stat": _f(res.t_stat),
        "p_value": _f(res.p_value),
        "ci_lo": _f(lo),
        "ci_hi": _f(hi),
    }


def _all(res: Any) -> Dict[str, Any]:
    return {"es": _rows(es_dict(res)), "group": _rows(group_dict(res)), "overall": _overall(res)}


def _es_only(res: Any, balance_e: int) -> Dict[str, Any]:
    return {"es": _rows(es_dict(res, balance_e=balance_e))}


def fresh_analytic() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    plain = T._fit_efficient(T._efficient_panel())
    out["default_all"] = _all(plain)
    out["default_balance_e1"] = _es_only(plain, 1)
    out["fractional_balance_e1"] = _es_only(T._fit_efficient(T._efficient_fractional_panel()), 1)
    out["clustered_all"] = _all(
        T._fit_efficient(T._efficient_clustered_panel(), est_kw={"cluster": "cl"})
    )
    d_sw, _ = T._efficient_survey_panel()
    out["survey_weights_all"] = _all(
        T._fit_efficient(d_sw, survey_design=T._efficient_survey_design())
    )
    for tag, degenerate in (("healthy", None), ("dropped", "dropped"), ("undefined", "undefined")):
        d_rep, rep_cols = T._efficient_survey_panel(replicate=True, degenerate=degenerate)
        out[f"replicate_{tag}_all"] = _all(
            T._fit_efficient(d_rep, survey_design=T._efficient_survey_design(rep_cols))
        )
    return out


def fresh_boot() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    ep = T._efficient_panel()
    default = T._efficient_boot_fit(ep)
    out["default_all"] = _all(default)
    out["default_plain_overall"] = _overall(default)
    out["clustered_all"] = _all(
        T._efficient_boot_fit(T._efficient_clustered_panel(), est_kw={"cluster": "cl"})
    )
    d_sw, _ = T._efficient_survey_panel()
    out["survey_weights_all"] = _all(
        T._efficient_boot_fit(d_sw, survey_design=T._efficient_survey_design())
    )
    frames = T.TestEfficientBootstrapReplayDesigns._psu_survey_frame
    d_ps, sd_ps = frames(strata=True)
    out["stratified_psu_survey_all"] = _all(T._efficient_boot_fit(d_ps, survey_design=sd_ps))
    d_fpc, sd_fpc = frames(fpc=200.0)
    out["fpc_survey_all"] = _all(T._efficient_boot_fit(d_fpc, survey_design=sd_fpc))
    out["fractional_balance_e1_es"] = _es_only(
        T._efficient_boot_fit(T._efficient_fractional_panel()), 1
    )
    d_cov = ep.copy()
    rng_cov = np.random.default_rng(3)
    xmap = {u: rng_cov.normal() for u in d_cov["unit"].unique()}
    d_cov["x1"] = d_cov["unit"].map(xmap)
    out["covariates_all"] = _all(T._efficient_boot_fit(d_cov, covariates=["x1"]))
    out["anticipation1_all"] = _all(T._efficient_boot_fit(ep, est_kw={"anticipation": 1}))
    out["alpha10_mammen_all"] = _all(
        T._efficient_boot_fit(ep, est_kw={"alpha": 0.10, "bootstrap_weights": "mammen"})
    )
    return out


# --------------------------------------------------------------------------- #
# leaf walk: (path, stored container, key, fresh value)
# --------------------------------------------------------------------------- #
Leaf = Tuple[str, Dict[str, Any], str, Optional[float]]


def _leaves(arm: str, stored: Dict[str, Any], fresh: Dict[str, Any]) -> List[Leaf]:
    """Pair every numeric leaf this routine owns with its stored container.

    Raises if the fresh fit's row labels differ from the stored ones: the splice
    preserves structure, so a label drift is a different kind of change and must be
    looked at, not written through.
    """
    out: List[Leaf] = []
    if set(fresh) == set(OVERALL_LEAVES):  # a bare overall record
        for k in OVERALL_LEAVES:
            out.append((f"{arm}.{k}", stored, k, fresh[k]))
        return out
    for surface in ("es", "group"):
        if surface not in fresh:
            continue
        have, want = stored[surface], fresh[surface]
        if set(have) != set(want):
            raise SystemExit(
                f"{arm}.{surface}: label set changed - stored {sorted(have)} vs fresh "
                f"{sorted(want)}; this is not a numeric re-baseline"
            )
        for label in sorted(want, key=float):
            for k in ROW_LEAVES:
                out.append((f"{arm}.{surface}[{label}].{k}", have[label], k, want[label][k]))
    if "overall" in fresh:
        for k in OVERALL_LEAVES:
            out.append((f"{arm}.overall.{k}", stored["overall"], k, fresh["overall"][k]))
    return out


def _tolerance(key: str, *, boot: bool) -> Tuple[float, float]:
    """(rtol, atol) the contract tests apply to this leaf."""
    tol = T.BOOT_TOL if boot else T.ANALYTIC_TOL
    rtol, atol = tol["rtol"], tol["atol"]
    if key in ("ci_lo", "ci_hi"):
        rtol = max(rtol, T.CI_RTOL)
    elif key == "t_stat":
        rtol = T._t_rtol(rtol)
    elif key == "p_value" and boot:
        atol = 2.0 / T._EDID_NBOOT
    return rtol, atol


def compare(
    stored: Dict[str, Any], fresh: Dict[str, Dict[str, Any]], *, boot: bool, label: str
) -> Tuple[List[str], Dict[str, float]]:
    """Mismatches at the test tolerances, and the largest relative shift per arm."""
    failures: List[str] = []
    shifts: Dict[str, float] = {}
    for arm, fresh_arm in fresh.items():
        worst = 0.0
        for path, container, key, new in _leaves(arm, stored[arm], fresh_arm):
            old = container[key]
            if old is None or new is None:
                if old is not new:
                    failures.append(f"{label}.{path}: null pattern {old!r} -> {new!r}")
                    worst = math.inf
                continue
            diff = abs(new - old)
            rtol, atol = _tolerance(key, boot=boot)
            if diff > atol + rtol * abs(old):
                failures.append(f"{label}.{path}: stored {old!r}, fresh {new!r}")
            worst = max(worst, diff / max(abs(old), 1e-300))
        shifts[arm] = worst
    return failures, shifts


def splice(stored: Dict[str, Any], fresh: Dict[str, Dict[str, Any]], *, label: str) -> None:
    for arm, fresh_arm in fresh.items():
        for path, container, key, new in _leaves(arm, stored[arm], fresh_arm):
            if (container[key] is None) != (new is None):
                raise SystemExit(
                    f"{label}.{path}: null pattern would change "
                    f"({container[key]!r} -> {new!r}); not a numeric re-baseline"
                )
            container[key] = new


# --------------------------------------------------------------------------- #
# cross-backend invariants of the stored bootstrap section
# --------------------------------------------------------------------------- #
def check_cross_backend(boot: Dict[str, Any]) -> List[str]:
    """What holds between ``boot.numpy`` and ``boot.rust`` for EfficientDiD.

    The two backends draw different seeded weight streams, so bootstrap
    ``se / t / p / CI`` leaves differ by design; point estimates do not, except
    on the covariate arm (Cholesky vs LU ridge solve). The stratified PSU arm
    routes both backends through the portable generator and is identical.
    """
    problems: List[str] = []
    if not {"numpy", "rust"} <= set(boot):
        return problems
    a, b = boot["numpy"]["EfficientDiD"], boot["rust"]["EfficientDiD"]
    if a["stratified_psu_survey_all"] != b["stratified_psu_survey_all"]:
        problems.append("stratified_psu_survey_all differs between backends")
    for arm in a:
        if arm == "covariates_all":
            continue
        pairs: List[Tuple[str, Any, Any]] = []
        if "att" in a[arm]:
            pairs.append((f"{arm}.att", a[arm]["att"], b[arm]["att"]))
        for surface in ("es", "group"):
            for lab, row in (a[arm].get(surface) or {}).items():
                pairs.append(
                    (f"{arm}.{surface}[{lab}]", row["effect"], b[arm][surface][lab]["effect"])
                )
        if "overall" in a[arm]:
            pairs.append((f"{arm}.overall", a[arm]["overall"]["att"], b[arm]["overall"]["att"]))
        for path, x, y in pairs:
            if x != y:
                problems.append(f"point estimate differs between backends: {path}: {x!r} vs {y!r}")
    return problems


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=HERE, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _rows_of(arm: Dict[str, Any]) -> Dict[str, Tuple[Dict[str, Any], str]]:
    """Every row of an arm, keyed by a stable path, with its point-estimate key."""
    if "att" in arm:
        return {"overall": (arm, "att")}
    rows: Dict[str, Tuple[Dict[str, Any], str]] = {}
    for surface in ("es", "group"):
        for label, row in (arm.get(surface) or {}).items():
            rows[f"{surface}[{label}]"] = (row, "effect")
    if "overall" in arm:
        rows["overall"] = (arm["overall"], "att")
    return rows


def movement(stored: Dict[str, Any], fresh: Dict[str, Dict[str, Any]]) -> Dict[str, Tuple]:
    """Per arm: the largest point-estimate move in units of the stored SE, and
    the largest relative SE move. Relative moves of the leaves themselves are
    not informative (pre-period effects and p-values sit near zero)."""
    out: Dict[str, Tuple[float, float]] = {}
    for arm, fresh_arm in fresh.items():
        d_att, d_se = 0.0, 0.0
        old_rows, new_rows = _rows_of(stored[arm]), _rows_of(fresh_arm)
        for path, (new_row, key) in new_rows.items():
            old_row = old_rows[path][0]
            se = old_row.get("se")
            if se and new_row.get("se") is not None:
                d_se = max(d_se, abs(new_row["se"] - se) / se)
                if old_row[key] is not None and new_row[key] is not None:
                    d_att = max(d_att, abs(new_row[key] - old_row[key]) / se)
        out[arm] = (d_att, d_se)
    return out


def _report(shifts: Dict[str, float], moves: Dict[str, Tuple], title: str) -> None:
    print(title)
    for arm in sorted(shifts):
        d_att, d_se = moves[arm]
        print(
            f"  {arm:<28} max leaf shift {shifts[arm]:.3e} | point estimate moved "
            f"{d_att:.4f} SE | SE moved {100 * d_se:.2f}%"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare, write nothing")
    mode.add_argument("--write", action="store_true", help="rewrite the EfficientDiD leaves")
    parser.add_argument("--reason", default="", help="recorded in provenance (with --write)")
    parser.add_argument(
        "--new-round",
        action="store_true",
        help="start a new re-baseline round: pass it on the FIRST backend's --write "
        "(the second backend's --write then joins that round). Implied when the "
        "fixture on disk was written at another commit.",
    )
    parser.add_argument(
        "--pre-fix-check", default="", help="result of --check on the parent tree (--write)"
    )
    args = parser.parse_args(argv)

    with open(FIXTURE) as fh:
        raw = fh.read()
    fixture = json.loads(raw)
    if dump_fixture(fixture) != raw:
        raise SystemExit("fixture does not round-trip through dump_fixture; refusing to continue")
    before = copy.deepcopy(fixture)

    backend = effective_weight_backend()
    if backend not in fixture["boot"]:
        raise SystemExit(f"fixture has no bootstrap section for weight backend {backend!r}")
    stored_analytic = fixture["analytic"]["EfficientDiD"]
    stored_boot = fixture["boot"][backend]["EfficientDiD"]

    fresh_a, fresh_b = fresh_analytic(), fresh_boot()
    for stored, fresh, name in (
        (stored_analytic, fresh_a, "analytic"),
        (stored_boot, fresh_b, f"boot.{backend}"),
    ):
        missing = set(stored) ^ set(fresh)
        if missing:
            raise SystemExit(f"{name}.EfficientDiD arm set mismatch: {sorted(missing)}")

    fail_a, shift_a = compare(stored_analytic, fresh_a, boot=False, label="analytic")
    fail_b, shift_b = compare(stored_boot, fresh_b, boot=True, label=f"boot.{backend}")
    _report(
        shift_a,
        movement(stored_analytic, fresh_a),
        f"analytic.EfficientDiD (weight backend {backend})",
    )
    _report(shift_b, movement(stored_boot, fresh_b), f"boot.{backend}.EfficientDiD")
    worst = max([*shift_a.values(), *shift_b.values()])
    print(f"largest relative shift over all EfficientDiD leaves: {worst:.3e}")

    if args.check:
        problems = fail_a + fail_b + check_cross_backend(fixture["boot"])
        for line in problems[:40]:
            print("MISMATCH", line)
        if problems:
            print(f"{len(problems)} leaf mismatch(es) at the contract tolerances")
            return 1
        print("OK: every EfficientDiD leaf matches the fixture at the contract tolerances")
        return 0

    # --write. The analytic section is stored once: the first backend writes it,
    # the second must agree with what the first wrote.
    rebase = fixture["provenance"].setdefault("rebaselines", {}).setdefault("EfficientDiD", {})
    head = _git("rev-parse", "HEAD")
    if args.new_round or rebase.get("rebaselined_at_head") != head:
        # A new re-baseline round (asked for, or the fixture on disk was written
        # at another commit): neither backend has written yet, so the first one
        # writes the analytic section and the cross-backend check waits for the
        # second. The round number stays until both backends have written.
        rebase["round"] = int(rebase.get("round", 1)) + 1
        rebase.pop("analytic_written_by", None)
        rebase["boot_backends_written"] = []
        # a new round does not inherit the last one's record; the second
        # backend's write keeps what the first one stored (the fallbacks below)
        rebase["reason"] = ""
        rebase["pre_fix_check"] = ""
    rebase.setdefault("round", 1)
    if rebase.get("analytic_written_by") in (None, backend):
        splice(stored_analytic, fresh_a, label="analytic")
        rebase["analytic_written_by"] = backend
    elif fail_a:
        for line in fail_a[:40]:
            print("MISMATCH", line)
        raise SystemExit("analytic leaves disagree with the copy the other backend wrote")
    splice(stored_boot, fresh_b, label=f"boot.{backend}")

    import pandas
    import scipy

    import diff_diff

    rebase.update(
        {
            "script": "tests/_recapture_v4_edid_oracles.py",
            "reason": args.reason or rebase.get("reason", ""),
            "pre_fix_check": args.pre_fix_check or rebase.get("pre_fix_check", ""),
            "rebaselined_at_head": head,
            "diff_diff_version": diff_diff.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "platform": platform.platform(),
            "analytic_arms": sorted(stored_analytic),
            "boot_arms": sorted(stored_boot),
        }
    )
    backends = set(rebase.get("boot_backends_written", [])) | {backend}
    rebase["boot_backends_written"] = sorted(backends)

    # Nothing outside the EfficientDiD arms and the provenance block may move.
    def _strip(doc: Dict[str, Any]) -> Dict[str, Any]:
        d = copy.deepcopy(doc)
        d["analytic"].pop("EfficientDiD")
        for bk in d["boot"].values():
            bk.pop("EfficientDiD")
        d.pop("provenance")
        return d

    if _strip(fixture) != _strip(before):
        raise SystemExit("a non-EfficientDiD subtree changed; refusing to write")
    for key, value in before["provenance"].items():
        # ``rebaselines`` is this routine's own record (the second backend's run
        # extends what the first one wrote); the original capture's is read-only.
        if key != "rebaselines" and fixture["provenance"].get(key) != value:
            raise SystemExit(f"provenance.{key} changed; refusing to write")

    problems = check_cross_backend(fixture["boot"]) if backends == {"numpy", "rust"} else []
    if problems:
        for line in problems[:40]:
            print("MISMATCH", line)
        raise SystemExit("cross-backend invariants of the bootstrap section do not hold")

    with open(FIXTURE, "w") as fh:
        fh.write(dump_fixture(fixture))
    print(f"wrote {FIXTURE} (analytic + boot.{backend}); backends written: {sorted(backends)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
