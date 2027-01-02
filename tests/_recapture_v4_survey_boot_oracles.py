"""Re-baseline multiplier-bootstrap arms of ``tests/fixtures/v4_aggregate_oracles.json``.

Why this exists. The survey multiplier bootstrap now centers (and Bessel-rescales)
its PSU multipliers within strata, so its bootstrap variance equals the Taylor
design variance. That deliberately moves the stored bootstrap inference of every
fixture arm whose fit takes the PSU multiplier path (strata, PSUs or an FPC in the
resolved design, injected PSUs included). The fixture's original capture script,
``tests/_capture_v4_aggregate_oracles.py``, only runs at the fixture's
``provenance.captured_at_head``, so the moved leaves are re-baselined here from
the current public API: ``fit()`` plus ``results.aggregate()``.

What it does. A structure-preserving numeric splice of the arms in ``ARMS``:

* every arm is refitted with the SAME panels and fit helpers the contract tests
  use (imported from ``tests/test_aggregate_contract.py``; the CallawaySantAnna
  design frames repeat the test bodies, which build them inline);
* the leaf walker is the inverse of the contract test's assertions
  (``_assert_es_matches_oracle``, ``_assert_group_matches_oracle``,
  ``_assert_overall_matches_oracle``): it pairs every stored leaf those
  assertions read with the fresh container value, and skips the arm's
  ``ref_labels`` rows exactly as the assertion does;
* only inference leaves are written: ``se / t_stat / p_value / ci_lo / ci_hi``
  of each event-study, group and overall record, ``cband_lo / cband_hi``,
  ``cband_crit_value`` and every ``event_study_vcov`` entry. Point estimates,
  counts, labels, the vcov index and every other leaf are read-only: a drift
  there refuses the write, because the centering cannot move them;
* the bootstrap section is per weight backend, so this is run ONCE PER BACKEND.

The two ContinuousDiD arms (no survey design, no group surface, plus the overall
ACRT the contract test also pins) were registered later, for the re-baseline that
put the cohort-share and dose-mix terms into that estimator's bootstrap.

``EfficientDiD.clustered_all`` and ``EfficientDiD.survey_weights_all`` were
controls for the centering (neither fit took the PSU multiplier path then); they
moved when issue #1445 put both on that path. The other
EfficientDiD arms without a survey design were registered for the re-baseline that
put the cohort-share term into that estimator's overall and event-study bootstrap.

Usage::

    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_survey_boot_oracles.py --check
    DIFF_DIFF_BACKEND=rust   python tests/_recapture_v4_survey_boot_oracles.py --check

    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_survey_boot_oracles.py --write \\
        --arms <estimator.arm,...> --record-key bootstrap.<name> \\
        --reason "..." --pre-fix-check "..."

``--check`` compares every leaf of every registered arm with the fixture at the
contract tests' tolerances, prints the largest movement per arm, and exits
non-zero on a mismatch. Run it on the tree BEFORE the change: reproducing the
fixture there proves this routine captures the same quantities the contract
tests assert. ``--write`` splices only the arms named in ``--arms`` and refuses
if any other registered arm moved; it records the re-baseline under
``provenance.rebaselines[<--record-key>]`` (``bootstrap.survey_centering`` and
``bootstrap.continuous_share_variance``, ``bootstrap.efficient_share_variance``,
``bootstrap.continuous_leverage``, ``bootstrap.efficient_cluster_centering``), once
per backend.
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
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "helpers"))

import test_aggregate_contract as T  # noqa: E402  (panels, fit helpers, tolerances)
from _capture_v4_aggregate_oracles import dump_fixture  # noqa: E402

from diff_diff.bootstrap_chunking import effective_weight_backend  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "v4_aggregate_oracles.json")
INFERENCE_KEYS = ("se", "t_stat", "p_value", "ci_lo", "ci_hi", "cband_lo", "cband_hi")
SE_KEYS = ("se", "overall_acrt_se")
COUNT_KEYS = ("n_obs", "n_groups", "n_units")


# --------------------------------------------------------------------------- #
# fresh fits: (es container | None, group container | None, results | None)
# --------------------------------------------------------------------------- #
Fresh = Tuple[Any, Any, Any]


def _quiet(fn: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _surfaces(res: Any) -> Fresh:
    return (
        _quiet(lambda: res.aggregate("event_study")),
        _quiet(lambda: res.aggregate("group")),
        res,
    )


def _cont_boot() -> Fresh:
    """ContinuousDiD bootstrap fit: an event study, no group surface."""
    res = _quiet(lambda: T._fit_cont(T._cont_panel(), est_kw=dict(T._CO_BOOT_KW)))
    return _quiet(lambda: res.aggregate("event_study")), None, res


def _cs_weighted(seed: int):
    d = T._panel().copy()
    rng = np.random.default_rng(seed)
    wmap = {u: rng.uniform(0.5, 2.0) for u in d["unit"].unique()}
    d["w"] = d["unit"].map(wmap)
    d["psu"] = d["unit"] % 7
    return d


def _cs_psu_cluster() -> Fresh:
    d = T._panel().copy()
    d["psu"] = d["unit"] % 7
    return _surfaces(T._boot_fit(d, cluster="psu"))


def _cs_stratified() -> Fresh:
    from diff_diff import SurveyDesign

    d = _cs_weighted(5)
    d["stratum"] = d["unit"] % 2
    sd = SurveyDesign(weights="w", strata="stratum", psu="psu", nest=True)
    return _surfaces(T._boot_fit(d, fit_kwargs={"survey_design": sd}))


def _cs_fpc() -> Fresh:
    from diff_diff import SurveyDesign

    d = _cs_weighted(6)
    d["fpc"] = 100
    sd = SurveyDesign(weights="w", psu="psu", fpc="fpc")
    return _surfaces(T._boot_fit(d, fit_kwargs={"survey_design": sd}))


def _cs_unbalanced() -> Fresh:
    panel = T._panel()
    thinned = panel.drop(panel.index[::13]).reset_index(drop=True)
    return _surfaces(T._boot_fit(thinned, allow_unbalanced_panel=True))


def _ed_psu(**frame_kw: Any) -> Fresh:
    d, sd = T.TestEfficientBootstrapReplayDesigns._psu_survey_frame(**frame_kw)
    return _surfaces(T._efficient_boot_fit(d, survey_design=sd))


def _ed_clustered() -> Fresh:
    return _surfaces(
        T._efficient_boot_fit(T._efficient_clustered_panel(), est_kw={"cluster": "cl"})
    )


def _ed_weights_only() -> Fresh:
    d, _ = T._efficient_survey_panel()
    return _surfaces(T._efficient_boot_fit(d, survey_design=T._efficient_survey_design()))


def _ed_default(**est_kw: Any) -> Fresh:
    return _surfaces(T._efficient_boot_fit(T._efficient_panel(), est_kw=est_kw))


def _ed_covariates() -> Fresh:
    d = T._efficient_panel().copy()
    rng = np.random.default_rng(3)
    d["x1"] = d["unit"].map({u: rng.normal() for u in d["unit"].unique()})
    return _surfaces(T._efficient_boot_fit(d, covariates=["x1"]))


def _ed_fractional() -> Fresh:
    """Event study only, balanced at horizon 1."""
    with T._fit_as_before_the_label_checks():
        res = T._efficient_boot_fit(T._efficient_fractional_panel())
        return _quiet(lambda: res.aggregate("event_study", balance_e=1)), None, res


def _im_survey_tsl() -> Fresh:
    d, _ = T._imputation_survey_panel()
    res = T._fit_imputation(d, est_kw=T._IM_BOOT_KW, survey_design=T._imputation_survey_design())
    return _surfaces(res)


def _overall_only(build: Callable[[], Fresh]) -> Callable[[], Fresh]:
    def run() -> Fresh:
        return (None, None, build()[2])

    return run


#: (estimator, arm) -> (fresh-fit builder, n_bootstrap of that fit)
ARMS: Dict[Tuple[str, str], Tuple[Callable[[], Fresh], int]] = {
    ("CallawaySantAnna", "psu_cluster_all"): (_cs_psu_cluster, T._CS_NBOOT),
    ("CallawaySantAnna", "stratified_survey_all"): (_cs_stratified, T._CS_NBOOT),
    ("CallawaySantAnna", "fpc_survey_all"): (_cs_fpc, T._CS_NBOOT),
    ("CallawaySantAnna", "unbalanced_all"): (_cs_unbalanced, T._CS_NBOOT),
    ("EfficientDiD", "stratified_psu_survey_all"): (
        lambda: _ed_psu(strata=True),
        T._EDID_NBOOT,
    ),
    ("EfficientDiD", "fpc_survey_all"): (lambda: _ed_psu(fpc=200.0), T._EDID_NBOOT),
    ("EfficientDiD", "clustered_all"): (_ed_clustered, T._EDID_NBOOT),
    ("EfficientDiD", "survey_weights_all"): (_ed_weights_only, T._EDID_NBOOT),
    ("EfficientDiD", "default_all"): (_ed_default, T._EDID_NBOOT),
    ("EfficientDiD", "default_plain_overall"): (_overall_only(_ed_default), T._EDID_NBOOT),
    ("EfficientDiD", "covariates_all"): (_ed_covariates, T._EDID_NBOOT),
    ("EfficientDiD", "anticipation1_all"): (lambda: _ed_default(anticipation=1), T._EDID_NBOOT),
    ("EfficientDiD", "alpha10_mammen_all"): (
        lambda: _ed_default(alpha=0.10, bootstrap_weights="mammen"),
        T._EDID_NBOOT,
    ),
    ("EfficientDiD", "fractional_balance_e1_es"): (_ed_fractional, T._EDID_NBOOT),
    ("ImputationDiD", "survey_tsl_all"): (_im_survey_tsl, T._IM_BOOT_KW["n_bootstrap"]),
    ("ImputationDiD", "survey_tsl_plain_overall"): (
        _overall_only(_im_survey_tsl),
        T._IM_BOOT_KW["n_bootstrap"],
    ),
    ("ContinuousDiD", "default_eventstudy"): (_cont_boot, T._CO_BOOT_KW["n_bootstrap"]),
    ("ContinuousDiD", "default_plain"): (
        _overall_only(_cont_boot),
        T._CO_BOOT_KW["n_bootstrap"],
    ),
}


# --------------------------------------------------------------------------- #
# leaf walk: the inverse of the contract test's oracle assertions
# --------------------------------------------------------------------------- #
#: (path, stored container, key, fresh value, writable, tolerance kind)
Leaf = Tuple[str, Any, Any, Optional[float], bool, str]


def _num(x: Any) -> Optional[float]:
    v = float(x)
    if math.isinf(v):
        raise SystemExit(f"fresh leaf is infinite ({v!r}); the fixture cannot hold it")
    return None if math.isnan(v) else v


def _es_leaves(arm: str, stored: Dict[str, Any], es: Any) -> List[Leaf]:
    rows = stored["es"]
    ref = np.asarray(es.is_reference, dtype=bool)
    labels = list(es.event_time)
    ref_keys = {T._oracle_key(e) for e, r in zip(labels, ref) if r}
    non_ref = {T._oracle_key(e) for e, r in zip(labels, ref) if not r}
    expected_ref = stored.get("ref_labels")
    if expected_ref is not None and ref_keys != set(expected_ref):
        raise SystemExit(f"{arm}.es: reference set changed {sorted(ref_keys)} vs {expected_ref}")
    if set(rows) - ref_keys != non_ref:
        raise SystemExit(f"{arm}.es: label set changed {sorted(non_ref)} vs {sorted(rows)}")
    # Read-only contract invariants (test_aggregate_contract asserts them; the
    # rebaseline never writes them): reference rows are normalized, and a stored
    # event-study df is the df of every finite fresh row.
    for i, is_ref in enumerate(ref):
        if is_ref and not (float(es.att[i]) == 0.0 and math.isnan(float(es.se[i]))):
            raise SystemExit(f"{arm}.es[{labels[i]}]: reference row is not att 0 / se NaN")
    if stored.get("event_study_df") is not None:
        df_col = np.asarray(es.df, dtype=float)
        finite = df_col[np.isfinite(df_col)]
        if finite.size == 0 or not np.all(finite == float(stored["event_study_df"])):
            raise SystemExit(f"{arm}.es: df {finite.tolist()} vs stored {stored['event_study_df']}")
    out: List[Leaf] = []
    for i, e in enumerate(labels):
        try:
            # Looked up before the reference skip, as the contract test does: a
            # stored surface must carry a row for every label, reference included.
            r = T._oracle_row(rows, e)
        except AssertionError as exc:
            raise SystemExit(f"{arm}.es: {exc}") from None
        if ref[i]:
            continue
        tag = f"{arm}.es[{T._oracle_key(e)}]"
        fresh = {
            "effect": es.att[i],
            "se": es.se[i],
            "t_stat": es.t_stat[i],
            "p_value": es.p_value[i],
            "ci_lo": es.conf_int_lower[i],
            "ci_hi": es.conf_int_upper[i],
        }
        if "cband_lo" in r:
            if es.cband_lower is None or es.cband_upper is None:
                raise SystemExit(f"{tag}: stored a band, the fresh surface has none")
            fresh["cband_lo"] = es.cband_lower[i]
            fresh["cband_hi"] = es.cband_upper[i]
        for k, v in fresh.items():
            out.append((f"{tag}.{k}", r, k, _num(v), k in INFERENCE_KEYS, k))
        for k in COUNT_KEYS:
            if k in r:
                out.append((f"{tag}.{k}", r, k, _num(es.n[i]), False, "exact"))
    if stored.get("event_study_vcov") is not None:
        if es.vcov is None:
            raise SystemExit(f"{arm}: stored a joint vcov, the fresh surface has none")
        if [float(x) for x in es.vcov_index] != [
            float(x) for x in stored["event_study_vcov_index"]
        ]:
            raise SystemExit(f"{arm}: vcov index changed")
        V = np.asarray(es.vcov, dtype=float)
        for a, row in enumerate(stored["event_study_vcov"]):
            for b in range(len(row)):
                out.append((f"{arm}.vcov[{a},{b}]", row, b, _num(V[a, b]), True, "vcov"))
    if stored.get("cband_crit_value") is not None:
        if es.cband_crit_value is None:
            raise SystemExit(f"{arm}: stored a band critical value, the fresh surface has none")
        out.append(
            (
                f"{arm}.cband_crit_value",
                stored,
                "cband_crit_value",
                _num(es.cband_crit_value),
                True,
                "crit",
            )
        )
    return out


def _group_leaves(arm: str, stored: Dict[str, Any], agg: Any) -> List[Leaf]:
    rows = stored["group"]
    labels = list(agg.label)
    if {T._oracle_key(g) for g in labels} != set(rows):
        raise SystemExit(f"{arm}.group: label set changed {labels} vs {sorted(rows)}")
    out: List[Leaf] = []
    for i, g in enumerate(labels):
        r = T._oracle_row(rows, g)
        tag = f"{arm}.group[{T._oracle_key(g)}]"
        fresh = {
            "effect": agg.att[i],
            "se": agg.se[i],
            "t_stat": agg.t_stat[i],
            "p_value": agg.p_value[i],
            "ci_lo": agg.conf_int_lower[i],
            "ci_hi": agg.conf_int_upper[i],
        }
        for k, v in fresh.items():
            out.append((f"{tag}.{k}", r, k, _num(v), k in INFERENCE_KEYS, k))
        for k in COUNT_KEYS:
            if k in r:
                out.append((f"{tag}.{k}", r, k, _num(agg.n[i]), False, "exact"))
        if "df_used" in r:
            # Read-only, as in test_aggregate_contract: df is the stored df_used
            # (None -> NaN) beside a finite p, and NaN beside a non-finite p.
            got = float(agg.df[i])
            if np.isfinite(agg.p_value[i]):
                want = float("nan") if r["df_used"] is None else float(r["df_used"])
                same = (got == want) or (math.isnan(got) and math.isnan(want))
            else:
                same = math.isnan(got)
            if not same:
                raise SystemExit(f"{tag}.df: {got} vs stored df_used {r['df_used']}")
    return out


def _overall_leaves(path: str, stored: Dict[str, Any], res: Any) -> List[Leaf]:
    lo, hi = res.conf_int
    fresh = {
        "att": res.att,
        "se": res.se,
        "t_stat": res.t_stat,
        "p_value": res.p_value,
        "ci_lo": lo,
        "ci_hi": hi,
    }
    return [
        (f"{path}.{k}", stored, k, _num(v), k in INFERENCE_KEYS, "effect" if k == "att" else k)
        for k, v in fresh.items()
    ]


def leaves(arm: str, stored: Dict[str, Any], fresh: Fresh) -> List[Leaf]:
    es, grp, res = fresh
    if es is None and grp is None and "overall" not in stored:  # a bare overall record
        return _overall_leaves(arm, stored, res)
    for name, surface in (("es", es), ("group", grp)):
        if (stored.get(name) is None) != (surface is None):
            raise SystemExit(f"{arm}: stored and fresh disagree on having a {name} surface")
    out: List[Leaf] = []
    if es is not None:
        out += _es_leaves(arm, stored, es)
    if grp is not None:
        out += _group_leaves(arm, stored, grp)
    if isinstance(stored.get("overall"), dict):
        out += _overall_leaves(f"{arm}.overall", stored["overall"], res)
    if "overall_acrt" in stored:  # ContinuousDiD's second headline estimand
        for key, kind in (("overall_acrt", "effect"), ("overall_acrt_se", "se")):
            value = _num(getattr(res, key))
            out.append((f"{arm}.{key}", stored, key, value, kind == "se", kind))
    return out


def _tolerance(kind: str, n_boot: int) -> Tuple[float, float]:
    """(rtol, atol) the contract tests apply to a leaf of this kind."""
    rtol, atol = T.BOOT_TOL["rtol"], T.BOOT_TOL["atol"]
    if kind in ("ci_lo", "ci_hi", "cband_lo", "cband_hi"):
        return max(rtol, T.CI_RTOL), atol
    if kind == "t_stat":
        return T._t_rtol(rtol), atol
    if kind == "p_value":
        return rtol, 2.0 / n_boot
    if kind == "exact":
        return 0.0, 0.0
    return rtol, atol


# --------------------------------------------------------------------------- #
# compare / splice
# --------------------------------------------------------------------------- #
def compare(name: str, lv: List[Leaf], n_boot: int) -> Tuple[List[str], List[str], float]:
    """(inference mismatches, read-only mismatches, largest SE move in %)."""
    moved: List[str] = []
    frozen: List[str] = []
    se_move = 0.0
    for path, container, key, new, writable, kind in lv:
        old = container[key]
        bucket = moved if writable else frozen
        if old is None or new is None:
            if old is not new:
                bucket.append(f"{path}: null pattern {old!r} -> {new!r}")
            continue
        rtol, atol = _tolerance(kind, n_boot)
        if abs(new - old) > atol + rtol * abs(old):
            bucket.append(f"{path}: stored {old!r}, fresh {new!r}")
        if key in SE_KEYS and old:
            se_move = max(se_move, abs(new - old) / abs(old))
    return moved, frozen, 100.0 * se_move


def splice(lv: List[Leaf]) -> None:
    for path, container, key, new, writable, _ in lv:
        if not writable:
            continue
        if (container[key] is None) != (new is None):
            raise SystemExit(f"{path}: null pattern would change ({container[key]!r} -> {new!r})")
        container[key] = new


#: Arms that draw through the portable (backend-independent) stratified generator.
PORTABLE_ARMS = (
    ("CallawaySantAnna", "stratified_survey_all"),
    ("EfficientDiD", "stratified_psu_survey_all"),
)


def check_cross_backend(boot: Dict[str, Any]) -> List[str]:
    """The stratified arms draw through the portable generator: identical across backends."""
    if not {"numpy", "rust"} <= set(boot):
        return []
    problems = []
    for est, arm in PORTABLE_ARMS:
        if boot["numpy"][est][arm] != boot["rust"][est][arm]:
            problems.append(f"{est}.{arm} differs between backends")
    return problems


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=HERE, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare, write nothing")
    mode.add_argument("--write", action="store_true", help="splice the --arms leaves")
    parser.add_argument("--arms", default="", help="comma-separated estimator.arm to write")
    parser.add_argument("--reason", default="", help="recorded in provenance (with --write)")
    parser.add_argument(
        "--pre-fix-check", default="", help="result of --check on the parent tree (--write)"
    )
    parser.add_argument(
        "--record-key",
        default="",
        help="provenance.rebaselines key --write sets (bootstrap.*; required with --write)",
    )
    args = parser.parse_args(argv)
    if args.write and not args.record_key.startswith("bootstrap."):
        parser.error("--write needs --record-key bootstrap.<name>")

    with open(FIXTURE) as fh:
        raw = fh.read()
    fixture = json.loads(raw)
    if dump_fixture(fixture) != raw:
        raise SystemExit("fixture does not round-trip through dump_fixture; refusing to continue")
    before = copy.deepcopy(fixture)

    backend = effective_weight_backend()
    if backend not in fixture["boot"]:
        raise SystemExit(f"fixture has no bootstrap section for weight backend {backend!r}")
    boot = fixture["boot"][backend]

    requested = {tuple(a.split(".", 1)) for a in args.arms.split(",") if a.strip()}
    unknown = requested - set(ARMS)
    if unknown:
        raise SystemExit(f"--arms names unregistered arms: {sorted(unknown)}")
    if args.write and not requested:
        raise SystemExit("--write needs --arms")

    walked: Dict[Tuple[str, str], List[Leaf]] = {}
    moved_any: List[str] = []
    problems: List[str] = []
    print(f"boot.{backend}")
    for key, (build, n_boot) in ARMS.items():
        est, arm = key
        lv = leaves(f"{est}.{arm}", boot[est][arm], build())
        walked[key] = lv
        moved, frozen, se_move = compare(f"{est}.{arm}", lv, n_boot)
        status = "MOVED" if moved else "matches"
        print(f"  {est + '.' + arm:<44} {status:<8} largest SE move {se_move:.3f}%")
        problems += [f"READ-ONLY {line}" for line in frozen]
        if moved:
            moved_any.append(f"{est}.{arm}")
            if args.check or key not in requested:
                problems += moved[:10]

    if args.check:
        # The stored portable arms must agree across the two backend sections.
        problems += check_cross_backend(fixture["boot"])
        for line in problems[:60]:
            print("MISMATCH", line)
        if problems:
            print(f"{len(problems)} mismatch(es) at the contract tolerances")
            return 1
        print("OK: every registered arm matches the fixture at the contract tolerances")
        return 0

    if problems:
        for line in problems[:60]:
            print("REFUSED", line)
        raise SystemExit("read-only leaves drifted, or an arm outside --arms moved")
    for key in sorted(requested):
        splice(walked[key])

    import pandas
    import scipy

    import diff_diff

    rebase = fixture["provenance"].setdefault("rebaselines", {}).setdefault(args.record_key, {})
    rebase.update(
        {
            "script": "tests/_recapture_v4_survey_boot_oracles.py",
            "reason": args.reason or rebase.get("reason", ""),
            "pre_fix_check": args.pre_fix_check or rebase.get("pre_fix_check", ""),
            "rebaselined_at_head": _git("rev-parse", "HEAD"),
            "diff_diff_version": diff_diff.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "platform": platform.platform(),
            "boot_arms": sorted(f"{e}.{a}" for e, a in requested),
        }
    )
    # A backend counts as written only while its portable arms agree with the
    # ones just written: if this write moved them, the other backend's section is
    # stale until it is re-written there (then --check enforces parity).
    other = ({"numpy", "rust"} - {backend}).pop()
    backends = set(rebase.get("boot_backends_written", [])) | {backend}
    if other in fixture["boot"] and check_cross_backend(fixture["boot"]):
        backends.discard(other)
        print(
            f"note: the portable arms now differ from boot.{other}; re-run --write "
            f"under the {other} weight backend, then --check under both"
        )
    rebase["boot_backends_written"] = sorted(backends)

    # Nothing outside the requested arms of this backend, and this routine's own
    # provenance record, may change.
    def _strip(doc: Dict[str, Any]) -> Dict[str, Any]:
        d = copy.deepcopy(doc)
        for est, arm in requested:
            d["boot"][backend][est].pop(arm)
        d["provenance"].get("rebaselines", {}).pop(args.record_key, None)
        return d

    if _strip(fixture) != _strip(before):
        raise SystemExit("a leaf outside the requested arms changed; refusing to write")

    with open(FIXTURE, "w") as fh:
        fh.write(dump_fixture(fixture))
    print(f"wrote {FIXTURE} (boot.{backend}); backends written: {sorted(backends)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
