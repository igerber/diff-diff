"""Re-baseline four ContinuousDiD analytic arms of ``tests/fixtures/v4_aggregate_oracles.json``.

Why this exists. The analytic survey arms ``survey_tsl_eventstudy``,
``survey_zero_dose_drop_eventstudy``, ``replicate_healthy_eventstudy`` and
``replicate_dropped_eventstudy`` were captured while ContinuousDiD's analytical
survey standard errors applied the survey weights twice (the per-unit influence
functions already carry them, and the Taylor-linearization and replicate routes
weighted them again). Correcting the ESTIMATOR moves their inference leaves; the
aggregation layer the fixture exists to pin is unchanged, so the point estimates
must not move at all.

What it does. A structure-preserving splice of those four arms only, reusing the
EfficientDiD re-baseline machinery (``tests/_recapture_v4_edid_oracles.py``):

* each arm is refitted with the SAME panels, designs and fit helper the contract
  test's dispatch uses (``tests/test_aggregate_contract.py``), and its fresh surface
  is ``{"es": ..., "overall": ...}`` (ContinuousDiD has no group surface);
* ``--check`` compares every ``es`` and ``overall`` numeric leaf with the fixture at
  the contract tolerances; run on the pre-fix source it must reproduce the four
  arms, which is the proof that this routine captures what the original oracle did;
* ``--write`` refuses unless every fresh point estimate (``effect`` / ``att``)
  matches the stored one at the contract tolerance, and it then KEEPS the stored
  point estimates verbatim, so only ``se / t_stat / p_value / ci_lo / ci_hi`` change;
  it also refuses any infinite leaf, any change to the label sets, ``ref_labels``
  or ``event_study_df``, and any change outside the arms it was run on.

Flags for a later, narrower re-baseline:

* ``--arms NAME[,NAME]`` runs on a subset of the four arms (default: all four);
  the "nothing else changed" guard still covers the arms left out.
* ``--allow-df`` (``--write`` with ``--arms survey_zero_dose_drop_eventstudy``
  only) lets that arm's ``event_study_df`` change: it is set to the fresh per-row
  df, which must be finite, positive and the same on every non-reference row.
  Used when ContinuousDiD started keeping zero-dose treated units in the survey
  design (domain estimation), which changes that arm's survey df.
* ``--record-key`` (default ``ContinuousDiD``; must be ``ContinuousDiD`` or start
  with ``ContinuousDiD.``) names the ``provenance.rebaselines`` record the write
  sets; every other record must be left exactly as stored.

The analytic section is backend-independent, so one ``--write`` suffices; run
``--check`` under both backends afterwards::

    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_cdid_oracles.py --check
    DIFF_DIFF_BACKEND=python python tests/_recapture_v4_cdid_oracles.py --write \\
        --reason "..." --pre-fix-check "..." --rebased-onto <sha>
    DIFF_DIFF_BACKEND=rust   python tests/_recapture_v4_cdid_oracles.py --check
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "helpers"))

import test_aggregate_contract as T  # noqa: E402  (panels, designs, fit helper)
from _capture_v4_aggregate_oracles import dump_fixture  # noqa: E402
from _recapture_v4_edid_oracles import (  # noqa: E402
    _leaves,
    _overall,
    _rows,
    _tolerance,
    compare,
    movement,
    splice,
)
from legacy_surface import es_dict_from_container  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "v4_aggregate_oracles.json")
ARMS = (
    "survey_tsl_eventstudy",
    "survey_zero_dose_drop_eventstudy",
    "replicate_healthy_eventstudy",
    "replicate_dropped_eventstudy",
)
POINT_KEYS = ("effect", "att")


Meta = Dict[str, Dict[str, Any]]


def _surface(res: Any, arm: str, meta: Meta) -> Dict[str, Any]:
    """The numeric surface of one fit; its reference labels and per-row event-study
    df go to ``meta`` so ``--check`` / ``--write`` can test them against the stored
    fields."""
    es = res.aggregate("event_study")
    df_col = np.asarray(es.df, dtype=float)
    meta[arm] = {
        "ref_labels": sorted(
            T._oracle_key(e) for e, r in zip(es.event_time, es.is_reference) if bool(r)
        ),
        "event_study_df": {
            T._oracle_key(e): float(v)
            for e, r, v in zip(es.event_time, es.is_reference, df_col)
            if not bool(r)
        },
    }
    return {"es": _rows(es_dict_from_container(es)), "overall": _overall(res)}


def fresh_arms(arms: Tuple[str, ...] = ARMS) -> Tuple[Dict[str, Dict[str, Any]], Meta]:
    """Refit the selected arms exactly as ``test_event_study_across_designs`` does."""
    out: Dict[str, Dict[str, Any]] = {}
    meta: Meta = {}
    arm = "survey_tsl_eventstudy"
    if arm in arms:
        data, _ = T._cont_survey_panel()
        out[arm] = _surface(T._fit_cont(data, survey_design=T._cont_survey_design()), arm, meta)
    arm = "survey_zero_dose_drop_eventstudy"
    if arm in arms:
        data, _ = T._cont_survey_panel(zero_dose_treated=True)
        out[arm] = _surface(T._fit_cont(data, survey_design=T._cont_survey_design()), arm, meta)
    for tag, degenerate in (("healthy", None), ("dropped", "dropped")):
        arm = f"replicate_{tag}_eventstudy"
        if arm not in arms:
            continue
        data, rep = T._cont_survey_panel(replicate=True, degenerate=degenerate)
        out[arm] = _surface(
            T._fit_cont(data, survey_design=T._cont_survey_design(rep_cols=rep)), arm, meta
        )
    return out, meta


def _fresh_scalar_df(arm: str, m: Dict[str, Any]) -> float:
    """The single per-row df of an arm's fresh event study, or SystemExit."""
    values = set(m["event_study_df"].values())
    if len(values) != 1:
        raise SystemExit(f"{arm}: non-reference rows disagree on df {sorted(values)}; refusing")
    (value,) = values
    if not (math.isfinite(value) and value > 0):
        raise SystemExit(f"{arm}: fresh event-study df {value!r} is not finite and positive")
    return value


def _metadata_drift(
    stored: Dict[str, Any], meta: Meta, allow_df_arms: frozenset = frozenset()
) -> List[str]:
    """Fresh reference labels and event-study df against the stored fields.

    ``allow_df_arms`` skips the df comparison for those arms (``--allow-df``);
    their reference labels are still checked."""
    bad: List[str] = []
    for arm, m in meta.items():
        want_ref = sorted(stored[arm].get("ref_labels") or [])
        if m["ref_labels"] != want_ref:
            bad.append(f"{arm}.ref_labels: stored {want_ref}, fresh {m['ref_labels']}")
        if arm in allow_df_arms:
            continue
        want_df = stored[arm].get("event_study_df")
        if want_df is not None:
            for label, got in sorted(m["event_study_df"].items()):
                # Every non-reference row of these arms carries the stored scalar
                # df; a NaN (lost df) or a different value is a drift.
                if not got == float(want_df):
                    bad.append(f"{arm}.es[{label}].df: stored {want_df}, fresh {got}")
    return bad


def _infinite_leaves(stored: Dict[str, Any], fresh: Dict[str, Dict[str, Any]]) -> List[str]:
    bad: List[str] = []
    for arm, fresh_arm in fresh.items():
        for path, container, key, new in _leaves(arm, stored[arm], fresh_arm):
            for side, v in (("stored", container[key]), ("fresh", new)):
                if v is not None and not math.isfinite(v):
                    bad.append(f"{path}: {side} value {v!r} is not finite")
    return bad


def _point_moves(stored: Dict[str, Any], fresh: Dict[str, Dict[str, Any]]) -> List[str]:
    """Point-estimate leaves whose fresh value differs beyond the contract tolerance."""
    bad: List[str] = []
    for arm, fresh_arm in fresh.items():
        for path, container, key, new in _leaves(arm, stored[arm], fresh_arm):
            if key not in POINT_KEYS:
                continue
            old = container[key]
            if old is None or new is None:
                if old is not new:
                    bad.append(f"{path}: null pattern {old!r} -> {new!r}")
                continue
            rtol, atol = _tolerance(key, boot=False)
            if abs(new - old) > atol + rtol * abs(old):
                bad.append(f"{path}: point estimate moved {old!r} -> {new!r}")
    return bad


def _keep_stored_points(stored: Dict[str, Any], fresh: Dict[str, Dict[str, Any]]) -> None:
    """Overwrite the fresh point estimates with the stored ones, so the splice
    rewrites inference leaves only."""
    for arm, fresh_arm in fresh.items():
        for label, row in fresh_arm["es"].items():
            row["effect"] = stored[arm]["es"][label]["effect"]
        fresh_arm["overall"]["att"] = stored[arm]["overall"]["att"]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare, write nothing")
    mode.add_argument("--write", action="store_true", help="rewrite the four arms' inference")
    parser.add_argument(
        "--reason", default="", help="recorded in provenance (required with --write)"
    )
    parser.add_argument(
        "--pre-fix-check",
        default="",
        help="result of --check on the pre-fix source (required with --write)",
    )
    parser.add_argument(
        "--rebased-onto", default="", help="origin/main SHA the fix sits on (required with --write)"
    )
    parser.add_argument(
        "--arms", default=",".join(ARMS), help="comma-separated subset of the four arms"
    )
    parser.add_argument(
        "--allow-df",
        action="store_true",
        help="--write only: let survey_zero_dose_drop_eventstudy's event_study_df change",
    )
    parser.add_argument(
        "--record-key",
        default="ContinuousDiD",
        help="provenance.rebaselines key --write sets (ContinuousDiD or ContinuousDiD.*)",
    )
    args = parser.parse_args(argv)
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    unknown = [a for a in arms if a not in ARMS]
    if unknown or not arms or len(set(arms)) != len(arms):
        parser.error(f"--arms must name distinct arms from {list(ARMS)}; got {args.arms!r}")
    allow_df_arms: frozenset = frozenset()
    if args.allow_df:
        if not args.write or arms != ("survey_zero_dose_drop_eventstudy",):
            parser.error("--allow-df needs --write and --arms survey_zero_dose_drop_eventstudy")
        allow_df_arms = frozenset(arms)
    record_key = args.record_key
    if record_key != "ContinuousDiD" and not record_key.startswith("ContinuousDiD."):
        parser.error("--record-key must be ContinuousDiD or start with 'ContinuousDiD.'")
    if args.write:
        missing = [
            flag
            for flag, value in (
                ("--reason", args.reason),
                ("--pre-fix-check", args.pre_fix_check),
                ("--rebased-onto", args.rebased_onto),
            )
            if not value.strip()
        ]
        if missing:
            # --write replaces provenance.rebaselines[record_key] whole; refuse
            # rather than blank the recorded rationale.
            parser.error("--write needs " + ", ".join(missing) + " (recorded in provenance)")

    with open(FIXTURE) as fh:
        raw = fh.read()
    fixture = json.loads(raw)
    if dump_fixture(fixture) != raw:
        raise SystemExit("fixture does not round-trip through dump_fixture; refusing to continue")
    before = copy.deepcopy(fixture)

    stored_all = fixture["analytic"]["ContinuousDiD"]
    missing = [a for a in arms if a not in stored_all]
    if missing:
        raise SystemExit(f"fixture has no ContinuousDiD arm(s) {missing}")
    stored = {a: stored_all[a] for a in arms}
    fresh, meta = fresh_arms(arms)

    infinite = _infinite_leaves(stored, fresh)
    drift = _metadata_drift(stored, meta, allow_df_arms)
    failures, shifts = compare(stored, fresh, boot=False, label="analytic.ContinuousDiD")
    moves = movement(stored, fresh)
    print("analytic.ContinuousDiD")
    for arm in arms:
        d_att, d_se = moves[arm]
        print(
            f"  {arm:<34} max leaf shift {shifts[arm]:.3e} | point estimate moved "
            f"{d_att:.4f} SE | SE moved {100 * d_se:.2f}%"
        )

    if args.check:
        problems = infinite + drift + failures
        for line in problems[:60]:
            print("MISMATCH", line)
        if problems:
            print(f"{len(problems)} leaf mismatch(es) at the contract tolerances")
            return 1
        print(f"OK: every leaf of {list(arms)} matches the fixture at the contract tolerances")
        return 0

    # --write
    if infinite:
        raise SystemExit("non-finite leaf; refusing to write:\n" + "\n".join(infinite))
    if drift:
        raise SystemExit(
            "reference labels or event-study df changed; refusing to write:\n" + "\n".join(drift)
        )
    point_moves = _point_moves(stored, fresh)
    if point_moves:
        raise SystemExit(
            "a point estimate moved; this is not an inference-only re-baseline:\n"
            + "\n".join(point_moves)
        )
    _keep_stored_points(stored, fresh)
    splice(stored, fresh, label="analytic.ContinuousDiD")
    df_moves: Dict[str, Dict[str, Any]] = {}
    for arm in sorted(allow_df_arms):
        new_df = _fresh_scalar_df(arm, meta[arm])
        old_df = stored_all[arm].get("event_study_df")
        # Keep the stored field's numeric type (the fixture records df as a float).
        stored_all[arm]["event_study_df"] = (
            int(new_df) if isinstance(old_df, int) and float(new_df).is_integer() else float(new_df)
        )
        df_moves[arm] = {"before": old_df, "after": stored_all[arm]["event_study_df"]}

    # Only se / t_stat / p_value / ci_lo / ci_hi of the selected arms may differ
    # (and event_study_df of an --allow-df arm).
    allowed = {"se", "t_stat", "p_value", "ci_lo", "ci_hi"}
    for arm in arms:
        old_arm, new_arm = before["analytic"]["ContinuousDiD"][arm], stored_all[arm]
        if set(old_arm) != set(new_arm):
            raise SystemExit(f"{arm}: key set changed; refusing to write")
        for key in old_arm:
            if key in ("es", "overall"):
                continue
            if key == "event_study_df" and arm in allow_df_arms:
                continue
            if old_arm[key] != new_arm[key]:
                raise SystemExit(f"{arm}.{key} changed; refusing to write")
        rows = [
            (f"{arm}.es[{lab}]", old_arm["es"][lab], new_arm["es"][lab]) for lab in old_arm["es"]
        ]
        rows.append((f"{arm}.overall", old_arm["overall"], new_arm["overall"]))
        for path, old_row, new_row in rows:
            if set(old_row) != set(new_row):
                raise SystemExit(f"{path}: leaf set changed; refusing to write")
            for key in old_row:
                if key not in allowed and old_row[key] != new_row[key]:
                    raise SystemExit(f"{path}.{key} changed; refusing to write")

    def _strip(doc: Dict[str, Any]) -> Dict[str, Any]:
        d = copy.deepcopy(doc)
        for arm in arms:
            d["analytic"]["ContinuousDiD"].pop(arm)
        d.pop("provenance")
        return d

    if _strip(fixture) != _strip(before):
        raise SystemExit(f"something outside {list(arms)} changed; refusing to write")

    import pandas
    import scipy

    import diff_diff

    rebase = fixture["provenance"].setdefault("rebaselines", {})
    record: Dict[str, Any] = {
        "script": "tests/_recapture_v4_cdid_oracles.py",
        "reason": args.reason,
        "pre_fix_check": args.pre_fix_check,
        "rebased_onto": args.rebased_onto,
        "fix_commit": "the squashed commit of the PR that writes this record",
        "diff_diff_version": diff_diff.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "platform": platform.platform(),
        "analytic_arms": list(arms),
        "leaves_rewritten": sorted(allowed),
    }
    if df_moves:
        record["event_study_df"] = df_moves
    rebase[record_key] = record
    for key, value in before["provenance"].items():
        if key != "rebaselines" and fixture["provenance"].get(key) != value:
            raise SystemExit(f"provenance.{key} changed; refusing to write")
    stored_rebase = before["provenance"].get("rebaselines", {})
    others_now = {k: v for k, v in rebase.items() if k != record_key}
    others_before = {k: v for k, v in stored_rebase.items() if k != record_key}
    if others_now != others_before:
        raise SystemExit("another re-baseline record changed; refusing to write")

    with open(FIXTURE, "w") as fh:
        fh.write(dump_fixture(fixture))
    print(f"wrote {FIXTURE} ({list(arms)}, inference leaves only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
