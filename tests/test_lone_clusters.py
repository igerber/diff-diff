"""Inference is withheld when one side of a comparison is a single cluster or unit.

The rule is REGISTRY.md, "Numerical conventions (all estimators)", Note "one cluster or
unit on a side" (``diff_diff/_lone_clusters.py``).
"""

import pickle
import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    BusinessReport,
    DiagnosticReport,
    DifferenceInDifferences,
    EfficientDiD,
    ImputationDiD,
    LPDiD,
    LWDiD,
    StackedDiD,
    SunAbraham,
    SurveyDesign,
    TwoStageDiD,
    TwoWayFixedEffects,
    WooldridgeDiD,
    compute_honest_did,
    compute_pretrends_power,
    simulate_power,
    simulate_sample_size,
)
from diff_diff._lone_clusters import ImputedSides, LoneSides, two_by_two
from diff_diff.design import _lost_message, _PlaceboFit
from diff_diff.lwdid_wild_bootstrap import wild_cluster_bootstrap
from diff_diff.utils import _linked_through_untreated
from tests.conftest import assert_nan_inference

GROUPS = {"treated": (1, 12), "comparison": (12, 1)}


def make_panel(n_treated, n_comparison, periods=7, start=4, seed=0):
    rng = np.random.default_rng(seed)
    n = n_treated + n_comparison
    unit = np.repeat(np.arange(n), periods)
    t = np.tile(np.arange(periods), n)
    d = (unit < n_treated).astype(int)
    post = (t >= start).astype(int)
    shift = rng.normal(size=n)
    return pd.DataFrame(
        {
            "unit": unit,
            "t": t,
            "d": d,
            "post": post,
            "on": d * post,
            "g": np.where(d == 1, start, 0),
            "fine": unit * 100 + t,
            "x": rng.normal(size=len(unit)),
            "w": 1.0 + 0.01 * unit,
            "one": 0,
            "lat": 0.5 * unit,
            "lon": 0.3 * unit,
            "y": rng.normal(size=len(unit)) + shift[unit] * post,
        }
    )


def did(df, fit=None, **kw):
    return DifferenceInDifferences(**kw).fit(df, "y", "d", "post", **(fit or {}))


def twfe(df, fit=None, **kw):
    return TwoWayFixedEffects(**kw).fit(df, "y", "d", post="post", unit="unit", **(fit or {}))


def event_study(df, fit=None, spec="within", **kw):
    post = sorted(df.loc[df.post == 1, "t"].unique())
    args = dict(time="t", unit="unit", event_study=True, post_periods=post, spec=spec)
    return TwoWayFixedEffects(**kw).fit(df, "y", "d", **{**args, **(fit or {})})


def stacked(df, fit=None, **kw):
    est = StackedDiD(**{"kappa_pre": 2, "kappa_post": 2, **kw})
    return est.fit(df, "y", "unit", "t", "g", **(fit or {}))


def lpdid(df, fit=None, **kw):
    est = LPDiD(**{"pre_window": 2, "post_window": 2, **kw})
    return est.fit(df, "y", "unit", "t", "on", **(fit or {}))


def sun_abraham(df, fit=None, **kw):
    return SunAbraham(**kw).fit(df, "y", "unit", "t", "g", **(fit or {}))


def etwfe(df, fit=None, **kw):
    return WooldridgeDiD(**kw).fit(df, "y", "unit", "t", first_treat="g", **(fit or {}))


def lwdid(df, fit=None, common=False, **kw):
    timing = {} if common else dict(first_treat="g")
    est = LWDiD(**{"vcov_type": "hc1", **kw})
    return est.fit(df, "y", "unit", "t", treatment="on", **timing, **(fit or {}))


def edid(df, fit=None, **kw):
    return EfficientDiD(**kw).fit(df, "y", "unit", "t", "g", **(fit or {}))


def edid_x(df, **kw):
    df["z"] = df.groupby("unit").x.transform("first")
    return edid(df, dict(covariates=["z"]), **kw)


def imputation(df, fit=None, **kw):
    return ImputationDiD(**kw).fit(df, "y", "unit", "t", "g", **(fit or {}))


def two_stage(df, fit=None, **kw):
    return TwoStageDiD(**kw).fit(df, "y", "unit", "t", "g", **(fit or {}))


BOOTSTRAP = dict(n_bootstrap=60, seed=1, pretrends=True)
CONLEY = dict(
    vcov_type="conley",
    conley_coords=("lat", "lon"),
    conley_cutoff_km=100.0,
    conley_lag_cutoff=1,
)
FITS = {
    "did-cluster": lambda df: did(df, cluster="unit"),
    "did-unit": lambda df: did(df, dict(unit="unit")),
    "did-fine-cluster": lambda df: did(df, dict(unit="unit"), cluster="fine"),
    "did-hc2_bm": lambda df: did(df, dict(unit="unit"), vcov_type="hc2_bm"),
    "did-absorb": lambda df: did(df, dict(absorb=["unit", "t"]), cluster="unit"),
    "did-wild": lambda df: did(
        df, cluster="unit", inference="wild_bootstrap", n_bootstrap=99, seed=1
    ),
    "twfe": twfe,
    "twfe-unclustered": lambda df: twfe(df, cluster=False),
    "twfe-fine-cluster": lambda df: twfe(df, cluster="fine"),
    "twfe-classical": lambda df: twfe(df, vcov_type="classical"),
    "twfe-hc2_bm": lambda df: twfe(df, vcov_type="hc2_bm"),
    "twfe-wild": lambda df: twfe(df, inference="wild_bootstrap", n_bootstrap=99, seed=1),
    "event-pooled": lambda df: event_study(df, spec="pooled"),
    "event-within": event_study,
    "event-conley": lambda df: event_study(df, **CONLEY),
    "stacked": stacked,
    "stacked-subexp": lambda df: stacked(df, cluster="unit_subexp"),
    "lpdid": lpdid,
    "lpdid-unclustered": lambda df: lpdid(df, cluster=False),
    "lpdid-reweight": lambda df: lpdid(df, reweight=True),
    "lpdid-ra": lambda df: lpdid(df, dict(covariates=["x"]), reweight=True),
    "sunab": sun_abraham,
    "sunab-unclustered": lambda df: sun_abraham(df, cluster=False),
    "sunab-fine-cluster": lambda df: sun_abraham(df, cluster="fine"),
    "sunab-classical": lambda df: sun_abraham(df, vcov_type="classical"),
    "etwfe": etwfe,
    "etwfe-never": lambda df: etwfe(df, control_group="never_treated"),
    "etwfe-unclustered": lambda df: etwfe(df, cluster=False),
    "etwfe-fine-cluster": lambda df: etwfe(df, cluster="fine"),
    "etwfe-classical": lambda df: etwfe(df, vcov_type="classical"),
    "etwfe-trends": lambda df: etwfe(df, cohort_trends=True),
    "etwfe-conley": lambda df: etwfe(df, **CONLEY),
    "etwfe-bootstrap": lambda df: etwfe(df, n_bootstrap=20, seed=1),
    "etwfe-logit": lambda df: etwfe(df.assign(y=1 / (1 + np.exp(-df.y))), method="logit"),
    "etwfe-poisson": lambda df: etwfe(df.assign(y=np.exp(df.y)), method="poisson"),
    "lwdid": lwdid,
    "lwdid-common": lambda df: lwdid(df, common=True),
    "lwdid-common-bootstrap": lambda df: lwdid(df, common=True, n_bootstrap=20, seed=1),
    "lwdid-bands": lambda df: lwdid(df, n_bootstrap=20, seed=1),
    "lwdid-detrend": lambda df: lwdid(df, rolling="detrend"),
    "edid": edid,
    "edid-pinv": lambda df: edid(df, omega_ridge=0.0),
    "edid-fine-cluster": lambda df: edid(df, cluster="unit"),
    "edid-bootstrap": lambda df: edid(df, n_bootstrap=20, seed=1),
    "edid-covariate": edid_x,
    "imputation": imputation,
    "imputation-fine-cluster": lambda df: imputation(df, cluster="fine"),
    "imputation-loo": lambda df: imputation(df, leave_one_out=True),
    "imputation-bootstrap": lambda df: imputation(df, **BOOTSTRAP),
    "two-stage": two_stage,
    "two-stage-fine-cluster": lambda df: two_stage(df, cluster="fine"),
    "two-stage-bootstrap": lambda df: two_stage(df, **BOOTSTRAP),
}


def fit_with_warnings(fit, df):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit(df)
    return result, [
        w
        for w in caught
        if "NaN" in str(w.message)
        and "rests on" in str(w.message)
        or "Without one of" in str(w.message)
    ]


def rows_of(result):
    """(estimate, se, t, p, low, high) for every reported row except the reference."""
    rows = []
    if hasattr(result, "event_time") and not hasattr(result, "p_values_overall"):
        ref = np.asarray(result.is_reference) if hasattr(result, "is_reference") else None
        for i in range(len(result.att)):
            if ref is not None and ref[i]:
                continue
            rows.append(
                (
                    result.att[i],
                    result.se[i],
                    result.t_stat[i],
                    result.p_value[i],
                    result.conf_int_lower[i],
                    result.conf_int_upper[i],
                )
            )
        return rows
    rows.append((result.att, result.se, result.t_stat, result.p_value, *result.conf_int))
    for name in (
        "event_study_effects",
        "group_time_effects",
        "cohort_time_effects",
        "cohort_effects",
        "group_effects",
        "calendar_effects",
    ):
        for row in (getattr(result, name, None) or {}).values():
            if "t_stat" in row and not row.get("is_reference"):
                effect = row["effect"] if "effect" in row else row["att"]
                keys = ("se", "t_stat", "p_value")
                rows.append((effect, *(row[k] for k in keys), *row["conf_int"]))
    table = getattr(result, "event_study", None)
    if isinstance(table, pd.DataFrame):
        cols = ["coefficient", "se", "t_stat", "p_value", "conf_low", "conf_high"]
        rows += [tuple(r) for r in table.loc[table.horizon != -1, cols].to_numpy()]
        rows += [tuple(r) for r in result.pooled[cols].to_numpy()]
    return rows


# --------------------------------------------------------------------------------------
# Every estimator
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("side", GROUPS)
@pytest.mark.parametrize("name", FITS)
def test_one_unit_on_a_side_withholds_all_inference(name, side):
    result, told = fit_with_warnings(FITS[name], make_panel(*GROUPS[side]))
    rows = rows_of(result)
    assert rows
    for effect, *inference in rows:
        assert np.isfinite(effect)
        assert np.all(np.isnan(inference))
    assert len(told) == 1, [str(w.message) for w in told]
    assert told[0].filename == __file__


@pytest.mark.parametrize("name", FITS)
def test_several_units_on_both_sides_keep_inference(name):
    result, told = fit_with_warnings(FITS[name], make_panel(10, 10))
    assert not told
    for row in rows_of(result):
        assert np.all(np.isfinite(row))
    assert result._inference_withheld_reason is None


def test_the_estimate_is_the_one_a_fit_without_the_unit_column_gives():
    df = make_panel(*GROUPS["treated"])
    plain = did(df)
    assert np.isfinite(plain.se)
    with pytest.warns(UserWarning, match="treated side .* single unit"):
        withheld = did(df, dict(unit="unit"))
    assert withheld.att == plain.att
    assert_nan_inference({k: getattr(withheld, k) for k in ("se", "t_stat", "p_value", "conf_int")})
    assert withheld.inference_df is None
    assert withheld._headline_se_withheld
    assert withheld._inference_withheld_reason == "the treated side rests on a single unit"


@pytest.mark.parametrize("unit", ["untt", ""])
def test_did_rejects_a_unit_name_that_is_not_in_the_data(unit):
    df = make_panel(*GROUPS["treated"])
    with pytest.raises(ValueError, match=f"Unit column '{unit}' not found in data"):
        did(df, dict(unit=unit))


def test_did_formula_rejects_missing_unit_even_with_cluster():
    df = make_panel(4, 12)
    with pytest.raises(ValueError, match="Unit column 'untt' not found in data"):
        DifferenceInDifferences(cluster="unit").fit(df, formula="y ~ d * post", unit="untt")


def test_one_treated_cluster_of_several_units():
    df = make_panel(4, 12)
    df["state"] = np.where(df.d == 1, 99, df.unit)
    for fit in (
        lambda d: did(d, cluster="state"),
        lambda d: twfe(d, cluster="state"),
        lambda d: lpdid(d, cluster="state"),
        lambda d: sun_abraham(d, cluster="state"),
        lambda d: etwfe(d, cluster="state"),
        lambda d: etwfe(d.assign(y=np.exp(d.y)), cluster="state", method="poisson"),
        lambda d: lwdid(d, cluster="state"),
        lambda d: lwdid(d, cluster="state", common=True),
        lambda d: edid(d, cluster="state"),
        lambda d: edid(d, cluster="state", n_bootstrap=20, seed=1),
        lambda d: edid_x(d, cluster="state"),
    ):
        with pytest.warns(UserWarning, match="'state'"):
            assert np.isnan(fit(df).se)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("name", ["default", "reweight", "ra"])
def test_a_cluster_column_called_unit(name, wide):
    """Eight treated units in one cluster; the panel identifier has another name."""
    df = make_panel(8, 20)
    df["id"] = df.unit
    df["unit"] = np.where(df.d == 1, 99, df.id)
    if wide:  # as float64 the eight identifiers are one label, equal to each of them
        df["id"] += np.where(df.d == 1, 2**62, 0)
        df["unit"] = df.id.astype(float)
        assert np.array_equal(df.id, df.unit) and df.unit.nunique() == 21
    est = LPDiD(pre_window=2, post_window=2, cluster="unit", reweight=name != "default")
    covariates = ["x"] if name == "ra" else None
    with pytest.warns(UserWarning, match="single 'unit' cluster"):
        result = est.fit(df, "y", "id", "t", "on", covariates=covariates)
    for effect, *inference in rows_of(result):
        assert np.isfinite(effect) and np.isnan(inference).all()


def test_methods_for_one_treated_unit_are_named_only_then():
    for side, named in (("treated", True), ("comparison", False)):
        _, told = fit_with_warnings(twfe, make_panel(*GROUPS[side]))
        assert ("SyntheticControl" in str(told[0].message)) is named


# --------------------------------------------------------------------------------------
# Baseline rows, unit effects, periods
# --------------------------------------------------------------------------------------


def test_unit_effects_absorb_units_without_a_baseline():
    """Five treated units, one of them seen before treatment."""
    df = make_panel(5, 12)
    df = df[~((df.d == 1) & (df.unit > 0) & (df.post == 0))]
    with pytest.warns(UserWarning, match="single unit"):
        assert np.isnan(twfe(df).se)


def test_baseline_in_one_cluster_without_unit_effects():
    df = make_panel(5, 12)
    df = df[~((df.d == 1) & (df.unit > 0) & (df.post == 0))]
    with pytest.warns(UserWarning, match="treated side"):
        assert np.isnan(did(df, cluster="unit").se)
    with pytest.warns(UserWarning, match="treated side"):
        surface = event_study(df, spec="pooled")
    assert np.isnan(surface.se).all()


def test_repeated_rows_at_the_reference_do_not_link_periods():
    """One comparison unit has the reference period and others; a second, twice, only it."""
    df = make_panel(6, 6)
    links = (df.d == 1) | (df.unit == 6)
    only_there = df[(df.unit == 7) & (df.t == 3)]
    df = pd.concat([df[links | ((df.unit > 7) & (df.t != 3))], only_there, only_there])
    with pytest.warns(UserWarning, match="comparison side .* single unit"):
        surface = event_study(df)
    assert np.isfinite(surface.att).all()
    assert np.isnan(surface.se[~np.asarray(surface.is_reference)]).all()


@pytest.mark.parametrize("inference", ["analytical", "wild_bootstrap"])
@pytest.mark.parametrize("effect", ["absorb", "fixed_effects"])
def test_state_effects_where_one_state_has_all_comparison_units(effect, inference):
    """That state also has treated units, which do not make it a treated state."""
    rng = np.random.default_rng(0)
    group = np.repeat([0, 1, 2, 3], 6)  # comparison units in A, treated units in A, B, C
    df = pd.DataFrame({"unit": np.repeat(np.arange(24), 2), "post": np.tile([0, 1], 24)})
    df["state"] = np.array(list("AABC"))[group[df.unit]]
    df["d"] = (group[df.unit] > 0).astype(int)
    df["y"] = rng.normal(size=48) + df.post * df.state.map({"A": 1.0, "B": -0.5, "C": 0.3})
    est = dict(cluster="state", inference=inference, n_bootstrap=99, seed=1)
    with pytest.warns(UserWarning, match="comparison side .* single 'state' cluster"):
        result = did(df, {"unit": "unit", effect: ["state"]}, **est)
    assert np.isfinite(result.att)
    assert_nan_inference({k: getattr(result, k) for k in ("se", "t_stat", "p_value", "conf_int")})
    # with comparison units in B and C too, both sides span three states
    df["d"] = df.unit % 2
    assert np.isfinite(did(df, {effect: ["state"]}, **est).se)


def test_a_treatment_column_that_switches_on():
    df = make_panel(1, 12)
    df["d"] = df["on"]
    with pytest.warns(UserWarning, match="treated side"):
        assert np.isnan(twfe(df).se)
    assert np.isfinite(twfe(make_panel(4, 12).assign(d=lambda x: x["on"])).se)


def test_only_the_event_time_that_one_unit_reaches_is_withheld():
    df = make_panel(6, 12)
    late = df[~((df.d == 1) & (df.unit > 0) & (df.t == 6))]
    with pytest.warns(UserWarning, match="period 6"):
        surface = event_study(late)
    lone = np.asarray(surface.event_time) == 6
    assert np.isnan(surface.se[lone]).all()
    keep = ~lone & np.isfinite(surface.t_stat)
    assert keep.sum() == 5
    # its row leaves the covariance, so the bands use the others
    assert 6 not in list(surface.vcov_index)

    with pytest.warns(UserWarning, match="horizon 2"):
        table = lpdid(late).event_study.set_index("horizon")
    assert np.isnan(table.loc[2, "se"]) and np.isfinite(table.loc[[0, 1], "se"]).all()

    with pytest.warns(UserWarning, match=r"event time\(s\) 2"):
        sa = sun_abraham(late)
    assert np.isnan(sa.event_study_effects[2]["se"])
    assert np.isfinite(sa.event_study_effects[1]["se"])
    assert np.isnan(sa.cohort_effects[(4, 2)]["se"])
    assert np.isfinite(sa.cohort_effects[(4, 1)]["se"])


def staggered(n_never=1, n_early=5, n_late=10):
    cohorts = [0] * n_never + [3] * n_early + [5] * n_late
    df = make_panel(1, len(cohorts) - 1, periods=8, seed=3)
    df["g"] = np.asarray(cohorts)[df.unit]
    df["on"] = ((df.g > 0) & (df.t >= df.g)).astype(int)
    return df


def test_one_period_with_a_single_comparison_unit():
    """Only the never-treated unit is left to compare the late cohort with.

    A weight by cohort size carries its shock into the pooled estimate; the
    variance-weighted LP-DiD regression gives that period little weight.
    """
    df = staggered()
    with pytest.warns(UserWarning, match="at least one sub-experiment"):
        assert np.isnan(stacked(df, control_group="not_yet_treated", kappa_post=1).se)
    with pytest.warns(UserWarning, match="at least one event period"):
        assert np.isnan(lpdid(df, reweight=True, post_window=1).se)
    assert np.isfinite(lpdid(df, post_window=1).se)


def test_cohort_cell_of_one_unit_in_sun_abraham():
    result = None
    with pytest.warns(UserWarning, match=r"cohort_effects cell"):
        result = sun_abraham(staggered(n_never=8, n_early=1))
    se = {cell: row["se"] for cell, row in result.cohort_effects.items()}
    assert all(np.isnan(v) == (cell[0] == 3) for cell, v in se.items())
    assert np.isfinite(result.se)


@pytest.mark.parametrize("fallback", [False, True])
def test_cohort_cells_whose_reference_has_one_comparison_unit(fallback):
    """The comparison side is judged at the cohort's own reference period too."""
    df = make_panel(6, 12)
    if fallback:  # nobody of the cohort is observed right before treatment
        df = df[~((df.d == 1) & (df.t == 3))]
    reference = 2 if fallback else 3
    df = df[~((df.d == 0) & (df.unit > 6) & (df.t == reference))]
    with pytest.warns(UserWarning, match="cohort_effects cell"):
        result = sun_abraham(df)
    assert result.cohort_effects
    assert all(np.isnan(row["se"]) for row in result.cohort_effects.values())


def test_cohort_cells_against_identification_without_each_unit():
    """Two cohorts, random gaps, a zero-weight unit: a cell needs a unit or it does not."""
    seen = set()
    for seed in range(40):
        rng = np.random.default_rng(seed)
        sizes = rng.integers(1, 4, size=3)
        df = make_panel(0, int(sizes.sum()), periods=6, seed=seed)
        df["g"] = np.repeat([0, 3, 4], sizes)[df.unit]
        df = df[rng.random(len(df)) < 0.85].reset_index(drop=True)
        df["w"] = np.where(df.unit == df.unit.max(), 0.0, 1.0)
        used = df[df.w > 0]
        est = SunAbraham()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = est.fit(df, "y", "unit", "t", "g", survey_design=SurveyDesign(weights="w"))
            except ValueError:  # the panel itself cannot be fitted
                continue
        references = est._cohort_references
        used = used[used.g.isin([0, *references])]
        event = used.t - used.g
        cells = [
            (g, e)
            for g, reference in references.items()
            for e in sorted(set(event[used.g == g]))
            if e != reference
        ]
        X = np.column_stack(
            [*(((used.g == g) & (event == e)).astype(float) for g, e in cells)]
            + [dummies(used.unit), dummies(used.t)]
        )
        for (g, e), row in result.cohort_effects.items():
            if (g, e) not in cells or not np.isfinite(row["effect"]):
                continue
            column = cells.index((g, e))
            lost = lost_without_a_unit(X, column, used.unit.to_numpy(), np.ones(len(used), bool))
            assert np.isnan(row["se"]) == lost, (seed, g, e)
            seen.add(lost)
    assert seen == {True, False}


# --------------------------------------------------------------------------------------
# Survey designs
# --------------------------------------------------------------------------------------

SURVEY_FITS = {
    "did": lambda df, s: did(df, dict(survey_design=s, unit="unit")),
    "twfe": lambda df, s: twfe(df, dict(survey_design=s)),
    "event": lambda df, s: event_study(df, dict(survey_design=s)),
    "stacked": lambda df, s: stacked(df, dict(survey_design=s)),
    "lpdid": lambda df, s: lpdid(df, dict(survey_design=s)),
    "sunab": lambda df, s: sun_abraham(df, dict(survey_design=s)),
    "edid": lambda df, s: edid(df, dict(survey_design=s)),
    "edid-post": lambda df, s: edid(df, dict(survey_design=s), pt_assumption="post"),
    "imputation": lambda df, s: imputation(df, dict(survey_design=s)),
    "two-stage": lambda df, s: two_stage(df, dict(survey_design=s)),
}


def has_se(result):
    se = np.atleast_1d(result.se)
    if hasattr(result, "event_time"):
        se = se[~np.asarray(result.is_reference)]
    return np.isfinite(se).all()


@pytest.mark.parametrize("name", SURVEY_FITS)
def test_survey_counts_the_psu_and_the_unit_only_without_one(name):
    fit = SURVEY_FITS[name]
    lone_unit = make_panel(1, 12)
    with pytest.warns(UserWarning):
        assert not has_se(fit(lone_unit, SurveyDesign(weights="w")))
    # four treated units in one PSU
    df = make_panel(4, 12)
    df["psu"] = np.where(df.d == 1, 99, df.unit)
    with pytest.warns(UserWarning):
        assert not has_se(fit(df, SurveyDesign(weights="w", psu="psu")))
    df["psu"] = df.unit
    assert has_se(fit(df, SurveyDesign(weights="w", psu="psu")))


@pytest.mark.parametrize("name", SURVEY_FITS)
def test_a_cluster_that_the_design_fixes_withholds_nothing(name):
    """The treated PSU is all of its stratum, so it is not a draw."""
    df = make_panel(4, 12)
    df["psu"] = np.where(df.d == 1, 99, df.unit)
    df["stratum"] = df.d
    df["size"] = np.where(df.d == 1, 1, 1000)
    design = dict(weights="w", psu="psu", strata="stratum", fpc="size")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert has_se(SURVEY_FITS[name](df, SurveyDesign(**design, lonely_psu="certainty")))
        # "adjust" gives a lone PSU a variance again, whatever the FPC
        assert not has_se(SURVEY_FITS[name](df, SurveyDesign(**design, lonely_psu="adjust")))


MORE_SURVEY_FITS = {
    **SURVEY_FITS,
    "did-absorb": lambda df, s: did(df, dict(survey_design=s, absorb=["unit", "t"])),
    "etwfe": lambda df, s: etwfe(df, dict(survey_design=s)),
    "etwfe-never": lambda df, s: etwfe(df, dict(survey_design=s), control_group="never_treated"),
    "sunab-bootstrap": lambda df, s: sun_abraham(df, dict(survey_design=s), n_bootstrap=9, seed=1),
    "edid-bootstrap": lambda df, s: edid(df, dict(survey_design=s), n_bootstrap=20, seed=1),
    "imputation-bootstrap": lambda df, s: imputation(df, dict(survey_design=s), **BOOTSTRAP),
    "two-stage-bootstrap": lambda df, s: two_stage(df, dict(survey_design=s), **BOOTSTRAP),
}


def with_side(side, kinds):
    """A panel whose ``side`` has one PSU of two units for each of ``kinds``; the other side
    has ten sampled ones.

    "census" PSUs are all of their stratum, and a "single" one is alone in a sampled stratum.
    """
    n = 2 * len(kinds)
    df = make_panel(*((n, 20) if side == "treated" else (20, n)))
    psu, on_side = df.unit // 2, df.d == (side == "treated")
    first = 0 if side == "treated" else 10
    kind = np.where(on_side, np.array(kinds)[(psu - first).clip(0, len(kinds) - 1)], "sampled")
    df["psu"] = psu
    df["stratum"] = np.where(kind == "single", "single" + psu.astype(str), kind)
    df["size"] = np.where(kind == "census", kinds.count("census"), 1000)
    return df


def fit_side(name, side, kinds, lonely_psu):
    design = dict(weights="w", psu="psu", strata="stratum", fpc="size")
    survey = SurveyDesign(**design, lonely_psu=lonely_psu)
    return fit_with_warnings(lambda d: MORE_SURVEY_FITS[name](d, survey), with_side(side, kinds))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("side", ["treated", "comparison"])
@pytest.mark.parametrize("name", MORE_SURVEY_FITS)
def test_only_psus_that_the_variance_uses_count(name, side):
    """#1133: a census PSU has no sampling variance, and ``remove`` drops that of a PSU alone
    in its stratum, so neither shows how a single sampled PSU varies."""
    for kinds, lonely_psu in (
        (["sampled", "census"], "remove"),
        (["sampled", "single"], "certainty"),
        (["sampled", "single"], "remove"),
        (["single", "single"], "remove"),
        (["single"], "remove"),
        (["single", "census"], "remove"),
    ):
        result, told = fit_side(name, side, kinds, lonely_psu)
        estimates = np.atleast_1d(result.att)
        se = np.atleast_1d(result.se)
        if hasattr(result, "is_reference"):
            estimates, se = (a[~np.asarray(result.is_reference)] for a in (estimates, se))
        assert np.isfinite(estimates).all() and np.isnan(se).all(), (kinds, lonely_psu)
        if not hasattr(result, "event_time"):
            assert_nan_inference(
                dict(se=result.se, t_stat=result.t_stat, p_value=result.p_value)
                | dict(conf_int=result.conf_int)
            )
        (warning,) = told
        assert "(census or certainty PSUs and those left out by" in str(warning.message)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("side", ["treated", "comparison"])
@pytest.mark.parametrize("name", MORE_SURVEY_FITS)
def test_sides_with_a_variance_or_without_any_keep_their_inference(name, side):
    """Two PSUs that count are enough, "adjust" keeps single ones, and a side in PSUs without
    sampling variance is exempt."""
    for kinds, lonely_psu in (
        (["sampled", "sampled", "census", "single"], "remove"),
        (["single", "single"], "adjust"),
        (["census", "census"], "remove"),
        (["single", "census"], "certainty"),
    ):
        result, told = fit_side(name, side, kinds, lonely_psu)
        assert has_se(result) and not told, (kinds, lonely_psu)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["imputation", "two-stage", "etwfe", "sunab"])
def test_each_estimate_of_a_staggered_fit_counts_its_own_psus(name):
    """Cohort 4: one sampled and one census PSU. Cohort 5: three sampled ones."""
    df = make_panel(10, 16)
    df["g"] = np.select([df.unit < 4, df.unit < 10], [4, 5], 0)
    df["on"] = ((df.g > 0) & (df.t >= df.g)).astype(int)
    df["psu"] = df.unit // 2
    df["stratum"], df["size"] = (df.psu != 0).astype(int), np.where(df.psu == 0, 1, 1000)
    survey = SurveyDesign(weights="w", psu="psu", strata="stratum", fpc="size")
    result, told = fit_with_warnings(lambda d: MORE_SURVEY_FITS[name](d, survey), df)
    assert np.isfinite(result.se) and result.p_value < 1
    if name in ("sunab", "etwfe"):  # their cells are judged in the fit
        cells = result.cohort_effects if name == "sunab" else result.group_time_effects
        assert all(np.isnan(row["se"]) == (g == 4) for (g, _), row in cells.items())
        assert len(told) == 1
    # Only cohort 4 reaches event time 2
    if name in ("imputation", "two-stage"):
        with pytest.warns(UserWarning, match="treated side of .* rests on a single unit or PSU"):
            assert without_se(result, "group") == {4}
        assert without_se(result) == {2}
    elif name == "etwfe":
        by_cohort = result.aggregate("group").group_effects
        assert {g for g, row in by_cohort.items() if np.isnan(row["se"])} == {4}
        by_event = result.aggregate("event_study").event_study_effects
        assert {e for e, row in by_event.items() if np.isnan(row["se"])} == {2}


@pytest.mark.filterwarnings("ignore")
def test_a_psu_left_out_of_the_variance_does_not_restore_inference():
    """SunAbraham: cohort 5 is one sampled PSU and one that is left out and seen only from
    period 5 on. Its cells need the sampled one, whether or not the other is in the fit."""
    df = make_panel(5, 6)
    df["g"] = np.select([df.unit < 3, df.unit < 5], [4, 5], 0)
    df = df[(df.unit != 4) | (df.t >= 5)]
    df["stratum"] = (df.unit == 4).astype(int)
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", lonely_psu="remove")
    result, told = fit_with_warnings(lambda d: sun_abraham(d, dict(survey_design=survey)), df)
    assert np.isfinite(result.event_study_effects[0]["effect"]) and len(told) == 1
    assert np.isnan([result.se, result.event_study_effects[0]["se"]]).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_a_unit_that_its_own_effect_absorbs_does_not_count(fit, bootstrap):
    """The comparison side is two census PSUs, and one sampled unit seen only at the first lead.
    Its outcome changes nothing, so the side stays exempt."""
    df = make_panel(4, 5, periods=6, start=3)
    df = df[(df.unit != 8) | (df.t == 0)]
    df["stratum"] = df.unit.isin([4, 5, 6, 7]).astype(int)
    df["size"] = np.where(df.stratum == 1, 4, 1000)
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")
    fits = []
    for data in (df, df.assign(w=df.w.where(df.unit != 8, 0.0))):
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            result = fit(
                data,
                dict(survey_design=survey),
                **(BOOTSTRAP if bootstrap else dict(pretrends=True)),
            )
            lost = without_se(result)
        assert not lost and not [x for x in told if "rests on" in str(x.message)]
        if fit is imputation:
            test = result.pretrend_test()
            assert np.isfinite([test["f_stat"], test["p_value"]]).all()
            fits.append(test["f_stat"])
    assert len(fits) < 2 or fits[0] == pytest.approx(fits[1], rel=1e-9)
    # Seen in all periods it counts, and it is the only one of its side that does
    df = make_panel(4, 5, periods=6, start=3)
    df["stratum"] = df.unit.isin([4, 5, 6, 7]).astype(int)
    df["size"] = np.where(df.stratum == 1, 4, 1000)
    result = fit(
        df, dict(survey_design=survey), **(BOOTSTRAP if bootstrap else dict(pretrends=True))
    )
    assert np.isnan(result.se) and without_se(result) >= {-3, -2, 0, 1, 2}
    if fit is imputation:
        assert np.isnan(result.pretrend_test()["f_stat"])


@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_cohorts_compare_for_a_lead_that_they_have_in_another_period(fit):
    """Cohorts 2 and 3 have lead -2 in periods 0 and 1, each against the other one and the
    never-treated units: one in a sampled PSU and one in a census PSU."""
    start = np.array([2, 2, 3, 3, 0, 0])
    df = pd.DataFrame({"unit": np.repeat(np.arange(6), 4), "t": np.tile(np.arange(4), 6)})
    df["g"] = start[df.unit]
    df["y"] = ((df.unit == 4) & (df.t == 0)).astype(float)
    df["stratum"] = (df.unit == 5).astype(int)
    df = df.assign(size=np.where(df.stratum == 1, 1, 50), w=1.0)
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")

    def leads(data):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit(data, dict(survey_design=survey), pretrends=True)
            return result, result.aggregate("event_study").to_dataframe().set_index("event_time")

    result, events = leads(df)
    assert np.isfinite(events.loc[-2, ["se", "p_value"]].astype(float)).all()
    if fit is imputation:
        # The regression of the untreated rows on unit and period effects and lead -2, with
        # the variance between the five sampled PSUs
        rows = df[(df.g == 0) | (df.t < df.g)]
        lead = ((rows.g > 0) & (rows.t - rows.g == -2)).to_numpy(float)
        X = np.column_stack([dummies(rows.unit), dummies(rows.t)])
        net = lead - X @ np.linalg.pinv(X) @ lead
        X = np.column_stack([X, lead])
        beta = np.linalg.pinv(X) @ rows.y.to_numpy()
        scores = np.bincount(rows.unit, net * (rows.y - X @ beta) / (net @ net))[:5]
        variance = (1 - 5 / 50) * 5 * np.var(scores, ddof=1)
        test = result.pretrend_test(n_leads=1)
        assert test["f_stat"] == pytest.approx(beta[-1] ** 2 / variance, rel=1e-8)
        assert test["f_stat"] == pytest.approx(0.2400483, rel=1e-6)
        assert 0 < test["p_value"] < 1
    # Cohort 3 in census PSUs and not seen in period 1: the lead is that of cohort 2 alone. Its
    # own later rows compare for nothing, so one sampled PSU is left to compare with.
    census = df.assign(stratum=df.unit.isin([2, 3, 5]).astype(int))
    census["size"] = np.where(census.stratum == 1, 3, 50)
    census = census[(census.g != 3) | (census.t != 1)]
    assert np.isnan(leads(census)[1].loc[-2, "se"])


def exact_shares(X, y, w):
    """The weight of each outcome in the coefficient of ``y`` next to the columns of ``X``, over
    the largest one, and columns of ``X`` that span it. Integers and fractions: no rounding."""
    X, w = X.astype(int).tolist(), [Fraction(float(v)) for v in w]
    k = len(X[0])
    Z = [[*x, v] for x, v in zip(X, y)]
    A = [[sum(wi * z[a] * z[b] for wi, z in zip(w, Z)) for b in range(k + 1)] for a in range(k)]
    pivots = []
    for c in range(k):
        r = len(pivots)
        at = next((i for i in range(r, k) if A[i][c]), None)
        if at is None:
            continue
        A[r], A[at] = A[at], A[r]
        A[r] = [v / A[r][c] for v in A[r]]
        for i in range(k):
            if i != r and A[i][c]:
                A[i] = [v - A[i][c] * p for v, p in zip(A[i], A[r])]
        pivots.append(c)
    slopes = {c: A[r][k] for r, c in enumerate(pivots)}
    parts = [abs(wi * (v - sum(b * x[c] for c, b in slopes.items()))) for wi, x, v in zip(w, X, y)]
    largest = max(parts)
    return np.array([float(p / largest) if largest else 0.0 for p in parts]), pivots


@pytest.mark.parametrize("covariate", ["none", "some", "close to collinear"])
def test_the_outcomes_that_move_a_coefficient(covariate):
    """Against exact arithmetic: weights by arm, unit or row whose ratio goes up to 1e8."""
    from diff_diff._lone_clusters import _moves, moving_outcomes

    seen = {True: 0, False: 0}
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n = rng.integers(10, 40)
        effects = [rng.integers(0, 10, n), rng.integers(0, 2, n), rng.integers(0, 2, n)]
        lead = effects[1] * effects[2]
        ratio = [1.0, 6.0, 1e3, 1e6, 1e8][seed % 5]
        high = [effects[1] == 1, (rng.random(10) < 0.5)[effects[0]], rng.random(n) < 0.5][seed % 3]
        w = np.where(high, ratio, 1.0)
        X, x = np.column_stack([dummies(c) for c in effects]), None
        if covariate != "none":
            x = rng.integers(-5, 6, (n, 1)) + (covariate != "some") * 10**5 * lead[:, None]
            X = np.column_stack([X, x])
            x = x.astype(float)
        share, columns = exact_shares(X, lead.tolist(), w)
        if not share.any():
            continue
        Z = np.column_stack([X[:, columns], lead]).astype(float)
        for got in (
            _moves(effects, lead, w, x),
            moving_outcomes(Z, [len(columns)], np.ones(len(columns) + 1), w)[:, 0],
        ):
            # The limit is 1e-7. Next to it rounding decides
            assert got[share > 2e-7].all() and not got[share < 3e-8].any(), seed
        seen[True] += int((share > 2e-7).sum())
        seen[False] += int((share == 0).sum())
    assert min(seen.values()) > 200


@pytest.mark.parametrize("solved", ["slowly", "directly", "not"])
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_the_count_with_many_periods_in_a_chain(monkeypatch, fit, solved):
    """Every pair of neighbouring periods has four comparison units, so the solve behind the
    count is slow, or stops early if weights differ too. A direct one then decides, or, if that is
    too large, nothing does and the warning says so. In the last pair three units are in census
    PSUs. A sampled unit that is seen in the last period only has no weight, so the comparison
    side there has one sampled PSU."""
    rng = np.random.default_rng(0)
    n, powers = (999, 8) if solved == "slowly" else (240, 15)
    if solved == "not":
        monkeypatch.setattr("diff_diff._lone_clusters._DENSE", 0)
    pair = np.repeat(np.arange(n), 4)
    size = 2.0 ** np.repeat(rng.integers(0, powers, n), 4)
    size[-4:] = [128, 1, 1, 1]
    census = np.zeros(len(pair) + 5, dtype=int)
    census[len(pair) - 3 : len(pair)] = 1
    first = np.concatenate([pair, [0] * 4, [n]])
    last = np.concatenate([pair + 1, [n] * 5])
    unit = np.arange(len(first))
    df = pd.DataFrame({"unit": np.tile(unit, 2), "t": np.concatenate([first, last])})
    df = df.drop_duplicates()
    df["g"] = np.where((df.unit >= len(pair)) & (df.unit < len(pair) + 4), n, 0)
    df["w"] = np.concatenate([size, np.ones(5)])[df.unit]
    df["stratum"] = census[df.unit]
    df["size"] = np.where(df.stratum == 1, 3, 10_000)
    df["y"] = rng.normal(size=len(df))
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")
    said = "comparison side of the overall ATT rests on"
    if solved == "not":
        said = (
            "PSUs on the comparison side of the overall ATT could not be counted, because the sol"
        )
    with pytest.warns(UserWarning, match=said):
        result = fit(df, dict(survey_design=survey))
    assert np.isfinite(result.att)
    assert_nan_inference(
        dict(se=result.se, t_stat=result.t_stat, p_value=result.p_value, conf_int=result.conf_int)
    )


@pytest.mark.parametrize("fit", [imputation, two_stage, sun_abraham, etwfe])
def test_without_a_solve_only_estimates_that_need_the_count_lose_their_se(monkeypatch, fit):
    """Units 0-3 are treated in period 4 and not seen in period 1. Units 4-7 are seen before
    period 4, and units 8-11 in periods 1 and 4, so only a chain links them with the treated
    ones. Unit 12 is a census PSU."""
    monkeypatch.setattr("diff_diff._lone_clusters._moves", lambda *a, **k: None)
    df = pd.DataFrame({"unit": np.repeat(np.arange(13), 5), "t": np.tile(np.arange(5), 13)})
    df["g"] = np.where(df.unit < 4, 4, 0)
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    df["w"] = 1.0
    df["stratum"] = (df.unit == 12).astype(int)
    df["size"] = np.where(df.stratum == 1, 1, 50)
    df = df[~df.unit.between(4, 7) | (df.t < 4)]
    chain = df[(df.unit > 3) | (df.t != 1)]
    chain = chain[~chain.unit.between(8, 11) | chain.t.isin([1, 4])].reset_index(drop=True)
    census = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")
    with pytest.warns(UserWarning, match="could not be counted, because the solve"):
        result = fit(chain, dict(survey_design=census))
    assert np.isfinite(result.att)
    assert_nan_inference(
        dict(se=result.se, t_stat=result.t_stat, p_value=result.p_value, conf_int=result.conf_int)
    )
    assert "could not be counted" in result._inference_withheld_reason
    # Where all PSUs count, or the units compare directly, no solve is needed
    sampled = SurveyDesign(weights="w", psu="unit")
    for data, design in [(chain, sampled), (chain, None), (df.reset_index(drop=True), census)]:
        assert np.isfinite(fit(data, dict(survey_design=design)).se)
    monkeypatch.undo()
    assert np.isfinite(fit(chain, dict(survey_design=census)).se)


@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_a_lead_without_a_solve_has_no_se(monkeypatch, fit):
    monkeypatch.setattr("diff_diff._lone_clusters._moves", lambda *a, **k: None)
    df = make_panel(6, 6)
    df["w"] = 1.0
    df["stratum"] = (df.unit == df.unit.max()).astype(int)
    df["size"] = np.where(df.stratum == 1, 1, 50)
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")
    result = fit(df, dict(survey_design=survey), pretrends=True)
    assert np.isfinite(result.se)
    with pytest.warns(UserWarning, match="event time -2.* could not be counted, because the solve"):
        events = result.aggregate("event_study").to_dataframe().set_index("event_time")
    assert np.isfinite(events.loc[-2, "att"]) and np.isnan(events.loc[-2, "se"])
    assert np.isfinite(events.loc[0, "se"])


CENSUS = dict(weights="w", psu="psu", strata="stratum", fpc="size")
COVARIATE_FITS = {
    "did": lambda df, f: did(df, dict(covariates=["x"], unit="unit", **f)),
    "did-absorb": lambda df, f: did(df, dict(covariates=["x"], absorb=["unit", "t"], **f)),
    "twfe": lambda df, f: twfe(df, dict(covariates=["x"], **f)),
    "event": lambda df, f: event_study(df, dict(covariates=["x"], **f)),
    "sunab": lambda df, f: sun_abraham(df, dict(covariates=["x"], **f)),
    "sunab-bootstrap": lambda df, f: sun_abraham(
        df, dict(covariates=["x"], **f), n_bootstrap=9, seed=1
    ),
    "lpdid": lambda df, f: lpdid(df, dict(covariates=["x"], **f), pre_window=2, post_window=0),
    "etwfe": lambda df, f: etwfe(df, dict(xtvar=["x"], **f)),
    "etwfe-never": lambda df, f: etwfe(df, dict(xtvar=["x"], **f), control_group="never_treated"),
    "imputation": lambda df, f: imputation(df, dict(covariates=["x"], **f)),
    "two-stage": lambda df, f: two_stage(df, dict(covariates=["x"], **f)),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("side", ["treated", "comparison"])
@pytest.mark.parametrize("name", COVARIATE_FITS)
def test_a_psu_that_a_covariate_takes_out_of_the_estimate_does_not_count(name, side):
    """#1133: two sampled PSUs and a census one, and a policy of one sampled PSU as covariate."""
    if name.startswith("etwfe") and side == "treated":
        pytest.skip("refuses the covariate: it is the effect of that PSU")
    periods = 4 if name == "lpdid" else 2
    df = make_panel(*((6, 20) if side == "treated" else (20, 6)), periods, periods - 1)
    first = 0 if side == "treated" else 10
    df["psu"] = df.unit // 2
    df["stratum"] = (df.psu == first + 2).astype(int)
    df["size"] = np.where(df.stratum == 1, 1, 1000)
    survey = dict(survey_design=SurveyDesign(**CENSUS))
    policy = 1.0 * ((df.psu == first + 1) & (df.post == 1))
    change = 5.0 * policy
    with_policy, told = fit_with_warnings(
        lambda d: COVARIATE_FITS[name](d, survey), df.assign(x=policy)
    )
    moved = COVARIATE_FITS[name](df.assign(x=policy, y=df.y + change), survey)
    assert np.isfinite(with_policy.att).all()
    np.testing.assert_allclose(moved.att, with_policy.att, atol=1e-8)
    assert not has_se(with_policy) and told
    # An ordinary covariate leaves both PSUs in the estimate
    ordinary, told = fit_with_warnings(lambda d: COVARIATE_FITS[name](d, survey), df)
    assert has_se(ordinary) and not told


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_a_covariate_that_the_fit_leaves_out_changes_no_count(fit, bootstrap):
    """The second covariate is the first one but for 1e-9, which the first step ignores."""
    df = make_panel(20, 6, periods=2, start=1)
    df["psu"] = np.where(df.d == 1, df.unit, 20 + (df.unit - 20) // 2)
    df["stratum"] = (df.psu == 22).astype(int)
    df["size"] = np.where(df.stratum == 1, 1, 1000)
    df["policy"] = 1.0 * ((df.psu == 21) & (df.post == 1))
    df["near"] = df.policy / 2 + 1e-9 * df.x
    options = dict(rank_deficient_action="silent", **(BOOTSTRAP if bootstrap else {}))
    survey = SurveyDesign(**CENSUS)
    results = [
        fit(df, dict(covariates=x, survey_design=survey), **options)
        for x in (["policy"], ["policy", "near"])
    ]
    assert results[0].att == pytest.approx(results[1].att, abs=1e-6)
    assert np.isnan([r.se for r in results]).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_only_covariates_that_the_fit_kept_enter_the_count(fit, monkeypatch):
    """The fixed effects contain the covariate "age", so the first step drops it."""
    given, build = [], ImputedSides.__init__

    def spy(self, *args, covariates=None, **kwargs):
        given.append(covariates)
        build(self, *args, covariates=covariates, **kwargs)

    monkeypatch.setattr(ImputedSides, "__init__", spy)
    df = with_side("treated", ["sampled", "census"])
    df["age"] = 30.0 + df.unit + df.t
    survey = dict(survey_design=SurveyDesign(**CENSUS))
    result = fit(df, dict(covariates=["age", "x"], **survey), pretrends=True)
    without_se(result)  # the aggregation builds its own
    assert len(given) >= 2
    for covariates in given:
        np.testing.assert_array_equal(covariates, df[["x"]])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_covariates_of_rows_without_weight_change_no_count(fit, bootstrap):
    """The comparison side is two sampled PSUs, the policy of one of them as covariate, and a
    census PSU. A PSU of weight zero has a code for a missing value in the covariate."""
    df = make_panel(8, 4, periods=2, start=1)
    df["x"] = ((df.unit == 8) & (df.t == 1)).astype(float)
    df["w"] = np.where(df.unit == 11, 0.0, 1.0)
    df["stratum"] = (df.unit == 10).astype(int)
    df["size"] = np.where(df.stratum == 1, 1, 1000)
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")
    fits = [
        fit(
            df.assign(x=df.x.where((df.unit != 11) | (df.t == 0), code)),
            dict(covariates=["x"], survey_design=survey),
            **(dict(n_bootstrap=49, seed=1) if bootstrap else {}),
        )
        for code in (0.0, 1e12)
    ]
    assert fits[0].att == pytest.approx(fits[1].att, rel=1e-9)
    for result in fits:
        assert np.isnan(result.se) and 0 in without_se(result)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_leads_with_a_covariate_and_a_large_heavy_comparison_side(fit, bootstrap):
    """One sampled and one census comparison PSU of 3,750 units with weight 5e7 each."""
    df = make_panel(4, 7500, periods=6, start=3)
    df["psu"] = np.where(df.d == 1, df.unit, 4 + (df.unit - 4) // 3750)
    df["w"] = np.where(df.d == 1, 1.0, 5e7)
    df["stratum"] = (df.psu == 5).astype(int)
    df["size"] = np.where(df.stratum == 1, 1, 1000)
    survey = dict(covariates=["x"], survey_design=SurveyDesign(**CENSUS))
    result = fit(df, survey, **(BOOTSTRAP if bootstrap else dict(pretrends=True)))
    assert without_se(result) >= {-3, -2, 0, 1, 2}
    if fit is imputation:
        test = result.pretrend_test()
        assert np.isnan([test["f_stat"], test["p_value"]]).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("seed", [1, 5, 12])
def test_covariates_decide_which_psus_count_in_a_panel_with_gaps(seed):
    """SunAbraham: a cell has a standard error exactly if, on each side, two sampled PSUs, or
    census ones only, move it when their outcomes change."""
    rng = np.random.default_rng(seed)
    cohorts = [0] * rng.integers(2, 6) + [3] * rng.integers(2, 5) + [4] * rng.integers(2, 4)
    df = make_panel(0, 2 * len(cohorts), periods=5)
    df["psu"] = df.unit // 2
    df["g"] = np.array(cohorts)[df.psu]
    census = rng.random(len(cohorts)) < 0.4
    df["stratum"] = census[df.psu].astype(int)
    df["size"] = np.where(df.stratum == 1, max(census.sum(), 1), 1000)
    df = df[rng.random(len(df)) > 0.3].reset_index(drop=True)
    fit = dict(covariates=["x"], survey_design=SurveyDesign(**CENSUS))
    cells, change = sun_abraham(df, fit).cohort_effects, rng.normal(size=len(df))
    moves = {}
    for psu, t in set(zip(df.psu, df.t)):
        here = (df.psu == psu) & (df.t == t)
        moved = sun_abraham(df.assign(y=df.y + here * change), fit).cohort_effects
        for cell, row in cells.items():
            moves[cell, psu, t] = abs(moved[cell]["effect"] - row["effect"]) > 1e-7
    for (g, e), row in cells.items():
        few = False
        for treated in (True, False):
            counted = [
                census[p]
                for p in range(len(cohorts))
                if (cohorts[p] == g) == treated
                and moves.get(((g, e), p, g + e))
                and (treated or cohorts[p] in (0, g + e + 1))
            ]
            few |= bool(counted) and not all(counted) and counted.count(False) < 2
        assert np.isnan(row["se"]) == few, (g, e)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
def test_etwfe_rows_left_out_of_the_variance_stay_out(control_group):
    """PSU L is alone in its stratum. Without it, cohort 2 rests on PSU A in period 2, and A is
    on both sides of that cell. With never-treated comparisons only L has the reference period of
    cohort 2, so the cohort is lost on its treated side and the averages rest on cohort 3."""
    df = pd.DataFrame(
        [
            (f"{psu}{g}{i}", t, g, psu, "L" if psu == "L" else "S")
            for g, psu, periods in (
                (2, "A", (0, 2)),
                (2, "L", (1, 2)),
                (3, "D", (1, 2, 3)),
                (3, "E", (1, 2, 3)),
                (0, "A", (0, 2)),
                (0, "B", (1, 2, 3)),
                (0, "C", (1, 2, 3)),
            )
            for i in range(3)
            for t in periods
        ],
        columns=["unit", "t", "g", "psu", "stratum"],
    )
    df["y"], df["w"] = np.random.default_rng(0).normal(size=len(df)), 1.0
    survey = SurveyDesign(weights="w", psu="psu", strata="stratum", lonely_psu="remove")
    result = etwfe(df, dict(survey_design=survey), control_group=control_group)
    by_event = result.aggregate("event_study").event_study_effects
    both_sides = control_group == "not_yet_treated"
    assert np.isfinite(result.att) and np.isnan(result.se) == both_sides
    assert np.isfinite(by_event[0]["att"]) and np.isnan(by_event[0]["se"]) == both_sides
    assert np.isnan(result.group_time_effects[(2, 2)]["se"])
    assert np.isfinite(result.group_time_effects[(3, 3)]["se"])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "left_out, se", [((0, 1, 9), 0.860604), ((0, 1), 0.858768), ((9,), 0.845714)]
)
def test_etwfe_a_cohort_left_out_of_the_variance_is_a_loss_of_the_treated_side(left_out, se):
    """PSUs 0 and 1 are all of cohort 2, and PSU 9 is one of five never-treated ones. Without
    them cohort 2 has no treated side. Cohort 3 and the comparisons are not affected."""
    cohort = np.array([2, 2, 3, 3, 3, 0, 0, 0, 0, 0])
    df = pd.DataFrame({"unit": np.repeat(np.arange(10), 4), "t": np.tile(np.arange(4), 10)})
    df["g"], df["w"] = cohort[df.unit], 1.0
    df["y"] = ((7 * df.unit + 11 * df.t + 5 * df.unit * df.t) % 19) / 4
    df["stratum"] = np.where(df.unit.isin(left_out), 100 + df.unit, 0)
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", lonely_psu="remove")
    result = etwfe(df, dict(survey_design=survey), cohort_shares="fixed")
    assert result.se == pytest.approx(se, abs=1e-6)
    lone = {cell for cell, row in result.group_time_effects.items() if np.isnan(row["se"])}
    assert lone == ({(2, 2), (2, 3)} if 0 in left_out else set())
    events = withheld_keys(result.aggregate("event_study").event_study_effects)
    assert events == ({1} if 0 in left_out else set())  # only cohort 2 has event time 1


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("every_psu_counts", [True, False])
def test_etwfe_looks_at_all_rows_only_for_a_count(monkeypatch, every_psu_counts):
    looked_at, build = [], LoneSides.__init__

    def spy(self, *args, rows=None, **kwargs):
        looked_at.append(len(rows))
        build(self, *args, rows=rows, **kwargs)

    monkeypatch.setattr(LoneSides, "__init__", spy)
    df = make_panel(20, 20, periods=4, start=2)
    df["psu"] = df.unit // 5
    df["stratum"] = 0 if every_psu_counts else (df.psu == 7).astype(int)
    survey = SurveyDesign(weights="w", psu="psu", strata="stratum")
    etwfe(df, dict(xtvar=["x"], survey_design=survey))
    assert looked_at == [4 * 16 if every_psu_counts else len(df)]


@pytest.mark.filterwarnings("ignore")
def test_sun_abraham_builds_the_psu_layout_once(monkeypatch):
    import diff_diff.survey as survey_module

    calls, build = [], survey_module.variance_status
    monkeypatch.setattr(
        survey_module, "variance_status", lambda design: calls.append(1) or build(design)
    )
    result, told = fit_side("sunab", "treated", ["sampled", "census"], "remove")
    assert np.isnan(result.se) and told and len(calls) == 1


def test_the_rows_that_move_a_coefficient_of_a_fit_with_covariates():
    """Against the exact weights of a regression, with a column left out and row weights."""
    from diff_diff._lone_clusters import moving_outcomes

    for seed in range(100):
        rng = np.random.default_rng(seed)
        n = 40
        place = rng.integers(0, 6, n)
        alone = 1.0 * (np.arange(n) == 7)
        X = np.column_stack([dummies(place), rng.normal(size=n) * 1e4, alone, alone])
        w = rng.choice([0.5, 1.0, 3.0], n)
        coefficients = np.r_[np.zeros(X.shape[1] - 1), np.nan]
        root = np.sqrt(w)[:, None]
        weight = np.linalg.pinv(X[:, :-1] * root, rcond=1e-14) * root.T
        columns = [0, X.shape[1] - 3]
        expected = np.abs(weight[columns].T)
        got = moving_outcomes(X, columns, coefficients, w)
        assert (got == (expected > 1e-9 * expected.max(axis=0))).all(), seed
        assert not got[7].any() and got[:, 1].sum() > n / 2
    # Many rows with large weights on one side
    d = np.r_[np.ones(8), np.zeros(40_000)]
    post = np.tile([0.0, 1.0], len(d) // 2)
    X = np.column_stack([np.ones(len(d)), d * post, d, post])
    assert moving_outcomes(X, [1], np.zeros(4), np.where(d == 1, 1.0, 1e8)).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("fit", [imputation, two_stage])
def test_leads_of_a_side_with_very_large_weights(fit, bootstrap):
    """One sampled and one census treated PSU whose weights are 1e8 times the others."""
    df = make_panel(6, 18, periods=6, start=3)
    df["psu"] = df.unit // 3
    df["w"] = np.where(df.psu < 2, 1e8, 1.0)
    df["stratum"] = (df.psu == 0).astype(int)
    df["size"] = np.where(df.psu == 0, 1, 1000)
    survey = SurveyDesign(weights="w", psu="psu", strata="stratum", fpc="size")
    result = fit(
        df, dict(survey_design=survey), **(BOOTSTRAP if bootstrap else dict(pretrends=True))
    )
    assert without_se(result) >= {-3, -2, 0, 1, 2}
    if fit is imputation:
        assert np.isnan(result.pretrend_test()["f_stat"])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["did-absorb", "etwfe", "sunab", "imputation", "two-stage"])
def test_a_comparison_unit_seen_once_does_not_end_the_exemption(name):
    """The comparison side is a census PSU, without and with a sampled unit seen in one period."""
    df = make_panel(4, 6, periods=6, start=4)
    df["stratum"], df["size"] = (df.unit == 4).astype(int), np.where(df.unit == 4, 1, 1000)
    alone = df[~df.unit.isin([5, 6, 7, 8, 9])]
    absorbed = df[~df.unit.isin([6, 7, 8, 9]) & ((df.unit != 5) | (df.t == 5))]
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", fpc="size")
    for data in (alone, absorbed):
        result, told = fit_with_warnings(lambda d: MORE_SURVEY_FITS[name](d, survey), data)
        assert has_se(result) and not told


@pytest.mark.parametrize("lonely_psu, withheld", [("remove", True), ("certainty", False)])
def test_fixed_effects_that_absorb_all_psus_but_those_left_out(lonely_psu, withheld):
    """Three treated PSUs move to a place of their own as treatment starts; the two that stay
    are alone in their strata."""
    df = make_panel(5, 12)
    df["place"] = np.where((df.unit < 3) & (df.post == 1), "B", "A")
    alone = df.unit.isin([3, 4])
    df["stratum"] = np.where(alone, "s" + df.unit.astype(str), "rest")
    survey = SurveyDesign(weights="w", psu="unit", strata="stratum", lonely_psu=lonely_psu)
    fit = dict(survey_design=survey, unit="unit", absorb=["unit", "t", "place"])
    result, told = fit_with_warnings(lambda d: did(d, fit), df)
    assert np.isfinite(result.att) and np.isnan(result.se) == bool(told) == withheld


def test_a_census_counted_in_rows_withholds_nothing():
    """Without a PSU the variance counts rows: six of six, from three units."""
    df = make_panel(1, 14, periods=2, start=1)
    df["s"] = (df.unit > 2).astype(int)
    design = dict(weights="w", strata="s", fpc="size")
    for fit in (
        lambda s: did(df, dict(survey_design=s, unit="unit")),
        lambda s: twfe(df, dict(survey_design=s), cluster=False),
        lambda s: event_study(df, dict(survey_design=s, reference_period=0), cluster=False),
        lambda s: sun_abraham(df, dict(survey_design=s), cluster=False),
    ):
        df["size"] = np.where(df.s == 0, 6, 500)
        assert has_se(fit(SurveyDesign(**design)))
        df["size"] = 500
        with pytest.warns(UserWarning):
            assert not has_se(fit(SurveyDesign(**design)))


def test_only_the_rows_of_the_side_decide_whether_it_varies():
    """The only treated unit after treatment is in a census there, but sampled before."""
    df = make_panel(5, 12, periods=2, start=1)
    df = df[~((df.d == 1) & (df.unit > 0) & (df.post == 1))]
    df = pd.concat([df, df[(df.unit == 0) & (df.post == 1)].assign(y=1.5)])
    census = (df.d == 1) & (df.post == 1)
    df["s"] = (~census).astype(int)
    df["size"] = np.where(census, 2, 500)
    survey = SurveyDesign(weights="w", strata="s", fpc="size")
    assert has_se(did(df, dict(unit="unit", survey_design=survey)))
    df["size"] = 500
    with pytest.warns(UserWarning, match="treated side"):
        assert not has_se(did(df, dict(unit="unit", survey_design=survey)))


@pytest.mark.parametrize("fit", [did, twfe, event_study, sun_abraham])
def test_conley_with_one_cluster_label_for_all_rows(fit):
    """The label limits no pair of rows, so the fit is the one without it."""
    more = {did: dict(unit="unit", time="t"), twfe: dict(time="t")}.get(fit)
    df = make_panel(8, 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = fit(df, more, cluster="one", **CONLEY)
        plain = fit(df, more, **CONLEY)
    np.testing.assert_allclose(rows_of(same), rows_of(plain), rtol=1e-12)
    assert np.isfinite(rows_of(plain)).all()
    with pytest.warns(UserWarning, match="single unit|'unit' clusters"):
        assert not has_se(fit(make_panel(1, 12), more, cluster="one", **CONLEY))


def test_lpdid_periods_whose_controls_have_no_weight_do_not_count():
    """Three units enter at 6, where the only control has weight 0; one enters at 3."""
    entry = np.array([3, 6, 6, 6, 0])
    df = make_panel(0, 5, periods=9)
    df["on"] = ((entry[df.unit] > 0) & (df.t >= entry[df.unit])).astype(int)
    df["w"] = np.where(df.unit == 4, 0.0, 1.0)
    with pytest.warns(UserWarning, match="treated side of .*horizon 0.* single unit"):
        result = lpdid(df, dict(survey_design=SurveyDesign(weights="w")), post_window=0)
    assert np.isfinite(result.att) and np.isnan(result.se)
    row = result.event_study.set_index("horizon").loc[0]
    assert np.isfinite(row.coefficient) and np.isnan(row.se)


def test_rows_without_weight_do_not_count():
    df = make_panel(3, 12)
    df["w"] = np.where((df.d == 1) & (df.unit > 0), 0.0, 1.0)
    with pytest.warns(UserWarning, match="treated side"):
        assert np.isnan(twfe(df, dict(survey_design=SurveyDesign(weights="w"))).se)


# --------------------------------------------------------------------------------------
# Tools that read the results
# --------------------------------------------------------------------------------------


def panel_with_a_lone_period(period):
    """Six treated and 12 comparison units; one treated unit is observed at ``period``."""
    df = make_panel(6, 12)
    return df[~((df.d == 1) & (df.unit > 0) & (df.t == period))]


@pytest.mark.filterwarnings("ignore")
def test_sensitivity_and_pretrend_power_use_the_other_event_times():
    after = event_study(panel_with_a_lone_period(6))
    bounds = compute_honest_did(after, M=0.5)
    assert np.isfinite([bounds.ci_lb, bounds.ci_ub]).all()
    # A withheld lead leaves a gap, which the restrictions cannot span
    before = event_study(panel_with_a_lone_period(1))
    with pytest.raises(ValueError, match="consecutive"):
        compute_honest_did(before, M=0.5)
    for surface, leads in ((after, 3), (before, 2)):
        assert compute_pretrends_power(surface).n_pre_periods == leads
    nothing = event_study(make_panel(1, 12))
    assert nothing.vcov is None
    with pytest.raises(ValueError):
        compute_honest_did(nothing, M=0.5)
    with pytest.raises(ValueError):
        compute_pretrends_power(nothing)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("period, leads", [(6, 3), (1, 2)])
def test_diagnostic_report_counts_the_usable_leads(period, leads):
    df = panel_with_a_lone_period(period)
    report = DiagnosticReport(
        sun_abraham(df),
        data=df,
        outcome="y",
        treatment="d",
        unit="unit",
        time="t",
        first_treat="g",
    ).to_dict()
    assert report["parallel_trends"]["n_pre_periods"] == leads


@pytest.mark.filterwarnings("ignore")
def test_simulate_power_counts_withheld_fits_as_failed():
    """Not as "no rejection", which would report a power of 0."""
    with pytest.raises(RuntimeError, match="inference withheld: the treated side rests on"):
        simulate_power(
            TwoWayFixedEffects(),
            n_units=12,
            treatment_fraction=1 / 12,
            n_simulations=3,
            seed=1,
            progress=False,
        )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("n_range", [None, (20, 80)])
def test_sample_size_search_goes_past_samples_with_one_treated_unit(n_range):
    """5% of 20 units is one treated unit: no p-value there, but not the end of the search."""
    found = simulate_sample_size(
        TwoWayFixedEffects(),
        treatment_effect=5,
        treatment_fraction=0.05,
        n_simulations=5,
        n_range=n_range,
        seed=1,
        progress=False,
    )
    assert found.search_path[0] == {"n_units": 20.0, "power": 0.0}
    assert int(0.05 * found.required_n) >= 2
    assert found.power_at_n >= 0.8


def test_sample_size_search_stops_when_the_largest_sample_has_one_treated_unit():
    with pytest.raises(RuntimeError, match="too small.*treated side rests on a single unit"):
        simulate_sample_size(
            TwoWayFixedEffects(),
            treatment_fraction=0.05,
            n_simulations=2,
            n_range=(20, 30),
            seed=1,
            progress=False,
        )


def test_automatic_sample_size_search_never_reports_a_size_without_p_values():
    """Ten states, one of them treated, however many units are drawn."""

    def ten_states(n_units, seed=None, **kwargs):
        data = make_panel(1, 9, periods=4, start=2, seed=seed)
        return data.rename(columns={"unit": "state"})

    with pytest.raises(RuntimeError, match="treated side rests on a single"):
        simulate_sample_size(
            DifferenceInDifferences(cluster="state"),
            n_simulations=2,
            data_generator=ten_states,
            estimator_kwargs={"outcome": "y", "treatment": "d", "post": "post"},
            seed=1,
            progress=False,
        )


def test_automatic_sample_size_search_reports_a_size_it_evaluated():
    """No size reaches the target: the answer is the largest one tried, with its own power."""

    def small(n_units, seed=None, **kwargs):  # as many units at every step: fast
        return make_panel(1 if n_units == 20 else 5, 9, periods=4, start=2, seed=seed)

    with pytest.warns(UserWarning, match="Could not bracket"):
        found = simulate_sample_size(
            DifferenceInDifferences(cluster="unit"),
            n_simulations=2,
            alpha=1e-9,
            max_steps=1,
            data_generator=small,
            estimator_kwargs={"outcome": "y", "treatment": "d", "post": "post"},
            seed=1,
            progress=False,
        )
    tried = {step["n_units"]: step["power"] for step in found.search_path}
    assert found.required_n == max(tried) and found.power_at_n == tried[found.required_n]


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
def test_psu_effects_absorb_psus_without_a_baseline(effects):
    """Five treated PSUs, one of them in both periods. The PSU column says what the units are."""
    rng = np.random.default_rng(3)
    periods = {0: (0, 1), 1: (0,), 2: (0,), 3: (1,), 4: (1,)}
    rows = [
        {"psu": u, "tr": int(u < 5), "post": t, "w": 1.0, "y": rng.normal()}
        for u in range(25)
        for t in periods.get(u, (0, 1))
        for _ in range(3)
    ]
    data, design = pd.DataFrame(rows), SurveyDesign(weights="w", psu="psu")
    kwargs = {effects: ["psu"], "survey_design": design}
    fit = DifferenceInDifferences(rank_deficient_action="silent").fit
    with pytest.warns(UserWarning, match="treated side .* single"):
        result = fit(data, "y", "tr", "post", **kwargs)
    with pytest.warns(UserWarning, match="treated side .* single"):
        named = fit(data, "y", "tr", "post", unit="psu", **kwargs)
    assert result.att == named.att and np.isfinite(result.att)
    assert_nan_inference(result.__dict__)
    # Another absorbed column named by unit= or cluster= does not hide the effects of the PSU:
    # a coarser one, one that crosses the PSUs, one with extra labels on rows without weight.
    data["region"] = data["psu"] // 5
    data["district"] = np.where(
        data["tr"] == 1, 0, 2 * data["psu"] + data.groupby("psu").cumcount() % 2
    )
    empty = data.iloc[[-1] * 25].assign(w=0.0, region=range(100, 125))
    padded = pd.concat([data, empty], ignore_index=True)
    for sample, column in ((data, "region"), (data, "district"), (padded, "region")):
        kwargs[effects] = [column, "psu"]
        for method, extra in (({}, {"unit": column}), ({"cluster": column}, {})):
            fit = DifferenceInDifferences(rank_deficient_action="silent", **method).fit
            with pytest.warns(UserWarning, match="treated side .* single"):
                crossed = fit(sample, "y", "tr", "post", **extra, **kwargs)
            assert np.isfinite(crossed.att)
            assert_nan_inference(crossed.__dict__)


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
def test_a_crossing_effect_does_not_hide_a_single_psu(effects):
    """Three treated PSUs. The only one seen after treatment changes its sector."""
    rng = np.random.default_rng(4)
    rows = [(0, 0, 1, 0), (0, 1, 1, 1)]
    rows += [(u, 0, 1, sector) for u in (1, 2) for sector in (0, 1)]
    rows += [(u, t, 0, (u + k) % 2) for u in range(3, 23) for t in (0, 1) for k in (0, 1)]
    data = pd.DataFrame(rows, columns=["psu", "post", "tr", "sector"])
    data["y"], data["w"] = rng.normal(size=len(data)), 1.0
    kwargs = {effects: ["sector", "psu"], "survey_design": SurveyDesign(weights="w", psu="psu")}
    for method, extra in (({}, {"unit": "sector"}), ({"cluster": "sector"}, {})):
        fit = DifferenceInDifferences(rank_deficient_action="silent", **method).fit
        with pytest.warns(UserWarning, match="treated side .* single"):
            result = fit(data, "y", "tr", "post", **extra, **kwargs)
        assert np.isfinite(result.att)
        assert_nan_inference(result.__dict__)


def test_a_saturated_lpdid_fit_gives_its_reason():
    """One unit per side: as many coefficients as rows, so there was no SE to withhold."""
    result = lpdid(make_panel(1, 1), reweight=True)
    assert np.isfinite(result.att) and np.isnan(result.se)
    assert "single unit" in result._inference_withheld_reason
    with pytest.raises(RuntimeError, match="inference withheld"):
        simulate_power(
            LPDiD(pre_window=2, post_window=2, reweight=True),
            data_generator=lambda seed=None, **_: make_panel(1, 1, seed=seed or 0),
            estimator_kwargs=dict(outcome="y", unit="unit", time="t", treatment="on"),
            n_simulations=3,
            seed=1,
            progress=False,
        )


def test_design_diagnosis_counts_withheld_fits_as_non_finite():
    adapter = _PlaceboFit(DifferenceInDifferences(cluster="unit"))
    kwargs = dict(outcome="y", treatment="d", post="post")
    adapter.fit(make_panel(5, 5), **kwargs)
    with pytest.warns(UserWarning, match="single"):
        with pytest.raises(ValueError, match="inference withheld"):
            adapter.fit(make_panel(1, 5), **kwargs)
    assert (adapter.n_nan, adapter.n_raised, adapter.n_fits) == (1, 0, 2)
    assert "1 with non-finite inference (1 x inference withheld: the treated" in _lost_message(
        adapter
    )


@pytest.mark.filterwarnings("ignore")
def test_reports_say_that_inference_is_unavailable():
    text = BusinessReport(twfe(make_panel(1, 12))).full_report()
    assert "inference unavailable" in text


# --------------------------------------------------------------------------------------
# The rule against identification without each unit
# --------------------------------------------------------------------------------------


def dummies(codes):
    return (np.asarray(codes)[:, None] == np.unique(codes)).astype(float)


def identified(X, column):
    """Whether the coefficient of ``column`` is identified: it is not spanned by the rest."""
    if not len(X):
        return False
    rest = np.delete(X, column, axis=1)
    fitted = rest @ np.linalg.lstsq(rest, X[:, column], rcond=None)[0]
    return bool(np.abs(X[:, column] - fitted).max() > 1e-8)


def lost_without_a_unit(X, column, unit, used):
    return any(not identified(X[used & (unit != k)], column) for k in np.unique(unit[used]))


@pytest.mark.parametrize("missing", ["none", "baseline", "target"])
def test_static_rule_is_identification_without_each_unit(missing):
    rng = np.random.default_rng(8)
    seen = set()
    for _ in range(150):
        n_treated, n_comparison = rng.integers(1, 5, size=2)
        df = make_panel(n_treated, n_comparison, periods=4, start=2)
        if missing != "none":
            hit = rng.random(n_treated + n_comparison) < 0.4
            df = df[~(hit[df.unit] & (df.post == int(missing == "target")))]
        weights = np.where(rng.random(n_treated + n_comparison) < 0.15, 0.0, 1.0)[df.unit]
        used, unit = weights > 0, df.unit.to_numpy()
        effect = (df.d * df.post).to_numpy(dtype=float)
        X = np.column_stack([effect, dummies(unit), dummies(df.post)])
        if not identified(X[used], 0):
            continue
        rule = two_by_two(
            df.d.to_numpy(),
            df.post.to_numpy(),
            {"unit": unit},
            weights=weights,
            unit_effects=unit,
        )
        expected = lost_without_a_unit(X, 0, unit, used)
        assert bool(rule.withheld) == expected
        seen.add(expected)
    assert seen == {True, False}


def event_rule_and_truth(df, period, reference):
    unit, t, d = (df[c].to_numpy() for c in ("unit", "t", "d"))
    others = [p for p in np.unique(t) if p != reference]
    if period not in others:
        return None
    X = np.column_stack(
        [*((d * (t == p)).astype(float) for p in others), dummies(unit), dummies(t)]
    )
    column = others.index(period)
    every = np.ones(len(df), dtype=bool)
    if not identified(X, column):
        return None
    lone = LoneSides(d == 1, {"unit": unit}, unit_effects=unit)
    rule = lone.check(period, t == period, t != period, reference=t == reference)
    return rule, lost_without_a_unit(X, column, unit, every)


def test_event_time_rule_where_the_target_or_the_baseline_is_missing():
    rng = np.random.default_rng(9)
    seen = set()
    for i in range(120):
        n_treated, n_comparison = rng.integers(1, 5, size=2)
        df = make_panel(n_treated, n_comparison, periods=4, start=2)
        gone = 3 if i % 2 else 1  # the target or the reference period
        hit = rng.random(n_treated + n_comparison) < 0.4
        both = event_rule_and_truth(df[~(hit[df.unit] & (df.t == gone))], 3, 1)
        if both is not None:
            rule, truth = both
            assert rule or not truth
            seen.add(both)
    assert {(True, True), (False, False)} <= seen


def test_known_limit_units_that_alone_link_periods():
    """On panels with random gaps the rule can miss a unit that links two periods."""
    rng = np.random.default_rng(10)
    pairs = []
    for _ in range(300):
        df = make_panel(*rng.integers(2, 6, size=2), periods=5, start=3)
        both = event_rule_and_truth(df[rng.random(len(df)) < 0.75], 4, 2)
        if both is not None:
            pairs.append(both)
    rule, truth = np.array(pairs).T
    missed = (truth & ~rule).sum() / truth.sum()
    assert 0 < missed < 0.25


def test_placebo_tests_tell_the_fit_what_the_units_are():
    """One treated unit with several rows on each side of every date."""
    from diff_diff import diagnostics as d

    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        [(u, t, int(u == 0)) for u in range(13) for t in range(9)], columns=["u", "t", "tr"]
    )
    data["y"] = rng.normal(size=13)[data["u"]] + rng.normal(size=len(data))
    data.loc[(data["u"] == 0) & (data["t"] >= 3), "y"] += 4.0
    roles = dict(outcome="y", treatment="tr", time="t", post_periods=[6, 7, 8])
    timing = dict(fake_treatment_period=3, **roles)
    group = dict(outcome="y", time="t", unit="u", post_periods=[3, 4, 5, 6, 7, 8])
    for run in (
        lambda: d.placebo_timing_test(data, unit="u", **timing),
        lambda: d.run_placebo_test(data, unit="u", test_type="fake_timing", **timing),
        lambda: d.placebo_group_test(data, fake_treated_units=[0], **group),
    ):
        with pytest.warns(UserWarning, match="treated side .* single"):
            result = run()
        assert np.isfinite(result.placebo_effect) and not result.is_significant
        assert np.isnan([result.se, result.t_stat, result.p_value, *result.conf_int]).all()
        assert "Inference is undefined" in result.summary()
    with pytest.warns(UserWarning, match="treated side .* single"):
        every = d.run_all_placebo_tests(
            data, unit="u", pre_periods=[0, 3], n_permutations=19, seed=1, **roles
        )
    assert np.isnan(every["fake_timing_3"].p_value)
    # The permutation test is made for this case: only the SE of the original fit is withheld.
    assert np.isfinite(every["permutation"].p_value)
    assert np.isnan(every["permutation"].original_se)
    # Several units on each side: the unit column changes nothing.
    data["tr"] = (data["u"] < 5).astype(int)
    plain = d.placebo_timing_test(data, **timing)
    named = d.placebo_timing_test(data, unit="u", **timing)
    assert plain.to_dict() == named.to_dict() and np.isfinite(plain.se)


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
@pytest.mark.parametrize("name", ["unit", "label"])
def test_the_unit_effect_is_known_by_its_groups_not_its_name(effects, name):
    """Five treated units, only one of them seen before and after."""
    rng = np.random.default_rng(3)
    rows = [(0, 0, 1), (0, 1, 1), (1, 0, 1), (2, 0, 1), (3, 1, 1), (4, 1, 1)]
    rows += [(u, t, 0) for u in range(5, 25) for t in (0, 1)]
    data = pd.DataFrame(rows, columns=["unit", "post", "tr"])
    data["label"] = "shop " + (90 - data["unit"]).astype(str)
    data["y"] = rng.normal(size=len(data))
    fit = DifferenceInDifferences(rank_deficient_action="silent").fit
    with pytest.warns(UserWarning, match="treated side .* single"):
        result = fit(data, "y", "tr", "post", unit="unit", **{effects: [name]})
    assert np.isfinite(result.att)
    assert_nan_inference(result.__dict__)


def test_simulate_power_asks_which_column_of_a_custom_generator_is_the_unit():
    def sales(seed=None, **_):  # independent customers; "unit" is the currency
        rng = np.random.default_rng(seed)
        data = pd.DataFrame({"treated": np.repeat([0, 1], 40), "post": np.tile([0, 1], 40)})
        data["outcome"] = rng.normal(size=80) + 2 * data["treated"] * data["post"]
        return data.assign(unit="USD", shop=np.where(data["treated"] == 1, 0, data.index + 1))

    def power(**estimator_kwargs):
        return simulate_power(
            DifferenceInDifferences(),
            data_generator=sales,
            estimator_kwargs=estimator_kwargs,
            n_simulations=5,
            seed=1,
            progress=False,
        )

    result = power()
    assert result.n_simulation_failures == 0 and result.power > 0.5
    with pytest.raises(RuntimeError, match="treated side rests on a single unit"):
        power(unit="shop")


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
@pytest.mark.parametrize("psu", ["shop", "local"])
@pytest.mark.parametrize("by_cluster", [False, True])
def test_the_unit_effect_is_matched_with_the_psus_of_the_design(effects, psu, by_cluster):
    """PSU labels that start again in every stratum describe the same design."""
    rng = np.random.default_rng(3)
    rows = [(0, 0, 1), (0, 1, 1), (1, 0, 1), (2, 0, 1), (3, 1, 1), (4, 1, 1)]
    rows += [(u, t, 0) for u in range(5, 25) for t in (0, 1)]
    data = pd.DataFrame(rows, columns=["shop", "post", "tr"])
    data["stratum"], data["local"], data["w"] = data["shop"] % 2, data["shop"] // 2, 1.0
    data["y"] = rng.normal(size=len(data))
    design = SurveyDesign(weights="w", strata="stratum", psu=None if by_cluster else psu, nest=True)
    did = DifferenceInDifferences(
        cluster=psu if by_cluster else None, rank_deficient_action="silent"
    )
    with pytest.warns(UserWarning, match="treated side .* single"):
        result = did.fit(data, "y", "tr", "post", survey_design=design, **{effects: ["shop"]})
    assert np.isfinite(result.att)
    assert_nan_inference(result.__dict__)


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
@pytest.mark.parametrize("switches_on", [False, True])
def test_places_that_leave_one_treated_unit_withhold_the_se(effects, switches_on):
    """Four of five treated units move from B to C when treatment starts: the effects of
    the places absorb them, and the unit that stays in A alone gives the estimate."""
    rows = [(u, t, 1, "A" if u == 0 else "BC"[t]) for u in range(5) for t in (0, 1)]
    rows += [(u, t, 0, "D") for u in range(5, 25) for t in (0, 1)]
    data = pd.DataFrame(rows, columns=["unit", "post", "tr", "place"])
    data["y"] = data["post"] * (-1.0) ** data["unit"] * (data["tr"] == 0)
    data.loc[data["unit"] == 0, "y"] = 4.0 * data["post"]
    if switches_on:
        data["tr"] *= data["post"]
    fit = DifferenceInDifferences(cluster="unit", rank_deficient_action="silent").fit
    if switches_on:  # the effect equals the group column: no ATT
        assert np.isnan(fit(data, "y", "tr", "post", unit="unit", **{effects: ["place"]}).att)
        return
    with pytest.warns(UserWarning, match="treated side .* single .* once the fixed effects"):
        result = fit(data, "y", "tr", "post", unit="unit", **{effects: ["place"]})
    assert result.att == pytest.approx(4.0)
    assert_nan_inference(result.__dict__)
    # A second treated unit that stays: the data show how the treated side varies.
    data.loc[data["unit"] == 1, "place"] = "A"
    assert np.isfinite(fit(data, "y", "tr", "post", unit="unit", **{effects: ["place"]}).se)


def test_the_check_with_fixed_effects_agrees_with_leaving_out_each_unit():
    rng = np.random.default_rng(1)
    seen = {True: 0, False: 0}
    for _ in range(400):
        n, places = int(rng.integers(5, 12)), int(rng.integers(2, 6))
        unit = np.repeat(np.arange(n), 3)
        data = pd.DataFrame({"unit": unit, "time": np.tile([0, 1, 2], n)})
        data["place"] = np.where(
            rng.random(3 * n) < 0.4, rng.integers(0, places, 3 * n), unit % places
        )
        data = data[rng.random(3 * n) < 0.7]
        treated = (data["unit"] < n // 2).to_numpy()
        post = (data["time"] > 0).to_numpy()
        labels = [data["place"], data["unit"]][: int(rng.integers(1, 3))]

        def identified(keep):
            columns = [treated[keep], post[keep]]
            columns += [c[keep] for x in labels for c in pd.get_dummies(x).to_numpy().T]
            others = np.column_stack([np.ones(keep.sum()), *columns]).astype(float)
            both = np.column_stack([others, (treated & post)[keep]])
            return np.linalg.matrix_rank(both) > np.linalg.matrix_rank(others)

        units = data["unit"].to_numpy()
        if not identified(np.ones(len(data), dtype=bool)):
            continue
        expected = any(not identified(units != u) for u in np.unique(units))
        lone = LoneSides(treated, {"unit": units})
        assert lone.check_effects("overall", treated, post, labels) == expected
        seen[expected] += 1
    assert min(seen.values()) > 20


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
def test_a_long_chain_of_places_does_not_hide_a_single_unit(effects):
    """Without the last unit the effect is a sum of place effects of size 1, 2, 4, ...:
    an iterative solve that stops early leaves a residual and looks identified."""
    rows = []

    def add(a, b, c, cells):
        rows.extend((len(rows), t, tr, a, b, c) for tr, t in cells)

    length, comparison = 18, ((0, 0), (0, 1), (1, 0))
    for i in range(1, length):
        add(i + 1, i, i, comparison)
    for i in range(1, length + 1):
        add(i, i, 0, comparison)
        add(i, 0, i, [(0, 1)])
    add(1, 0, 0, [(1, 1)] * 4)
    add(0, 0, 0, comparison * 4)
    data = pd.DataFrame(rows, columns=["unit", "post", "tr", "a", "b", "c"])
    data["unit"] = np.arange(len(data))
    last = {"unit": len(data), "post": [0, 1], "tr": 0, "a": 1, "b": 0, "c": 0}
    data = pd.concat([data, pd.DataFrame(last)], ignore_index=True)
    data["y"] = np.random.default_rng(0).normal(size=len(data))
    fit = DifferenceInDifferences(cluster="unit", rank_deficient_action="silent").fit
    with pytest.warns(UserWarning, match="comparison side .* single .* once the fixed effects"):
        result = fit(data, "y", "tr", "post", **{effects: ["a", "b", "c"]})
    assert np.isfinite(result.att)
    assert_nan_inference(result.__dict__)


@pytest.mark.parametrize("effects", ["absorb", "fixed_effects"])
@pytest.mark.parametrize("sampled", [False, True])
def test_only_sampled_rows_make_an_effect_rest_on_one_unit(effects, sampled):
    """The treated unit that stays in place A gives the estimate. Its rows there are in a
    fully enumerated stratum (or not); a third row of it, elsewhere, is always sampled."""
    rows = [(0, 0, 1, "A"), (0, 1, 1, "A"), (0, 1, 1, "Z")]
    rows += [(u, t, 1, "BC"[t]) for u in range(1, 5) for t in (0, 1)]
    rows += [(u, t, 0, "D") for u in range(5, 25) for t in (0, 1)]
    data = pd.DataFrame(rows, columns=["unit", "post", "tr", "place"])
    census = (data["unit"] == 0) & (data["place"] == "A") & (not sampled)
    data["stratum"], data["fpc"] = np.where(census, 1, 0), np.where(census, census.sum(), 9000)
    data["w"], data["y"] = 1.0, np.random.default_rng(2).normal(size=len(data))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = DifferenceInDifferences(rank_deficient_action="silent").fit(
            data,
            "y",
            "tr",
            "post",
            unit="unit",
            survey_design=SurveyDesign(weights="w", strata="stratum", fpc="fpc"),
            **{effects: ["place"]},
        )
    assert np.isfinite(result.att)
    assert np.isnan(result.se) == sampled
    assert any("treated side" in str(w.message) for w in caught) == sampled


# --------------------------------------------------------------------------------------
# WooldridgeDiD: every cell, and the averages that aggregate() forms later
# --------------------------------------------------------------------------------------

AGGREGATES = {
    "group": "group_effects",
    "calendar": "calendar_effects",
    "event_study": "event_study_effects",
}


def withheld_keys(rows):
    assert all(np.isfinite(row["effect" if "effect" in row else "att"]) for row in rows.values())
    for row in rows.values():
        nan = np.isnan([row["se"], row["t_stat"], row["p_value"], *row["conf_int"]])
        assert nan.all() or not nan.any()
    return {key for key, row in rows.items() if np.isnan(row["se"])}


@pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
def test_etwfe_withholds_the_cohort_of_one_unit_and_not_the_averages(control_group):
    df = staggered(n_never=12, n_early=1)
    result, told = fit_with_warnings(lambda d: etwfe(d, control_group=control_group), df)
    assert len(told) == 1 and "ATT(g=3, t=4)" in str(told[0].message)
    assert np.isfinite(result.se) and result._inference_withheld_reason is None
    assert withheld_keys(result.group_time_effects) == {
        cell for cell in result.group_time_effects if cell[0] == 3
    }
    # the covariance matrix behind the averages stays as computed
    assert np.isfinite(result._gt_vcov).all()
    expected = {"group": {3}, "calendar": {3, 4}, "event_study": {3, 4}}
    if control_group == "never_treated":  # placebo cells: event times -3 and -2 have both
        assert min(t - g for g, t in result.group_time_effects) == -5
    for kind, attribute in AGGREGATES.items():
        _, told = fit_with_warnings(lambda _: result.aggregate(kind), df)
        assert withheld_keys(getattr(result, attribute)) == expected[kind]
        assert len(told) == 1 and told[0].filename == __file__


@pytest.mark.parametrize("weights", ["cell", "cohort_share"])
def test_etwfe_simple_aggregate_stays_withheld_and_does_not_warn_again(weights):
    with pytest.warns(UserWarning, match="the overall ATT"):
        result = etwfe(make_panel(1, 12))
    _, told = fit_with_warnings(lambda _: result.aggregate("simple", weights=weights), None)
    assert not told
    assert np.isfinite(result.att) and np.isnan([result.se, result.p_value]).all()
    assert result._headline_se_withheld


def test_etwfe_comparison_side_is_judged_in_every_period():
    """Until period 5 the late cohort is compared with too; then only one unit is left."""
    df = staggered()
    with pytest.warns(UserWarning, match="overall ATT rests on a single unit in at least one"):
        result = etwfe(df)
    assert np.isnan(result.se)
    kept = {cell for cell in result.group_time_effects if cell[1] < 5}
    assert kept == {(3, 3), (3, 4)}
    assert withheld_keys(result.group_time_effects) == set(result.group_time_effects) - kept
    with pytest.warns(UserWarning, match="single unit"):
        never = etwfe(df, control_group="never_treated")
    assert withheld_keys(never.group_time_effects) == set(never.group_time_effects)


@pytest.mark.parametrize("n_bootstrap", [0, 20])
@pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
def test_etwfe_average_with_a_comparison_unit_seen_only_in_its_periods(control_group, n_bootstrap):
    """The only comparison unit of period 4 is seen in 4 and 5, both part of the averages."""
    df = make_panel(6, 12)
    alone = (df.unit == 6) & df.t.isin([4, 5])
    df = df[(df.d == 1) | alone | ((df.unit != 6) & (df.t != 4))]
    kw = dict(control_group=control_group, n_bootstrap=n_bootstrap, seed=1)
    result, told = fit_with_warnings(lambda d: etwfe(d, **kw), df)
    assert len(told) == 1 and "ATT(g=4, t=4) rests on a single unit" in str(told[0].message)
    assert "overall ATT rests on a single unit in at least one period" in str(told[0].message)
    assert np.isfinite(result.att)
    assert np.isnan([result.se, result.t_stat, result.p_value, *result.conf_int]).all()
    assert withheld_keys(result.group_time_effects) == {(4, 4)}
    with pytest.warns(UserWarning, match="group 4 rests on a single unit in at least one period"):
        result.aggregate("group")
    assert withheld_keys(result.group_effects) == {4}


@pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
def test_etwfe_periods_of_an_average_can_be_linked_through_each_other(control_group):
    """One comparison unit links period 4 with the baseline, but six link it through period 3."""
    seen = [(3, (1, 2, 3, 4))] * 10 + [(0, (1, 2, 3))] * 6 + [(0, (3, 4))] * 6 + [(0, (1, 2, 4))]
    rows = [(unit, t, g) for unit, (g, periods) in enumerate(seen) for t in periods]
    df = pd.DataFrame(rows, columns=["unit", "t", "g"])
    df["y"] = np.random.default_rng(0).normal(size=len(df))

    def fit(d):
        return etwfe(d, control_group=control_group)

    result, told = fit_with_warnings(fit, df)
    assert not told and all(np.isfinite(row).all() for row in rows_of(result))
    assert np.isfinite(result.aggregate("group").group_effects[3]["se"])
    left_out = [fit_with_warnings(fit, df[df.unit != u])[0].att for u in df.unit.unique()]
    assert np.isfinite(left_out).all()  # no single unit is needed
    # without the six there is only the one
    with pytest.warns(UserWarning, match="overall ATT rests on a single unit"):
        assert np.isnan(fit(df[(df.g > 0) | ~df.unit.isin(range(16, 22))]).se)


@pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
@pytest.mark.parametrize("n_seen", [1, 2])
def test_etwfe_one_comparison_unit_seen_before_treatment(method, n_seen):
    """The other ones compare the periods after treatment with each other only."""
    df = staggered(n_never=12, n_early=0, n_late=6)
    df = df[(df.g > 0) | (df.t >= 5) | (df.unit < n_seen)]
    if method != "ols":
        noise = np.random.default_rng(1).random(len(df))
        df["y"] = (noise < 0.5).astype(float) if method == "logit" else np.floor(4 * noise)
    result, told = fit_with_warnings(lambda d: etwfe(d, method=method), df)
    assert (len(told) == 1) == (n_seen == 1)
    tables = [result.group_time_effects] + [
        getattr(result.aggregate(kind), f"{name}_effects")
        for kind, name in [
            ("group", "group"),
            ("calendar", "calendar"),
            ("event_study", "event_study"),
        ]
    ]
    for table in tables:
        after = {k: row for k, row in table.items() if not row.get("is_reference")}
        assert withheld_keys(after) == (set(after) if n_seen == 1 else set())
    assert np.isnan(result.se) == (n_seen == 1)


def test_etwfe_one_comparison_unit_links_two_later_periods():
    """Late treated units reach their baseline through period 5, and period 6 through one unit."""
    seen = [(4, range(6))] * 3 + [(4, range(5, 8))] * 3
    seen += [(0, range(6))] * 5 + [(0, (5, 6))] + [(0, (6, 7))] * 6
    rows = [(unit, t, g) for unit, (g, periods) in enumerate(seen) for t in periods]
    df = pd.DataFrame(rows, columns=["unit", "t", "g"])
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    result, told = fit_with_warnings(etwfe, df)
    assert len(told) == 1
    assert withheld_keys(result.group_time_effects) == {(4, 6), (4, 7)}
    assert np.isnan(result.se) and np.isfinite(result.att)
    assert withheld_keys(result.aggregate("event_study").event_study_effects) == {2, 3}
    with pytest.warns(UserWarning, match="at least one period"):
        assert np.isnan(etwfe(df, n_bootstrap=20, seed=1).se)
    second = df[df.unit == 11].assign(unit=99, y=[0.3, -0.4])
    result, told = fit_with_warnings(etwfe, pd.concat([df, second]))
    assert not told and withheld_keys(result.group_time_effects) == set()


@pytest.mark.parametrize("fit", [dict(cluster="c"), dict(survey_design=True)])
def test_etwfe_cluster_with_the_links_of_both_sides(fit):
    """Period 1 and 2 are linked by one treated and one comparison unit of the same cluster."""
    seen = [(3, (1, 3))] * 8 + [(0, (2, 3))] * 8 + [(3, (2, 3)), (0, (1, 3))]
    rows = [(unit, t, g) for unit, (g, periods) in enumerate(seen) for t in periods]
    df = pd.DataFrame(rows, columns=["unit", "t", "g"]).assign(w=1.0)
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    df["c"] = df.unit.clip(upper=16)

    def run(data, **kw):
        if "cluster" in fit:
            return etwfe(data, cluster="c", **kw)
        return etwfe(data, dict(survey_design=SurveyDesign(weights="w", psu="c")), **kw)

    result, told = fit_with_warnings(run, df)
    assert len(told) == 1 and "treated and comparison side" in str(told[0].message)
    assert np.isnan(result.se) and np.isfinite(result.att)
    assert withheld_keys(result.group_time_effects) == {(3, 3)}
    for kind in ("group", "event_study"):
        result.aggregate(kind)
    assert withheld_keys(result.group_effects) == {3}
    assert withheld_keys(result.event_study_effects) == {0}
    if "cluster" in fit:
        with pytest.warns(UserWarning, match="treated and comparison side"):
            assert np.isnan(run(df, n_bootstrap=20, seed=1).se)
    # the same two units in clusters of their own
    result, told = fit_with_warnings(run, df.assign(c=df.unit))
    assert not told and np.isfinite(result.se)


def test_lwdid_names_a_one_unit_cell_whose_outcome_has_no_noise():
    df = make_panel(4, 12)
    df["y"] = np.where(df.t < df.t[df.post == 1].min(), df.unit, df.y)
    first = df.t.min()
    df = df[(df.d == 0) | (df.unit == 0) | (df.t != first)]
    result, told = fit_with_warnings(lwdid, df)
    cells = result.cohort_time_effects
    lone = {k for k, v in cells.items() if np.isfinite(v["att"]) and v["n_treated"] == 1}
    assert lone
    for key in lone:
        assert np.isnan(cells[key]["se"]) and str(key[1]) in str(told[0].message)


@pytest.mark.parametrize("sampled_link", [False, True])
def test_etwfe_link_of_a_unit_with_fixed_and_sampled_rows(sampled_link):
    """Only the rows that the design samples can be missing in another sample."""
    seen = [(4, range(6))] * 3 + [(4, range(5, 8))] * 3
    seen += [(0, range(6))] * 5 + [(0, (4, 5, 6))] + [(0, (6, 7))] * 6
    rows = [(unit, t, g) for unit, (g, periods) in enumerate(seen) for t in periods]
    df = pd.DataFrame(rows, columns=["unit", "t", "g"]).assign(w=1.0)
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    census = (df.unit == 11) & (df.t > 4)
    df["s"], df["size"] = census.astype(int), np.where(census, census.sum(), 1e6)
    if sampled_link:
        df["s"], df["size"] = 0, 1e6
    design = SurveyDesign(weights="w", strata="s", fpc="size")
    result, told = fit_with_warnings(lambda d: etwfe(d, dict(survey_design=design)), df)
    withheld = withheld_keys(result.group_time_effects)
    assert withheld == ({(4, 6), (4, 7)} if sampled_link else set())
    assert len(told) == sampled_link and np.isfinite(result.se) != sampled_link


@pytest.mark.parametrize("left_out", [False, True])
@pytest.mark.parametrize("kind", ["unit", "pair of units", "row", "mover"])
def test_links_against_the_rank_of_the_design(kind, left_out):
    """Leave out every label in turn and ask the least-squares design for each cell. Labels that
    the variance leaves out go too. Where a cell is lost without them alone, they go on one side
    at a time, so that the loss counts for the side whose rows cause it."""
    from diff_diff.survey import LEFT_OUT, SAMPLED

    def identified(group, mean, cell, period, n):
        if not len(group):
            return False
        design = np.zeros((len(group), group.max() + 1 + n))
        design[np.arange(len(group)), group] = 1
        design[np.arange(len(group)), group.max() + 1 + mean] = 1
        effect = np.zeros(design.shape[1])
        effect[group.max() + 1 + cell], effect[group.max() + 1 + period] = 1, -1
        solved = np.linalg.lstsq(design.T, effect, rcond=None)[0]
        return np.abs(design.T @ solved - effect).max() < 1e-8

    found, checked = 0, 0
    for draw in range(60):
        rng = np.random.default_rng([ord(kind[0]), draw])
        cohort_of = np.repeat([0, 2, 3], rng.integers(1, 5, 3))
        n, t = len(cohort_of), 5
        unit, period = np.repeat(np.arange(n), t), np.tile(np.arange(t), n)
        seen = rng.random(n * t) < rng.choice([0.4, 0.6, 0.9])
        unit, period = unit[seen], period[seen]
        cohort = cohort_of[unit]
        treated = (cohort > 0) & (period >= cohort)
        mean = np.where(treated, t + 5 * (cohort == 3) + period, period)
        group = unit if draw % 3 else cohort
        label = {
            "unit": unit,
            "pair of units": unit // 2,
            "row": np.arange(len(unit)),
            "mover": rng.integers(0, 4, len(unit)),
        }[kind]
        out = np.zeros(len(unit), dtype=bool)
        if left_out:
            out = np.isin(label, [x for x in np.unique(label) if rng.random() < 0.3])
        status = np.where(out, LEFT_OUT, SAMPLED)
        sides = LoneSides(cohort > 0, {"x": label}, unit_effects=group, status=status)
        links = sides.links(mean, cohort, 3 * t)
        for cell in np.unique(mean[treated]):
            g, at = (3 if cell >= 2 * t else 2), cell % t
            whole = identified(group, mean, cell, at, 3 * t)
            assert links.identified(cell, at) == whole
            rest = identified(group[~out], mean[~out], cell, at, 3 * t)
            alone: set = set()
            for side, spared in (
                ("treated", cohort != g),
                ("comparison", cohort == g),
                ("treated and comparison", np.zeros(len(cohort), dtype=bool)),
            ):
                needed = [
                    x
                    for x in [*np.unique(label[~out]), *([-1] if out.any() else [])]
                    for left in [((label != x) & ~out | spared) & ~(out & rest)]
                    if whole and not identified(group[left], mean[left], cell, at, 3 * t)
                ]
                # The check numbers the labels as they come, and -1 are only those left out
                codes = {**dict(enumerate(pd.unique(label))), -1: -1}
                if side == "treated and comparison":
                    needed = [x for x in needed if x not in alone]
                told = {codes[c] for _, c in links.needed(side, cell, at, g)}
                # A cell that is lost without the left-out labels alone is lost with any other
                # one gone as well. The check names only those that another cell may need.
                assert told <= set(needed) if -1 in told & set(needed) else told == set(needed)
                alone |= set(needed)
                found, checked = found + bool(needed), checked + 1
    assert found > 20 and checked - found > 20


def test_etwfe_event_time_with_a_comparison_unit_seen_only_in_its_periods():
    """Event time 0 averages periods 3 and 5; the only comparison unit of 3 is seen in both."""
    df = staggered(n_never=12, n_early=5, n_late=5)
    df["state"] = df.unit
    alone = (df.unit == 0) & df.t.isin([3, 5])
    df = df[((df.g > 0) & ~((df.g == 5) & (df.t == 3))) | alone | ((df.unit > 0) & (df.t != 3))]
    for fit in (None, dict(survey_design=SurveyDesign(weights="w", psu="state"))):
        with pytest.warns(UserWarning, match=r"ATT\(g=3, t=3\)"):
            result = etwfe(df, fit)
        assert withheld_keys(result.group_time_effects) == {(3, 3)}
        with pytest.warns(UserWarning, match="event time 0"):
            result.aggregate("event_study")
        assert withheld_keys(result.event_study_effects) == {0}


def test_etwfe_anticipation_cells_are_no_baseline():
    """Two treated units, one of them first seen in the anticipation period."""
    df = make_panel(2, 12)
    df = df[~((df.unit == 1) & (df.t < 3))]
    assert np.isfinite(etwfe(df).se)
    with pytest.warns(UserWarning, match="treated side .* single unit"):
        assert np.isnan(etwfe(df, anticipation=1).se)


@pytest.mark.parametrize("method", ["ols", "poisson"])
def test_etwfe_units_without_a_baseline_row(method):
    """Unit effects absorb them; the cohort effects of a Poisson fit do not."""
    df = make_panel(5, 12)
    df = df[~((df.d == 1) & (df.unit > 0) & (df.post == 0))].assign(y=lambda x: np.exp(x.y))
    df = pd.concat([df, df[(df.d == 1) & (df.unit == 0)].assign(unit=99)])
    seen_twice = etwfe(df, method=method)
    assert np.isfinite(seen_twice.se)
    df = df[df.unit != 99]
    with pytest.warns(UserWarning, match="treated side"):
        # one unit has all baseline rows of the cohort, with either kind of effect
        assert np.isnan(etwfe(df, method=method).se)
    # two units in the last period, one without a baseline: it is linked to that by the others
    # in the periods before, so the effect does not need either
    late = make_panel(5, 12).assign(y=lambda x: np.exp(x.y))
    late = late[
        ~((late.unit == 0) & (late.t < 4)) & ~((late.d == 1) & (late.unit > 1) & (late.t == 6))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cells = etwfe(late, method=method).group_time_effects
    assert np.isfinite(cells[(4, 6)]["se"])
    late = late[(late.unit != 1) | (late.t < 6)]
    with pytest.warns(UserWarning, match="treated side"):
        cells = etwfe(late, method=method).group_time_effects
    assert np.isnan(cells[(4, 6)]["se"])


@pytest.mark.parametrize("control_group", ["not_yet_treated", "never_treated"])
@pytest.mark.parametrize("others, withheld", [(0, True), (1, False)])
def test_etwfe_one_treated_unit_links_the_later_periods(control_group, others, withheld):
    """Ten treated units leave after period 2 and ten enter in 3; one is seen in both."""
    seen = [(0, (1, 2, 3, 4))] * 20 + [(2, (1, 2))] * 10 + [(2, (3, 4))] * 10
    seen += [(2, (2, 3))] + [(2, (1, 2, 3, 4))] * others
    rows = [(unit, t, g) for unit, (g, periods) in enumerate(seen) for t in periods]
    df = pd.DataFrame(rows, columns=["unit", "t", "g"])
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    result, told = fit_with_warnings(lambda d: etwfe(d, control_group=control_group), df)
    assert len(told) == withheld and np.isfinite(result.se)  # the overall effect has period 2
    assert withheld_keys(result.group_time_effects) == ({(2, 3), (2, 4)} if withheld else set())


def test_etwfe_each_cohort_has_its_own_reference_period():
    """Never treated: all units at the late cohort's reference, one at the early one's."""
    df = staggered(n_never=6, n_early=5)
    df = df[~((df.g == 0) & (df.unit > 0) & (df.t == 2))]
    with pytest.warns(UserWarning, match="comparison side"):
        result = etwfe(df, control_group="never_treated")
    assert withheld_keys(result.group_time_effects) == {
        cell for cell in result.group_time_effects if cell[0] == 3 or cell == (5, 2)
    }
    assert np.isnan(result.se)  # it averages the early cohort's effects too
    with pytest.warns(UserWarning, match="group 3 "):
        result.aggregate("group")
    assert withheld_keys(result.group_effects) == {3}


def test_etwfe_survey_designs():
    df = make_panel(6, 12)
    df["psu"] = np.where(df.d == 1, 0, df.unit)
    with pytest.warns(UserWarning, match=r"single sampled cluster \(PSU\)"):
        assert np.isnan(etwfe(df, dict(survey_design=SurveyDesign(weights="w", psu="psu"))).se)
    # the treated PSU is all of its stratum: nothing about it was sampled
    df["stratum"], df["fpc"] = df.d, np.where(df.d == 1, 1, 10_000)
    census = SurveyDesign(weights="w", strata="stratum", psu="psu", fpc="fpc")
    result, told = fit_with_warnings(lambda d: etwfe(d, dict(survey_design=census)), df)
    assert not told and np.isfinite(result.se)
    # five of the six treated units have no weight; OLS refuses units without any
    df["w"] = np.where((df.d == 1) & (df.unit > 0), 0.0, 1.0)
    with pytest.warns(UserWarning, match="treated side .* single unit"):
        design = SurveyDesign(weights="w")
        result = etwfe(df.assign(y=np.exp(df.y)), dict(survey_design=design), method="poisson")
    assert np.isnan(result.se)


def test_etwfe_conley_with_one_cluster_label_for_all_rows():
    result, told = fit_with_warnings(lambda d: etwfe(d, cluster="one", **CONLEY), make_panel(6, 12))
    assert not told and np.isfinite(result.se)


def test_etwfe_estimate_withheld_for_rounding_is_named_once():
    df = make_panel(1, 12)
    df["y"] = 1.0 * df.unit + df.t + df.on
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = etwfe(df)
    assert np.isnan(result.se)
    named = [w for w in caught if "the overall ATT" in str(w.message)]
    assert len(named) <= 1


def test_etwfe_results_from_older_pickles_are_not_checked():
    with pytest.warns(UserWarning, match="treated side"):
        result = etwfe(make_panel(1, 12))
    again = pickle.loads(pickle.dumps(result))
    with pytest.warns(UserWarning, match="group 4 rests on a single unit"):
        again.aggregate("group")
    state = dict(result.__dict__)
    del state["_lone_sides"]
    old = object.__new__(type(result))
    old.__setstate__(state)
    assert np.isfinite(old.aggregate("group").group_effects[4]["se"])


def test_looking_at_two_units_of_a_kind_changes_nothing(monkeypatch):
    """The shortcut for large panels against all rows, on panels with gaps."""
    import diff_diff.wooldridge as module

    def outcome(df, **kw):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return etwfe(df, **kw)._lone_sides
        except ValueError as refused:
            return str(refused)

    found, kept = 0, 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        df = staggered(*rng.integers(1, 6, size=3))
        df = df[rng.random(len(df)) < 0.9].reset_index(drop=True)
        df["state"] = df.unit // 3
        kw = dict(
            cluster=[None, "state"][seed % 2],
            control_group=["not_yet_treated", "never_treated"][seed // 2 % 2],
        )
        short = outcome(df, **kw)
        with monkeypatch.context() as patch:
            patch.setattr(module, "enough_rows", lambda unit, *_: np.arange(len(unit)))
            assert outcome(df, **kw) == short
        found += isinstance(short, dict) and bool(short)
        kept += short == {}
    assert found >= 5 and kept >= 1
    df = staggered(50, 50, 50)
    rows = module.enough_rows(df.unit.to_numpy(), [df.g, df.t])
    assert df.iloc[rows].groupby("g").unit.nunique().tolist() == [2, 2, 2]


# --------------------------------------------------------------------------------------
# LWDiD: cross-sections with one row per unit
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("rolling", ["demean", "detrend", "demeanq", "detrendq"])
@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
def test_lwdid_methods_and_transformations(method, rolling):
    df = make_panel(2, 14, periods=14, start=10)
    covariates = None if method == "reg" else dict(covariates=["x0"])
    df["x0"] = np.random.default_rng(5).normal(size=16)[df.unit]
    kw = dict(estimation_method=method, rolling=rolling, common=True, pscore_trim=0.01)
    two, told = fit_with_warnings(lambda d: lwdid(d, covariates, **kw), df)
    assert not told and np.isfinite(two.se)
    with pytest.warns(UserWarning, match="treated side .* single unit"):
        one = lwdid(df[df.unit != 0], covariates, **kw)
    for effect, *inference in rows_of(one):
        assert np.isfinite(effect) and np.isnan(inference).all()


@pytest.mark.parametrize("side", GROUPS)
@pytest.mark.parametrize("common", [False, True])
def test_lwdid_classical_keeps_its_inference(common, side):
    """It takes the variance of a lone unit's arm from the other one."""
    df = make_panel(*GROUPS[side])
    result, told = fit_with_warnings(lambda d: lwdid(d, common=common, vcov_type="classical"), df)
    assert not told
    assert all(np.isfinite(row).all() for row in rows_of(result))
    bands = lwdid(df, common=False, vcov_type="classical", n_bootstrap=20, seed=1)
    assert np.isfinite(bands.se) and bands.cband_crit_value is not None
    # The unit bootstrap draws the lone unit every time, so it shows no variance of it.
    with pytest.warns(UserWarning, match="the overall ATT rests on a single unit"):
        boot = lwdid(df, common=True, vcov_type="classical", n_bootstrap=20, seed=1)
    assert np.isnan(boot.se) and boot._headline_se_withheld
    assert boot.att == pytest.approx(result.att)
    assert all(np.isfinite(row["se"]) for row in boot.event_study_effects.values())


def test_lwdid_classical_averages_need_the_same_units_in_every_cell():
    """The lone unit's residual is 0 in each cell, so only the others carry the covariance."""
    df = make_panel(1, 12)
    post = sorted(df.t[df.on == 1].unique())
    gap = df[~((df.unit == 5) & (df.t == post[0]))]
    with pytest.warns(UserWarning, match="same units in all of them") as told:
        result = lwdid(gap, vcov_type="classical")
    assert not any("Methods built for one treated unit" in str(w.message) for w in told)
    assert np.isnan(result.se) and result._headline_se_withheld
    assert withheld_keys(result.cohort_effects) == set(result.cohort_effects)
    assert withheld_keys(result.cohort_time_effects) == set()
    assert withheld_keys(result.event_study_effects) == set()  # one cell each
    assert result.att == pytest.approx(lwdid(gap, vcov_type="hc1").att)
    # a gap without a lone unit
    two = make_panel(2, 12)
    two = two[~((two.unit == 5) & (two.t == post[0]))]
    result, told = fit_with_warnings(lambda d: lwdid(d, vcov_type="classical"), two)
    assert not told and np.isfinite(result.se)


def test_lwdid_classical_cohort_whose_comparison_group_shrinks():
    kw = dict(vcov_type="classical")
    with pytest.warns(UserWarning, match="treated side of cohort 3 rests on a single unit"):
        result = lwdid(staggered(n_never=12, n_early=1), **kw)
    assert withheld_keys(result.cohort_effects) == {3}
    assert withheld_keys(result.cohort_time_effects) == set()
    assert np.isfinite(result.se) and result._inference_withheld_reason is None
    with pytest.warns(UserWarning, match="single unit in at least one cohort-time cell"):
        result = lwdid(staggered(), **kw)
    # the cells of the late cohort all have its units and the never-treated one
    assert np.isnan(result.se) and withheld_keys(result.cohort_effects) == {3}
    assert withheld_keys(result.cohort_time_effects) == set()


def test_lwdid_classical_overall_effect_from_one_regression():
    """With never-treated controls it is the t test of one row per unit, gaps or not."""
    df = make_panel(1, 12)
    df = df[~((df.unit == 5) & (df.t == df.t.max()))]
    with pytest.warns(UserWarning, match="same units in all of them"):
        result = lwdid(df, vcov_type="classical", control_group="never_treated")
    assert withheld_keys(result.cohort_effects) == set(result.cohort_effects)
    assert result._inference_withheld_reason is None and not result._headline_se_withheld
    start = df.t[df.on == 1].min()
    after = df[df.t >= start].groupby("unit").y.mean()
    change = after - df[df.t < start].groupby("unit").y.mean()
    lone = df.groupby("unit").on.max() == 1
    controls = change[~lone]
    assert result.att == pytest.approx(change[lone].iloc[0] - controls.mean())
    assert result.se == pytest.approx(controls.std() * np.sqrt(1 + 1 / len(controls)))
    assert result.df_inference == len(controls) - 1
    # a unit that this regression has to drop: the overall ATT is an average again
    dropped = df[~((df.unit == 6) & (df.t >= start))]
    with pytest.warns(UserWarning, match="has to be dropped"):
        result = lwdid(dropped, vcov_type="classical", control_group="never_treated")
    assert np.isnan(result.se) and result._headline_se_withheld
    assert np.isfinite(result.att_tau_omega_complete_case)
    # no comparison unit serves both cohorts, so that regression has no estimate
    df = staggered(n_never=8, n_early=3, n_late=3)
    df = df[(df.g > 0) | (df.t <= 4) & (df.unit % 2 == 0) | (df.t >= 3) & (df.unit % 2 == 1)]
    with pytest.warns(UserWarning, match="composite cannot be estimated"):
        result = lwdid(df, vcov_type="classical", control_group="never_treated")
    assert np.isfinite(result.att) and result.att_tau_omega_complete_case is None


@pytest.mark.parametrize("vcov_type", ["hc2", "hc3"])
def test_lwdid_hc2_and_hc3_have_their_own_reason(vcov_type):
    """A lone unit has leverage 1, so these are undefined already, and so is any average."""
    result, told = fit_with_warnings(
        lambda d: lwdid(d, vcov_type=vcov_type), staggered(n_never=12, n_early=1)
    )
    assert not told
    assert np.isnan(result.se) and np.isfinite(result.cohort_effects[5]["se"])


def test_lwdid_withholds_the_cohort_of_one_unit_and_not_the_averages():
    df = staggered(n_never=12, n_early=1)
    result, told = fit_with_warnings(lwdid, df)
    assert len(told) == 1
    assert np.isfinite(result.se) and result._inference_withheld_reason is None
    assert withheld_keys(result.cohort_effects) == {3}
    assert withheld_keys(result.event_study_effects) == {3, 4}
    assert withheld_keys(result.cohort_time_effects) == {
        cell for cell in result.cohort_time_effects if cell[0] == 3
    }
    # the average has the variance of a sum of influence functions, computed by hand
    late = df[df.g != 3]
    alone = lwdid(late)
    assert result.cohort_effects[5]["att"] == pytest.approx(alone.att)
    assert set(result.event_study_vcov_index) == set(result.event_study_effects) - {3, 4}


def test_lwdid_one_cell_with_a_single_comparison_unit_withholds_its_averages():
    with pytest.warns(UserWarning, match="single unit in at least one cohort-time cell"):
        result = lwdid(staggered(), n_bootstrap=20, seed=1)
    assert np.isnan(result.se)
    assert withheld_keys(result.cohort_effects) == {3, 5}
    kept = set(result.cohort_time_effects) - withheld_keys(result.cohort_time_effects)
    assert kept == {(3, t) for t in (0, 1, 3, 4)}
    for row in result.event_study_effects.values():
        assert np.isfinite(row["se"]) == ("cband_conf_int" in row)


@pytest.mark.parametrize("split", [False, True])
def test_lwdid_pools_the_treated_clusters_of_an_average(split):
    """Each cohort is one state. Two states make an average, one state does not."""
    df = staggered(n_never=12, n_early=4, n_late=4)
    df["state"] = np.where(df.g == 0, df.unit, 90 + (df.g == 5) * split)
    with pytest.warns(UserWarning, match="treated side of .* single 'state' cluster"):
        result = lwdid(df, cluster="state")
    assert withheld_keys(result.cohort_effects) == {3, 5}
    assert np.isfinite(result.se) == split
    assert np.isfinite(result.event_study_effects[0]["se"]) == split
    assert np.isnan(result.event_study_effects[4]["se"])


@pytest.mark.parametrize("cluster", [None, "state"])
def test_lwdid_covariance_of_a_withheld_fit(cluster):
    df = make_panel(1, 12)
    df["state"] = df.unit
    with pytest.warns(UserWarning, match="treated side of the overall ATT"):
        assert np.isnan(lwdid(df, common=True, cluster=cluster).vcov).all()
    analytical = lwdid(df, common=True, vcov_type="classical")
    with pytest.warns(UserWarning, match="treated side of the overall ATT"):
        boot = lwdid(df, common=True, vcov_type="classical", n_bootstrap=20, seed=1)
    np.testing.assert_array_equal(boot.vcov, analytical.vcov)
    assert np.isfinite(boot.vcov).all()


def test_lwdid_event_periods_of_a_fit_without_a_headline_are_named():
    """No unit is seen in all periods after treatment, so only the event periods are left."""
    df = make_panel(2, 12)
    post = sorted(df.t[df.on == 1].unique())
    df = df[(df.t < post[0]) | (df.t.isin(post[::2]) == (df.unit % 2 == 0))]
    result, told = fit_with_warnings(lambda d: lwdid(d, common=True), df)
    assert np.isnan(result.att) and len(told) == 1 and "event time 0" in str(told[0])
    assert withheld_keys(result.event_study_effects) == set(result.event_study_effects)


def test_lwdid_event_periods_have_samples_of_their_own():
    df = make_panel(6, 12)
    df = df[~((df.d == 1) & (df.unit > 0) & (df.t == 6))]
    result = None
    with pytest.warns(UserWarning, match="event time 2"):
        result = lwdid(df, common=False, n_bootstrap=20, seed=1)
    assert withheld_keys(result.event_study_effects) == {2}
    assert "cband_conf_int" not in result.event_study_effects[2]
    assert "cband_conf_int" in result.event_study_effects[1]
    assert np.isfinite(result.se)


def test_lwdid_matching_gives_no_second_reason():
    df = make_panel(1, 12)
    df["x0"] = np.random.default_rng(5).normal(size=13)[df.unit]
    result, told = fit_with_warnings(
        lambda d: lwdid(d, dict(covariates=["x0"]), estimation_method="psm"), df
    )
    assert not told and np.isnan(result.se)


@pytest.mark.parametrize("side", GROUPS)
def test_lwdid_wild_cluster_bootstrap(side):
    """One cluster of several units on a side, by either way to the bootstrap."""
    n_treated, n_comparison = GROUPS[side]
    df = make_panel(4 * n_treated, 4 * n_comparison)
    df["state"] = df.unit // 4
    with pytest.warns(UserWarning, match="single 'state' cluster"):
        fit = lwdid(df, common=True, cluster="state")
    with pytest.warns(UserWarning, match=f"{side} side of the ATT rests on"):
        boot = fit.wild_cluster_bootstrap(n_bootstrap=99, seed=1)
    spec = fit._replay_spec
    with pytest.warns(UserWarning, match=f"{side} side of the ATT rests on"):
        direct = wild_cluster_bootstrap(spec["y"], spec["treatment"], spec["cluster_ids"])
    for result in (boot, direct):
        assert result.att == pytest.approx(fit.att) and result.n_bootstrap == 0
        assert np.isnan([result.se, result.p_value, result.ci_lower, result.ci_upper]).all()
    # a randomization test needs no variance of the lone unit
    assert 0 < lwdid_one_unit(side).randomization_test(n_reps=99, seed=1).pvalue <= 1


def lwdid_one_unit(side):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lwdid(make_panel(*GROUPS[side]), common=True)


# --------------------------------------------------------------------------------------
# What reads these two estimators
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fit", [etwfe, lwdid, edid])
def test_reports_and_serialization_of_staggered_fits(fit):
    with pytest.warns(UserWarning, match="treated side"):
        result = fit(make_panel(1, 12))
    assert result._inference_withheld_reason == "the treated side rests on a single unit"
    row = result.to_dict()
    assert np.isfinite(row["att"]) and np.isnan([row["se"], row["p_value"]]).all()
    assert np.isnan(pickle.loads(pickle.dumps(result)).se)
    assert isinstance(result.summary(), str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = BusinessReport(result).summary().lower()
    assert "statistically significant" not in text


@pytest.mark.parametrize("noise", [True, False])
@pytest.mark.parametrize(
    "estimator",
    [WooldridgeDiD(), LWDiD(), LWDiD(vcov_type="hc3"), EfficientDiD()],
    ids=["etwfe", "hc1", "hc3", "edid"],
)
@pytest.mark.parametrize("common", [True, False])
def test_simulate_power_counts_no_fit_without_inference(estimator, noise, common):
    """Also when the SE is NaN for another reason first: rounding or leverage 1."""

    def panels(n_units, n_periods, seed=None, **_):
        df = make_panel(1, n_units - 1, periods=n_periods, start=3, seed=seed)
        return df if noise else df.assign(y=1.0 * df.unit + df.t + df.on)

    args = dict(outcome="y", unit="unit", time="t")
    if isinstance(estimator, LWDiD):
        args["treatment"] = "on"
    elif common:
        pytest.skip("this estimator always takes first_treat")
    if not common:
        args["first_treat"] = "g"
    kw = dict(n_units=10, n_periods=5, n_simulations=4, seed=1, progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="single unit"):
            simulate_power(estimator, data_generator=panels, estimator_kwargs=args, **kw)


@pytest.mark.parametrize("n_bootstrap", [0, 20])
@pytest.mark.parametrize("common", [True, False])
def test_simulate_power_when_one_cluster_is_left(common, n_bootstrap):
    """Several units on both sides. The other clusters are not observed in the periods of
    the estimate (common timing) or of one of its cells."""

    def panels(n_units, n_periods, seed=None, **_):
        if common:
            df = make_panel(4, 8, periods=6, seed=seed)
            df["state"] = np.where(df.unit % 4 < 3, 0, 1)
            return df[(df.state == 0) | (df.t < 4)]
        df = staggered(n_never=12, n_early=4, n_late=4)
        df["state"] = df.unit % 4
        return df[(df.state == 0) | (df.t != 3)]

    args = dict(outcome="y", unit="unit", time="t", treatment="on")
    if not common:
        args["first_treat"] = "g"
    kw = dict(n_units=10, n_periods=5, n_simulations=2, seed=1, progress=False)
    estimator = LWDiD(cluster="state", n_bootstrap=n_bootstrap, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="single 'state' cluster"):
            simulate_power(estimator, data_generator=panels, estimator_kwargs=args, **kw)


def test_lwdid_without_noise_still_says_why():
    df = make_panel(1, 9)
    with pytest.warns(UserWarning, match="treated side of the overall ATT rests on a single unit"):
        assert np.isnan(lwdid(df.assign(y=1.0 * df.unit + df.t + df.on), common=True).se)


def test_lwdid_classical_multiplier_bootstrap_covers_the_event_periods_only():
    df = make_panel(1, 12)
    plain, drawn = (
        lwdid(df, vcov_type="classical", **kw) for kw in ({}, dict(n_bootstrap=99, seed=1))
    )

    def inference(row):
        return [row["se"], row["p_value"], *row["conf_int"]]

    assert (drawn.att, drawn.se, drawn.p_value) == (plain.att, plain.se, plain.p_value)
    assert drawn.conf_int == plain.conf_int
    assert plain.cohort_time_effects
    for key, cell in plain.cohort_time_effects.items():
        np.testing.assert_array_equal(inference(drawn.cohort_time_effects[key]), inference(cell))
    eligible = [e for e, row in plain.event_study_effects.items() if np.isfinite(row["se"])]
    assert eligible
    for event in eligible:
        row = drawn.event_study_effects[event]
        assert np.isfinite(inference(row)).all() and np.isfinite(row["cband_conf_int"]).all()
        assert row["effect"] == plain.event_study_effects[event]["effect"]
        assert row["se"] != plain.event_study_effects[event]["se"]


# --------------------------------------------------------------------------------------
# EfficientDiD: under PT-All every cohort with a baseline is a comparison for all estimates
# --------------------------------------------------------------------------------------


def edid_panel(sizes, size=1, seed=0):
    """``sizes``: clusters per cohort (0 never treated); ``size`` units in each."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.repeat(list(sizes), list(sizes.values())), size)
    unit, t = np.repeat(np.arange(len(g)), 7), np.tile(np.arange(1, 8), len(g))
    y = rng.normal(size=len(unit)) + rng.normal(size=len(g))[unit] * (t >= 4)
    df = pd.DataFrame(dict(unit=unit, t=t, g=g[unit], y=y, state=unit // size, w=1.0))
    return df.assign(x=rng.normal(size=len(g))[unit])


def edid_rows(result):
    """Finite standard errors by estimate; the inference fields of a row are NaN together."""
    kept = {"overall": np.isfinite(result.se)}
    found = {"overall": (result.se, result.t_stat, result.p_value, *result.conf_int)}
    for cell, row in result.group_time_effects.items():
        assert np.isfinite(row["effect"])
        found[f"cell {cell[0]:g},{cell[1]:g}"] = (
            row["se"],
            row["t_stat"],
            row["p_value"],
            *row["conf_int"],
        )
    survey = result.survey_metadata is not None  # no total there
    for kind in ("event_study", "group", "simple", *(() if survey else ("total",))):
        table = result.aggregate(kind)
        keys = table.event_time if kind == "event_study" else table.label
        for i, key in enumerate(keys):
            assert np.isfinite(table.att[i])
            low, high = table.conf_int_lower[i], table.conf_int_upper[i]
            row = (table.se[i], table.t_stat[i], table.p_value[i], low, high)
            found[f"{kind} {key}"] = row
            if np.isnan(row[0]) and kind != "event_study":
                assert np.isnan(table.df[i])
    if result.bootstrap_results is not None:
        boot = result.bootstrap_results
        found["boot"] = (boot.overall_att_se, boot.overall_att_p_value, *boot.overall_att_ci)
        for cell, se in boot.group_time_ses.items():
            row = (se, boot.group_time_p_values[cell], *boot.group_time_cis[cell])
            found[f"boot {cell[0]:g},{cell[1]:g}"] = row
    for name, row in found.items():
        assert np.isnan(row).all() or np.isfinite(row).all() or row[0] == 0, name
        kept[name] = bool(np.isfinite(row[1]))
    return kept


ONE_LATE = {4: 10, 6: 1, 0: 20}  # cohort 6 is one unit
EDID_PATHS = {
    "analytical": lambda df, **kw: edid(df, **kw),
    "pinv": lambda df, **kw: edid(df, omega_ridge=0.0, **kw),
    "bootstrap": lambda df, **kw: edid(df, n_bootstrap=20, seed=1, **kw),
    "covariate": lambda df, **kw: edid(df, dict(covariates=["x"]), **kw),
    "weights": lambda df, **kw: edid(df, dict(survey_design=SurveyDesign(weights="w")), **kw),
    "cluster": lambda df, **kw: edid(df, cluster="state", **kw),
    "cluster-bootstrap": lambda df, **kw: edid(df, cluster="state", n_bootstrap=20, seed=1, **kw),
    "psu": lambda df, **kw: edid(
        df, dict(survey_design=SurveyDesign(weights="w", psu="state")), **kw
    ),
    "psu-bootstrap": lambda df, **kw: edid(
        df,
        dict(survey_design=SurveyDesign(weights="w", psu="state")),
        n_bootstrap=20,
        seed=1,
        **kw,
    ),
}


@pytest.mark.parametrize("path", EDID_PATHS)
@pytest.mark.filterwarnings("ignore")
def test_edid_one_comparison_cohort_withholds_everything_under_pt_all(path):
    df = edid_panel(ONE_LATE, size=3 if path.startswith(("cluster", "psu")) else 1)
    kept = edid_rows(EDID_PATHS[path](df))
    assert len(kept) > 20 and not any(kept.values())


@pytest.mark.parametrize("path", EDID_PATHS)
@pytest.mark.filterwarnings("ignore")
def test_edid_pt_post_withholds_only_what_the_cohort_forms_alone(path):
    df = edid_panel(ONE_LATE, size=3 if path.startswith(("cluster", "psu")) else 1)
    kept = edid_rows(EDID_PATHS[path](df, pt_assumption="post"))
    alone = {key for key in kept if key.startswith(("cell 6", "boot 6"))}
    alone |= {"group 6", "event_study -4", "event_study -3"}
    references = {"cell 4,3", "event_study -1", "boot 4,3"} & set(kept)
    assert {key for key, has in kept.items() if not has} == alone | references
    assert kept["overall"] and kept["group 4"] and kept["simple overall"]


@pytest.mark.parametrize("path", EDID_PATHS)
def test_edid_two_units_in_every_cohort_keep_inference(path):
    df = edid_panel({4: 2, 6: 2, 0: 2}, size=3 if path.startswith(("cluster", "psu")) else 1)
    result, told = fit_with_warnings(EDID_PATHS[path], df)
    _, later = fit_with_warnings(lambda _: result.aggregate("event_study"), None)
    assert not told and not later
    assert np.isfinite(result.se) and result._inference_withheld_reason is None


def test_edid_warning_names_the_cohort_and_what_post_does():
    df = edid_panel(ONE_LATE)
    result, told = fit_with_warnings(edid, df)
    assert len(told) == 1 and told[0].filename == __file__
    text = str(told[0].message)
    assert "the overall ATT" in text and "comparison cohort (cohort 6)" in text
    assert "pt_assumption='post'" in text and "still has no inference" in text
    assert result._headline_se_withheld
    assert result._inference_withheld_reason == (
        "the comparison side rests on a single unit in at least one comparison cohort (cohort 6)"
    )
    for kind in ("event_study", "group"):
        _, told = fit_with_warnings(lambda _: result.aggregate(kind), None)
        assert len(told) == 1 and told[0].filename == __file__
    for kind in ("simple", "total"):  # the overall row again, which fit() has named
        assert not fit_with_warnings(lambda _: result.aggregate(kind), None)[1]
    # "post" compares with the never treated too, so it is no advice when they are one unit
    _, told = fit_with_warnings(edid, edid_panel({4: 10, 6: 1, 0: 1}))
    assert len(told) == 1 and "post" not in str(told[0].message)


def test_edid_names_a_one_unit_cohort_once():
    """The older warning about a cohort of one unit is left to fits that are not checked."""
    df = edid_panel(ONE_LATE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        edid(df)
    assert not [w for w in caught if "only 1 unit" in str(w.message)]
    for i in range(4):
        df[f"r{i}"] = np.where(df.unit % 4 == i, 0.0, 4 / 3)
    names = [f"r{i}" for i in range(4)]
    design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")
    with pytest.warns(UserWarning, match="only 1 unit") as caught:
        replicate = edid(df, dict(survey_design=design))
    assert np.isfinite(replicate.se)  # replicate weights are not checked
    # The one-unit cohort does not hide that the next group counts as four clusters
    (few,) = [w for w in caught if "PT-All estimates" in str(w.message)]
    assert "only 4 clusters, so unequal in size" in str(few.message)
    assert "in cohort 4." in str(few.message)


def test_edid_replicate_weights_that_leave_one_control_warn():
    """No other check sees it: the cohort of controls has 4 units, 3 of them without weight."""
    df = edid_panel({4: 60, 0: 4})
    df["w"] = np.where((df.g == 0) & (df.unit % 4 != 0), 0.0, 1.0)
    for i in range(4):
        df[f"r{i}"] = df["w"] * np.where(df.unit % 4 == i, 0.5, 7 / 6)
    names = [f"r{i}" for i in range(4)]
    design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")
    with pytest.warns(UserWarning, match="only 1 cluster in the control group") as caught:
        result = edid(df, dict(survey_design=design))
    assert np.isfinite(result.se)
    (warning,) = [w for w in caught if "PT-All estimates" in str(w.message)]
    assert "whatever the assumption" in str(warning.message)


def test_edid_cohort_without_a_baseline_is_no_comparison():
    """Cohort 2 has no untreated period after the first, so no moment uses it."""
    result, told = fit_with_warnings(edid, edid_panel({2: 1, 4: 10, 0: 20}))
    assert len(told) == 1 and "comparison" not in str(told[0].message)
    cells = result.group_time_effects
    assert {g for (g, t), row in cells.items() if np.isnan(row["se"])} == {2}
    assert {g for (g, t), row in cells.items() if np.isfinite(row["se"])} == {4}
    assert np.isfinite(result.se)
    # with a year of anticipation cohort 3 has none either
    result, _ = fit_with_warnings(
        lambda d: edid(d, anticipation=1), edid_panel({3: 1, 5: 10, 0: 20})
    )
    assert np.isfinite(result.se)


def test_edid_last_cohort_as_the_comparison():
    fit = {"control_group": "last_cohort"}
    result, _ = fit_with_warnings(lambda d: edid(d, **fit), edid_panel({4: 10, 6: 1}))
    assert np.isnan(result.se)
    assert result._inference_withheld_reason == "the comparison side rests on a single unit"
    result, told = fit_with_warnings(lambda d: edid(d, **fit), edid_panel({4: 10, 6: 5}))
    assert np.isfinite(result.se) and not told


def test_edid_last_cohort_and_never_treated_units_form_one_comparison_side():
    """One unit in the last cohort is no lone side next to two never-treated units."""
    fit = {"control_group": "last_cohort"}
    result, told = fit_with_warnings(lambda d: edid(d, **fit), edid_panel({4: 10, 6: 1, 0: 2}))
    assert np.isfinite(result.se) and not told


def test_edid_draws_of_a_withheld_overall_effect_are_not_kept():
    fit = dict(n_bootstrap=199, seed=1)
    result, _ = fit_with_warnings(lambda d: edid(d, **fit), edid_panel({4: 1, 0: 20}))
    assert np.isfinite(result.att) and np.isnan(result.se)
    assert result.bootstrap_results.bootstrap_distribution is None
    again = pickle.loads(pickle.dumps(result))
    with pytest.warns(UserWarning, match="single unit"):
        assert np.isnan(again.aggregate("event_study").se).all()  # replays the bootstrap
    assert isinstance(result.summary(), str) and np.isnan(result.to_dict()["se"])
    # the overall effect of this fit rests on other cohorts too
    result, _ = fit_with_warnings(
        lambda d: edid(d, pt_assumption="post", **fit), edid_panel(ONE_LATE)
    )
    draws = result.bootstrap_results.bootstrap_distribution
    assert np.isfinite(draws).all() and len(draws) == 199


@pytest.mark.parametrize("as_type", [int, float])
def test_edid_date_labels_are_written_in_full(as_type):
    df = edid_panel(ONE_LATE)
    df["t"] = (df.t + 20200100).astype(as_type)
    df["g"] = np.where(df.g > 0, df.g + 20200100, 0).astype(as_type)
    texts = [str(w.message) for w in fit_with_warnings(edid, df)[1]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hausman(df)
        df["r0"], df["r1"] = 2.0 * (df.unit % 2), 2.0 * (df.unit % 2 == 0)
        design = SurveyDesign(weights="w", replicate_weights=["r0", "r1"], replicate_method="JK1")
        edid(df, dict(survey_design=design))
    texts += [str(w.message) for w in caught]
    assert "ATT(g=20200104, t=20200102)" in texts[0] and "(cohort 20200106)" in texts[0]
    assert any("cohort 20200106 is a single unit" in text for text in texts)
    assert any("Cohort 20200106 has only 1 unit" in text for text in texts)
    assert not [text for text in texts if "e+07" in text]


def test_edid_cluster_column_with_an_empty_name():
    df = edid_panel({4: 10, 0: 20}, size=3)
    df[""] = np.where(df.g == 4, 99, df.state)
    result, told = fit_with_warnings(lambda d: edid(d, cluster=""), df)
    assert np.isnan(result.se) and "single '' cluster" in str(told[0].message)


@pytest.mark.parametrize("common", [False, True])
def test_lwdid_cluster_column_with_an_empty_name(common):
    df = make_panel(10, 20)
    treated = df.groupby("unit").on.transform("max") == 1
    df[""] = np.where(treated, 99, df.unit % 7)
    result, told = fit_with_warnings(lambda d: lwdid(d, common=common, cluster=""), df)
    assert np.isnan(result.se) and "single '' cluster" in str(told[0].message)


def test_edid_units_without_weight_and_fixed_psus():
    df = edid_panel({4: 10, 6: 5, 0: 20})
    df.loc[(df.g == 6) & (df.unit > 10), "w"] = 0.0
    design = SurveyDesign(weights="w")
    result, told = fit_with_warnings(lambda d: edid(d, dict(survey_design=design)), df)
    assert np.isnan(result.se) and "(cohort 6)" in str(told[0].message)
    # the cohort's PSU is all of its stratum: nothing about it was sampled
    df = edid_panel(ONE_LATE, size=3)
    df["s"], df["n"] = (df.g == 6).astype(int), np.where(df.g == 6, 1, 1000)
    design = SurveyDesign(weights="w", psu="state", strata="s", fpc="n", lonely_psu="certainty")
    result, told = fit_with_warnings(lambda d: edid(d, dict(survey_design=design)), df)
    assert not told and np.isfinite(result.se)


@pytest.mark.parametrize("assumption", ["all", "post"])
def test_edid_check_changes_nothing_but_the_inference(assumption, monkeypatch):
    df = edid_panel(ONE_LATE)
    result, _ = fit_with_warnings(
        lambda d: edid(d, dict(store_eif=True), pt_assumption=assumption), df
    )
    monkeypatch.setattr("diff_diff._lone_clusters.LoneSides.check_side", lambda *a, **k: False)
    plain, told = fit_with_warnings(
        lambda d: edid(d, dict(store_eif=True), pt_assumption=assumption), df
    )
    assert not told and result.att == plain.att and np.isfinite(plain.se)
    for cell, row in plain.group_time_effects.items():
        assert row["effect"] == result.group_time_effects[cell]["effect"]
        eif = result.influence_functions[cell]
        assert np.array_equal(eif, plain.influence_functions[cell]) and np.isfinite(eif).all()
    for kind in ("event_study", "group"):
        assert np.array_equal(result.aggregate(kind).att, plain.aggregate(kind).att)


def test_edid_saved_results_are_checked_when_aggregated():
    with pytest.warns(UserWarning, match="cohort 6"):
        result = edid(edid_panel(ONE_LATE))
    again = pickle.loads(pickle.dumps(result))
    with pytest.warns(UserWarning, match="cohort 6"):
        assert np.isnan(again.aggregate("group").se).all()


def hausman(df, **kw):
    return EfficientDiD.hausman_pretest(df, "y", "unit", "t", "g", **kw)


@pytest.mark.parametrize(
    "sizes, named",
    [
        ({4: 1, 0: 20}, "cohort 4 is a single"),
        ({4: 20, 0: 1}, "the comparison side rests on a single"),
        (ONE_LATE, "cohort 6 is a single"),
        ({4: 1, 6: 10, 0: 20}, "cohort 4 is a single"),
        ({2: 1, 4: 10, 0: 20}, "cohort 2 is a single"),
    ],
)
@pytest.mark.parametrize("cluster", [None, "state"])
def test_edid_hausman_pretest_with_one_cluster_is_inconclusive(sizes, named, cluster):
    df = edid_panel(sizes, size=1 if cluster is None else 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        test = hausman(df, cluster=cluster)
    assert np.isnan([test.statistic, test.p_value]).all()
    assert test.recommendation == "inconclusive" and test.reject is False
    assert np.isfinite([test.att_all, test.att_post]).all()
    told = [str(w.message) for w in caught if "a single" in str(w.message)]
    assert len(told) == 1 and named in told[0] and "Hausman" in told[0]


def test_edid_hausman_pretest_with_several_units_has_a_verdict():
    test = hausman(edid_panel({4: 10, 6: 10, 0: 20}))
    assert np.isfinite([test.statistic, test.p_value]).all()
    assert test.recommendation in ("pt_all", "pt_post")


@pytest.mark.filterwarnings("ignore")
def test_edid_reports_do_not_read_a_withheld_fit_as_a_pass():
    df = edid_panel(ONE_LATE)
    result = edid(df)
    columns = dict(data=df, outcome="y", unit="unit", time="t", first_treat="g")
    report = DiagnosticReport(result, **columns).run_all()
    trends = report.schema["parallel_trends"]
    assert trends["method"] == "hausman" and trends["verdict"] == "inconclusive"
    assert any("cohort 6 is a single unit" in text for text in trends["warnings"])
    for text in (report.interpretation, BusinessReport(result, **columns).full_report()):
        assert "inconclusive" in text.lower()
        for claim in ("do not reject", "statistically significant", "consistent with parallel"):
            assert claim not in text.lower()
    assert result.to_dataframe()[["se", "t_stat", "p_value"]].isna().all().all()
    assert "nan" in result.summary() and "***" not in result.summary().split("Signif")[0]


# --------------------------------------------------------------------------------------
# ImputationDiD and TwoStageDiD
# --------------------------------------------------------------------------------------

IMPUTERS = pytest.mark.parametrize("fit", [imputation, two_stage])


def cohort_panel(*cohorts, periods=7, seed=0):
    """``cohorts``: (number of units, first treated period or 0)."""
    start = np.concatenate([[g] * n for n, g in cohorts])
    df = make_panel(1, len(start) - 1, periods=periods, seed=seed)
    return df.assign(g=start[df.unit])


def without_se(result, level="event_study", **kwargs):
    """The keys of ``aggregate(level)`` with an estimate and no standard error."""
    table = result.aggregate(level, **kwargs)
    keys = table.event_time if level == "event_study" else table.label
    reference = getattr(table, "is_reference", np.zeros(len(keys), dtype=bool))
    lost = set()
    for i, key in enumerate(keys):
        if reference[i] or not np.isfinite(table.att[i]):
            continue
        rest = [table.t_stat[i], table.p_value[i], table.conf_int_lower[i]]
        assert np.isnan(rest).all() == np.isnan(table.se[i])
        if np.isnan(table.se[i]):
            lost.add(int(key))
    return lost


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "cohorts, overall, events, groups, leads",
    [
        # leads: (ImputationDiD, TwoStageDiD)
        ([(1, 4), (20, 0)], True, {0, 1, 2}, {4}, ({-4, -3, -2}, {-4, -3, -2})),
        ([(20, 4), (1, 0)], True, {0, 1, 2}, {4}, ({-4, -3, -2}, {-4, -3, -2})),
        # Without the never-treated unit, all leads together are a trend in ImputationDiD.
        ([(10, 4), (10, 6), (1, 0)], True, {0, 2}, {4, 6}, ({-6, -5, -4, -3, -2}, set())),
        ([(1, 4), (10, 6), (20, 0)], False, {1, 2}, {4}, (set(), set())),
        ([(10, 4), (10, 0)], False, set(), set(), (set(), set())),
        # Leads of the untreated rows only: the late cohort's have one unit to compare with.
        ([(6, 1), (6, 3), (1, 0)], True, {0, 1, 2, 3, 4, 5}, {1, 3}, ({-3, -2}, {-3, -2})),
        # ImputationDiD leaves out the earliest lead, -4 (-2 while the pivoted QR chose);
        # the others are judged without it.
        ([(1, 3), (6, 5)], True, {0, 1}, {3}, ({-3, -2}, {-5, -4, -3, -2})),
    ],
)
@IMPUTERS
def test_which_rows_rest_on_one_unit(fit, cohorts, overall, events, groups, leads):
    df = cohort_panel(*cohorts)
    result = fit(df, pretrends=True)
    assert np.isfinite(result.att) and np.isnan(result.se) == overall
    assert result._headline_se_withheld == overall
    lost = without_se(result)
    assert {e for e in lost if e >= 0} == events
    assert {e for e in lost if e < 0} == leads[fit is two_stage]
    assert without_se(result, "group") == groups
    booted = fit(df, **BOOTSTRAP)
    assert np.isnan(booted.se) == overall
    assert (without_se(booted), without_se(booted, "group")) == (lost, groups)
    stored = booted.bootstrap_results
    assert (stored.bootstrap_distribution is None) == np.isnan(stored.overall_att_se) == overall
    for kind, keys in (("event_study", lost), ("group", groups)):
        for name in ("ses", "cis", "p_values"):
            for key, value in getattr(stored, f"{kind}_{name}").items():
                has_effect = np.isfinite(getattr(booted, f"{kind}_effects")[key]["effect"])
                assert np.isnan(value).all() == (key in keys or not has_effect), (kind, name, key)


@IMPUTERS
def test_estimates_are_those_of_the_untouched_columns(fit):
    """The cluster column changes the inference only."""
    df = cohort_panel((4, 4), (8, 0)).assign(arm=lambda d: (d.g > 0).astype(int))
    df["pair"] = np.where(df.g > 0, 0, df.unit)
    plain = fit(df)
    with pytest.warns(UserWarning, match="treated side of the overall ATT .* 'pair' cluster"):
        result = fit(df, cluster="pair")
    assert np.isfinite(plain.se) and np.isnan(result.se)
    assert result.att == plain.att
    # Each cluster holds units of both sides, so none is needed.
    assert np.isfinite(fit(df.assign(mixed=df.unit % 4), cluster="mixed").se)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("n_bootstrap", [0, 60])
@IMPUTERS
def test_one_cluster_with_the_whole_baseline_of_the_treated_units(fit, n_bootstrap):
    """The cluster varies within units: its shock moves every treated baseline."""
    df = make_panel(8, 8, periods=3, start=2)
    before = (df.d == 1) & (df.t < 2)
    kwargs = dict(cluster="mix", n_bootstrap=n_bootstrap, seed=1)
    result, told = fit_with_warnings(
        lambda d: fit(d, **kwargs), df.assign(mix=np.where(before, 99, df.unit))
    )
    assert np.isfinite(result.att)
    assert_nan_inference({k: getattr(result, k) for k in ("se", "t_stat", "p_value", "conf_int")})
    assert len(told) == 1
    text = str(told[0].message)
    assert "the treated side of the overall ATT" in text
    assert "rests on a single 'mix' cluster in the periods before treatment" in text
    assert without_se(result) == {0} and without_se(result, "group") == {2}
    # A period that only the treated units have before treatment does not help
    late = df.assign(mix=np.where(before & (df.t == 1), 99, df.unit))
    late = late[(late.d == 1) | (late.t > 0)]
    wave, told = fit_with_warnings(lambda d: fit(d, **kwargs), late)
    assert wave.att == pytest.approx(fit(late[late.t > 0], **kwargs).att, abs=1e-10)
    assert_nan_inference({k: getattr(wave, k) for k in ("se", "t_stat", "p_value", "conf_int")})
    assert len(told) == 1 and "in the periods before treatment" in str(told[0].message)
    assert without_se(wave) == {0} and without_se(wave, "group") == {2}
    # One cluster with the baseline of some treated units and the later rows of the others
    mixed = np.where((df.d == 1) & ((df.unit % 2 == 0) == (df.t < 2)), 99, df.unit)
    mixed, told = fit_with_warnings(lambda d: fit(d, **kwargs), df.assign(mix=mixed))
    assert np.isnan(mixed.se) and "a single 'mix' cluster," in str(told[0].message)
    split = fit(df.assign(mix=np.where(before, 98 + df.unit % 2, df.unit)), **kwargs)
    assert np.isfinite(split.se) and not without_se(split) and not without_se(split, "group")


@IMPUTERS
def test_aggregate_warns_about_its_own_rows_only(fit):
    df = cohort_panel((1, 4), (10, 6), (20, 0))
    result, told = fit_with_warnings(fit, df)
    assert not told
    for level, name in (("event_study", "event time 1, event time 2"), ("group", "group 4")):
        _, told = fit_with_warnings(lambda r: r.aggregate(level), result)
        assert len(told) == 1 and told[0].filename == __file__
        assert f"the treated side of {name} rests on a single unit" in str(told[0].message)
    # Relays repeat what the fit withheld without telling it again
    booted, told = fit_with_warnings(lambda d: fit(d, **BOOTSTRAP), df)
    assert len(told) == 1 and "group 4" in str(told[0].message)
    for level in ("event_study", "group", "simple", "total"):
        assert not fit_with_warnings(lambda r: r.aggregate(level), booted)[1]
    lone, _ = fit_with_warnings(fit, make_panel(1, 12))
    assert (
        np.isnan(lone.aggregate("simple").se).all() and np.isnan(lone.aggregate("total").se).all()
    )


@pytest.mark.filterwarnings("ignore")
@IMPUTERS
def test_balance_e_can_leave_one_treated_unit(fit):
    result = fit(cohort_panel((1, 3), (8, 6), (10, 0)))
    assert 0 not in without_se(result)
    assert without_se(result, balance_e=2) == {0, 1, 2, 3}


@pytest.mark.filterwarnings("ignore")
@IMPUTERS
def test_imputed_effects_with_anticipation(fit):
    result = fit(cohort_panel((5, 4), (1, 0)), anticipation=1, pretrends=True)
    assert np.isnan(result.se)
    assert without_se(result) == {-4, -3, -1, 0, 1, 2}


@pytest.mark.filterwarnings("ignore")
@IMPUTERS
def test_a_unit_that_alone_links_two_periods(fit):
    """Units 5 to 9 are seen before period 4 only and 10 to 14 from 4 on; one joins them."""
    df = cohort_panel((5, 4), (11, 0))
    early, late = df.unit.between(5, 9) & (df.t >= 4), df.unit.between(10, 14) & (df.t < 4)
    linked = df[~early & ~late]
    assert np.isnan(fit(linked).se)
    another = df[(df.unit == 15)].assign(unit=16, y=lambda d: d.y[::-1].to_numpy())
    assert np.isfinite(fit(pd.concat([linked, another])).se)


@pytest.mark.filterwarnings("ignore")
@IMPUTERS
def test_rows_without_an_imputed_effect_do_not_count(fit):
    """The first treated units have no covariate after the treatment."""
    df = cohort_panel((10, 4), (12, 0))

    def run(n_treated, n_missing):
        d = df[(df.unit < n_treated) | (df.g == 0)].copy()
        d.loc[(d.unit < n_missing) & (d.t >= 4), "x"] = np.nan
        return fit(d, dict(covariates=["x"]))

    # ImputationDiD has no variance with missing covariates, for a reason of its own
    assert not run(10, 1)._headline_se_withheld
    assert run(3, 2)._headline_se_withheld


def test_a_lead_that_the_fixed_effects_absorb():
    """Nobody else is seen in period 1, so its period effect takes the lead."""
    df = cohort_panel((8, 4), (8, 0))
    df = df[(df.g > 0) | (df.t != 1)]
    result = two_stage(df, pretrends=True)
    with pytest.warns(UserWarning, match="effects absorb event time -3, so"):
        table = result.aggregate("event_study").to_dataframe().set_index("event_time")
    assert (
        abs(table.att[-3]) < 1e-8 and np.isnan(table.loc[-3, ["se", "p_value"]].astype(float)).all()
    )
    assert np.isfinite(table.se[[-4, -2, 0]]).all()


def test_the_covariance_of_two_stage_has_no_withheld_event_time():
    result = two_stage(cohort_panel((1, 4), (10, 6), (20, 0)), pretrends=True)
    with pytest.warns(UserWarning, match="event time 1, event time 2"):
        surface = result.aggregate("event_study")
    index = list(surface.vcov_index)
    assert index == [-6, -5, -4, -3, -2, 0]
    assert surface.vcov.shape == (6, 6) and np.isfinite(surface.vcov).all()


def pretrend(result, n_leads=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        test = result.pretrend_test(n_leads)
    return test, [str(w.message) for w in caught if "NaN" in str(w.message)]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("side", GROUPS)
def test_pretrend_test_with_one_unit_on_a_side(side):
    result = imputation(make_panel(*GROUPS[side]))
    test, told = pretrend(result)
    assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])
    assert np.isfinite(list(test["lead_coefficients"].values())).all()
    assert len(told) == 1 and f"the {side} side of event time -4" in told[0]
    assert "The joint test is undefined" in told[0] and "n_leads" not in told[0]
    with pytest.raises(ValueError):
        imputation(make_panel(5, 5), cluster="one").pretrend_test()


def test_pretrend_test_without_the_lead_of_one_unit():
    """Only one unit starts late enough to have the two earliest leads."""
    result = imputation(cohort_panel((10, 4), (1, 6), (12, 0)))
    test, told = pretrend(result)
    assert np.isnan(test["p_value"]) and len(told) == 1
    assert "event time -6, event time -5 rests on" in told[0] and "(n_leads=)" in told[0]
    test, told = pretrend(result, 3)
    assert 0 < test["p_value"] < 1 and not told


@pytest.mark.parametrize("fails", ["with surfaces", "always"])
@IMPUTERS
def test_the_warning_names_stored_rows_only(fit, fails, monkeypatch):
    cls = {imputation: ImputationDiD, two_stage: TwoStageDiD}[fit]
    name = {imputation: "_precompute_bootstrap_psi", two_stage: "_run_bootstrap"}[fit]
    real = getattr(cls, name)

    def broken(self, **kw):
        rows = kw.get("event_study_effects", kw.get("original_event_study"))
        if fails == "always" or rows is not None:
            raise RuntimeError("no draws")
        return real(self, **kw)

    monkeypatch.setattr(cls, name, broken)
    result, told = fit_with_warnings(lambda d: fit(d, **BOOTSTRAP), make_panel(1, 12))
    assert np.isnan(result.se) and result.event_study_effects is None
    told = [w for w in told if "rests on" in str(w.message)]
    assert len(told) == 1
    assert "side of the overall ATT rests on" in str(told[0].message)
    if fails == "always":
        with pytest.warns(UserWarning, match="treated side of event time"):
            assert 0 in without_se(result)


@pytest.mark.filterwarnings("ignore")
def test_always_treated_units_do_not_shift_the_design():
    """TwoStageDiD drops them; the survey design keeps their rows."""
    df = cohort_panel((3, 0), (4, 4), (12, 0)).assign(size=1000)
    df["g"] = np.where(df.unit < 3, -1, df.g)
    df["stratum"] = (df.unit >= 7).astype(int) + (df.unit >= 3)
    df["psu"] = np.where(df.unit.between(3, 6), 99, df.unit)
    kwargs = dict(weights="w", psu="psu", strata="stratum", fpc="size")
    # The treated PSU is all of its stratum, unless "adjust" gives it a variance again
    for lonely_psu, withheld in (("certainty", False), ("adjust", True)):
        design = SurveyDesign(**kwargs, lonely_psu=lonely_psu)
        result = two_stage(df, dict(survey_design=design))
        assert np.isnan(result.se) == result._headline_se_withheld == withheld


@pytest.mark.filterwarnings("ignore")
@IMPUTERS
def test_replicate_weights_are_not_checked(fit):
    df = make_panel(1, 12)
    columns = []
    for r in range(13):
        columns.append(f"r{r}")
        df[f"r{r}"] = np.where(df.unit == r, 0.0, 13 / 12) if r else df.w
    design = SurveyDesign(weights="w", replicate_weights=columns, replicate_method="JK1")
    result, told = fit_with_warnings(lambda d: fit(d, dict(survey_design=design)), df)
    assert not told and np.isfinite(result.se)


@IMPUTERS
def test_reports_pickles_and_older_kits(fit):
    with pytest.warns(UserWarning, match="treated side"):
        result = fit(make_panel(1, 12), pretrends=True)
    assert result._inference_withheld_reason == "the treated side rests on a single unit"
    assert isinstance(result.summary(), str)
    again = pickle.loads(pickle.dumps(result))
    assert np.isnan(again.se) and again._headline_se_withheld
    with pytest.warns(UserWarning, match="group 4 rests on a single unit"):
        again.aggregate("group")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = BusinessReport(result).summary().lower()
        parallel = DiagnosticReport(result).to_dict()["parallel_trends"]
    assert "statistically significant" not in text
    assert parallel["verdict"] == "inconclusive" and len(parallel["periods_left_out"]) == 3
    assert "a single treated or comparison unit or cluster" in parallel["reason"]
    del again._aggregation_kit.bookkeeping["lone_levels"]
    assert np.isfinite(again.aggregate("group").se).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("estimator", [ImputationDiD(), TwoStageDiD()], ids=["bjs", "gardner"])
def test_simulate_power_counts_withheld_imputation_fits_as_failed(estimator):
    with pytest.raises(RuntimeError, match="inference withheld: the treated side rests on"):
        simulate_power(
            estimator,
            n_units=12,
            treatment_fraction=1 / 12,
            n_simulations=3,
            seed=1,
            progress=False,
        )


def test_imputation_on_many_periods_with_few_rows_per_unit():
    """The check needs memory for the rows, not for every unit in every period."""
    periods = 3000
    late = np.repeat(np.arange(1, periods + 1), 2)  # two comparison units join each to period 0
    unit = np.repeat(np.arange(2 * periods + 4), 2)
    t = np.column_stack([np.zeros(2 * periods + 4, dtype=int), [*late, *[periods] * 4]]).ravel()
    df = pd.DataFrame({"unit": unit, "t": t, "g": np.where(unit < 2 * periods, np.inf, periods)})
    df["y"] = np.random.default_rng(0).normal(size=len(df))
    tracemalloc.start()
    try:
        result = ImputationDiD().fit(df, "y", "unit", "t", "g")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert np.isfinite(result.se) and result.se > 0
    assert peak < 60e6  # a table of units by periods takes 144 MB for one number per cell


@pytest.mark.parametrize("base", [0, 500])
def test_periods_that_no_treated_unit_uses_are_not_searched(monkeypatch, base):
    """Each of 200 units alone links a period; with ``base`` 0 to a period of the effect."""
    extra = [(100 + k, t, False) for k in range(200) for t in (base, 1000 + k)]
    effect = [(u, t, u < 2 and t == 1) for u in range(4) for t in (0, 1)]
    unit, t, imputed = map(np.array, zip(*effect, *extra))
    calls = []
    left_out = ImputedSides._linked
    monkeypatch.setattr(
        ImputedSides, "_linked", lambda self, *args: calls.append(1) or left_out(self, *args)
    )

    def lone(level):
        cohort = np.where(unit < 2, 1.0, np.nan)
        return ImputedSides(
            unit=unit,
            period=t,
            cohort=cohort,
            untreated=~imputed,
            imputed=imputed,
            levels={"it": level},
        )

    assert not lone(unit).check("it", imputed) and not calls
    # The comparison units in one cluster are found among them
    assert lone(np.where(unit == 3, 2, unit)).check("it", imputed) and len(calls) == 1


def test_imputed_sides_against_leaving_out_each_cluster():
    """Random panels with gaps, clusters of both sides, rows of weight zero, and PSUs that a
    survey variance leaves out or that have no sampling variance."""
    seen = {}

    def note(kind, got, expected, seed):
        assert got == expected, (kind, seed)
        seen[kind, got] = seen.get((kind, got), 0) + 1

    def in_span(lead, columns, keep):
        X = np.column_stack([dummies(c[keep]) for c in columns])
        with_lead = np.column_stack([X, lead[keep]])
        return np.linalg.matrix_rank(with_lead) == np.linalg.matrix_rank(X)

    for seed in [*range(120), *range(120, 420, 5)]:
        rng = np.random.default_rng(seed)
        n, periods = rng.integers(3, 9), rng.integers(3, 7)
        start = rng.choice([99, *range(1, periods)], n)
        unit, t = np.repeat(np.arange(n), periods), np.tile(np.arange(periods), n)
        keep = rng.random(len(unit)) > rng.choice([0, 0.15, 0.4])
        unit, t = unit[keep], t[keep]
        cohort = start[unit]
        untreated = t < cohort
        cluster = [
            unit,
            rng.integers(0, 4, n)[unit],
            unit * 10 + rng.integers(0, 2, len(unit)),
            rng.integers(0, 6, len(unit)),
        ][seed % 4]
        w = np.where(rng.random(len(unit)) < 0.1 * (seed % 3 == 0), 0.0, 1.0)
        status = np.ones(len(unit), dtype=int)
        if seed % 5 == 0:  # a survey design is constant within units
            cluster = rng.integers(0, 6, n)[unit]
            status = rng.choice([0, 1, 2], 6, p=[0.2, 0.6, 0.2])[cluster]
        counts, stays = status == 1, status != 2
        imputed = ~untreated & (w > 0) & _linked_through_untreated(unit, t, untreated, w)

        def sides():
            return ImputedSides(
                unit=unit,
                period=t,
                cohort=np.where(cohort == 99, np.nan, cohort),
                untreated=untreated,
                imputed=imputed,
                levels={"it": cluster},
                weights=w,
                status=status,
            )

        def too_few(side):
            """By count: fewer than two clusters that count, unless all are fixed."""
            return side.any() and status[side].any() and len(set(cluster[side & counts])) < 2

        def comparison(i):
            """The rows of other cohorts in the period of row i with a weight in the mean of
            the imputed effects of its cohort then."""
            free = untreated & (w > 0)
            X = np.column_stack([dummies(unit), dummies(t)])
            cell = imputed & (cohort == cohort[i]) & (t == t[i])
            weight = X @ np.linalg.pinv(X[free].T @ X[free]) @ X[cell].mean(axis=0)
            return free & (cohort != cohort[i]) & (t == t[i]) & (abs(weight) > 1e-9)

        # -1: nothing but the clusters that the variance leaves out
        names = [-1, *np.unique(cluster[untreated & counts & (w > 0)])]
        for row in np.flatnonzero(imputed)[:4]:
            # With rows of two clusters the treated side has several: the comparison is judged
            others = np.flatnonzero(imputed & (cluster != cluster[row]))
            if len(others) == 0:
                continue
            rows = np.isin(np.arange(len(unit)), [row, others[0]])
            expected = False
            if not counts.all():
                expected = any(map(too_few, (rows, comparison(row), comparison(others[0]))))
            for one in names:
                gone = (cluster == one) & counts | ~stays
                still = _linked_through_untreated(unit, t, untreated & ~gone, w)
                expected |= not (still & rows & ~gone).any()
                for i in (row, others[0]):
                    left = untreated & ~(gone & (unit != unit[i]))
                    expected |= not _linked_through_untreated(unit, t, left, w)[i]
            note("effect", sides().check("it", rows), expected, seed)

        def sides_of_lead(lead, columns):
            """The rows with a weight in the coefficient of ``lead``, by side."""
            X = np.column_stack([dummies(c) for c in columns])[used]
            weight = np.zeros(len(at))
            weight[used] = lead[used] - X @ np.linalg.pinv(X) @ lead[used]
            moves = abs(weight) > 1e-9
            others = ~lead & np.isin(t[at], t[at][lead & moves])
            for side in (lead, others):
                rows = np.zeros(len(unit), dtype=bool)
                rows[at[side & moves]] = True
                yield rows

        at = np.flatnonzero(untreated)
        used, event = w[at] > 0, np.where(cohort == 99, 0, t - cohort)[at]
        for h in np.unique(event[event < 0]):
            lead = event == h
            if not lead[used].any():
                continue
            other = np.where(event == h - 1, 1, 0)
            for more in (None, other):
                columns = [unit[at], t[at]] + ([] if more is None else [more])
                expected = "kept"
                if in_span(lead, columns, used):
                    expected = "absorbed"
                elif any(
                    in_span(lead, columns, used & stays[at] & ~((cluster[at] == one) & counts[at]))
                    for one in names
                ):
                    expected = "withheld"
                elif not counts[at][used].all() and any(map(too_few, sides_of_lead(lead, columns))):
                    expected = "withheld"
                lone = sides()
                lone.check_lead("it", lead, more, absorbed=True)
                got = "withheld" if lone.withheld else "absorbed" if lone.absorbed else "kept"
                note("lead", got, expected, seed)
    assert min(seen.values()) > 20 and len(seen) == 5, seen


def test_a_lead_that_a_few_units_do_not_identify():
    """The search then looks at all rows."""
    looked_at = []

    class Spy(ImputedSides):
        def _few(self, level):
            looked_at.append(super()._few(level))
            return np.zeros_like(looked_at[-1])  # the smallest possible part

    df = make_panel(1, 6)
    untreated = ((df.g == 0) | (df.t < df.g)).to_numpy()
    for cls in (ImputedSides, Spy):
        lone = cls(
            unit=df.unit,
            period=df.t,
            cohort=df.g.where(df.g > 0),
            untreated=untreated,
            imputed=~untreated,
            levels={"unit": df.unit},
        )
        assert lone.check_lead("lead", ((df.g > 0) & (df.t == 1)).to_numpy()[untreated])
        assert lone.withheld["lead"].side == "treated"
    assert looked_at


# --------------------------------------------------------------------------------------
# LWDiD: covariate values that a single comparison unit has (#1316)
# --------------------------------------------------------------------------------------


def one_control_in_a_region(n_control=1, n_treated=6, seed=0, cohorts=(4,)):
    """40 never-treated units, 40 per cohort. Region 1 has ``n_control`` of the former."""
    region = [1] * n_control + list(np.resize([0, 2], 40 - n_control))
    region += ([1] * n_treated + list(np.resize([0, 2], 40 - n_treated))) * len(cohorts)
    df = make_panel(1, len(region) - 1, seed=seed)
    df["g"] = np.repeat([0, *cohorts], 40)[df.unit]
    df["on"] = ((df.g > 0) & (df.t >= df.g)).astype(int)
    df["region"] = np.asarray(region)[df.unit]
    df["y"] += 0.4 * df.t * df.region
    return df.assign(**{f"r{k}": 1.0 * (df.region == k) for k in range(3)})


def regions(omitted=0):
    return dict(covariates=[f"r{k}" for k in range(3) if k != omitted])


ONE_CONTROL = "comparison side .* a single unit for some values of the covariates"


@pytest.mark.parametrize("common", [False, True])
@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
def test_lwdid_region_with_one_control_unit(method, common):
    df = one_control_in_a_region()
    kw = dict(common=common, estimation_method=method)
    kept, told = fit_with_warnings(lambda d: lwdid(d, regions(), **kw), one_control_in_a_region(2))
    assert not told and all(np.isfinite(row).all() for row in rows_of(kept))
    atts = []
    for omitted in range(3):
        with pytest.warns(UserWarning, match=ONE_CONTROL) as caught:
            result = lwdid(df, regions(omitted), **kw)
        (text,) = [str(w.message) for w in caught if "rests on" in str(w.message)]
        assert "merge it with another category or leave out the covariate" in text
        assert result._headline_se_withheld
        for effect, *inference in rows_of(result):
            assert np.isfinite(effect) and np.isnan(inference).all()
        atts.append(result.att)
    assert np.ptp(atts) < 1e-6


def test_lwdid_estimate_moves_one_for_one_with_the_lone_control_unit():
    """Its shock reaches the ATT, but no standard error of the other units shows it."""
    df = one_control_in_a_region()
    shocked = df.assign(y=df.y + 100.0 * ((df.unit == 0) & (df.t >= 4)))
    fits = [lwdid(d, regions(), common=True, vcov_type="classical") for d in (df, shocked)]
    assert fits[1].att - fits[0].att == pytest.approx(-100.0 * 6 / 40)
    assert fits[1].se == pytest.approx(fits[0].se)


def test_lwdid_classical_keeps_its_inference_with_one_control_in_a_region():
    df = one_control_in_a_region()
    for common in (False, True):
        result, told = fit_with_warnings(
            lambda d: lwdid(d, regions(), common=common, vcov_type="classical"), df
        )
        assert not told and all(np.isfinite(row).all() for row in rows_of(result))
    # The unit bootstrap keeps the draws that have the lone unit: they show no variance of it.
    with pytest.warns(UserWarning, match=ONE_CONTROL):
        boot = lwdid(df, regions(), common=True, vcov_type="classical", n_bootstrap=20, seed=1)
    assert np.isnan(boot.se) and boot._headline_se_withheld
    assert all(np.isfinite(row["se"]) for row in boot.event_study_effects.values())
    # An average over cells with other units in each: like an arm of one unit.
    gap = df[~((df.unit == 20) & (df.t == 5))]
    with pytest.warns(UserWarning, match="same units in all of them"):
        result = lwdid(gap, regions(), vcov_type="classical")
    assert np.isnan(result.se) and not withheld_keys(result.cohort_time_effects)


def test_lwdid_lone_control_unit_that_no_treated_unit_needs():
    """Region 1 has no treated unit, so its control unit is in no counterfactual."""
    df = one_control_in_a_region(n_treated=0)
    for method in ("reg", "ipw", "dr"):
        for common in (False, True):
            result, told = fit_with_warnings(
                lambda d: lwdid(d, regions(), common=common, estimation_method=method), df
            )
            assert not told and np.isfinite(result.se)


def test_lwdid_high_leverage_below_one_is_kept():
    df = one_control_in_a_region(2)
    x = np.random.default_rng(1).normal(size=80)
    x[0] = 1e3  # one control unit far out, but the others vary too
    df["x"] = x[df.unit]
    result, told = fit_with_warnings(lambda d: lwdid(d, dict(covariates=["x"]), common=True), df)
    assert not told and np.isfinite(result.se)


@pytest.mark.parametrize("vcov_type", ["hc2", "hc3"])
def test_lwdid_hc2_and_hc3_with_one_control_in_a_region(vcov_type):
    """Undefined at leverage 1 already, with a reason of their own."""
    result, told = fit_with_warnings(
        lambda d: lwdid(d, regions(), common=True, vcov_type=vcov_type), one_control_in_a_region()
    )
    assert not told and np.isfinite(result.att) and np.isnan(result.se)


@pytest.mark.parametrize("n_bootstrap", [0, 20])
def test_lwdid_control_units_of_a_region_in_one_cluster(n_bootstrap):
    df = one_control_in_a_region(4)
    df["state"] = np.where(df.unit < 4, 0, df.unit // 4)
    kw = dict(common=True, n_bootstrap=n_bootstrap, seed=1)
    assert np.isfinite(lwdid(df, regions(), **kw).se)
    with pytest.warns(UserWarning, match="a single 'state' cluster for some values") as caught:
        result = lwdid(df, regions(), cluster="state", **kw)
    assert not any("did not cover" in str(w.message) for w in caught)
    assert np.isnan(result.se) and np.isnan(result.vcov).all()
    df.loc[df.unit == 0, "state"] = 1
    result, told = fit_with_warnings(lambda d: lwdid(d, regions(), cluster="state"), df)
    assert not told and np.isfinite(result.se)


def test_lwdid_staggered_cells_judge_their_own_treated_units():
    """Only cohort 5 has treated units in region 1. Cohort 3 keeps its standard errors."""
    df = one_control_in_a_region(cohorts=(3, 5))
    df = df[~((df.g == 3) & (df.region == 1))]
    with pytest.warns(UserWarning, match="in at least one cohort-time cell"):
        result = lwdid(df, regions(), control_group="never_treated", n_bootstrap=20, seed=1)
    assert np.isnan(result.se) and result._headline_se_withheld
    assert withheld_keys(result.cohort_effects) == {5}
    assert withheld_keys(result.cohort_time_effects) == {
        cell for cell in result.cohort_time_effects if cell[0] == 5
    }
    # event times 2 and 3 are later than cohort 5 is observed after treatment
    kept = set(result.event_study_effects) - withheld_keys(result.event_study_effects)
    assert {2, 3} <= kept and not {0, 1} & kept
    for row in result.event_study_effects.values():
        assert np.isfinite(row["se"]) == ("cband_conf_int" in row)


@pytest.mark.parametrize("side", ["treated", "comparison"])
def test_lwdid_common_slope_that_leaves_one_unit(side):
    """Three units on one side: one slope for both. Two dummies absorb two of them."""
    n = (3, 12) if side == "treated" else (12, 3)
    df = make_panel(*n)
    first = 0 if side == "treated" else 12
    absorbed = df.unit.isin([first + 1, first + 2])
    df["x1"], df["x2"] = 1.0 * (df.unit == first + 1), 1.0 * (df.unit == first + 2)
    fit = dict(covariates=["x1", "x2"])
    kw = dict(common=True)
    with pytest.warns(UserWarning, match=f"{side} side .* once the covariates are taken out"):
        result = lwdid(df, fit, **kw)
    others = df[~absorbed]
    with pytest.warns(UserWarning, match=f"{side} side .* a single unit"):
        alone = lwdid(others, **kw)
    assert result.att == pytest.approx(alone.att) and np.isnan(result.se)
    result = lwdid(df, fit, vcov_type="classical", **kw)
    assert np.isfinite(result.se)


def test_wild_cluster_bootstrap_with_the_controls_of_a_region_in_one_cluster():
    df = one_control_in_a_region(4)
    df["state"] = np.where(df.unit < 4, 0, df.unit // 4)
    with pytest.warns(UserWarning, match="for some values of the covariates"):
        fit = lwdid(df, regions(), common=True, cluster="state")
    with pytest.warns(UserWarning, match="wild_cluster_bootstrap: the comparison side"):
        wild = fit.wild_cluster_bootstrap(n_bootstrap=19, seed=1)
    assert wild.att == pytest.approx(fit.att) and np.isnan([wild.se, wild.p_value]).all()
    df.loc[df.unit == 0, "state"] = 1
    fit = lwdid(df, regions(), common=True, cluster="state")
    assert np.isfinite(fit.wild_cluster_bootstrap(n_bootstrap=19, seed=1).p_value)


@pytest.mark.parametrize("cohorts", [1, 2])
def test_lwdid_staggered_averages_inherit_a_treated_unit_the_covariates_leave_alone(cohorts):
    """Three treated units per cohort, dummies for two of them: the third has no residual."""
    df = make_panel(3 * cohorts, 12)
    df["g"] = np.where(df.d == 1, np.where(df.unit < 3, 3, 5), 0)
    df["on"] = ((df.g > 0) & (df.t >= df.g)).astype(int)
    order = df.unit.where(df.g > 0).rank(method="dense").sub(1)
    df["x1"], df["x2"] = 1.0 * (order % 3 == 1), 1.0 * (order % 3 == 2)
    with pytest.warns(UserWarning, match="treated side .* once the covariates are taken out"):
        result = lwdid(df, dict(covariates=["x1", "x2"]), control_group="never_treated")
    assert np.isfinite(result.att) and np.isnan(result.se)
    assert np.isnan([row["se"] for row in result.cohort_effects.values()]).all()
    assert np.isnan([row["se"] for row in result.event_study_effects.values()]).all()


def test_lwdid_staggered_judges_the_covariates_of_a_cohort_in_one_cluster():
    df = one_control_in_a_region(cohorts=(3, 5))
    df = df[~((df.g == 3) & (df.region == 1))]
    df["state"] = df.unit.where(df.g != 5, -1)
    with pytest.warns(UserWarning, match="single"):
        result = lwdid(df, regions(), control_group="never_treated", cluster="state")
    assert np.isnan(result.se)
    assert np.isnan([result.event_study_effects[e]["se"] for e in (0, 1)]).all()


def test_wild_cluster_bootstrap_with_a_treated_unit_the_covariates_leave_alone():
    df = make_panel(3, 12)
    df["x1"], df["x2"] = 1.0 * (df.unit == 1), 1.0 * (df.unit == 2)
    with pytest.warns(UserWarning, match="once the covariates are taken out"):
        fit = lwdid(df, dict(covariates=["x1", "x2"]), common=True, cluster="unit")
    with pytest.warns(UserWarning, match="wild_cluster_bootstrap: the treated side"):
        wild = fit.wild_cluster_bootstrap(n_bootstrap=19, seed=1)
    assert wild.att == pytest.approx(fit.att) and np.isnan([wild.se, wild.p_value]).all()
    assert wild.n_bootstrap == 0


@pytest.mark.parametrize("scale", [1.0, 1e-9])
def test_wild_cluster_bootstrap_does_not_depend_on_the_units_of_a_covariate(scale):
    """Only the first control unit shares the covariate values of the treated units."""
    from diff_diff.lwdid_wild_bootstrap import wild_cluster_bootstrap

    treated = np.repeat([1.0, 0.0], [3, 12])
    x, z = np.zeros(15), np.zeros(15)
    x[4:], z[4:] = np.linspace(-5, 5, 11), scale
    y = np.random.default_rng(0).normal(size=15)
    with pytest.warns(UserWarning, match="once the covariates are taken out"):
        wild = wild_cluster_bootstrap(
            y, treated, np.arange(15), np.column_stack([x, z]), n_bootstrap=19, seed=1
        )
    assert wild.att == pytest.approx(y[:3].mean() - y[3]) and np.isnan(wild.se)


@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
@pytest.mark.parametrize("level", [0.0, 600_000.0])
def test_a_lone_control_region_is_found_at_any_level_of_the_code(method, level):
    """One control unit in a region with 20 treated units, the region coded 0/1 or 600000/600001."""
    region = np.r_[1.0, np.zeros(399), np.ones(20), np.zeros(20)]
    unit, time = np.repeat(np.arange(440), 4), np.tile(np.arange(1, 5), 440)
    treated = (unit >= 400) & (time >= 3)
    y = np.random.default_rng(0).normal(size=len(unit)) + treated
    data = pd.DataFrame(
        {"unit": unit, "time": time, "D": treated.astype(int), "x": level + region[unit], "y": y}
    )
    with pytest.warns(UserWarning, match="for some values of the covariates|covariates are taken"):
        res = LWDiD(estimation_method=method).fit(data, "y", "unit", "time", "D", covariates=["x"])
    assert np.isfinite(res.att) and np.isnan(res.se)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_standalone_wild_bootstrap_checks_the_design_as_given(scale):
    """The only treated unit with x = 1 is fitted exactly, however the interaction is scaled."""
    from diff_diff.lwdid_wild_bootstrap import wild_cluster_bootstrap

    treated = np.repeat([1.0, 0.0], 10)
    x = np.r_[1.0, np.zeros(9), np.ones(5), np.zeros(5)]
    controls = np.column_stack([x, scale * treated * (x - 0.1)])
    y = np.random.default_rng(0).normal(size=20)
    with pytest.warns(UserWarning, match="once the covariates are taken out"):
        wild = wild_cluster_bootstrap(y, treated, np.arange(20), controls, n_bootstrap=19, seed=1)
    assert np.isfinite(wild.att) and np.isnan(wild.se)
