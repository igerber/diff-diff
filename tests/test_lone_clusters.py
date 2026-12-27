"""Inference is withheld when one side of a comparison is a single cluster or unit.

The rule is REGISTRY.md, "Numerical conventions (all estimators)", Note "one cluster or
unit on a side" (``diff_diff/_lone_clusters.py``).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    BusinessReport,
    DiagnosticReport,
    DifferenceInDifferences,
    LPDiD,
    StackedDiD,
    SunAbraham,
    SurveyDesign,
    TwoWayFixedEffects,
    compute_honest_did,
    compute_pretrends_power,
    simulate_power,
    simulate_sample_size,
)
from diff_diff._lone_clusters import LoneSides, two_by_two
from diff_diff.design import _lost_message, _PlaceboFit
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
    effects = getattr(result, "event_study_effects", None)
    if effects:
        for row in effects.values():
            if not row.get("is_reference"):
                keys = ("effect", "se", "t_stat", "p_value")
                rows.append((*(row[k] for k in keys), *row["conf_int"]))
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
    if switches_on and effects == "absorb":  # the effect equals the group column: no ATT
        assert np.isnan(fit(data, "y", "tr", "post", unit="unit", absorb=["place"]).att)
        return
    with pytest.warns(UserWarning, match="treated side .* single .* once the fixed effects"):
        result = fit(data, "y", "tr", "post", unit="unit", **{effects: ["place"]})
    if not switches_on:  # without the group column the levels of the places differ
        assert result.att == pytest.approx(4.0)
    assert_nan_inference(result.__dict__)
    if switches_on:
        return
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
