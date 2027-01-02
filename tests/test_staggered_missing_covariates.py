"""CallawaySantAnna with missing covariate values.

A row with a missing value in any covariate has no usable covariates and is handled as
a missing outcome is (REGISTRY.md, CallawaySantAnna): the unit leaves each cell whose
base period lacks them, and the sample when none of its rows is complete. The adjustment
is never dropped.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, SurveyDesign, attgt_weights
from tests.conftest import assert_nan_inference

MARK = "Missing values in covariates"
METHODS = ["reg", "ipw", "dr"]
N, T = 160, 5


@pytest.fixture(scope="module")
def panel():
    """Treatment and the outcome trend depend on ``x``; the true effect is 1."""
    r = np.random.default_rng(11)
    unit, time = np.repeat(np.arange(N), T), np.tile(np.arange(1, T + 1), N)
    x = r.normal(size=N)
    g = np.where(r.random(N) < 1 / (1 + np.exp(-x)), np.where(r.random(N) < 0.5, 3, 4), 0)
    y = r.normal(size=N)[unit] + 0.5 * x[unit] * time + r.normal(size=N * T, scale=0.5)
    d = pd.DataFrame(dict(unit=unit, time=time, g=g[unit], x=x[unit], z=r.normal(size=N * T)))
    d["y"] = y + ((d.g > 0) & (d.time >= d.g))
    d["cl"] = d.unit // 8
    d["st"] = d.cl % 2
    d["w"] = r.uniform(0.5, 2, N)[unit]
    for k in range(N // 8):
        d[f"r{k}"] = d.w * np.where(d.cl == k, 0, (N // 8) / (N // 8 - 1))
    return d


def _fit(data, covariates=("x",), survey_design=None, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = CallawaySantAnna(**kw).fit(
            data, "y", "unit", "time", "g", covariates=list(covariates), survey_design=survey_design
        )
    return res, [str(w.message) for w in caught]


def _marked(messages):
    return [m for m in messages if MARK in m]


def _same(res, ref, counts=True, rtol=1e-10):
    keys = ["effect", "se", "t_stat", "p_value"] + (["n_treated", "n_control"] if counts else [])
    assert res.group_time_effects.keys() == ref.group_time_effects.keys()
    for gt, cell in res.group_time_effects.items():
        other = ref.group_time_effects[gt]
        assert cell["skip_reason"] == other["skip_reason"]
        np.testing.assert_allclose(
            [cell[k] for k in keys], [other[k] for k in keys], rtol=rtol, atol=1e-12
        )
    np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=rtol)
    if counts:
        for name in ("n_obs", "n_treated_units", "n_control_units"):
            assert getattr(res, name) == getattr(ref, name)


def _units(d, kind):
    first = d.drop_duplicates("unit").set_index("unit").g
    if kind == "control":
        return [first.index[first == 0][0]]
    if kind == "treated":
        return [first.index[first == 3][0]]
    return list(range(3, N, 40))


def _blank(d, bad):
    return d.assign(x=d.x.where(~bad))


class TestUnitsWithoutCovariates:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    @pytest.mark.parametrize("kind", ["control", "treated", "several"])
    def test_equals_the_fit_without_them(self, panel, method, control_group, base_period, kind):
        bad = panel.unit.isin(_units(panel, kind))
        kw = dict(estimation_method=method, control_group=control_group, base_period=base_period)
        res, messages = _fit(_blank(panel, bad), **kw)
        ref, _ = _fit(panel[~bad], **kw)
        _same(res, ref)
        assert len(_marked(messages)) == 1
        assert f"{len(_units(panel, kind))} unit(s)" in _marked(messages)[0]
        assert "has to hold among the remaining units" in _marked(messages)[0]
        assert "Unbalanced panel" not in " ".join(messages)

    def test_the_adjustment_is_kept(self, panel):
        # The confounded estimate without x is far from the adjusted one.
        complete, _ = _fit(panel)
        plain, _ = _fit(panel, covariates=())
        res, _ = _fit(_blank(panel, panel.unit == _units(panel, "control")[0]))
        assert abs(plain.att - complete.att) > 0.3
        assert abs(res.att - complete.att) < 0.05

    @pytest.mark.parametrize("extra", [dict(n_bootstrap=40, seed=3), dict(cluster="cl")])
    @pytest.mark.parametrize("method", METHODS)
    def test_bootstrap_and_cluster(self, panel, method, extra):
        bad = panel.unit.isin(_units(panel, "several"))
        res, _ = _fit(_blank(panel, bad), estimation_method=method, **extra)
        ref, _ = _fit(panel[~bad], estimation_method=method, **extra)
        _same(res, ref)
        for how in ("simple", "event_study", "group"):
            a, b = res.aggregate(how), ref.aggregate(how)
            if how == "simple":
                np.testing.assert_allclose([a.att, a.se], [b.att, b.se], rtol=1e-10)
            else:
                pd.testing.assert_frame_equal(a.to_dataframe(), b.to_dataframe())

    def test_jackknife_warns_once(self, panel):
        bad = panel.unit.isin(_units(panel, "several"))
        kw = dict(estimation_method="reg", cluster="cl", vcov_type="jackknife")
        res, messages = _fit(_blank(panel, bad), **kw)
        ref, _ = _fit(panel[~bad], **kw)
        _same(res, ref)
        assert len(_marked(messages)) == 1

    def test_a_cohort_without_covariates_is_named(self, panel):
        res, messages = _fit(_blank(panel, panel.g == 3))
        ref, _ = _fit(panel[panel.g != 3])
        _same(res, ref)
        assert "No unit is left in cohort(s) 3." in _marked(messages)[0]


class TestSomeRowsWithoutCovariates:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
    def test_each_cell_uses_the_units_complete_at_its_base(self, panel, method, control_group):
        kw = dict(estimation_method=method, control_group=control_group)
        bad = (panel.time == 2) & panel.unit.isin(range(0, N, 9))
        res, messages = _fit(_blank(panel, bad), **kw)
        complete, _ = _fit(panel, **kw)
        without, _ = _fit(panel[~panel.unit.isin(panel.unit[bad])], **kw)
        used = set()
        for (g, t), cell in res.group_time_effects.items():
            base = g - 1 if t >= g else t - 1
            ref = (without if base == 2 else complete).group_time_effects[(g, t)]
            used.add(base)
            for key in ("effect", "se", "n_treated", "n_control"):
                assert cell[key] == pytest.approx(ref[key], rel=1e-10)
        assert used == {1, 2, 3}  # affected and unaffected base periods
        assert len(_marked(messages)) == 1
        assert res.n_obs == len(panel)

    @pytest.mark.parametrize("method", METHODS)
    def test_a_period_that_is_no_base_changes_nothing(self, panel, method):
        res, messages = _fit(_blank(panel, panel.time == T), estimation_method=method)
        ref, _ = _fit(panel, estimation_method=method)
        assert (res.att, res.se) == (ref.att, ref.se)
        assert res.group_time_effects == ref.group_time_effects
        assert not _marked(messages)

    def test_outcome_and_covariates_on_different_rows(self, panel):
        # Unit 0 has an outcome only in period 5 and covariates only before it: it
        # stays and is counted, and enters no cell.
        data = panel.copy()
        data.loc[(data.unit == 0) & (data.time < 5), "y"] = np.nan
        data.loc[(data.unit == 0) & (data.time == 5), "x"] = np.nan
        res, _ = _fit(data)
        ref, _ = _fit(panel[panel.unit != 0])
        assert res.att == pytest.approx(ref.att, rel=1e-10)
        assert res.n_treated_units + res.n_control_units == N
        assert res.n_obs == ref.n_obs + 1

    def test_missing_outcome_and_covariate_of_one_unit(self, panel):
        data = panel.copy()
        data.loc[(data.unit == 0) & (data.time == 4), "y"] = np.nan
        data.loc[(data.unit == 0) & (data.time == 2), "x"] = np.nan
        res, _ = _fit(data)
        only_y, _ = _fit(data.assign(x=panel.x))
        without, _ = _fit(panel[panel.unit != 0])
        for (g, t), cell in res.group_time_effects.items():
            base = g - 1 if t >= g else t - 1
            ref = (without if base == 2 else only_y).group_time_effects[(g, t)]
            assert cell["effect"] == pytest.approx(ref["effect"], rel=1e-10)

    @pytest.mark.parametrize("route", ["rcs", "unbalanced"])
    @pytest.mark.parametrize("method", METHODS)
    def test_row_routes_equal_the_fit_without_the_rows(self, panel, route, method):
        kw = dict(panel=False) if route == "rcs" else dict(allow_unbalanced_panel=True)
        data = panel.assign(unit=np.arange(len(panel))) if route == "rcs" else panel
        bad = pd.Series(np.random.default_rng(2).random(len(panel)) < 0.04)
        res, messages = _fit(_blank(data, bad), estimation_method=method, **kw)
        ref, _ = _fit(data[~bad], estimation_method=method, **kw)
        _same(res, ref)
        assert len(_marked(messages)) == 1
        assert f"{int(bad.sum())} row(s)" in _marked(messages)[0]

    def test_unbalanced_route_drops_an_empty_period(self, panel):
        bad = panel.time == 2
        for extra in ([], [7]):  # still rectangular (panel route), and not
            gone = bad | panel.index.isin(extra)
            res, messages = _fit(_blank(panel, gone), allow_unbalanced_panel=True)
            ref, _ = _fit(panel[~gone], allow_unbalanced_panel=True)
            _same(res, ref)
            assert "No row is left in period(s) 2." in _marked(messages)[0]

    def test_balance_e_keeps_cohorts_when_a_year_has_no_covariates(self):
        # Year 4 leaves the calendar on this route. It is the year after treatment of
        # cohort 3, which used to drop out of the balanced averages for that reason.
        r = np.random.default_rng(0)
        unit, time = np.repeat(np.arange(300), 7), np.tile(np.arange(1, 8), 300)
        g = np.array([0, 3, 5])[unit % 3]
        effect = np.where(g == 3, 2.0, 5.0) * ((g > 0) & (time >= g))
        d = pd.DataFrame(dict(unit=unit, time=time, g=g, x=r.normal(size=300)[unit]))
        d["y"] = 0.3 * time + effect + r.normal(size=len(d), scale=1e-3)
        gone = d.time == 4

        res, messages = _fit(_blank(d, gone), allow_unbalanced_panel=True)
        ref, _ = _fit(d[~gone], allow_unbalanced_panel=True)
        assert len(_marked(messages)) == 1
        got = res.aggregate("event_study", balance_e=1).to_dataframe()
        want = ref.aggregate("event_study", balance_e=1).to_dataframe()
        cols = [c for c in want.columns if want[c].dtype.kind in "if"]
        pd.testing.assert_frame_equal(got[cols], want[cols])
        on_impact = got.loc[got.event_time == 0, "att"].item()
        assert on_impact == pytest.approx(3.5, abs=0.01)  # both cohorts: (2 + 5) / 2

    def test_cross_section_keeps_an_empty_period(self, panel):
        data = panel.assign(unit=np.arange(len(panel)))
        res, messages = _fit(_blank(data, data.time == 2), panel=False)
        assert res.time_periods == [1, 2, 3, 4, 5]
        cell = res.group_time_effects[(3, 3)]
        assert np.isnan(cell["effect"]) and cell["skip_reason"] == "zero_treated_control"
        assert_nan_inference(cell)
        assert "(3, 3)" in _marked(messages)[0]
        assert "No row is left in period(s) 2." in _marked(messages)[0]


class TestCellsWithoutUnits:
    @pytest.mark.parametrize("boot", [{}, dict(n_bootstrap=40, seed=1)])
    @pytest.mark.parametrize("method", METHODS)
    def test_an_emptied_cell_is_nan_and_named(self, panel, method, boot):
        res, messages = _fit(
            _blank(panel, (panel.g == 3) & (panel.time == 2)), estimation_method=method, **boot
        )
        for t in (3, 4, 5):
            cell = res.group_time_effects[(3, t)]
            assert np.isnan(cell["effect"]) and cell["skip_reason"] == "zero_treated_control"
            assert_nan_inference(cell)
        text = _marked(messages)[0]
        assert "In 3 cell(s)" in text and "(3, 3), (3, 4), (3, 5)" in text
        assert "filled into every period" in text
        # The average is that of the other cohort's cells.
        later = [res.group_time_effects[(4, t)]["effect"] for t in (4, 5)]
        assert res.att == pytest.approx(np.mean(later)) and np.isfinite(res.se)

    def test_a_cell_empty_for_another_reason_is_not_named(self, panel):
        data = _blank(panel, panel.unit == _units(panel, "control")[0])
        data.loc[(data.g == 3) & (data.time == 2), "y"] = np.nan
        res, messages = _fit(data)
        assert np.isnan(res.group_time_effects[(3, 3)]["effect"])
        assert "is left:" not in _marked(messages)[0]

    @pytest.mark.parametrize(
        "kw", [{}, dict(allow_unbalanced_panel=True), dict(panel=False)], ids=str
    )
    def test_covariate_in_the_last_period_only(self, panel, kw):
        data = _blank(panel, panel.time < T)
        if "panel" in kw:
            data["unit"] = np.arange(len(data))
        with pytest.raises(ValueError, match="Could not estimate.*filled into every period"):
            _fit(data, **kw)

    @pytest.mark.parametrize("kw", [{}, dict(allow_unbalanced_panel=True)], ids=str)
    def test_no_complete_row(self, panel, kw):
        with pytest.raises(ValueError, match="no row has a value in every covariate.*'x'"):
            _fit(panel.assign(x=np.nan), **kw)
        with pytest.raises(ValueError, match="no row has a value in every covariate.*'x', 'z'"):
            odd = panel.unit % 2 == 1
            _fit(panel.assign(x=panel.x.where(odd), z=panel.z.where(~odd)), ("x", "z"), **kw)

    def test_no_unit_with_outcome_and_covariates(self, panel):
        odd = panel.unit % 2 == 1
        data = panel.assign(x=panel.x.where(odd), y=panel.y.where(~odd))
        with pytest.raises(ValueError, match="no unit has both an observed 'y'"):
            _fit(data)

    def test_no_comparison_unit_with_covariates(self, panel):
        with pytest.raises(ValueError, match="No never-treated units found.*missing: 'x'"):
            _fit(_blank(panel, panel.g == 0))

    @pytest.mark.parametrize("route", ["panel", "unbalanced", "rcs", "survey"])
    def test_universal_base_without_covariates_is_refused(self, panel, route):
        data = _blank(panel, (panel.g == 3) & (panel.time == 2))
        kw = {}
        if route == "rcs":
            data, kw = data.assign(unit=np.arange(len(data))), dict(panel=False)
        elif route == "unbalanced":
            kw = dict(allow_unbalanced_panel=True)
        elif route == "survey":
            kw = dict(survey_design=SurveyDesign(weights="w"))
        with pytest.raises(ValueError, match=r"cohort 3 \(base period 2\).*missing values in 'x'"):
            _fit(data, base_period="universal", **kw)

    def test_reference_cell_counts_the_usable_units(self, panel):
        first = _units(panel, "treated")[0]
        data = _blank(panel, (panel.unit == first) & (panel.time == 2))
        res, _ = _fit(data, base_period="universal")
        cell = res.group_time_effects[(3, 2)]
        assert cell["is_reference"]
        assert cell["n_treated"] == res.group_time_effects[(3, 3)]["n_treated"]
        assert cell["n_treated"] == panel[panel.g == 3].unit.nunique() - 1

    @pytest.mark.parametrize("survey", [False, True])
    def test_fewer_comparison_units_than_coefficients(self, survey):
        # One comparison unit keeps its covariate at period 2 and shares the value of
        # the treated units, so it covers them.
        r = np.random.default_rng(0)
        d = pd.DataFrame(
            [(u, t, 3 if u < 12 else 0) for u in range(24) for t in range(1, 4)],
            columns=["unit", "time", "g"],
        )
        d["x"] = np.where((d.unit < 12) | (d.unit % 2 == 0), 1.0, 0.0)
        d["y"] = r.normal(size=len(d)) + d.time * d.x
        d["w"] = 1.0 + d.unit % 3
        d.loc[(d.time == 2) & (d.unit > 12), "x"] = np.nan
        design = SurveyDesign(weights="w") if survey else None
        kw = dict(estimation_method="reg" if survey else "dr", survey_design=design)
        res, _ = _fit(d, base_period="varying", control_group="never_treated", **kw)
        cell = res.group_time_effects[(3, 3)]
        assert np.isnan(cell["effect"]) and cell["skip_reason"] == "non_finite_regression"
        assert cell["n_control"] == 1
        assert np.isfinite(res.group_time_effects[(3, 2)]["effect"])
        with pytest.raises(ValueError, match="Fewer observations"):
            _fit(d, rank_deficient_action="error", **kw)

    @pytest.mark.parametrize("method", ["reg", "dr"])
    def test_a_zero_weight_unit_does_not_decide_that(self, method):
        # Two comparison units with a weight and three coefficients; a third comparison
        # unit has weight zero, with its covariate at a base period present or missing.
        r = np.random.default_rng(4)
        d = pd.DataFrame(
            [(u, t, 3 if u < 10 else 4 if u < 20 else 0) for u in range(23) for t in range(1, 5)],
            columns=["unit", "time", "g"],
        )
        d["x"], d["z"], d["w"] = 1.0, 2.0, np.where(d.unit == 22, 0.0, 1.0)
        d["y"] = r.normal(size=len(d)) + ((d.g > 0) & (d.time >= d.g))
        kw = dict(estimation_method=method, control_group="not_yet_treated")
        gone = (d.unit == 22) & (d.time == 2)
        filled, _ = _fit(d, ("x", "z"), SurveyDesign(weights="w"), **kw)
        blank, messages = _fit(_blank(d, gone), ("x", "z"), SurveyDesign(weights="w"), **kw)
        _same(blank, filled, counts=False)
        reasons = {c["skip_reason"] for c in blank.group_time_effects.values()}
        assert reasons == {None, "non_finite_regression"}
        assert not _marked(messages)


def _design(kind):
    if kind == "jk1":
        names = [f"r{k}" for k in range(N // 8)]
        return SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")
    return SurveyDesign(weights="w", strata="st", psu="cl", nest=True)


class TestSurveyDesigns:
    @pytest.mark.parametrize("kind", ["psu", "jk1"])
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("is_panel", [True, False])
    def test_equals_a_subpopulation_with_the_values_filled(self, panel, kind, method, is_panel):
        data = panel if is_panel else panel.assign(unit=np.arange(len(panel)))
        bad = panel.unit.isin([*range(8), 40, 77])  # cluster 0 has no covariates at all
        design = _design(kind)
        kw = dict(estimation_method=method, panel=is_panel)
        res, messages = _fit(_blank(data, bad), survey_design=design, **kw)
        sub_design, sub = design.subpopulation(data, (~bad).to_numpy())
        ref, _ = _fit(sub, survey_design=sub_design, **kw)
        _same(res, ref, counts=False)
        assert res.survey_metadata.df_survey == ref.survey_metadata.df_survey
        if kind == "psu":
            assert res.survey_metadata.n_psu == N // 8
        gone = 10 * (1 if is_panel else T)
        assert res.n_treated_units + res.n_control_units == (N if is_panel else N * T) - gone
        assert res.n_obs == N * T - 10 * T
        assert len(_marked(messages)) == 1

    @pytest.mark.parametrize("kind", ["psu", "jk1"])
    @pytest.mark.parametrize("method", METHODS)
    def test_a_unit_missing_at_one_base_period(self, panel, kind, method):
        # Reference per cell: those units out of the domain in every cell.
        design = _design(kind)
        out = panel.unit.isin([3, 40, 77])
        kw = dict(estimation_method=method)
        res, _ = _fit(_blank(panel, out & (panel.time == 2)), survey_design=design, **kw)
        full, _ = _fit(panel, survey_design=design, **kw)
        sub_design, sub = design.subpopulation(panel, (~out).to_numpy())
        without, _ = _fit(sub, survey_design=sub_design, **kw)
        for (g, t), cell in res.group_time_effects.items():
            base = g - 1 if t >= g else t - 1
            ref = (without if base == 2 else full).group_time_effects[(g, t)]
            for key in ("effect", "se", "p_value"):  # the p-value rests on the cell's df
                assert cell[key] == pytest.approx(ref[key], rel=1e-9)

    @pytest.mark.parametrize("is_panel", [True, False])
    def test_an_emptied_cohort_is_named(self, panel, is_panel):
        # Its label stays in the design, with weight zero.
        data = panel if is_panel else panel.assign(unit=np.arange(len(panel)))
        res, messages = _fit(
            _blank(data, data.g == 3), survey_design=_design("psu"), panel=is_panel
        )
        assert np.isnan(res.group_time_effects[(3, 3)]["effect"])
        assert np.isfinite(res.att)
        assert "No unit is left in cohort(s) 3." in _marked(messages)[0]

    def test_attgt_weights_ignore_a_unit_outside_the_sample(self, panel):
        out = panel.unit == 5
        design, sub = SurveyDesign(weights="w").subpopulation(panel, (~out).to_numpy())
        kw = dict(survey_design=design, control_group="never_treated", base_period="universal")
        ref = attgt_weights(_fit(sub, **kw)[0], type="simple")
        got = attgt_weights(_fit(_blank(sub, out & (sub.time == 2)), **kw)[0], type="simple")
        pd.testing.assert_frame_equal(got.weights, ref.weights)

    @pytest.mark.parametrize("is_panel", [True, False])
    def test_silent_about_rows_outside_the_sample(self, panel, is_panel):
        data = panel if is_panel else panel.assign(unit=np.arange(len(panel)))
        out = panel.unit == 5
        design, sub = _design("psu").subpopulation(data, (~out).to_numpy())
        res, messages = _fit(_blank(sub, out), survey_design=design, panel=is_panel)
        ref, _ = _fit(sub, survey_design=design, panel=is_panel)
        _same(res, ref, counts=False)
        assert not _marked(messages)
        # Nor about rows without an outcome.
        gone = data.assign(y=data.y.where(~out))
        assert not _marked(_fit(_blank(gone, out), panel=is_panel)[1])


class TestDownstream:
    def test_total_with_and_without_a_cluster(self, panel):
        first = _units(panel, "treated")[0]
        data = _blank(panel, (panel.unit == first) & (panel.time == 2))
        plain = _fit(data)[0]
        by_hand = sum(
            cell["n_treated"] * cell["effect"]
            for (g, t), cell in plain.group_time_effects.items()
            if t >= g
        )
        for res in (plain, _fit(data, cluster="cl")[0]):
            total = res.aggregate("total")
            assert total.att[0] == pytest.approx(by_hand, rel=1e-12)
            assert np.isfinite(total.se[0])

    def test_attgt_weights(self, panel):
        kw = dict(control_group="never_treated", base_period="universal")
        lost, _ = _fit(_blank(panel, (panel.unit == 0) & (panel.time == 2)), **kw)
        assert lost._aggregation_kit.bookkeeping["is_balanced"] is False
        with pytest.raises(ValueError):
            attgt_weights(lost, type="overall")
        # Period 1 is no base, and units without any covariate leave the sample.
        for bad in ((panel.unit == 0) & (panel.time == 1), panel.unit == 0):
            kept, _ = _fit(_blank(panel, bad), **kw)
            assert kept._aggregation_kit.bookkeeping["is_balanced"] is True
            assert attgt_weights(kept, type="overall").n_cells > 0


class TestInputForms:
    @pytest.mark.parametrize("extra", [{}, dict(cluster="cl")], ids=str)
    @pytest.mark.parametrize("missing_outcome", [False, True])
    def test_categorical_units_that_leave(self, panel, extra, missing_outcome):
        # pandas 2 groups by unused categories unless they are removed.
        bad, silent = panel.unit.isin([3, 40]), panel.unit == (7 if missing_outcome else -1)
        kw = dict(control_group="never_treated", base_period="universal", **extra)
        data = _blank(panel, bad).assign(y=panel.y.where(~silent))
        data["unit"] = data["unit"].astype("category")
        res, _ = _fit(data, allow_unbalanced_panel=True, **kw)
        ref, _ = _fit(panel[~bad & ~silent], **kw)
        _same(res, ref)
        assert np.isfinite(res.se)
        pd.testing.assert_frame_equal(
            attgt_weights(res, type="simple").weights, attgt_weights(ref, type="simple").weights
        )

    @pytest.mark.parametrize("is_panel", [True, False])
    def test_categorical_covariate_with_number_labels(self, panel, is_panel):
        data = panel.assign(x=(panel.x > 0) + (panel.x > 1) * 1.0)
        data = _blank(data, (panel.unit == 5) & (panel.time == 2))
        if not is_panel:
            data["unit"] = np.arange(len(data))
        res, messages = _fit(data.assign(x=data.x.astype("category")), panel=is_panel)
        ref, _ = _fit(data, panel=is_panel)
        _same(res, ref)
        assert len(_marked(messages)) == 1

    @pytest.mark.parametrize("dtype", ["Float64", "object", "double[pyarrow]"])
    @pytest.mark.parametrize("is_panel", [True, False])
    def test_storage(self, panel, dtype, is_panel):
        if "pyarrow" in dtype:
            pytest.importorskip("pyarrow")
        data = _blank(panel, panel.unit.isin([3, 40]) | ((panel.unit == 9) & (panel.time == 2)))
        if not is_panel:
            data["unit"] = np.arange(len(data))
        res, _ = _fit(data.assign(x=data.x.astype(dtype)), panel=is_panel)
        ref, _ = _fit(data, panel=is_panel)
        _same(res, ref, rtol=1e-12)

    @pytest.mark.parametrize("container", [tuple, pd.Index, iter])
    def test_any_container_of_names(self, panel, container):
        data = _blank(panel, panel.unit == 3).assign(unit=np.arange(len(panel)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = CallawaySantAnna(panel=False).fit(
                data, "y", "unit", "time", "g", covariates=container(["x"])
            )
        _same(res, _fit(data, panel=False)[0])

    def test_a_duplicate_row_is_still_refused(self, panel):
        data = pd.concat([panel, panel.iloc[[0]].assign(x=np.nan)], ignore_index=True)
        for flag in (False, True):
            with pytest.raises(ValueError, match="[Dd]uplicate"):
                _fit(data, allow_unbalanced_panel=flag)


GOLDEN = Path(__file__).parents[1] / "benchmarks/data/cs_missing_covariates_golden.json"


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden file not present")
class TestAgainstR:
    """R ``did`` 2.5.1 with ``DRDID`` 1.4.1 (before 1.4.0 the standard error of
    ``drdid_rc`` has a sign error). ``dr`` is not exact on a panel, with or without missing
    values: the control weights are normalized differently (REGISTRY.md). The unbalanced
    route applies ``sqrt(G / (G - 1))`` to the standard error.
    """

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("covariate", ["x_one", "x_units", "x_rows"])
    def test_cells_and_average(self, method, covariate):
        golden = json.loads(GOLDEN.read_text())
        data = pd.DataFrame(golden["data"]).astype(float)
        (ref,) = [f for f in golden["fits"] if (f["method"], f["covariate"]) == (method, covariate)]
        by_row = covariate == "x_rows"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = CallawaySantAnna(estimation_method=method, allow_unbalanced_panel=by_row).fit(
                data, "y", "unit", "period", "g", covariates=[covariate]
            )
        factor = np.sqrt(ref["n_units"] / (ref["n_units"] - 1)) if by_row else 1.0
        cells = [res.group_time_effects[gt] for gt in zip(ref["g"], ref["t"])]
        att = [c["effect"] for c in cells] + [res.att]
        se = [c["se"] for c in cells] + [res.se]
        exact = method != "dr" or by_row
        np.testing.assert_allclose(
            att, ref["att"] + [ref["overall_att"]], atol=1e-9 if exact else 5e-3
        )
        np.testing.assert_allclose(
            np.divide(se, factor),
            ref["se"] + [ref["overall_se"]],
            rtol=1e-8 if exact else 5e-3,
        )
