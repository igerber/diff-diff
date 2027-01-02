"""CallawaySantAnna panel cells whose sampling variance is not identified.

Each group's influence-function component is centered within the group, so
outcome variation confined to one sampling unit (a unit, or a PSU under
``cluster=`` or a survey design) that the group's fit absorbs never reaches a
score, and the analytical SE misses that unit's variance. On the panel route
a cell is withheld (NaN inference on it and on every aggregate over it, with
a warning) when its control side spans fewer than two sampling units, when the
control outcome regression (``reg``/``dr`` with covariates) has a unit or PSU
at leverage 1. A cell with one treated sampling unit has no inference either, but an
aggregate keeps its SE if one of its cells has two or more, and is withheld otherwise.
REGISTRY, CallawaySantAnna, panel cells whose variance is not
identified.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, PreTrendsPower, SurveyDesign
from tests.conftest import assert_nan_inference

NAN_MARKER = "so its sampling variance cannot be estimated"
UNDER_MARKER = "is not in the standard error"  # replicate weights only
LONE_MARKER = "so the data do not show how that side varies"

# Values from main at 56fc2fce (before the guard), on the fixtures below: the
# guard only withholds inference, so point estimates (and the SEs it keeps)
# must not move.
PINS = {
    "single_control_ipw_cov": 3.105006266604875,
    "single_control_ipw_survey": 3.1050062666048754,
    "two_controls_dr": 3.037998501756867,
    # with the rule replaced by a no-op (it only post-processes fitted cells)
    "absorbed_ipw": 2.6756343735816723,
    "jackknife_leverage_one_se": 0.30799183368347954,
    "single_treated_plain_se_2": 0.2221806230252403,
    "single_treated_plain_se_3": 0.24764923656770807,
    "single_treated_unit_clusters_se_2": 0.22402447723857172,
    "single_treated_unit_clusters_se_3": 0.24970445219387816,
}


def _build(units, periods=2, seed=0, effect=2.0):
    """One row per unit and period. ``units``: list of dicts with keys
    ``g`` (first treatment period, 0 = never), and optional ``cl``, ``x``,
    ``z``, ``b``, ``st``, ``fpc``, ``w``. Outcome: ``x`` + unit effect +
    ``effect`` once treated + N(0, 1) noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for u, spec in enumerate(units):
        g = spec["g"]
        alpha = rng.normal()
        for t in range(1, periods + 1):
            y = spec.get("x", 0.0) + alpha + effect * (g > 0 and t >= g) + rng.normal()
            row = dict(unit=u, period=t, first_treat=g, y=y)
            for k in ("cl", "x", "z", "b", "st", "fpc", "w"):
                if k in spec:
                    row[k] = spec[k]
            rows.append(row)
    return pd.DataFrame(rows)


def _units(g, n, start=0, **fixed):
    rng = np.random.default_rng(1000 + start + 37 * n + int(g))
    out = []
    for i in range(n):
        spec = dict(g=g, cl=f"c{start + i}", x=float(rng.normal()), z=float(rng.normal()))
        spec.update({k: (v(i) if callable(v) else v) for k, v in fixed.items()})
        out.append(spec)
    return out


def _fit(est, data, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = est.fit(data, "y", "unit", "period", "first_treat", **kw)
        es = res.aggregate("event_study")
        grp = res.aggregate("group")
    return res, es, grp, caught


def _msgs(caught, marker):
    return [str(w.message) for w in caught if marker in str(w.message)]


def _cell(res, g, t):
    eff = res.group_time_effects[(g, t)]
    return {k: eff[k] for k in ("se", "t_stat", "p_value", "conf_int")}


def _assert_nan_cell(res, g, t, finite_effect=True):
    eff = res.group_time_effects[(g, t)]
    if finite_effect:
        assert np.isfinite(eff["effect"])
    assert np.isnan(eff["se"])
    assert_nan_inference(_cell(res, g, t))
    assert isinstance(eff["conf_int"], tuple) and len(eff["conf_int"]) == 2


def _assert_nan_overall(res):
    assert np.isnan(res.se) and np.isnan(res.t_stat) and np.isnan(res.p_value)
    assert np.isnan(res.conf_int[0]) and np.isnan(res.conf_int[1])


def _assert_nan_row(agg, label_attr, label):
    i = list(getattr(agg, label_attr)).index(label)
    for f in ("se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"):
        assert np.isnan(getattr(agg, f)[i]), f


def _assert_finite_cell(res, g, t):
    assert np.isfinite(res.group_time_effects[(g, t)]["se"])


# --- fixtures -------------------------------------------------------------


def single_control(n_t=40):
    return _build(_units(2, n_t) + _units(0, 1, start=500))


def two_controls_one_has_b(n_t=40):
    treated = _units(2, n_t, b=lambda i: float(i % 2))
    controls = _units(0, 2, start=500, b=lambda i: float(i == 0))
    return _build(treated + controls)


def single_treated_unit(cluster_pair=False):
    # Cohort 2: one unit (or two units in one cluster); cohort 3 healthy.
    if cluster_pair:
        c2 = _units(2, 2, start=900, cl="T")
    else:
        c2 = _units(2, 1, start=900)
    return _build(c2 + _units(3, 30, start=100) + _units(0, 30, start=500), periods=3)


def controls_clustered(n_clusters):
    return _build(_units(2, 40) + _units(0, 30, start=500, cl=lambda i: f"C{i % n_clusters}"))


def treated_cohort_in_one_cluster():
    return _build(
        _units(2, 20, cl="T") + _units(3, 20, start=100) + _units(0, 30, start=500), periods=4
    )


def absorbed(n_clusters):
    levels = (-1.0, 1.0) if n_clusters == 2 else (-1.0, 0.0, 1.0)
    controls = _units(
        0,
        10 * n_clusters,
        start=500,
        cl=lambda i: f"C{i % n_clusters}",
        x=lambda i: levels[i % n_clusters],
    )
    return _build(_units(2, 40) + controls)


def leverage_one_row():
    treated = _units(2, 40, b=lambda i: float(i % 2), w=1.0)
    controls = _units(0, 30, start=500, b=lambda i: float(i == 0), w=1.0)
    return _build(treated + controls)


# --- tests ----------------------------------------------------------------


class TestPanelVarianceUnidentified:
    @pytest.mark.parametrize(
        "route",
        [
            "vectorized_nocov",
            "vectorized_nocov_boot",
            "vectorized_cov_reg",
            "ipw_cov",
            "ipw_survey",
        ],
    )
    def test_single_control(self, route):
        data = single_control()
        data["w"] = 1.0
        kw = {}
        est_kw = dict(estimation_method="reg")
        if route == "vectorized_nocov_boot":
            est_kw.update(n_bootstrap=99, seed=0)
        if route in ("vectorized_cov_reg", "ipw_cov"):
            # One control covers the treated units only if they share its value.
            data["x"] = 0.5
        if route == "vectorized_cov_reg":
            kw = dict(covariates=["x"])
        if route == "ipw_cov":
            est_kw = dict(estimation_method="ipw")
            kw = dict(covariates=["x"])
        if route == "ipw_survey":
            est_kw = dict(estimation_method="ipw")
            kw = dict(survey_design=SurveyDesign(weights="w"))
        res, es, grp, caught = _fit(CallawaySantAnna(**est_kw), data, **kw)
        _assert_nan_cell(res, 2, 2)
        _assert_nan_overall(res)
        _assert_nan_row(grp, "label", 2)
        _assert_nan_row(es, "event_time", 0)
        if route.startswith("vectorized"):
            d = data.pivot(index="unit", columns="period", values="y")
            change = d[2] - d[1]
            g = data.groupby("unit").first_treat.first()
            ref = change[g == 2].mean() - change[g == 0].mean()
        else:
            ref = PINS[f"single_control_{route}"]
        assert res.group_time_effects[(2, 2)]["effect"] == pytest.approx(ref, rel=1e-10)
        assert len(_msgs(caught, NAN_MARKER)) == 1
        assert not _msgs(caught, UNDER_MARKER)

    @pytest.mark.parametrize("variant", ["dr", "survey_reg", "cluster_reg", "reg_error"])
    def test_single_control_general_route_raises(self, variant):
        # Fewer controls than outcome-regression parameters: the general route has no
        # estimate for the cell, and the fit has no other cell; the vectorized reg route
        # fits the reduced design instead.
        # The treated units share the control's covariate value, so it covers them.
        data = single_control()
        data["x"] = 0.5
        data["w"] = 1.0
        kw = dict(covariates=["x"])
        if variant == "dr":
            est = CallawaySantAnna(estimation_method="dr")
        elif variant == "survey_reg":
            est = CallawaySantAnna(estimation_method="reg")
            kw["survey_design"] = SurveyDesign(weights="w")
        elif variant == "cluster_reg":
            # cluster= builds an internal survey design: the general route.
            est = CallawaySantAnna(estimation_method="reg", cluster="cl")
        else:
            est = CallawaySantAnna(estimation_method="reg", rank_deficient_action="error")
        match = "Fewer observations" if variant == "reg_error" else "fewer observations than coef"
        with pytest.raises(ValueError, match=match):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(data, "y", "unit", "period", "first_treat", **kw)

    def test_two_controls_dr_flagged(self):
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="dr"), two_controls_one_has_b(), covariates=["b"]
        )
        _assert_nan_cell(res, 2, 2)
        assert res.group_time_effects[(2, 2)]["effect"] == pytest.approx(
            PINS["two_controls_dr"], rel=1e-10
        )
        assert len(_msgs(caught, NAN_MARKER)) == 1

    @pytest.mark.parametrize("variant", ["plain", "unit_clusters", "two_in_one_cluster"])
    def test_single_treated_unit(self, variant):
        data = single_treated_unit(cluster_pair=variant == "two_in_one_cluster")
        kw = {} if variant == "plain" else dict(cluster="cl")
        res, es, grp, caught = _fit(CallawaySantAnna(estimation_method="reg", **kw), data)
        for t in (2, 3):
            _assert_nan_cell(res, 2, t)
        _assert_nan_row(es, "event_time", 1)
        _assert_nan_row(grp, "label", 2)
        assert np.isfinite(res.se) and np.isfinite(grp.se[1])
        assert np.isfinite(es.se[list(es.event_time).index(0)])  # cohorts 2 and 3
        assert 1 not in es.vcov_index and 0 in es.vcov_index
        fit_msg, event_msg, group_msg = _msgs(caught, LONE_MARKER)
        what = "cluster (PSU)" if variant == "two_in_one_cluster" else "unit"
        assert f"ATT(g=2, t=2), ATT(g=2, t=3) rests on a single {what}," in fit_msg
        assert "SyntheticControl" in fit_msg and "misses the variance of these" in fit_msg
        assert "usually too small when few other treated clusters remain" in fit_msg
        assert "event time 1 rests" in event_msg and "cohort 2 rests" in group_msg
        assert not _msgs(caught, NAN_MARKER) and not _msgs(caught, UNDER_MARKER)
        # The influence functions stay: the kept SEs are those of the plain formula.
        influence = res._aggregation_kit.influence
        se = np.sqrt(sum(np.sum(influence[(2, 2)][k] ** 2) for k in ("treated_inf", "control_inf")))
        assert np.isfinite(se)
        if variant == "plain":
            assert se == pytest.approx(PINS["single_treated_plain_se_2"], rel=1e-10)
        _assert_finite_cell(res, 3, 3)

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    @pytest.mark.parametrize("base_period", ["varying", "universal"])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_only_one_treated_unit(self, method, base_period, n_bootstrap):
        data = _build(_units(3, 1) + _units(0, 20, start=50), periods=5)
        est = CallawaySantAnna(
            estimation_method=method, base_period=base_period, n_bootstrap=n_bootstrap, seed=1
        )
        res, es, grp, caught = _fit(est, data)
        _assert_nan_overall(res)
        assert np.isfinite(res.att)
        assert res._inference_withheld_reason == "the treated side rests on a single unit"
        for g, t in res.group_time_effects:
            _assert_nan_cell(res, g, t)
        assert np.isfinite(es.att).all() and np.isnan(es.se).all() and np.isnan(grp.se).all()
        assert es.vcov is None
        fit_msg = _msgs(caught, LONE_MARKER)[0]
        assert "the overall ATT" in fit_msg and "keeps its" not in fit_msg
        if n_bootstrap:
            boot = res.bootstrap_results
            assert np.isnan(boot.overall_att_se) and np.isnan(boot.overall_att_ci).all()
            assert np.isnan(list(boot.group_time_ses.values())).all()
            assert boot.bootstrap_distribution is None
            assert es.cband_crit_value is None
            assert es.cband_lower is None or np.isnan(es.cband_lower).all()

    @pytest.mark.parametrize("kind", ["zero_df_survey", "noiseless"])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_withheld_when_there_is_no_p_value_to_withhold(self, kind, n_bootstrap):
        # Without degrees of freedom, and with a zero SE, the p-value is NaN already. The
        # SE and the covariance must go too: PreTrendsPower reads them.
        data = _build(_units(4, 1) + _units(0, 20, start=50), periods=6)
        kw = {}
        if kind == "noiseless":
            data["y"] = data.unit + data.period + 2.0 * data.first_treat.between(1, data.period)
        else:
            data["w"] = 1.0
            kw["survey_design"] = SurveyDesign(
                weights="w", strata="unit", psu="unit", lonely_psu="adjust"
            )
        est = CallawaySantAnna(base_period="universal", n_bootstrap=n_bootstrap, seed=0)
        res, es, grp, caught = _fit(est, data, **kw)
        assert _msgs(caught, LONE_MARKER)
        _assert_nan_overall(res)
        for g, t in res.group_time_effects:
            _assert_nan_cell(res, g, t)
        assert np.isfinite(res.att) and np.isfinite(es.att).all()
        assert np.isnan(es.se).all() and np.isnan(grp.se).all()
        assert es.vcov is None and es.vcov_index is None
        with pytest.raises(ValueError):
            PreTrendsPower().fit(es)

    def test_covariates_and_survey(self):
        data = _build(_units(3, 1, w=2.0) + _units(4, 6, w=1.0) + _units(0, 20, w=1.5), periods=5)
        data["unit"] = data.groupby(["unit"]).ngroup()
        res, es, _, _ = _fit(
            CallawaySantAnna(),
            data,
            covariates=["x"],
            survey_design=SurveyDesign(weights="w"),
        )
        _assert_nan_cell(res, 3, 3)
        _assert_finite_cell(res, 4, 4)
        _assert_nan_row(es, "event_time", 2)
        assert np.isfinite(res.se)

    def test_zero_weight_does_not_count(self):
        data = _build(_units(3, 1, w=1.0) + _units(3, 4, w=0.0) + _units(0, 20, w=1.0), periods=4)
        res, _, _, caught = _fit(CallawaySantAnna(), data, survey_design=SurveyDesign(weights="w"))
        _assert_nan_overall(res)
        assert _msgs(caught, LONE_MARKER)

    def test_band_without_the_withheld_event_time(self):
        # Two fits that differ only in the lone unit's last period: the event time that
        # rests on it alone is not in the band, so the critical value does not move.
        data = _build(_units(2, 1) + _units(3, 20, start=5) + _units(0, 30, start=50), periods=5)
        other = data.copy()
        other.loc[(other.unit == 0) & (other.period == 5), "y"] += 100
        est = CallawaySantAnna(n_bootstrap=199, seed=3)
        bands = [_fit(est, d)[1] for d in (data, other)]
        at = list(bands[0].event_time).index(3)
        for es in bands:
            assert np.isnan(es.se[at]) and np.isnan(es.cband_lower[at])
            assert 3 not in es.vcov_index
        assert np.isfinite(bands[0].cband_crit_value)
        assert bands[0].cband_crit_value == bands[1].cband_crit_value

    @pytest.mark.parametrize("sizes", [(1, 10), (1, 3), (1, 1)])
    @pytest.mark.parametrize("level", ["unit", "cluster", "shared_cluster", "state_psu"])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_average_needs_a_cohort_with_two_clusters(self, sizes, level, n_bootstrap):
        """A first cohort in one cluster (or of one unit) next to one of several."""
        per = 1 if level == "unit" else 6
        n, m = sizes
        cohort = {g: _units(g, k * per, start=200 * g) for g, k in ((3, n), (5, m), (0, 12))}
        for g, units in cohort.items():
            for i, spec in enumerate(units):
                spec["cl"] = f"s{g if level != 'shared_cluster' or not g else 3}-{i // per}"
                spec["w"] = 1.0 + i % 2
        data = _build([u for units in cohort.values() for u in units], periods=6)
        est, kw = dict(n_bootstrap=n_bootstrap, seed=4), {}
        if level == "state_psu":  # counties, sampled by state
            kw["survey_design"] = SurveyDesign(weights="w", psu="cl")
        elif level != "unit":
            est["cluster"] = "cl"
        res, es, grp, caught = _fit(CallawaySantAnna(**est), data, **kw)
        plain, plain_es, _, _ = _fit(
            CallawaySantAnna(),
            data,
            **({"survey_design": SurveyDesign(weights="w")} if kw else {}),
        )
        assert res.att == pytest.approx(plain.att, rel=1e-12)
        np.testing.assert_allclose(es.att, plain_es.att, rtol=1e-12)
        kept = m > 1
        for t in (3, 4, 5, 6):
            _assert_nan_cell(res, 3, t)
            assert np.isfinite(res.group_time_effects[(5, t)]["se"]) == kept
        assert np.isfinite([res.se, res.p_value, *res.conf_int]).all() == kept
        assert np.isfinite([res.se, res.p_value, *res.conf_int]).any() == kept
        # Cohort 5 has event times -3 to 1, cohort 3 has -1 to 3.
        finite = [e for e, se in zip(es.event_time, es.se) if np.isfinite(se)]
        assert finite == ([-3, -2, -1, 0, 1] if kept else [])
        assert (es.vcov is None) == (not kept)
        if kept:
            assert list(es.vcov_index) == finite and np.isfinite(es.vcov).all()
        assert list(np.isfinite(grp.se)) == [False, kept]
        if n_bootstrap:
            assert (res.bootstrap_results.bootstrap_distribution is not None) == kept
            assert (es.cband_crit_value is not None) == kept
        fit_msg = _msgs(caught, LONE_MARKER)[0]
        assert ("misses the variance of these" in fit_msg) == kept
        assert ("in each cohort" in fit_msg) == (not kept)
        assert not _msgs(caught, NAN_MARKER)

    @pytest.mark.parametrize("cluster", [None, "cl"])
    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_attrition_down_to_one_cluster_at_the_last_date(self, cluster, n_bootstrap):
        # The cohort has three units or clusters, the cell at the last date sees one of
        # them. Only that cell, and the event time that rests on it alone, are withheld.
        per = 4 if cluster else 1
        data = _build(
            _units(3, 3 * per, cl=lambda i: f"T{i // per}") + _units(0, 20, start=50), periods=5
        )
        data = data[~((data.period == 5) & data.unit.between(per, 3 * per - 1))]
        est = CallawaySantAnna(cluster=cluster, n_bootstrap=n_bootstrap, seed=1)
        res, es, grp, caught = _fit(est, data)
        _assert_nan_cell(res, 3, 5)
        _assert_finite_cell(res, 3, 4)
        _assert_nan_row(es, "event_time", 2)
        assert np.isfinite([res.se, res.p_value, *res.conf_int]).all()
        assert np.isfinite(grp.se[0]) and list(es.vcov_index) == [-1, 0, 1]
        if cluster is None and not n_bootstrap:
            # By hand: one cohort, so its three cells have equal weight, also the one
            # that has lost two of its three units.
            wide = data.pivot(index="unit", columns="period", values="y")
            arms = [(wide.index < 3, 1), (wide.index >= 3, -1)]
            psi = pd.Series(0.0, index=wide.index)
            for t in (3, 4, 5):
                for arm, sign in arms:
                    change = (wide[t] - wide[2])[arm].dropna()
                    part = sign * (change - change.mean()) / len(change) / 3
                    psi = psi.add(part, fill_value=0.0)
            assert res.se == pytest.approx(np.sqrt((psi**2).sum()), rel=1e-10)
        if n_bootstrap:
            assert np.isfinite(es.cband_crit_value)
        fit_msg, event_msg = _msgs(caught, LONE_MARKER)
        what = "cluster (PSU)" if cluster else "unit"
        assert f"ATT(g=3, t=5) rests on a single {what}," in fit_msg
        assert "a cell with two or more treated clusters" in fit_msg and "event time 2" in event_msg
        assert not _msgs(caught, NAN_MARKER)

    def test_average_of_thin_cells_over_different_units(self):
        # Every treated unit is seen at the base date and at one later date only.
        data = _build(_units(3, 3) + _units(0, 20, start=50), periods=5)
        data = data[(data.unit > 2) | (data.period < 3) | (data.period == data.unit + 3)]
        res, es, grp, caught = _fit(CallawaySantAnna(), data)
        assert np.isfinite(res.att) and np.isfinite(res.group_time_effects[(3, 2)]["se"])
        for t in (3, 4, 5):
            _assert_nan_cell(res, 3, t)
        _assert_nan_overall(res)
        assert np.isnan(grp.se[0]) and list(es.vcov_index) == [-1]
        assert (
            "the overall ATT rests on a single unit in each cell" in _msgs(caught, LONE_MARKER)[0]
        )

    @pytest.mark.parametrize("cluster", [None, "cl"])
    def test_thin_wave_of_a_repeated_cross_section(self, cluster):
        data = _build(
            _units(3, 24, cl=lambda i: f"T{i % 4}")
            + _units(0, 60, start=500, cl=lambda i: f"C{i % 12}"),
            periods=5,
        )
        thin = (data.cl != "T0") if cluster else (data.unit > 0)
        data = data[~((data.period == 5) & (data.first_treat == 3) & thin)]
        data = data.assign(unit=np.arange(len(data)))
        res, es, _, caught = _fit(CallawaySantAnna(cluster=cluster, panel=False), data)
        _assert_nan_cell(res, 3, 5)
        _assert_finite_cell(res, 3, 4)
        _assert_nan_row(es, "event_time", 2)
        assert np.isfinite(res.se)
        what = "cluster (PSU)" if cluster else "observation"
        assert f"ATT(g=3, t=5) rests on a single {what}," in _msgs(caught, LONE_MARKER)[0]

    def test_cohort_and_comparison_side_in_one_cluster(self):
        # The comparison side goes first: nothing over the cells keeps an SE.
        data = _build(
            _units(2, 5, cl="T") + _units(3, 20, start=100) + _units(0, 30, start=500, cl="C"),
            periods=4,
        )
        res, es, _, caught = _fit(CallawaySantAnna(cluster="cl"), data)
        _assert_nan_overall(res)
        assert np.isnan(es.se).all() and np.isfinite(res.att)
        assert _msgs(caught, NAN_MARKER) and not _msgs(caught, LONE_MARKER)

    @pytest.mark.parametrize("n_sampled", [0, 4])
    def test_certainty_cohort_does_not_stand_in(self, n_sampled):
        # Cohort 2 is a single PSU; cohort 3 lies in a certainty stratum, whose variance is
        # zero by design. Together they show no treated-side variance: withheld.
        units = _units(2, 5, cl="T", st="S") + _units(3, 5, start=100, cl="K", st="K")
        units += _units(4, n_sampled, start=200, st="S") + _units(0, 30, start=500, st="S")
        design = SurveyDesign(psu="cl", strata="st", lonely_psu="certainty")
        res, _, grp, caught = _fit(
            CallawaySantAnna(), _build(units, periods=5), survey_design=design
        )
        _assert_nan_cell(res, 2, 2)
        _assert_finite_cell(res, 3, 3)
        assert np.isfinite(res.se) == bool(n_sampled)
        assert list(np.isfinite(grp.se)) == [False, True, True][: len(grp.se)]
        assert _msgs(caught, LONE_MARKER)

    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("lonely_psu", ["remove", "adjust", "certainty"])
    def test_removed_strata_do_not_count(self, lonely_psu, panel, n_bootstrap):
        # Cohort 2 is a single PSU. The two PSUs of cohort 3 are alone in their strata: "remove"
        # leaves their scores out of the variance, "adjust" uses them, and under "certainty"
        # they have no sampling variance.
        def fit(extra=()):
            units = _units(2, 5, cl="T", st="S") + list(extra)
            units += _units(3, 10, start=100, cl=lambda i: f"R{i % 2}", st=lambda i: f"L{i % 2}")
            units += _units(0, 40, start=500, cl=lambda i: f"C{i % 10}", st="S")
            data = _build(units, periods=5)
            if not panel:
                data["unit"] = np.arange(len(data))
            est = CallawaySantAnna(panel=panel, n_bootstrap=n_bootstrap, seed=1)
            design = SurveyDesign(psu="cl", strata="st", lonely_psu=lonely_psu)
            return _fit(est, data, survey_design=design)

        res, es, _, caught = fit()
        assert np.isfinite(res.att)
        _assert_nan_cell(res, 2, 2)
        if lonely_psu == "remove":
            _assert_nan_cell(res, 3, 3)
            _assert_nan_overall(res)
            for event_time in (0, 1, 2, 3):
                _assert_nan_row(es, "event_time", event_time)
            assert es.vcov is None or not set(es.vcov_index) & {0, 1, 2, 3}
            if n_bootstrap:
                assert np.isnan(np.asarray(es.cband_lower, dtype=float)).all()
            assert "or on none, that the variance uses" in _msgs(caught, LONE_MARKER)[0]
            assert not _msgs(caught, NAN_MARKER)
        else:
            _assert_finite_cell(res, 3, 3)
            assert np.isfinite(res.se) == (lonely_psu == "adjust")
        # Two PSUs in a stratum that the variance uses let the averages keep a standard error,
        # and give a cell of theirs one; next to a single one, removed PSUs do not help.
        sampled = _units(4, 10, start=200, cl=lambda i: f"E{i % 2}", st="S")
        assert np.isfinite(fit(sampled)[0].se)
        if lonely_psu == "remove":
            one = _units(3, 5, start=300, cl="E", st="S")
            _assert_nan_cell(fit(one)[0], 3, 3)

    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("lone_side", ["treated", "comparison"])
    @pytest.mark.parametrize("fixed_by", ["census", "certainty", "census and removed"])
    def test_census_psus_do_not_count_next_to_a_sampled_one(self, fixed_by, lone_side, panel):
        # Census PSUs have no sampling variance, so they do not show that of a single sampled
        # one beside them. Two sampled ones do, and a side in census PSUs only needs none.
        def fit(n_sampled, n_bootstrap=0):
            g, other = (3, 0) if lone_side == "treated" else (0, 3)
            big, one = dict(st="S", fpc=1000.0), 1.0 if "census" in fixed_by else 1000.0
            units = _units(g, 5, cl="K", st="K", fpc=one)
            if "removed" in fixed_by and n_sampled:
                units += _units(g, 5, start=50, cl="R", st="R", fpc=1000.0)
            for i in range(n_sampled):
                units += _units(g, 5, start=100 * (i + 1), cl=f"T{i}", **big)
            units += _units(other, 40, start=500, cl=lambda i: f"C{i % 10}", **big)
            data = _build(units, periods=4)
            if not panel:
                data["unit"] = np.arange(len(data))
            est = CallawaySantAnna(panel=panel, n_bootstrap=n_bootstrap, seed=1)
            lonely = "certainty" if fixed_by == "certainty" else "remove"
            design = SurveyDesign(psu="cl", strata="st", fpc="fpc", lonely_psu=lonely)
            return _fit(est, data, survey_design=design)

        for n_bootstrap in (0, 49):
            res, es, _, caught = fit(1, n_bootstrap)
            assert np.isfinite(res.att)
            _assert_nan_cell(res, 3, 3)
            _assert_nan_overall(res)
            _assert_nan_row(es, "event_time", 0)
            marker = LONE_MARKER if lone_side == "treated" else "do not count"
            assert "do not count" in _msgs(caught, marker)[0]
        for n_sampled in (0, 2):
            res = fit(n_sampled)[0]
            _assert_finite_cell(res, 3, 3)
            assert np.isfinite(res.se)

    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("n_bootstrap", [0, 49])
    @pytest.mark.parametrize("lonely_psu", ["adjust", "remove"])
    def test_census_stratum_of_one_psu_counts_under_adjust(self, lonely_psu, n_bootstrap, panel):
        # "adjust" keeps the score of a PSU that is alone in its stratum in the variance, also if
        # the stratum has no other PSU in the population. The count follows the variance.
        units = _units(3, 5, cl="K", st="K", fpc=1.0) + _units(
            3, 5, start=100, cl="T", st="S", fpc=1000.0
        )
        units += _units(0, 40, start=500, cl=lambda i: f"C{i % 10}", st="S", fpc=1000.0)
        data = _build(units, periods=4)
        if not panel:
            data["unit"] = np.arange(len(data))
        design = SurveyDesign(psu="cl", strata="st", fpc="fpc", lonely_psu=lonely_psu)
        est = CallawaySantAnna(panel=panel, n_bootstrap=n_bootstrap, seed=1)
        res, _, _, caught = _fit(est, data, survey_design=design)
        counts = lonely_psu == "adjust"
        assert np.isfinite(res.se) == np.isfinite(res.group_time_effects[3, 3]["se"]) == counts
        assert bool(_msgs(caught, LONE_MARKER)) == (not counts)

    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("fpc", [1.0, 2.0])
    def test_comparison_side_in_removed_strata(self, panel, fpc):
        # Every never-treated PSU is alone in its stratum. In a stratum that has one PSU in the
        # population (fpc 1) nothing is missing; otherwise the variance leaves that side out.
        units = _units(3, 40, cl=lambda i: f"T{i % 10}", st="S", fpc=1000.0)
        units += _units(
            0, 20, start=500, cl=lambda i: f"C{i % 4}", st=lambda i: f"L{i % 4}", fpc=fpc
        )
        data = _build(units, periods=4)
        if not panel:
            data["unit"] = np.arange(len(data))
        design = SurveyDesign(psu="cl", strata="st", fpc="fpc", lonely_psu="remove")
        res, _, _, caught = _fit(CallawaySantAnna(panel=panel), data, survey_design=design)
        assert np.isfinite(res.se) == (fpc == 1.0)
        if fpc != 1.0:
            _assert_nan_cell(res, 3, 3)
            told = [str(w.message) for w in caught if "do not count" in str(w.message)]
            assert len(told) == 1 and "lonely_psu='remove'" in told[0]

    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    @pytest.mark.parametrize("m", [8, 1])
    def test_repeated_cross_sections(self, method, m):
        # A cohort in one cluster, by the same rule as on a panel.
        data = _build(
            _units(3, 20, cl="T")
            + _units(4, 12 * m, start=100, cl=lambda i: f"S{i % m}")
            + _units(0, 60, start=500, cl=lambda i: f"C{i % 12}"),
            periods=5,
        )
        rng = np.random.default_rng(0)
        data = data.assign(unit=np.arange(len(data)), x=rng.normal(size=len(data)))
        est = dict(estimation_method=method, panel=False)
        res, es, grp, caught = _fit(CallawaySantAnna(cluster="cl", **est), data, covariates=["x"])
        plain = _fit(CallawaySantAnna(**est), data, covariates=["x"])[0]
        assert res.att == pytest.approx(plain.att, rel=1e-12)
        _assert_nan_cell(res, 3, 3)
        assert np.isfinite(res.group_time_effects[(4, 4)]["se"]) == (m > 1)
        assert np.isfinite(res.se) == (m > 1)
        assert list(np.isfinite(grp.se)) == [False, m > 1]
        _assert_nan_row(es, "event_time", 2)
        assert "a single cluster (PSU)" in _msgs(caught, LONE_MARKER)[0]
        assert not _msgs(caught, NAN_MARKER)

    def test_balance_e(self):
        # Cohort 5 has no effect at event time 2, so balancing leaves the lone cohort 3.
        data = _build(_units(3, 1) + _units(5, 10, start=5) + _units(0, 20, start=50), periods=5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = CallawaySantAnna().fit(data, "y", "unit", "period", "first_treat")
            full, balanced = res.aggregate("event_study"), res.aggregate("event_study", balance_e=2)
        assert np.isfinite(full.se[list(full.event_time).index(0)])
        assert np.isfinite(balanced.att).all() and np.isnan(balanced.se).all()

    def test_jackknife_unchanged(self):
        data = single_treated_unit()
        res, _, _, caught = _fit(CallawaySantAnna(vcov_type="jackknife"), data)
        assert not _msgs(caught, LONE_MARKER)
        assert np.isfinite(res.se) and res._inference_withheld_reason is None

    def test_replicate_weights_keep_se_with_warning(self):
        data = single_treated_unit()
        data["w"] = 1.0
        reps = [f"rep{k}" for k in range(5)]
        for k, col in enumerate(reps):
            data[col] = np.where(data["unit"] % 5 == k, 0.0, 1.25)
        design = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
        res, _, _, caught = _fit(CallawaySantAnna(), data, survey_design=design)
        assert not _msgs(caught, LONE_MARKER)
        assert len(_msgs(caught, UNDER_MARKER)) == 1
        _assert_finite_cell(res, 2, 2)

    def test_single_treated_unit_reused_as_comparison(self):
        # Under not_yet_treated the single unit of cohort 3 is a comparison unit
        # for cohort 2 at period 2, so in the overall ATT its omitted treated-side
        # term covaries with a kept term: the warning says the error can go either way.
        data = _build(_units(2, 20) + _units(3, 1, start=20) + _units(0, 20, start=21), periods=3)
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", control_group="not_yet_treated"), data
        )
        msgs = _msgs(caught, LONE_MARKER)
        assert "ATT(g=3, t=3)" in msgs[0]
        assert "err in either direction when a single one is on the comparison side" in msgs[0]
        _assert_nan_cell(res, 3, 3)
        assert np.isfinite(res.se)
        _assert_finite_cell(res, 2, 2)

    def test_controls_in_one_cluster(self):
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", cluster="cl"), controls_clustered(1)
        )
        _assert_nan_cell(res, 2, 2)
        _assert_nan_overall(res)
        assert len(_msgs(caught, NAN_MARKER)) == 1

    def test_two_control_clusters_not_flagged(self):
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", cluster="cl"), controls_clustered(2)
        )
        _assert_finite_cell(res, 2, 2)
        assert np.isfinite(res.se)
        assert not _msgs(caught, NAN_MARKER) and not _msgs(caught, UNDER_MARKER)

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_treated_cohort_in_one_cluster(self, n_bootstrap):
        res, es, grp, caught = _fit(
            CallawaySantAnna(
                estimation_method="reg", cluster="cl", n_bootstrap=n_bootstrap, seed=0
            ),
            treated_cohort_in_one_cluster(),
        )
        for t in (2, 3, 4):
            _assert_nan_cell(res, 2, t)
        for t in (3, 4):
            _assert_finite_cell(res, 3, t)
        _assert_nan_row(grp, "label", 2)
        i3 = list(grp.label).index(3)
        assert np.isfinite(grp.se[i3])
        finite = [e for e, s in zip(es.event_time, es.se) if np.isfinite(s)]
        assert finite == [-1, 0, 1]  # e = 0 and 1 mix cohorts 2 and 3, e = 2 is cohort 2 alone
        assert np.isfinite(res.se)
        assert es.vcov is not None
        assert list(es.vcov_index) == finite
        se_finite = [s for s in es.se if np.isfinite(s)]
        np.testing.assert_allclose(np.diag(np.asarray(es.vcov)), np.square(se_finite), rtol=1e-8)
        if n_bootstrap:
            for e, s, lo, hi in zip(es.event_time, es.se, es.cband_lower, es.cband_upper):
                if np.isfinite(s):
                    assert np.isfinite(lo) and np.isfinite(hi), e
                else:
                    assert np.isnan(lo) and np.isnan(hi), e
        assert not _msgs(caught, NAN_MARKER)
        assert "a single cluster (PSU)" in _msgs(caught, LONE_MARKER)[0]

    @pytest.mark.parametrize("method", ["reg", "dr"])
    @pytest.mark.parametrize(
        "n_clusters,covs,flagged",
        [(2, ["x"], True), (2, ["x", "z"], True), (3, ["x"], False)],
    )
    def test_absorbed_cluster_regression(self, method, n_clusters, covs, flagged):
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method=method, cluster="cl"),
            absorbed(n_clusters),
            covariates=covs,
        )
        if flagged:
            _assert_nan_cell(res, 2, 2)
            assert len(_msgs(caught, NAN_MARKER)) == 1
        else:
            _assert_finite_cell(res, 2, 2)
            assert not _msgs(caught, NAN_MARKER)

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    @pytest.mark.parametrize("n_clusters,flagged", [(2, True), (3, False)])
    def test_ipw_cluster_level_covariate(self, n_clusters, flagged, n_bootstrap):
        # Under ipw the comparison-design leverage check is a conservative
        # proxy for what the propensity correction absorbs (REGISTRY); with x
        # constant within each of two comparison clusters the propensity is
        # saturated and the correction cancels each cluster's shock.
        res, es, grp, caught = _fit(
            CallawaySantAnna(
                estimation_method="ipw", cluster="cl", n_bootstrap=n_bootstrap, seed=0
            ),
            absorbed(n_clusters),
            covariates=["x"],
        )
        if flagged:
            _assert_nan_cell(res, 2, 2)
            _assert_nan_overall(res)
            _assert_nan_row(grp, "label", 2)
            _assert_nan_row(es, "event_time", 0)
            assert res.group_time_effects[(2, 2)]["effect"] == pytest.approx(
                PINS["absorbed_ipw"], rel=1e-10
            )
            assert len(_msgs(caught, NAN_MARKER)) == 1
        else:
            _assert_finite_cell(res, 2, 2)
            assert np.isfinite(res.se)
            assert not _msgs(caught, NAN_MARKER)

    @pytest.mark.parametrize("route", ["vectorized", "survey"])
    def test_leverage_one_control_row(self, route):
        data = leverage_one_row()
        kw = dict(covariates=["b"])
        if route == "survey":
            kw["survey_design"] = SurveyDesign(weights="w")
        res, _, _, caught = _fit(CallawaySantAnna(estimation_method="reg"), data, **kw)
        _assert_nan_cell(res, 2, 2)
        assert len(_msgs(caught, NAN_MARKER)) == 1

    @pytest.mark.parametrize("where", ["positive", "zero_weight"])
    def test_nan_covariate_unit_leaves_before_the_leverage_check(self, where):
        # The unit with the NaN covariate (a treated one, or one of weight zero) leaves
        # the cell. The others keep the covariate, so the control at leverage 1 is
        # flagged as it is without the missing value.
        data = leverage_one_row()
        if where == "positive":
            data.loc[(data.unit == 0) & (data.period == 1), "b"] = np.nan
            design, fit_data = None, data
        else:
            extra = _build(_units(0, 1, start=800, b=np.nan, w=1.0), seed=9)
            extra["unit"] += data["unit"].max() + 1
            data = pd.concat([data, extra], ignore_index=True)
            last = data["unit"].max()
            design, fit_data = SurveyDesign(weights="w").subpopulation(
                data, (data["unit"] != last).to_numpy()
            )
        kw = dict(covariates=["b"])
        if design is not None:
            kw["survey_design"] = design
        res, _, _, caught = _fit(CallawaySantAnna(estimation_method="reg"), fit_data, **kw)
        _assert_nan_cell(res, 2, 2)
        assert np.isfinite(res.group_time_effects[(2, 2)]["effect"])
        assert res.group_time_effects[(2, 2)]["n_treated"] == (39 if where == "positive" else 40)
        assert len(_msgs(caught, NAN_MARKER)) == 1
        warned = any("Missing values in covariates" in str(w.message) for w in caught)
        assert warned == (where == "positive")

    @pytest.mark.parametrize("n_positive", [1, 2])
    def test_survey_subpopulation_one_control(self, n_positive):
        data = _build(_units(2, 40, w=1.0) + _units(0, 5, start=500, w=1.0))
        controls = sorted(data.loc[data.first_treat == 0, "unit"].unique())
        keep = ~data["unit"].isin(controls[n_positive:])
        design, sub = SurveyDesign(weights="w").subpopulation(data, keep.to_numpy())
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg"), sub, survey_design=design
        )
        if n_positive == 1:
            _assert_nan_cell(res, 2, 2)
            assert len(_msgs(caught, NAN_MARKER)) == 1
        else:
            _assert_finite_cell(res, 2, 2)
            assert not _msgs(caught, NAN_MARKER)

    @pytest.mark.parametrize("declared", [True, False])
    @pytest.mark.parametrize("arm", ["certainty", "census", "census_leverage"])
    def test_known_zero_exempt(self, arm, declared):
        kw = {}
        if arm == "certainty":
            # Controls: one PSU alone in its stratum.
            units = _units(2, 30, st="S", fpc=1e6) + _units(0, 10, start=500, cl="K", st="K")
            design = dict(psu="cl", strata="st")
            if declared:
                design["lonely_psu"] = "certainty"
        elif arm == "census":
            # Cohort 2 is one PSU of a two-PSU census stratum.
            units = (
                _units(2, 20, cl="P1", st="C", fpc=2.0)
                + _units(0, 10, start=500, cl="P2", st="C", fpc=2.0)
                + _units(0, 20, start=600, st="S", fpc=1e6)
            )
            design = dict(psu="cl", strata="st")
            if declared:
                design["fpc"] = "fpc"
        else:
            # Controls: a census stratum of two PSUs, covariate constant within
            # each, so the control regression absorbs both PSUs' levels.
            units = _units(2, 30, st="S", fpc=1e6) + _units(
                0,
                20,
                start=500,
                cl=lambda i: f"P{i % 2}",
                x=lambda i: (-1.0, 1.0)[i % 2],
                st="C",
                fpc=2.0,
            )
            design = dict(psu="cl", strata="st")
            if declared:
                design["fpc"] = "fpc"
            kw["covariates"] = ["x"]
        data = _build(units)
        if not declared and arm != "certainty":
            data = data.drop(columns="fpc")
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg"),
            data,
            survey_design=SurveyDesign(**design),
            **kw,
        )
        if declared:
            _assert_finite_cell(res, 2, 2)
            assert not _msgs(caught, NAN_MARKER)
        else:
            _assert_nan_cell(res, 2, 2)
            _assert_nan_overall(res)
            assert _msgs(caught, LONE_MARKER if arm == "census" else NAN_MARKER)

    def test_replicate_design_unit_rule(self):
        data = single_control()
        data["w"] = 1.0
        n_rep = 5
        unit_group = data["unit"] % n_rep
        reps = []
        for k in range(n_rep):
            col = f"rep{k}"
            data[col] = np.where(unit_group == k, 0.0, n_rep / (n_rep - 1))
            reps.append(col)
        design = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="JK1")
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg"), data, survey_design=design
        )
        _assert_nan_cell(res, 2, 2)
        assert len(_msgs(caught, NAN_MARKER)) == 1

    @pytest.mark.parametrize("shift", [0.0, 2.0])
    def test_jackknife_leverage_one_finite(self, shift):
        # One control alone has b = 1 (leverage 1: analytical inference is
        # NaN), the treated all have b = 0, so every delete-one refit still
        # identifies the treated counterfactual: the jackknife SE is finite,
        # no rule warning is issued, and recoding b leaves it unchanged.
        treated = _units(2, 40, b=0.0)
        controls = _units(0, 30, start=500, b=lambda i: float(i == 0))
        data = _build(treated + controls)
        data["b"] += shift
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", cluster="cl", vcov_type="jackknife"),
            data,
            covariates=["b"],
        )
        assert np.isfinite(res.group_time_effects[(2, 2)]["se"])
        assert res.se == pytest.approx(PINS["jackknife_leverage_one_se"], rel=1e-8)
        assert not _msgs(caught, NAN_MARKER) and not _msgs(caught, UNDER_MARKER)
        analytical, _, _, _ = _fit(
            CallawaySantAnna(estimation_method="reg", cluster="cl"), data, covariates=["b"]
        )
        _assert_nan_cell(analytical, 2, 2)

    @pytest.mark.parametrize("n_bootstrap", [0, 99])
    def test_unused_unit_category_no_census(self, n_bootstrap):
        # Four sampled PSUs with fpc=5 and every comparison unit in one PSU.
        # A categorical unit column with an unused category (which pandas < 3
        # would turn into an extra unit with a missing PSU, read as a fifth PSU
        # and so a census) gives the same NaN cell as plain labels.
        treated = _units(2, 30, cl=lambda i: f"P{1 + i % 3}", fpc=5.0, w=1.0)
        controls = _units(0, 10, start=500, cl="P0", fpc=5.0, w=1.0)
        plain = _build(treated + controls)
        plain["unit"] = "u" + plain["unit"].astype(str)
        labels = sorted(plain["unit"].unique())
        cat = plain.assign(unit=pd.Categorical(plain["unit"], categories=labels + ["unused"]))
        design = SurveyDesign(weights="w", psu="cl", fpc="fpc")
        for data in (plain, cat):
            res, _, _, caught = _fit(
                CallawaySantAnna(estimation_method="reg", n_bootstrap=n_bootstrap, seed=0),
                data,
                survey_design=design,
            )
            _assert_nan_cell(res, 2, 2)
            assert len(_msgs(caught, NAN_MARKER)) == 1

    def test_ipw_unconditional_fallback_not_flagged(self, monkeypatch):
        # When the logit fails, pscore_fallback="unconditional" drops the
        # covariates, so the comparison design's leverage (1 here: two units that
        # a dummy tells apart) is irrelevant and the cell matches the fit
        # without covariates (ATT 3, SE 1).

        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("no solution")

        monkeypatch.setattr("diff_diff.staggered.solve_logit", fail)
        spec = [
            (2, 1.0, (0, 0, 1), 3.0),
            (2, 1.0, (0, 0, 0), 5.0),
            (0, 1.0, (0, 0, 1), 0.0),
            (0, 1.0, (0, 0, 0), 2.0),
            (0, 0.0, (1, 1, 1), 9.0),
        ]
        rows = []
        for u, (g, w, d, change) in enumerate(spec):
            for t in (1, 2):
                y = change if t == 2 else 0.0
                rows.append(
                    dict(unit=u, period=t, first_treat=g, w=w, y=y, d1=d[0], d2=d[1], d3=d[2])
                )
        data = pd.DataFrame(rows)
        design = SurveyDesign(weights="w")
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="ipw", pscore_fallback="unconditional"),
            data,
            covariates=["d1", "d2", "d3"],
            survey_design=design,
        )
        assert any("Falling back to unconditional propensity" in str(w.message) for w in caught)
        cell = res.group_time_effects[(2, 2)]
        assert cell["effect"] == pytest.approx(3.0, rel=1e-12)
        assert cell["se"] == pytest.approx(1.0, rel=1e-12)
        assert not _msgs(caught, NAN_MARKER)

    def test_jackknife_deletion_makes_singleton(self):
        # Cohort 2 has two units in two clusters: only a delete-one refit
        # leaves it with one unit. The refit's "understated" warning concerns
        # the refit's own analytical SE, which the jackknife discards.
        data = _build(
            _units(2, 2, start=900) + _units(3, 20, start=100) + _units(0, 20, start=500),
            periods=3,
        )
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", cluster="cl", vcov_type="jackknife"), data
        )
        assert np.isfinite(res.se)
        assert not _msgs(caught, UNDER_MARKER)

    @pytest.mark.parametrize("n_late", [1, 10])
    def test_not_yet_treated_single_control(self, n_late):
        data = _build(_units(2, 30) + _units(4, n_late, start=700), periods=4)
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", control_group="not_yet_treated"), data
        )
        if n_late == 1:
            _assert_nan_cell(res, 2, 2)
            _assert_nan_cell(res, 2, 3)
            assert len(_msgs(caught, NAN_MARKER)) == 1
        else:
            _assert_finite_cell(res, 2, 2)
            assert not _msgs(caught, NAN_MARKER)
        for t in (2, 3, 4):
            cell = res.group_time_effects.get((4, t))
            if cell is not None:
                assert cell["skip_reason"] == "zero_treated_control"

    def test_pretreatment_only_flag_keeps_overall(self):
        data = _build(_units(4, 30) + _units(0, 30, start=500), periods=4)
        controls = sorted(data.loc[data.first_treat == 0, "unit"].unique())
        data.loc[data.unit.isin(controls[1:]) & (data.period == 1), "y"] = np.nan
        res, _, _, caught = _fit(CallawaySantAnna(estimation_method="reg"), data)
        _assert_nan_cell(res, 4, 2)
        _assert_finite_cell(res, 4, 3)
        _assert_finite_cell(res, 4, 4)
        assert np.isfinite(res.se)
        assert len(_msgs(caught, NAN_MARKER)) == 1
