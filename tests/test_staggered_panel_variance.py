"""CallawaySantAnna panel cells whose sampling variance is not identified.

Each group's influence-function component is centered within the group, so
outcome variation confined to one sampling unit (a unit, or a PSU under
``cluster=`` or a survey design) that the group's fit absorbs never reaches a
score, and the analytical SE misses that unit's variance. On the panel route
a cell is withheld (NaN inference on it and on every aggregate over it, with
a warning) when its control side spans fewer than two sampling units, when the
control outcome regression (``reg``/``dr`` with covariates) has a unit or PSU
at leverage 1, or when its treated side has two or more units in one PSU. A
treated side of exactly one unit keeps its SE with a warning that it is
understated. REGISTRY, CallawaySantAnna, panel cells whose variance is not
identified.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, SurveyDesign
from tests.conftest import assert_nan_inference

NAN_MARKER = "so its sampling variance cannot be estimated"
UNDER_MARKER = "is not in the standard error"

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
        if route == "vectorized_cov_reg":
            kw = dict(covariates=["x"])
        if route == "ipw_cov":
            est_kw = dict(estimation_method="ipw")
            kw = dict(covariates=["x"])
        if route == "ipw_survey":
            est_kw = dict(estimation_method="ipw")
            kw = dict(survey_design=SurveyDesign(weights="w"))
        res, es, grp, caught = _fit(CallawaySantAnna(**est_kw), data, **kw)
        # One control cannot identify [1, x] under reg: the point estimate is
        # not asserted on that route (TODO.md, rank-deficient comparison
        # regressions).
        _assert_nan_cell(res, 2, 2, finite_effect=route != "vectorized_cov_reg")
        _assert_nan_overall(res)
        _assert_nan_row(grp, "label", 2)
        _assert_nan_row(es, "event_time", 0)
        if route.startswith("vectorized_nocov"):
            d = data.pivot(index="unit", columns="period", values="y")
            change = d[2] - d[1]
            g = data.groupby("unit").first_treat.first()
            ref = change[g == 2].mean() - change[g == 0].mean()
        elif route == "vectorized_cov_reg":
            # One control cannot identify [1, x]: the counterfactual depends on
            # which column the rank rule drops, so the ATT is not pinned
            # (TODO.md, rank-deficient comparison regressions).
            ref = None
        else:
            ref = PINS[f"single_control_{route}"]
        if ref is not None:
            assert res.group_time_effects[(2, 2)]["effect"] == pytest.approx(ref, rel=1e-10)
        assert len(_msgs(caught, NAN_MARKER)) == 1
        assert not _msgs(caught, UNDER_MARKER)

    @pytest.mark.parametrize("variant", ["dr", "survey_reg", "cluster_reg", "reg_error"])
    def test_single_control_general_route_raises(self, variant):
        # Fewer controls than outcome-regression parameters: the general route
        # aborts the fit (tracked in TODO.md); the vectorized reg route fits
        # the reduced design instead.
        data = single_control()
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
        with pytest.raises(ValueError, match="Fewer observations"):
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
    def test_single_treated_unit_warns_keeps_se(self, variant):
        data = single_treated_unit(cluster_pair=variant == "two_in_one_cluster")
        kw = {} if variant == "plain" else dict(cluster="cl")
        res, _, _, caught = _fit(CallawaySantAnna(estimation_method="reg", **kw), data)
        if variant == "two_in_one_cluster":
            _assert_nan_cell(res, 2, 2)
            _assert_nan_cell(res, 2, 3)
            assert len(_msgs(caught, NAN_MARKER)) == 1
            assert not _msgs(caught, UNDER_MARKER)
        else:
            for t in (2, 3):
                se = res.group_time_effects[(2, t)]["se"]
                assert np.isfinite(se)
                assert se == pytest.approx(PINS[f"single_treated_{variant}_se_{t}"], rel=1e-10)
            msgs = _msgs(caught, UNDER_MARKER)
            assert len(msgs) == 1 and "(2, 2)" in msgs[0] and "(2, 3)" in msgs[0]
            assert not _msgs(caught, NAN_MARKER)
        _assert_finite_cell(res, 3, 3)

    def test_single_treated_unit_reused_as_comparison(self):
        # Under not_yet_treated the single unit of cohort 3 is a comparison unit
        # for cohort 2 at period 2, so its omitted treated-side term covaries
        # with a kept term: the warning says the error can go either way.
        data = _build(_units(2, 20) + _units(3, 1, start=20) + _units(0, 20, start=21), periods=3)
        res, _, _, caught = _fit(
            CallawaySantAnna(estimation_method="reg", control_group="not_yet_treated"), data
        )
        msgs = _msgs(caught, UNDER_MARKER)
        assert len(msgs) == 1 and "(3, 3)" in msgs[0]
        assert (
            "either direction when the unit also enters other cells as a comparison unit" in msgs[0]
        )
        assert np.isfinite(res.group_time_effects[(3, 3)]["se"])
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
        assert 0 not in finite  # e = 0 mixes cohorts 2 and 3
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
        assert len(_msgs(caught, NAN_MARKER)) == 1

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
    def test_nan_covariate_fallback_skips_leverage(self, where):
        # A NaN covariate in the cell makes it fall back to unconditional
        # estimation, so the control regression that would put a control at
        # leverage 1 is never fitted: no flag.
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
        _assert_finite_cell(res, 2, 2)
        assert not _msgs(caught, NAN_MARKER)
        assert any("Missing values in covariates" in str(w.message) for w in caught)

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
            assert len(_msgs(caught, NAN_MARKER)) == 1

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

    def test_ipw_unconditional_fallback_not_flagged(self):
        # Four positive-weight units and three dummies that tell them apart:
        # the logit fails and pscore_fallback="unconditional" drops the
        # covariates, so the comparison design's leverage is irrelevant and the
        # cell matches the fit without covariates (ATT 3, SE 1).
        spec = [
            (2, 1.0, (1, 0, 0), 3.0),
            (2, 1.0, (0, 1, 0), 5.0),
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
