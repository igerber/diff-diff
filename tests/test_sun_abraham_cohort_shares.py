"""The variance of the estimated cohort shares in SunAbraham's averages (#979).

Paper: Sun & Abraham (2021), Proposition 6. Rules: REGISTRY.md, SunAbraham, "Cohort shares in
the standard errors". ``fixtures/sun_abraham_fixed_shares.json`` holds the numbers of
``_sun_abraham_share_cases.CASES`` as computed at a0829c65d, before the shares' variance existed.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import diff_diff._cohort_shares as shares
from diff_diff import (
    CallawaySantAnna,
    SunAbraham,
    SurveyDesign,
    compute_pretrends_power,
)
from diff_diff.diagnostic_report import DiagnosticReport
from tests._sun_abraham_share_cases import (
    CASES,
    COLUMNS,
    FIXTURE,
    fit_case,
    numbers,
    share_panel,
)
from tests.conftest import assert_nan_inference

STORED = json.loads(FIXTURE.read_text())


def _fit(df, call=None, **config):
    return SunAbraham(**config).fit(df, **COLUMNS, **(call or {}))


def _quiet(df, call=None, **config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(df, call, **config)


def _ses(res):
    return np.array([res.se] + [res.event_study_effects[e]["se"] for e in _periods(res)])


def _periods(res):
    return sorted(res.event_study_effects)


def _share_sums(df, res, periods, level="unit", weight=None):
    """Each unit's (or cluster's) influence through the shares, written out from the formula."""
    d = df.assign(e=df["time"] - df["g"], m=1.0 if weight is None else df[weight])
    d = d[(d["g"] > 0) & d["e"].isin(periods)]
    effect = np.array([res.cohort_effects[g, e]["effect"] for g, e in zip(d["g"], d["e"])])
    average = np.average(effect, weights=d["m"])
    return (d["m"] * (effect - average) / d["m"].sum()).groupby(d[level]).sum()


def _unit_level(df, res, periods, weight=None):
    q = _share_sums(df, res, periods, weight=weight)
    n = df["unit"].nunique()
    return n / (n - 1) * (q**2).sum()


POST = (0, 1, 2)


@pytest.fixture(scope="module")
def panel():
    return share_panel()


class TestFormula:
    def test_one_event_time_is_proposition_6(self, panel):
        """w'Vw plus the variance of the effects over the treated units, by unit."""
        new, old = _fit(panel), _fit(panel, cohort_shares="fixed")
        treated = panel[panel["g"] > 0].groupby("g")["unit"].nunique()
        n = panel["unit"].nunique()
        for e in (0, 1):
            share = treated / treated.sum()
            effect = pd.Series({g: new.cohort_effects[g, e]["effect"] for g in treated.index})
            gap = effect - (share * effect).sum()
            first_term = (share * gap**2).sum() / treated.sum()
            fixed = old.event_study_effects[e]["se"] ** 2
            total = new.event_study_effects[e]["se"] ** 2
            # The covariance of the two parts is zero here but for rounding
            assert total == pytest.approx(fixed + n / (n - 1) * first_term, rel=1e-10)
            assert total > 1.5 * fixed

    @pytest.mark.parametrize(
        "sizes, cluster", [((1,), None), ((5,), "cl"), ((2, 10), "cl")], ids=str
    )
    def test_equals_callaway_santanna(self, sizes, cluster):
        """Without the small-sample factors the two estimators have the same covariance."""
        df = share_panel(120, cluster_sizes=sizes, by_cluster=cluster is not None)
        sa = _fit(df, cluster=cluster)
        cs = CallawaySantAnna(
            control_group="never_treated", base_period="universal", cluster=cluster
        ).fit(df, **COLUMNS)
        event_study = cs.aggregate("event_study")
        index = list(event_study.vcov_index)
        level = cluster or "unit"
        n, G = len(df), df[level].nunique()
        k = len(sa.cohort_effects)
        K = k + df["time"].nunique()  # time effects and the constant; units are nested
        cr1 = G / (G - 1) * (n - 1) / (n - K)
        fixed = _fit(df, cluster=cluster, cohort_shares="fixed")
        periods = [e for e in sa.event_study_vcov_index if e in index]

        # The regression's influence is the joint one less the shares', factor by factor
        fit = _captured_fit(df, cluster=cluster)
        joint, regression_only = {}, {}
        for name, es in [*((e, (e,)) for e in periods), ("att", POST)]:
            contrast = _contrast(df, sa, es)
            p = shares._regression_influence(fit, contrast)[:, 0]
            p = pd.Series(p).groupby(df[level]).sum()
            q = _share_sums(df, sa, es, level).reindex(p.index, fill_value=0.0)
            joint[name], regression_only[name] = p + q, p
            reported = sa.se if name == "att" else sa.event_study_effects[name]["se"]
            by_hand = ((np.sqrt(cr1) * p + np.sqrt(G / (G - 1)) * q) ** 2).sum()
            assert reported**2 == pytest.approx(by_hand, rel=1e-9)
            held = fixed.se if name == "att" else fixed.event_study_effects[name]["se"]
            assert held**2 == pytest.approx(cr1 * (p**2).sum(), rel=1e-9)

        factor = G / (G - 1) if cluster else 1.0
        assert sa.att == pytest.approx(cs.att, rel=1e-9)
        assert factor * (joint["att"] ** 2).sum() == pytest.approx(cs.se**2, rel=1e-8)
        block = np.array([[factor * (joint[a] * joint[b]).sum() for b in periods] for a in periods])
        at = [index.index(e) for e in periods]
        np.testing.assert_allclose(
            block, event_study.vcov[np.ix_(at, at)], rtol=1e-8, atol=1e-8 * np.abs(block).max()
        )

    @pytest.mark.parametrize("name", CASES)
    def test_fixed_reproduces_the_stored_numbers(self, panel, name):
        got = numbers(fit_case(name, panel, cohort_shares="fixed"))
        for key, stored in STORED[name].items():
            np.testing.assert_allclose(got[key], stored, rtol=1e-10, atol=1e-13, err_msg=key)

    @pytest.mark.parametrize("name", CASES)
    def test_estimated_shares_change_the_errors_only(self, panel, name):
        res = fit_case(name, panel)
        got = numbers(res)
        assert got["att"][0] == pytest.approx(STORED[name]["att"][0], rel=1e-10)
        for new, old in zip(got["event_study"], STORED[name]["event_study"]):
            assert new[0] == pytest.approx(old[0], rel=1e-10)
        assert res.se > 1.2 * STORED[name]["att"][1]
        diagonal = np.sqrt(np.diag(res.event_study_vcov))
        np.testing.assert_allclose(diagonal, _ses(res)[1:], rtol=1e-12)
        eigenvalues = np.linalg.eigvalsh(res.event_study_vcov)
        assert eigenvalues[0] > -1e-10 * eigenvalues[-1]

    @pytest.mark.parametrize("name", ["hc1_split", "hc1_rows", "classical", "hc2", "hc2_bm_split"])
    def test_no_whole_clusters_adds_the_unit_level_variance(self, panel, name):
        res = fit_case(name, panel)
        old = np.array([STORED[name]["att"][1]] + [r[1] for r in STORED[name]["event_study"]])
        extra = [_unit_level(panel, res, e) for e in [POST, *((e,) for e in _periods(res))]]
        np.testing.assert_allclose(_ses(res) ** 2, old**2 + extra, rtol=1e-9)

    @pytest.mark.parametrize("name", ["survey_split", "survey_rows"])
    def test_survey_without_whole_psus_counts_units(self, panel, name):
        res = fit_case(name, panel)
        share = _unit_level(panel, res, POST, weight="w")
        assert res.se**2 == pytest.approx(STORED[name]["att"][1] ** 2 + share, rel=1e-9)

    def test_missing_rows_are_summed_within_units_first(self):
        df = share_panel(120, drop=0.2)
        res = _fit(df, cluster=False)
        fixed = _fit(df, cluster=False, cohort_shares="fixed")
        assert res.se**2 == pytest.approx(fixed.se**2 + _unit_level(df, res, POST), rel=1e-9)

    @pytest.mark.parametrize(
        "name", ["hc1_covariate", "hc1_cluster", "hc2_bm_unit", "hc2_bm_cluster"]
    )
    def test_regression_part_reproduces_the_fixed_variance(self, panel, name, monkeypatch):
        """With the shares' influence set to zero the joint sum is w'Vw."""
        real = shares._share_influence

        def no_shares(*args):
            influence, matters = real(*args)
            return np.zeros_like(influence), matters

        monkeypatch.setattr(shares, "_share_influence", no_shares)
        np.testing.assert_allclose(
            numbers(fit_case(name, panel))["vcov"], STORED[name]["vcov"], rtol=1e-8, atol=1e-12
        )

    @pytest.mark.parametrize(
        "name", ["survey_psu", "survey_unit", "survey_aweight", "survey_fweight"]
    )
    def test_survey_regression_part(self, panel, name, monkeypatch):
        real = shares._share_influence
        monkeypatch.setattr(shares, "_share_influence", lambda *a: (0 * real(*a)[0], real(*a)[1]))
        np.testing.assert_allclose(
            numbers(fit_case(name, panel))["vcov"], STORED[name]["vcov"], rtol=1e-8, atol=1e-12
        )

    def test_collinear_covariate(self, panel):
        """A covariate without a coefficient leaves the variance alone."""
        df = panel.assign(x2=2 * panel["x"])
        with pytest.warns(UserWarning):
            both = _fit(df, {"covariates": ["x", "x2"]})
        one = _fit(df, {"covariates": ["x"]})
        np.testing.assert_allclose(_ses(both), _ses(one), rtol=1e-8)


def _captured_fit(df, call=None, **config):
    """The regression that the helper receives."""
    seen = []
    real = shares._share_adjusted_covariance
    import diff_diff.sun_abraham as module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            module,
            "_share_adjusted_covariance",
            lambda c, e, v, fit, **k: (seen.append(fit), real(c, e, v, fit, **k))[1],
        )
        _quiet(df, call, **config)
    return seen[0]


def _contrast(df, res, periods):
    """Shares of the cells of ``periods``, in the order of the regression's columns."""
    size = df[df["g"] > 0].assign(e=df["time"] - df["g"]).groupby(["g", "e"]).size()
    used = np.array([size[cell] if cell[1] in periods else 0 for cell in res.cohort_effects], float)
    return (used / used.sum())[:, None]


class TestDegreesOfFreedom:
    @pytest.mark.parametrize("name", ["hc2_bm_unit", "hc2_bm_cluster", "hc2_bm_split"])
    def test_formula(self, panel, name):
        res, old = fit_case(name, panel), fit_case(name, panel, cohort_shares="fixed")
        level = "cl" if name == "hc2_bm_cluster" else "unit"
        draws = panel[level].nunique()
        cap = draws - 1
        rows = [(res.se, old.se, old.inference_df, res.inference_df, res.p_value, res.att, POST)]
        for e in _periods(res):
            new, was = res.event_study_effects[e], old.event_study_effects[e]
            df = old.event_study_df[e], res.event_study_df[e]
            rows.append((new["se"], was["se"], *df, new["p_value"], new["effect"], (e,)))
        for se, fixed_se, bm, used, p, effect, periods in rows:
            share = draws / (draws - 1) * (_share_sums(panel, res, periods, level) ** 2).sum()
            a = fixed_se**2 / (fixed_se**2 + share)
            limit = max(bm, min(12, draws) - 1) if name == "hc2_bm_split" else cap
            assert used == pytest.approx(
                min(1 / (a**2 / bm + (1 - a) ** 2 / (draws - 1)), limit), rel=1e-8
            )
            assert p == pytest.approx(2 * stats.t.sf(abs(effect / se), used), rel=1e-6)
        assert res.inference_df != old.inference_df

    @pytest.mark.parametrize("size", [1e100, 1e-100])
    def test_free_of_the_outcome_unit(self, size):
        df = share_panel(40)
        base = _quiet(df, vcov_type="hc2_bm")
        res = _quiet(df.assign(y=df["y"] * size), vcov_type="hc2_bm")
        assert res.inference_df == pytest.approx(base.inference_df, rel=1e-6)
        assert res.se / size == pytest.approx(base.se, rel=1e-6)

    def test_undefined_bm_df_withholds(self, panel, monkeypatch):
        import diff_diff.linalg as linalg

        monkeypatch.setattr(
            linalg, "_compute_cr2_bm_contrast_dof", lambda X, c, b, m: np.full(m.shape[1], np.nan)
        )
        res = _fit(panel, vcov_type="hc2_bm")
        assert np.isfinite(res.se) and np.isnan(res.p_value) and np.isnan(res.t_stat)

    def test_bm_df_error_keeps_the_fallback(self, panel, monkeypatch):
        import diff_diff.linalg as linalg

        def fail(*args):
            raise ValueError("forced")

        monkeypatch.setattr(linalg, "_compute_cr2_bm_contrast_dof", fail)
        with pytest.warns(UserWarning, match="could not compute Bell-McCaffrey"):
            res = _fit(panel, vcov_type="hc2_bm")
        assert res.inference_df == panel["unit"].nunique() - 1
        assert np.isfinite(res.p_value)


class TestWhenSharesCannotMatter:
    @pytest.mark.parametrize("name", CASES)
    def test_one_cohort(self, name):
        df = share_panel()
        df = df[df["g"] != 4].reset_index(drop=True)
        new, old = fit_case(name, df), fit_case(name, df, cohort_shares="fixed")
        for key, value in numbers(old).items():
            np.testing.assert_array_equal(numbers(new)[key], value, err_msg=key)
        assert new.event_study_df == old.event_study_df or name.startswith("conley")

    def test_one_cohort_with_missing_rows_counts(self):
        """Units of one cohort then weigh the event times differently."""
        df = share_panel(120, drop=0.2)
        df = df[df["g"] != 4].reset_index(drop=True)
        df["y"] += 2.0 * ((df["g"] > 0) & (df["time"] == 5))
        new, old = _fit(df, cluster=False), _fit(df, cluster=False, cohort_shares="fixed")
        assert new.se**2 == pytest.approx(old.se**2 + _unit_level(df, new, POST), rel=1e-9)
        assert new.event_study_effects[0]["se"] == old.event_study_effects[0]["se"]

    def test_same_for_all_units(self):
        """As many rows as cells is not a row in each cell."""

        def same(cell, unit, mass=None):
            mass = np.ones(len(cell)) if mass is None else np.array(mass, float)
            cells = np.array([2, 5])
            return shares._same_for_all_units(cells, np.array(cell), np.array(unit), mass)

        assert same([2, 5, 5, 2, 9], [0, 0, 3, 3, 3])
        assert not same([2, 5, 2, 2], [0, 0, 3, 3])
        assert not same([2, 5, 2], [0, 0, 3])
        assert not same([2, 5, 2, 5], [0, 0, 3, 3], [1, 1, 1, 2])
        assert same([2, 5, 2, 5], [0, 0, 3, 3], [1, 1, 2, 2])


class TestSurvey:
    def test_strata_by_hand(self, panel):
        res = fit_case("survey_psu", panel)
        fit = _captured_fit(panel, CASES["survey_psu"][1])
        weight = panel["w"].to_numpy()
        cells = panel.assign(e=panel["time"] - panel["g"]).groupby(["g", "e"])["w"].sum()
        w = np.array([cells[c] if c[1] >= 0 else 0 for c in res.cohort_effects], float)
        w /= w.sum()
        X, u = fit.design, fit.residuals
        p = weight * u * (X @ np.linalg.solve(X.T @ (X * weight[:, None]), w))
        psu = pd.Series(p).groupby(panel["cl"]).sum()
        q = _share_sums(panel, res, POST, "cl", weight="w")
        total = psu.add(q, fill_value=0.0)
        stratum = panel.groupby("cl")["stratum"].first()
        by_stratum = total.groupby(stratum)
        assert res.se**2 == pytest.approx((by_stratum.var() * by_stratum.size()).sum(), rel=1e-9)

    def test_weight_scale(self, panel):
        design = {"survey_design": SurveyDesign(weights="w", strata="stratum", psu="cl")}
        a = _fit(panel, design)
        b = _fit(panel.assign(w=panel["w"] * 1000), design)
        np.testing.assert_allclose(_ses(a), _ses(b), rtol=1e-10)

    def test_rows_without_weight_do_not_split_units(self):
        """Moving one to another PSU changes nothing."""
        df = share_panel(240, by_cluster=True).assign(w=1.0)
        df.loc[df["unit"] == 7, "w"] = 0.0
        df["moved"] = np.where((df["unit"] == 7) & (df["time"] == 2), 30, df["cl"])
        call = {"survey_design": SurveyDesign(weights="w")}
        a, b = _quiet(df, call, cluster="cl"), _quiet(df, call, cluster="moved")
        np.testing.assert_allclose(_ses(b), _ses(a), rtol=1e-12)
        np.testing.assert_allclose(b.event_study_vcov, a.event_study_vcov, rtol=1e-9, atol=1e-15)

    def test_no_usable_stratum(self, panel):
        """Every stratum a single PSU: no variance, never zero."""
        design = SurveyDesign(weights="w", strata="cl", psu="cl", lonely_psu="remove")
        res = _quiet(panel, {"survey_design": design})
        assert np.isnan(res.se) and np.isnan(res.p_value)
        assert np.isnan(res.event_study_vcov).all()

    def test_split_units_keep_the_sampling_fraction(self):
        df = share_panel(240).assign(fpc=100.0, w=1.0)
        df["split"] = (df["unit"] + df["time"]) % 40
        design = {"survey_design": SurveyDesign(weights="w", fpc="fpc")}
        new = _quiet(df, design, cluster="split")
        old = _quiet(df, design, cluster="split", cohort_shares="fixed")
        share = (1 - 40 / 100) * _unit_level(df, new, POST)
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-9)

    def test_rows_as_psus_census(self):
        df = share_panel(60).assign(w=1.0)
        df["fpc"] = float(len(df))
        design = {"survey_design": SurveyDesign(weights="w", fpc="fpc")}
        res = _quiet(df, design, cluster=False)
        assert res.se == _quiet(df, design, cluster=False, cohort_shares="fixed").se == 0.0

    def test_split_units_by_stratum(self, panel):
        """Each stratum at its own fraction, with the spread between its units."""
        df = panel.assign(fpc=15.0 + 10 * panel["stratum"])
        df["split"] = (df["unit"] + df["time"]) % 7 + 10 * df["stratum"]
        call = {"survey_design": SurveyDesign(weights="w", strata="stratum", fpc="fpc")}
        new = _quiet(df, call, cluster="split")
        old = _quiet(df, call, cluster="split", cohort_shares="fixed")
        q = _share_sums(df, new, POST, weight="w").reindex(df["unit"].unique(), fill_value=0.0)
        share = 0.0
        for h, rows in df.groupby("stratum"):
            values = q.loc[rows["unit"].unique()]
            share += (1 - 7 / (15.0 + 10 * h)) * len(values) * values.var()
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-9)

    @pytest.mark.parametrize("lonely", ["certainty", "remove", "adjust"])
    def test_stratum_with_one_psu(self, panel, lonely):
        """A PSU that the design removes or takes as certain adds nothing, whatever its units."""
        df = panel.assign(w=1.0, stratum=(panel["unit"] >= 30).astype(int))
        df["split"] = np.where(df["unit"] < 30, 0, 1 + (df["unit"] + df["time"]) % 10)
        design = SurveyDesign(weights="w", strata="stratum", lonely_psu=lonely)
        new = _quiet(df, {"survey_design": design}, cluster="split")
        old = _quiet(df, {"survey_design": design}, cluster="split", cohort_shares="fixed")
        q = _share_sums(df, new, POST).reindex(df["unit"].unique(), fill_value=0.0)
        counted = [q.loc[30:]] + ([q.loc[:29]] if lonely == "adjust" else [])
        share = sum(len(values) * values.var() for values in counted)
        assert share > 0
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-9)

    @pytest.mark.parametrize("population", [1, 2])
    def test_adjusted_stratum_with_one_psu_keeps_its_fraction(self, panel, population):
        df = panel.assign(w=1.0, stratum=(panel["unit"] >= 30).astype(int))
        df["split"] = np.where(df["unit"] < 30, 0, 1 + (df["unit"] + df["time"]) % 10)
        df["fpc"] = np.where(df["stratum"] == 0, float(population), 20.0)
        design = SurveyDesign(weights="w", strata="stratum", fpc="fpc", lonely_psu="adjust")
        new = _quiet(df, {"survey_design": design}, cluster="split")
        old = _quiet(df, {"survey_design": design}, cluster="split", cohort_shares="fixed")
        q = _share_sums(df, new, POST).reindex(df["unit"].unique(), fill_value=0.0)
        share = (1 - 1 / population) * 30 * q.loc[:29].var() + (1 - 10 / 20) * 60 * q.loc[30:].var()
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-9)

    @pytest.mark.parametrize("lonely", ["certainty", "remove", "adjust"])
    def test_sampled_stratum_with_one_unit(self, panel, lonely):
        """Its rows are several PSUs, so the design samples it: the unit still counts."""
        df = panel.assign(w=1.0)
        call = {"survey_design": SurveyDesign(weights="w", strata="unit", lonely_psu=lonely)}
        new = _quiet(df, call, cluster=False)
        old = _quiet(df, call, cluster=False, cohort_shares="fixed")
        q = _share_sums(df, new, POST)
        assert new.se**2 == pytest.approx(old.se**2 + (q**2).sum(), rel=1e-9)


class TestConley:
    def test_narrow_kernel_is_the_sum_over_units(self, panel):
        config = {**CASES["conley"][0], "conley_cutoff_km": 1e-6}
        new, old = _quiet(panel, **config), _quiet(panel, **config, cohort_shares="fixed")
        q = _share_sums(panel, new, POST)
        assert new.se**2 == pytest.approx(old.se**2 + (q**2).sum(), rel=1e-9)

    @pytest.mark.parametrize("name", ["conley", "conley_cluster"])
    def test_kernel_by_hand(self, panel, name):
        new = fit_case(name, panel)
        q = _share_sums(panel, new, POST)
        at = panel.groupby("unit")[["lat", "lon", "cl"]].first().loc[q.index]
        lat, lon = np.radians(at["lat"].to_numpy()), np.radians(at["lon"].to_numpy())
        h = (
            np.sin((lat[:, None] - lat) / 2) ** 2
            + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
        )
        distance = 2 * 6371.01 * np.arcsin(np.sqrt(h))
        kernel = np.clip(1 - distance / 150.0, 0, None)
        if name == "conley_cluster":
            kernel *= at["cl"].to_numpy()[:, None] == at["cl"].to_numpy()
        share = q.to_numpy() @ kernel @ q.to_numpy()
        assert new.se**2 == pytest.approx(STORED[name]["att"][1] ** 2 + share, rel=1e-4)

    def test_undefined_cells_stay_with_their_averages(self):
        """A covariate that all but equals one event time leaves only that one without a variance."""
        rng = np.random.default_rng(0)
        unit, time = np.repeat(np.arange(60), 5), np.tile(np.arange(1, 6), 60)
        g = np.repeat([0, 3, 4], 20)[unit]
        df = pd.DataFrame({"unit": unit, "time": time, "g": g})
        df["lat"] = rng.uniform(30, 35, 60)[unit]
        df["lon"] = rng.uniform(-90, -85, 60)[unit]
        effect = np.select([g == 3, g == 4], [1.0, 3.0]) * ((g > 0) & (time >= g))
        df["y"] = rng.normal(size=60)[unit] + effect + rng.normal(0, 0.3, 300)
        df["x"] = ((g > 0) & (time - g == -2)) + 1e-6 * rng.normal(size=300)
        config = CASES["conley"][0]
        new = _quiet(df, {"covariates": ["x"]}, **config)
        plain = _quiet(df, **config)
        assert np.isnan(new.event_study_effects[-2]["se"])
        assert new.se == pytest.approx(plain.se, rel=0.05)
        for e in (-3, 0, 1, 2):
            se = new.event_study_effects[e]["se"]
            assert se == pytest.approx(plain.event_study_effects[e]["se"], rel=0.05)
        at = [new.event_study_vcov_index.index(e) for e in (0, 1, 2)]
        assert np.isfinite(new.event_study_vcov[np.ix_(at, at)]).all()
        assert np.isnan(new.event_study_vcov[new.event_study_vcov_index.index(-2)]).all()

    def test_moving_units(self, panel):
        df = panel.copy()
        df.loc[(df["unit"] < 5) & (df["time"] > 2), "lat"] += 1.0
        config = CASES["conley"][0]
        with pytest.warns(UserWarning, match="units change location") as record:
            res = _fit(df, **config)
        assert sum("change location" in str(w.message) for w in record) == 1
        assert record[0].filename == __file__
        assert res.se > _quiet(df, **config, cohort_shares="fixed").se
        # Row order does not decide which period is the first
        again = _quiet(df.iloc[::-1].reset_index(drop=True), **config)
        assert again.se == pytest.approx(res.se, rel=1e-8)

    def test_negative_variance(self, panel, monkeypatch):
        real = shares._conley_share_variance

        def negative(*args):
            out = real(*args)
            out[2, 2] = out[-1, -1] = -1.0
            return out

        monkeypatch.setattr(shares, "_conley_share_variance", negative)
        with pytest.warns(UserWarning, match=r"overall ATT and event time\(s\) 0 is") as record:
            res = _fit(panel, **CASES["conley"][0])
        assert sum("is negative" in str(w.message) for w in record) == 1
        first = 0
        single = res.event_study_effects[first]
        assert_nan_inference({k: getattr(res, k) for k in ("se", "t_stat", "p_value", "conf_int")})
        assert np.isfinite(res.att) and res.inference_df is None
        assert res._withheld_for == "variance"  # the power functions go by this
        assert_nan_inference({k: single[k] for k in ("se", "t_stat", "p_value", "conf_int")})
        assert np.isnan(res.event_study_df[first])
        at = res.event_study_vcov_index.index(first)
        assert np.isnan(res.event_study_vcov[at]).all()
        others = np.delete(np.delete(res.event_study_vcov, at, 0), at, 1)
        assert np.isfinite(others).all()

    def test_negative_variance_with_one_cohort(self):
        """The rule holds for every average, also where the shares cannot matter."""
        rng = np.random.default_rng(39)
        unit, time = np.repeat(np.arange(60), 6), np.tile(np.arange(1, 7), 60)
        g = rng.permutation(np.resize([0, 4], 60))[unit]
        df = pd.DataFrame({"unit": unit, "time": time, "g": g})
        df["lat"] = rng.uniform(35, 45, 60)[unit]
        df["lon"] = rng.uniform(-100, -80, 60)[unit]
        df["y"] = rng.normal(size=60)[unit] + (g > 0) * (time >= g) + rng.normal(size=360)
        config = {
            **CASES["conley"][0],
            "conley_cutoff_km": 1000.0,
            "conley_kernel": "uniform",
            "conley_lag_cutoff": 0,
        }
        fixed = _quiet(df, **config, cohort_shares="fixed")
        diagonal = dict(zip(fixed.event_study_vcov_index, np.diag(fixed.event_study_vcov)))
        negative = [e for e in _periods(fixed) if diagonal.get(e, 0.0) < 0]
        assert negative
        named = ", ".join(map(str, negative))
        with pytest.warns(UserWarning, match=rf"event time\(s\) {named} is negative"):
            res = _fit(df, **config)
        for e in _periods(fixed):
            row = res.event_study_effects[e]
            if e in negative:
                assert_nan_inference({k: row[k] for k in ("se", "t_stat", "p_value", "conf_int")})
                at = res.event_study_vcov_index.index(e)
                assert np.isnan(res.event_study_vcov[at]).all()
            else:
                assert row["se"] == fixed.event_study_effects[e]["se"]


class TestEdgeCases:
    def test_unidentified_cell(self):
        """Rows that hold a cell without an estimate are NaN; the others do not change."""
        df = share_panel(120)
        lost = df[~((df["g"] == 0) & (df["time"] == 5))].reset_index(drop=True)
        res = _quiet(lost)
        nan_rows = [e for e in _periods(res) if np.isnan(res.event_study_effects[e]["effect"])]
        assert nan_rows and np.isnan(res.se)
        for e in _periods(res):
            i = res.event_study_vcov_index.index(e)
            if e in nan_rows:
                assert np.isnan(res.event_study_vcov[i]).all()
                assert np.isnan(res.event_study_effects[e]["se"])
            else:
                fixed = _quiet(lost, cohort_shares="fixed").event_study_effects[e]["se"]
                assert res.event_study_effects[e]["se"] >= fixed

    def test_lone_cluster_stays_withheld(self):
        df = share_panel(60)
        only = df.loc[df["g"] == 4, "unit"].min()
        df = df[(df["g"] != 4) | (df["unit"] == only)].reset_index(drop=True)
        with pytest.warns(UserWarning) as record:
            res = _fit(df)
        assert len(record) == 1
        old = _quiet(df, cohort_shares="fixed")
        lost = [e for e in _periods(res) if np.isnan(res.event_study_effects[e]["se"])]
        assert (
            lost == [e for e in _periods(old) if np.isnan(old.event_study_effects[e]["se"])] == [-3]
        )
        assert np.isfinite(res.event_study_effects[-3]["effect"])
        assert np.isnan(res.event_study_effects[-3]["p_value"])
        assert res.se > old.se

    def test_offsetting_clusters_lower_the_standard_error(self):
        """Clusters with more units of the low-effect cohort have larger effects in both."""
        rng = np.random.default_rng(0)
        cluster, position = np.repeat(np.arange(40), 14), np.tile(np.arange(14), 40)
        early = rng.integers(2, 9, 40)
        g = np.where(position < 4, 0, np.where(position < 4 + early[cluster], 3, 4))
        rows = 3.0 * early + 2.0 * (10 - early)  # treated rows of cohorts 3 and 4
        shift = 2.0 - (3.0 * early * 1.0 + 2.0 * (10 - early) * 3.0) / rows
        unit, time = np.repeat(np.arange(560), 5), np.tile(np.arange(1, 6), 560)
        df = pd.DataFrame({"unit": unit, "time": time, "g": g[unit], "cl": cluster[unit]})
        effect = np.where(df["g"] == 3, 1.0, 3.0) + shift[df["cl"]]
        treated = (df["g"] > 0) & (df["time"] >= df["g"])
        df["y"] = effect * treated + rng.normal(0, 0.05, len(df))
        new = _fit(df, cluster="cl")
        assert new.att == pytest.approx(2.0, abs=0.02)
        assert new.se < 0.2 * _fit(df, cluster="cl", cohort_shares="fixed").se

    def test_missing_periods_can_lower_the_standard_error(self):
        """Independent units: those observed for fewer periods offset the others."""
        paths = {
            0: (0, [0, 0, 0, 0, 0]),
            1: (4, [0, 0, 0, 2, 2]),
            2: (3, [-1, 0, 2]),
            3: (3, [1, 0, 0, 3, 3]),
        }
        rows = [
            (unit, t, paths[unit % 4][0], float(y))
            for unit in range(60)
            for t, y in enumerate(paths[unit % 4][1], start=1)
        ]
        df = pd.DataFrame(rows, columns=["unit", "time", "g", "y"])
        new, old = _quiet(df), _quiet(df, cohort_shares="fixed")
        assert new.att == pytest.approx(2.0, abs=1e-12)
        assert new.se < 0.1 * old.se

    def test_large_effects_keep_the_share_variance(self):
        """No cutoff on the share variance alone. With fixed shares the SE is rounding residue."""
        df = share_panel(120, noise=0.0)
        df["y"] = np.select([df["g"] == 3, df["g"] == 4], [1.0, 2.0], 0.0)
        df["y"] = (1e10 + df["y"]) * ((df["g"] > 0) & (df["time"] >= df["g"]))
        res = _quiet(df, cluster=False)
        n = df["unit"].nunique()
        treated = df.drop_duplicates("unit")["g"].value_counts()
        s = treated[3] / (treated[3] + treated[4])
        expected = n / (n - 1) * s * (1 - s) / (treated[3] + treated[4])
        fixed = _quiet(df, cluster=False, cohort_shares="fixed").event_study_effects[0]["se"]
        assert np.isnan(fixed) or fixed == 0
        assert res.event_study_effects[0]["se"] ** 2 == pytest.approx(expected, rel=1e-2)

    @pytest.mark.parametrize("name", ["hc1_unit", "hc1_split", "hc2_bm_cluster", "survey_psu"])
    def test_invariances(self, panel, name):
        base = fit_case(name, panel)
        shuffled = panel.sample(frac=1, random_state=0).reset_index(drop=True)
        np.testing.assert_allclose(_ses(fit_case(name, shuffled)), _ses(base), rtol=1e-8)
        moved = panel.assign(y=1000.0 + 7.0 * panel["y"])
        np.testing.assert_allclose(_ses(fit_case(name, moved)), 7 * _ses(base), rtol=1e-8)
        later = panel.assign(
            time=panel["time"] + 2000, g=np.where(panel["g"] > 0, panel["g"] + 2000, 0)
        )
        np.testing.assert_allclose(_ses(fit_case(name, later)), _ses(base), rtol=1e-8)


class TestOption:
    def test_default_and_params(self):
        est = SunAbraham()
        assert est.get_params()["cohort_shares"] == "estimated"
        est.set_params(cohort_shares="fixed")
        assert est.cohort_shares == "fixed"
        with pytest.raises(ValueError, match="n_bootstrap"):
            est.set_params(n_bootstrap=99)
        assert est.n_bootstrap == 0

    @pytest.mark.parametrize("value", ["Fixed", None, True])
    def test_other_values(self, value):
        with pytest.raises(ValueError, match="cohort_shares must be"):
            SunAbraham(cohort_shares=value)

    def test_refused_with_bootstrap(self):
        with pytest.raises(ValueError, match="bootstrap"):
            SunAbraham(cohort_shares="fixed", n_bootstrap=10)

    def test_bootstrap_skips_the_analytical_part(self, monkeypatch):
        """Its draws estimate the shares again, and its errors replace the analytical ones."""
        df = share_panel(60)
        expected = _quiet(df, n_bootstrap=10, seed=1)

        def refuse(*args, **kwargs):
            raise AssertionError("not needed for a bootstrap fit")

        monkeypatch.setattr("diff_diff.sun_abraham._ShareFit", refuse)
        np.testing.assert_array_equal(_ses(_quiet(df, n_bootstrap=10, seed=1)), _ses(expected))
        assert np.isfinite(expected.se) and expected.se > 0

    def test_replicate_weights(self, monkeypatch):
        df = share_panel(60)
        rng = np.random.default_rng(3)
        for r in range(12):
            df[f"r{r}"] = df["w"] * rng.choice([0.5, 1.5], df["unit"].max() + 1)[df["unit"]]
        design = SurveyDesign(
            weights="w",
            replicate_weights=[f"r{r}" for r in range(12)],
            replicate_method="Fay",
            fay_rho=0.5,
        )
        with pytest.raises(ValueError, match="replicate weights"):
            _fit(df, {"survey_design": design}, cohort_shares="fixed")

        def refuse(*args, **kwargs):
            raise AssertionError("not needed for a replicate-weight fit")

        monkeypatch.setattr("diff_diff.sun_abraham._ShareFit", refuse)
        assert _quiet(df, {"survey_design": design}).cohort_shares == "estimated"

    def test_results(self, panel):
        new, old = _fit(panel), _fit(panel, cohort_shares="fixed")
        assert (new.cohort_shares, old.cohort_shares) == ("estimated", "fixed")
        assert new.to_dict()["cohort_shares"] == "estimated"
        line = "Cohort shares: held fixed in the standard errors"
        assert line in old.summary() and "Cohort shares" not in new.summary()
        boot = _quiet(panel, n_bootstrap=20, seed=1)
        assert boot.cohort_shares == "estimated"

    def test_old_pickle(self, panel):
        res = _fit(panel)
        del res.__dict__["cohort_shares"]
        back = pickle.loads(pickle.dumps(res))
        assert back.cohort_shares is None
        assert "cohort_shares" not in back.to_dict() and "Cohort shares" not in back.summary()


class TestConsumers:
    @pytest.mark.parametrize("config", [{}, {"cohort_shares": "fixed"}], ids=str)
    def test_pretrends_power_uses_the_covariance(self, panel, config):
        res = _fit(panel, **config)
        power = compute_pretrends_power(res, pre_periods=[-3, -2])
        at = [res.event_study_vcov_index.index(e) for e in (-3, -2)]
        np.testing.assert_allclose(power.vcov, res.event_study_vcov[np.ix_(at, at)])

    @pytest.mark.parametrize("config", [{}, {"cohort_shares": "fixed"}], ids=str)
    def test_diagnostic_report_uses_the_covariance(self, config):
        res = _fit(share_panel(240), **config)
        section = DiagnosticReport(res).run_all().schema["parallel_trends"]
        pre = [e for e in res.event_study_vcov_index if e < 0]
        at = [res.event_study_vcov_index.index(e) for e in pre]
        effect = np.array([res.event_study_effects[e]["effect"] for e in pre])
        wald = effect @ np.linalg.solve(res.event_study_vcov[np.ix_(at, at)], effect)
        assert section["method"] == "joint_wald_event_study"
        assert section["test_statistic"] == pytest.approx(wald, rel=1e-8)


def _covers(df, truth, call=None, **config):
    low, high = _quiet(df, call, **config).conf_int
    return low <= truth <= high


@pytest.mark.slow
class TestCoverage:
    """The population effect is covered at about the nominal rate; it was not with fixed shares."""

    def _rates(self, draw, call=None, n=300, **config):
        new = old = 0
        for seed in range(n):
            df, truth = draw(seed)
            new += _covers(df, truth, call, **config)
            old += _covers(df, truth, call, cohort_shares="fixed", **config)
        return new / n, old / n

    # Overall ATT: 3 post periods of cohort 3 at probability 0.4, 2 of cohort 4 at 0.2
    TRUTH = (3 * 0.4 * 1 + 2 * 0.2 * 3) / (3 * 0.4 + 2 * 0.2)

    @pytest.mark.parametrize("drop", [0.0, 0.2])
    def test_by_unit(self, drop):
        new, old = self._rates(lambda s: (share_panel(240, seed=s, drop=drop), self.TRUTH))
        assert 0.92 <= new <= 0.98 and old < 0.85

    def test_by_cluster(self):
        new, old = self._rates(
            lambda s: (share_panel(300, seed=s, by_cluster=True), self.TRUTH), cluster="cl"
        )
        assert 0.91 <= new <= 0.98 and old < 0.85

    def test_unequal_clusters(self):
        def draw(seed):
            df = share_panel(360, seed=seed, by_cluster=True, cluster_sizes=(2, 10), size_effect=1)
            return df, self.TRUTH + (10 - 2) / 12

        new, old = self._rates(draw, cluster="cl")
        assert 0.90 <= new <= 0.98 and old < new - 0.05

    def test_survey(self):
        def draw(seed):
            df = share_panel(240, seed=seed, by_cluster=True, cluster_sizes=(3,))
            df["stratum"] = df["cl"] % 4
            return df.assign(w=1.0 + df["stratum"]), self.TRUTH

        design = SurveyDesign(weights="w", strata="stratum", psu="cl")
        new, old = self._rates(draw, {"survey_design": design})
        assert 0.91 <= new <= 0.98 and old < 0.85

    def test_hc2_bm_with_few_units(self):
        new, old = self._rates(
            lambda s: (share_panel(20, seed=s), self.TRUTH), n=200, vcov_type="hc2_bm"
        )
        assert new >= 0.92 and old < 0.9

    def test_bootstrap_agrees(self):
        df = share_panel(240)
        boot = _quiet(df, n_bootstrap=999, seed=5)
        assert boot.se == pytest.approx(_fit(df).se, rel=0.1)
