"""ImputationDiD / TwoStageDiD: covariates the fixed effects absorb on Omega_0.

Both estimators fit covariate coefficients on the untreated observations only. A
covariate that unit and time effects fully explain there has no identified
coefficient, however much it varies among treated observations. It must be
dropped, so every result has to equal the fit without it.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import ImputationDiD, SurveyDesign, TwoStageDiD

ESTIMATORS = [ImputationDiD, TwoStageDiD]
FIT = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
ABSORBED = "collinear with the absorbed fixed effects"
RANK = "Rank-deficient design matrix"


def absorbed_panel(seed):
    """90 units in cohorts 3, 4 and never-treated, periods 1-5, true effect 2.

    ``x`` is a fixed unit trait that shifts once the unit is treated; ``z`` is an
    ordinary time-varying covariate.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(90):
        g = 3 if i < 30 else (4 if i < 60 else 0)
        a, b = rng.normal(), rng.normal(50, 10)
        for t in range(1, 6):
            treated = g > 0 and t >= g
            x = b + (3 + rng.normal() if treated else 0)
            rows.append((i, t, g, x, a + 0.3 * t + 2.0 * treated + rng.normal()))
    df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "x", "y"])
    df["z"] = np.random.default_rng(1000 + seed).normal(size=len(df))
    return df


def is_treated(df):
    return (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])


def jk1(df):
    """Add 30 delete-one-PSU replicate weights (3 units per PSU)."""
    psu = df["unit"] // 3
    reps = {f"r{r}": np.where(psu == r, 0.0, 30 / 29) for r in range(30)}
    design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
    return df.assign(w=1.0, **reps), design


def fit(cls, df, covariates, survey_design=None, **params):
    """Fit and return ``(results, messages)``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = cls(**params).fit(df, covariates=covariates, survey_design=survey_design, **FIT)
    return res, [str(w.message) for w in caught]


def assert_same(res, ref, rtol=1e-10):
    np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=rtol)
    for kind in ("event_study", "group"):
        got = res.aggregate(kind).to_dataframe().select_dtypes("number")
        want = ref.aggregate(kind).to_dataframe().select_dtypes("number")
        assert len(want) > 0
        pd.testing.assert_frame_equal(got, want, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("cls", ESTIMATORS)
class TestAbsorbedCovariate:
    @pytest.mark.parametrize("overlap", [["firm"], ["year"], ["firm", "year"]])
    def test_rejects_fixed_effect_columns(self, cls, overlap):
        df = absorbed_panel(0).rename(columns={"unit": "firm", "time": "year"})
        with pytest.raises(ValueError, match="covariates") as exc:
            cls().fit(df, "y", "firm", "year", "first_treat", covariates=["z", *overlap])

        for name in overlap:
            assert name in str(exc.value)

    def test_separately_named_time_trend_is_absorbed(self, cls):
        df = absorbed_panel(0)
        df["trend"] = df["time"]
        res, messages = fit(cls, df, ["z", "trend"])
        ref, _ = fit(cls, df, ["z"])

        assert_same(res, ref)
        assert any(ABSORBED in m and "trend" in m for m in messages)

    @pytest.mark.parametrize("seed", range(10))
    def test_equals_fit_without_it(self, cls, seed):
        df = absorbed_panel(seed)
        res, messages = fit(cls, df, ["x"])
        ref, _ = fit(cls, df, None)

        assert_same(res, ref)
        assert abs(res.att - 2.0) < 1.0
        absorbed = [m for m in messages if ABSORBED in m]
        assert len(absorbed) == 1 and "['x']" in absorbed[0]

    def test_unit_level_plus_trend_on_unbalanced_panel(self, cls):
        df = absorbed_panel(0)
        rng = np.random.default_rng(7)
        # Contiguous, staggered observation windows make the demeaning slow to converge.
        start = df["unit"].map(dict(enumerate(rng.integers(1, 3, 90))))
        df = df[(df["time"] >= start) | (df["first_treat"] == 0)].copy()
        df["x"] = df["unit"] + 0.3 * df["time"] + 5.0 * is_treated(df)

        res, messages = fit(cls, df, ["x"])
        ref, _ = fit(cls, df, None)
        assert_same(res, ref)
        assert any(ABSORBED in m for m in messages)

    def test_error_raises(self, cls):
        with pytest.raises(ValueError, match="[Rr]ank-deficient"):
            fit(cls, absorbed_panel(0), ["x"], rank_deficient_action="error")

    def test_silent_drops_without_warning(self, cls):
        df = absorbed_panel(0)
        res, messages = fit(cls, df, ["x"], rank_deficient_action="silent")
        ref, _ = fit(cls, df, None)
        assert_same(res, ref)
        assert messages == []

    def test_ordinary_covariate_alongside_is_kept(self, cls):
        df = absorbed_panel(1)
        df["y"] += 0.5 * df["z"]
        res, _ = fit(cls, df, ["x", "z"])
        ref, messages = fit(cls, df, ["z"])
        assert_same(res, ref)
        assert not any(ABSORBED in m for m in messages)
        assert abs(ref.att - fit(cls, df, None)[0].att) > 1e-4

    def test_small_real_variation_is_kept(self, cls):
        df = absorbed_panel(2)
        # Relative within-variation about 1e-6: far above rounding noise.
        df["y"] += 0.5 * df["z"]
        df["x"] = 1e6 + df["z"]
        res, messages = fit(cls, df, ["x"])
        ref, _ = fit(cls, df, ["z"])
        assert not any(ABSORBED in m for m in messages)
        # ATT only: at this offset the SE's normal equations lose several digits.
        np.testing.assert_allclose(res.att, ref.att, rtol=1e-6)
        assert abs(ref.att - fit(cls, df, None)[0].att) > 1e-4

    def test_survey_weights(self, cls):
        df = absorbed_panel(3)
        df["w"] = 1.0 + (df["unit"] % 4) / 2
        design = SurveyDesign(weights="w")
        res, _ = fit(cls, df, ["x"], design)
        ref, _ = fit(cls, df, None, design)
        assert_same(res, ref)

    def test_absorbed_only_on_positive_weight_rows(self, cls):
        df = absorbed_panel(4)
        # Never-treated units 60-62 carry no weight and are the only untreated
        # rows where x varies within a unit, on a scale that dwarfs the rest.
        zero = df["unit"].between(60, 62)
        df["w"] = np.where(zero, 0.0, 1.0)
        df.loc[zero, "x"] = 1e9 * df.loc[zero, "z"]
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, ["x"], design)
        ref, _ = fit(cls, df, None, design)
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)
        assert any(ABSORBED in m for m in messages)

    def test_zero_weight_rows_do_not_hide_real_variation(self, cls):
        df = absorbed_panel(4)
        df["y"] += 0.5 * df["z"]
        # Never-treated units 60-62 carry no weight; their size must not make
        # the variation of z in the weighted rows look like rounding noise.
        zero = df["unit"].between(60, 62)
        df["w"] = np.where(zero, 0.0, 1.0)
        df["x"] = df["z"].where(~zero, 1e13)
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, ["x"], design)
        ref, _ = fit(cls, df, ["z"], design)
        np.testing.assert_allclose(res.att, ref.att, rtol=1e-8)
        assert not any(ABSORBED in m for m in messages)

    def test_multiplier_bootstrap(self, cls):
        df = absorbed_panel(5)
        res, _ = fit(cls, df, ["x"], n_bootstrap=50, seed=1)
        ref, _ = fit(cls, df, None, n_bootstrap=50, seed=1)
        assert res.bootstrap_results is not None
        assert_same(res, ref)

    @pytest.mark.parametrize("ordinary", [[], ["z"]])
    def test_replicate_weights(self, cls, ordinary):
        df = absorbed_panel(6)
        df["y"] += 0.5 * df["z"]
        df, design = jk1(df)
        res, messages = fit(cls, df, ["x", *ordinary], design)
        ref, _ = fit(cls, df, ordinary or None, design)
        assert_same(res, ref, rtol=1e-8)
        # Reported by the full-sample fit only, not again by each replicate.
        assert sum(ABSORBED in m for m in messages) == 1
        assert sum(RANK in m for m in messages) == 1


@pytest.mark.parametrize("covariates", [["z", "v"], ["f"]], ids=["regressor", "fixed_effects"])
@pytest.mark.parametrize("cls", ESTIMATORS)
class TestCovariateLostInOneReplicate:
    """Outside PSU 20, untreated ``v`` is ``2 * z`` and untreated ``f`` is a unit
    effect plus a time effect, so only the replicate without PSU 20 loses them."""

    @staticmethod
    def panel(covariates):
        df = absorbed_panel(7)
        other = np.random.default_rng(99).normal(size=len(df))
        own = is_treated(df) | (df["unit"] // 3 == 20)
        df["v"] = np.where(own, other, 2.0 * df["z"])
        df["f"] = df["unit"] + 0.3 * df["time"] + np.where(own, other, 0.0)
        df["y"] += 0.5 * df[covariates].sum(axis=1)
        return jk1(df)

    @staticmethod
    def reported(messages, covariates):
        return sum((ABSORBED if covariates == ["f"] else RANK) in m for m in messages)

    def test_error_fails_that_replicate(self, cls, covariates):
        df, design = self.panel(covariates)
        res, messages = fit(cls, df, covariates, design, rank_deficient_action="error")
        assert any("1 of 30 replicate refits failed" in m for m in messages)
        assert res.survey_metadata.df_survey == 28

        # JK1 by hand, from plain fits that leave out each other PSU.
        left_out = [p for p in range(30) if p != 20]
        loo = [fit(cls, df[df["unit"] // 3 != p], covariates)[0] for p in left_out]

        def jk1_se(estimates):
            estimates = np.array(estimates)
            return np.sqrt(29 / 30 * np.sum((estimates - estimates.mean(axis=0)) ** 2, axis=0))

        np.testing.assert_allclose(res.se, jk1_se([r.att for r in loo]), rtol=1e-8)
        for kind in ("event_study", "group"):
            with pytest.warns(UserWarning, match="1 of 30 replicate refits failed"):
                table = res.aggregate(kind).to_dataframe()
            estimated = table["se"].notna().to_numpy()
            assert estimated.sum() == {"event_study": 3, "group": 2}[kind]
            assert (table["df"][estimated] == 28).all()
            by_hand = jk1_se([r.aggregate(kind).to_dataframe()["att"] for r in loo])
            np.testing.assert_allclose(table["se"][estimated], by_hand[estimated], rtol=1e-8)

    def test_warn_reports_it(self, cls, covariates):
        df, design = self.panel(covariates)
        _, messages = fit(cls, df, covariates, design)
        assert self.reported(messages, covariates) == 1

    def test_silent(self, cls, covariates):
        df, design = self.panel(covariates)
        _, messages = fit(cls, df, covariates, design, rank_deficient_action="silent")
        assert self.reported(messages, covariates) == 0


def small_scale_panel(scale, level=0.0):
    """120 units, periods 1-8, about 70% of the rows kept; cohorts 5, 6 and never.

    ``x = scale * (a_unit + 0.3 t) + level`` lies in the span of the unit and time
    effects. Before the rescaled pass, an absolute stopping tolerance left a small
    ``x`` far from its projection, and the guard missed it.
    """
    rng = np.random.default_rng(5)
    df = pd.DataFrame([(u, t) for u in range(120) for t in range(1, 9)], columns=["unit", "time"])
    df = df[rng.random(len(df)) > 0.3].reset_index(drop=True)
    df["first_treat"] = np.where(df["unit"] < 40, 5, np.where(df["unit"] < 70, 6, 0))
    a, b = rng.normal(size=120), rng.normal(size=9)
    treated = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
    df["y"] = a[df["unit"]] + b[df["time"]] + 1.0 * treated + rng.normal(size=len(df))
    df["x"] = scale * (a[df["unit"]] + 0.3 * df["time"]) + level
    return df


@pytest.mark.parametrize("cls", ESTIMATORS)
@pytest.mark.parametrize("scale", [1e-9, 1e-12])
def test_a_small_covariate_inside_the_fixed_effects_is_dropped(cls, scale):
    df = small_scale_panel(scale)
    res, messages = fit(cls, df, ["x"])
    ref, _ = fit(cls, df, None)
    assert sum(ABSORBED in m for m in messages) == 1, messages
    assert res.att == pytest.approx(ref.att, rel=1e-10)


@pytest.mark.parametrize("level", [0.0, 1e3])
def test_the_lead_model_drops_a_small_covariate_inside_the_fixed_effects(level):
    # level 1e3 is a guard: there the raw-norm snap already dropped x
    df = small_scale_panel(1e-9, level)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ImputationDiD(pretrends=True).fit(df, covariates=["x"], **FIT)
        lead_x = res.pretrend_test()
    messages = [str(w.message) for w in caught]
    assert any(ABSORBED in m and "pretrends lead model" in m for m in messages), messages
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = ImputationDiD(pretrends=True).fit(df, **FIT)
        lead_ref = ref.pretrend_test()
    table = res.aggregate("event_study").to_dataframe().set_index("event_time")
    table_ref = ref.aggregate("event_study").to_dataframe().set_index("event_time")
    leads = table_ref.index[table_ref.index < 0]
    assert len(leads) >= 3
    np.testing.assert_allclose(table.loc[leads, "se"], table_ref.loc[leads, "se"], rtol=1e-9)
    assert lead_x["f_stat"] == pytest.approx(lead_ref["f_stat"], rel=1e-9)
