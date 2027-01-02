"""ImputationDiD / TwoStageDiD: covariates whose effect the untreated rows do not show.

Both estimators fit covariate coefficients on the untreated observations only. A
covariate that unit and time effects fully explain there has no identified
coefficient and is dropped. If it stays fixed after treatment too, every result
equals the fit without it. A treated observation for which it moves, or which moves
along a combination of covariates that no untreated observation shows, has no
estimated effect (#1313).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import ImputationDiD, SurveyDesign, TwoStageDiD
from diff_diff.utils import _FixedEffectSystem
from tests.conftest import assert_nan_inference

ESTIMATORS = [ImputationDiD, TwoStageDiD]
FIT = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
ABSORBED = "collinear with the absorbed fixed effects"
RANK = "Rank-deficient design matrix"
COVERAGE = "do not cover their covariates"


def absorbed_panel(seed):
    """90 units in cohorts 3, 4 and never-treated, periods 1-5, true effect 2.

    ``trait`` is a fixed unit trait and ``x`` the same trait, but shifting once the
    unit is treated; ``z`` is an ordinary time-varying covariate.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(90):
        g = 3 if i < 30 else (4 if i < 60 else 0)
        a, b = rng.normal(), rng.normal(50, 10)
        for t in range(1, 6):
            treated = g > 0 and t >= g
            x = b + (3 + rng.normal() if treated else 0)
            rows.append((i, t, g, b, x, a + 0.3 * t + 2.0 * treated + rng.normal()))
    df = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "trait", "x", "y"])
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


def assert_same(res, ref, rtol=1e-10, skip=()):
    np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=rtol)
    for kind in ("event_study", "group"):
        got = res.aggregate(kind).to_dataframe().select_dtypes("number").drop(columns=list(skip))
        want = ref.aggregate(kind).to_dataframe().select_dtypes("number").drop(columns=list(skip))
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
        res, messages = fit(cls, df, ["trait"])
        ref, _ = fit(cls, df, None)

        assert_same(res, ref)
        assert abs(res.att - 2.0) < 1.0
        absorbed = [m for m in messages if ABSORBED in m]
        assert len(absorbed) == 1 and "['trait']" in absorbed[0]
        assert not any(COVERAGE in m for m in messages)

    def test_unit_level_plus_trend_on_unbalanced_panel(self, cls):
        df = absorbed_panel(0)
        rng = np.random.default_rng(7)
        # Contiguous, staggered observation windows make the demeaning slow to converge.
        start = df["unit"].map(dict(enumerate(rng.integers(1, 3, 90))))
        df = df[(df["time"] >= start) | (df["first_treat"] == 0)].copy()
        df["trait"] = df["unit"] + 0.3 * df["time"]

        res, messages = fit(cls, df, ["trait"])
        ref, _ = fit(cls, df, None)
        assert_same(res, ref)
        assert any(ABSORBED in m for m in messages)

    def test_error_raises(self, cls):
        with pytest.raises(ValueError, match="[Rr]ank-deficient"):
            fit(cls, absorbed_panel(0), ["trait"], rank_deficient_action="error")

    def test_silent_drops_without_warning(self, cls):
        df = absorbed_panel(0)
        res, messages = fit(cls, df, ["trait"], rank_deficient_action="silent")
        ref, _ = fit(cls, df, None)
        assert_same(res, ref)
        assert messages == []

    def test_ordinary_covariate_alongside_is_kept(self, cls):
        df = absorbed_panel(1)
        df["y"] += 0.5 * df["z"]
        res, _ = fit(cls, df, ["trait", "z"])
        ref, messages = fit(cls, df, ["z"])
        assert_same(res, ref)
        assert not any(ABSORBED in m for m in messages)
        assert abs(ref.att - fit(cls, df, None)[0].att) > 1e-4

    def test_small_real_variation_is_kept(self, cls):
        df = absorbed_panel(2)
        # Relative within-variation about 1e-6: far above rounding noise.
        df["y"] += 0.5 * df["z"]
        df["trait"] = 1e6 + df["z"]
        res, messages = fit(cls, df, ["trait"])
        ref, _ = fit(cls, df, ["z"])
        assert not any(ABSORBED in m for m in messages)
        # ATT only: at this offset the SE's normal equations lose several digits.
        np.testing.assert_allclose(res.att, ref.att, rtol=1e-6)
        assert abs(ref.att - fit(cls, df, None)[0].att) > 1e-4

    def test_survey_weights(self, cls):
        df = absorbed_panel(3)
        df["w"] = 1.0 + (df["unit"] % 4) / 2
        design = SurveyDesign(weights="w")
        res, _ = fit(cls, df, ["trait"], design)
        ref, _ = fit(cls, df, None, design)
        assert_same(res, ref)

    def test_absorbed_only_on_positive_weight_rows(self, cls):
        df = absorbed_panel(4)
        # Never-treated units 60-62 carry no weight and are the only untreated
        # rows where x varies within a unit, on a scale that dwarfs the rest.
        zero = df["unit"].between(60, 62)
        df["w"] = np.where(zero, 0.0, 1.0)
        df.loc[zero, "trait"] = 1e9 * df.loc[zero, "z"]
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, ["trait"], design)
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
        df["trait"] = df["z"].where(~zero, 1e13)
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, ["trait"], design)
        ref, _ = fit(cls, df, ["z"], design)
        np.testing.assert_allclose(res.att, ref.att, rtol=1e-8)
        assert not any(ABSORBED in m for m in messages)

    def test_multiplier_bootstrap(self, cls):
        df = absorbed_panel(5)
        res, _ = fit(cls, df, ["trait"], n_bootstrap=50, seed=1)
        ref, _ = fit(cls, df, None, n_bootstrap=50, seed=1)
        assert res.bootstrap_results is not None
        assert_same(res, ref)

    @pytest.mark.parametrize("ordinary", [[], ["z"]])
    def test_replicate_weights(self, cls, ordinary):
        df = absorbed_panel(6)
        df["y"] += 0.5 * df["z"]
        df, design = jk1(df)
        res, messages = fit(cls, df, ["trait", *ordinary], design)
        ref, _ = fit(cls, df, ordinary or None, design)
        assert_same(res, ref, rtol=1e-8)
        # Reported by the full-sample fit only, not again by each replicate.
        assert sum(ABSORBED in m for m in messages) == 1
        assert sum(RANK in m for m in messages) == 1


@pytest.mark.parametrize("covariates", [["z", "v"], ["f"]], ids=["regressor", "fixed_effects"])
@pytest.mark.parametrize("cls", ESTIMATORS)
class TestCovariateLostInOneReplicate:
    """Outside PSU 20, untreated ``v`` is ``2 * z`` and untreated ``f`` is a unit
    effect plus a time effect, so only the replicate without PSU 20 loses them. The
    treated units in ``moving`` move along what is lost; the others do not."""

    @staticmethod
    def panel(covariates, moving):
        df = absorbed_panel(7)
        other = np.random.default_rng(99).normal(size=len(df))
        own = (is_treated(df) & df["unit"].isin(moving)) | (df["unit"] // 3 == 20)
        df["v"] = np.where(own, other, 2.0 * df["z"])
        df["f"] = df["unit"] + 0.3 * df["time"] + np.where(own, other, 0.0)
        df["y"] += 0.5 * df[covariates].sum(axis=1)
        return jk1(df)

    @staticmethod
    def reported(messages, covariates):
        return sum((ABSORBED if covariates == ["f"] else RANK) in m for m in messages)

    def by_hand(self, cls, df, covariates, left_out):
        """JK1 from plain fits that leave out one PSU each."""
        loo = [fit(cls, df[df["unit"] // 3 != p], covariates)[0] for p in left_out]

        def se(estimates):
            estimates = np.array(estimates)
            return np.sqrt(29 / 30 * np.sum((estimates - estimates.mean(axis=0)) ** 2, axis=0))

        tables = {
            kind: se([r.aggregate(kind).to_dataframe()["att"] for r in loo])
            for kind in ("event_study", "group")
        }
        return se([r.att for r in loo]), tables

    def test_error_fails_that_replicate(self, cls, covariates):
        df, design = self.panel(covariates, moving=range(0, 60, 2))
        res, messages = fit(cls, df, covariates, design, rank_deficient_action="error")
        assert any("1 of 30 replicate refits failed" in m for m in messages)
        assert not any(COVERAGE in m and "treated observations have" in m for m in messages)
        assert res.survey_metadata.df_survey == 28
        se, tables = self.by_hand(cls, df, covariates, [p for p in range(30) if p != 20])

        np.testing.assert_allclose(res.se, se, rtol=1e-8)
        for kind in ("event_study", "group"):
            with pytest.warns(UserWarning, match="1 of 30 replicate refits failed"):
                table = res.aggregate(kind).to_dataframe()
            estimated = table["se"].notna().to_numpy()
            assert estimated.sum() == {"event_study": 3, "group": 2}[kind]
            assert (table["df"][estimated] == 28).all()
            np.testing.assert_allclose(table["se"][estimated], tables[kind][estimated], rtol=1e-8)

    @pytest.mark.parametrize("action", ["warn", "silent"])
    def test_that_replicate_averages_the_rows_it_covers(self, cls, covariates, action):
        df, design = self.panel(covariates, moving=range(0, 60, 2))
        res, messages = fit(cls, df, covariates, design, rank_deficient_action=action)
        ref, _ = fit(cls, df, covariates)
        assert res.att == pytest.approx(ref.att, rel=1e-10)
        assert self.reported(messages, covariates) == (action == "warn")
        # The standard error rests on fewer rows in one replicate: said under "silent" too.
        assert sum("1 of 30 replicates could not impute some" in m for m in messages) == 1
        if action == "silent":
            assert len(messages) == 1
        se, tables = self.by_hand(cls, df, covariates, range(30))
        np.testing.assert_allclose(res.se, se, rtol=1e-8)
        table = res.aggregate("group").to_dataframe()
        np.testing.assert_allclose(table["se"], tables["group"], rtol=1e-8)

    @pytest.mark.parametrize("action", ["warn", "silent", "error"])
    def test_no_standard_error_when_it_covers_no_row(self, cls, covariates, action):
        df, design = self.panel(covariates, moving=range(60))
        res, messages = fit(cls, df, covariates, design, rank_deficient_action=action)
        ref, _ = fit(cls, df, covariates)
        assert res.att == pytest.approx(ref.att, rel=1e-10)
        assert np.isnan(res.se)
        assert any("from which to estimate: overall ATT (1 of 30)" in m for m in messages)
        assert_nan_inference(vars(res) | {"se": res.se})

    @pytest.mark.parametrize("action", ["warn", "silent", "error"])
    def test_other_estimates_keep_their_standard_error(self, cls, covariates, action):
        # All of cohort 3 moves, none of cohort 4.
        df, design = self.panel(covariates, moving=range(30))
        res, _ = fit(cls, df, covariates, design, rank_deficient_action=action)
        table = fit_table(res, "group").set_index("cohort")
        assert table["att"].notna().all()
        assert np.isnan(table.loc[3, "se"]) and table.loc[4, "se"] > 0


def fit_table(res, kind):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = res.aggregate(kind).to_dataframe()
    return table.rename(columns={"label": "cohort"}) if kind == "group" else table


def visits_panel(seed=0, missing=0.0):
    """100 units, 6 periods, half treated from period 4 on, true effect 1 (#1313).

    ``visits`` is zero until treatment, so untreated rows do not show its effect.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"unit": np.repeat(np.arange(100), 6), "time": np.tile(range(1, 7), 100)})
    df["first_treat"] = np.where(df["unit"] < 25, 4, np.where(df["unit"] < 50, 5, 0))
    on = is_treated(df)
    df["hours"] = rng.normal(size=len(df))
    df["visits"] = np.where(on, rng.poisson(1, len(df)), 0)
    df["total"] = df["hours"] + df["visits"]
    df["y"] = df["hours"] + 0.5 * df["visits"] + on + rng.normal(size=len(df)) / 2
    df["w"] = 1.0 + df["unit"] % 3
    return df[rng.uniform(size=len(df)) >= missing].reset_index(drop=True)


CODINGS = [["hours", "visits"], ["total", "hours"], ["visits", "total"]]


@pytest.mark.parametrize("cls", ESTIMATORS)
class TestTreatedRowsOutside:
    @staticmethod
    def without_them(df):
        return df[df["visits"] == 0].reset_index(drop=True)

    @pytest.mark.parametrize("missing", [0.0, 0.15])
    @pytest.mark.parametrize("covariates", CODINGS)
    def test_equals_a_fit_without_these_rows(self, cls, covariates, missing):
        df = visits_panel(missing=missing)
        res, _ = fit(cls, df, covariates)
        ref, messages = fit(cls, self.without_them(df), ["hours"])
        assert not any(COVERAGE in m for m in messages)
        # The event-study n of ImputationDiD counts all treated rows.
        assert_same(res, ref, skip=["n"])
        assert abs(res.att - 1.0) < 0.3
        effects = res.treatment_effects.set_index(["unit", "time"])["tau_hat"]
        outside = df[df["visits"] > 0].set_index(["unit", "time"]).index
        assert set(effects.index[effects.isna()]) == set(outside)
        n = res.aggregate("event_study").to_dataframe().set_index("event_time")["n"]
        kept = is_treated(df) & ((df["visits"] == 0) | (cls is ImputationDiD))
        assert n[0] == (kept & (df["time"] == df["first_treat"])).sum()

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("covariates", CODINGS)
    def test_one_warning_with_counts_and_names(self, cls, covariates, action):
        df = visits_panel()
        _, messages = fit(cls, df, covariates, rank_deficient_action=action)
        coverage = [m for m in messages if COVERAGE in m and m.startswith(cls.__name__)]
        n_out, n_treated = int((df["visits"] > 0).sum()), int(is_treated(df).sum())
        assert len(coverage) == 1
        assert f"{n_out} of {n_treated} treated observations" in coverage[0]
        for name in ("hours", "visits", "total"):
            # Untreated rows show the effects of hours and of total, not of visits.
            involved = ["visits"] if "visits" in covariates else covariates
            assert (name in coverage[0].split("(")[1]) == (name in involved)
        if action == "silent":
            assert messages == coverage

    def test_error_raises(self, cls):
        df = visits_panel()
        with pytest.raises(ValueError, match="[Rr]ank-deficient"):
            fit(cls, df, ["total", "hours"], rank_deficient_action="error")
        # Rounding keeps both coefficients finite, although one direction is cut off.
        df["total"] = (2 * df["hours"] + df["visits"]).round(6)
        with pytest.raises(ValueError, match=COVERAGE):
            fit(cls, df, ["total", "hours"], rank_deficient_action="error")

    def test_a_total_rounded_to_six_decimals(self, cls):
        df = visits_panel()
        ref, _ = fit(cls, self.without_them(df), ["hours"])
        df["total"] = (2 * df["hours"] + df["visits"]).round(6)
        res, _ = fit(cls, df, ["total", "hours"])
        effects = res.treatment_effects.set_index(["unit", "time"])["tau_hat"]
        keys = pd.MultiIndex.from_frame(df[["unit", "time"]])
        left_out = keys.isin(effects.index[effects.isna()])
        assert left_out[df["visits"] > 0].all()
        # The documented limit: a few covered rows can go as well.
        assert left_out[df["visits"] == 0].sum() <= 5
        assert res.se == pytest.approx(ref.se, rel=0.1)
        assert_same(res, fit(cls, df[~left_out], ["total", "hours"])[0], rtol=1e-6, skip=["n"])

    def test_covariate_that_moves_for_every_treated_row(self, cls):
        df = absorbed_panel(0)
        res, messages = fit(cls, df, ["x"])
        assert sum(COVERAGE in m and m.startswith(cls.__name__) for m in messages) == 1
        assert np.isnan(res.att) and np.isnan(res.se)
        assert_nan_inference(vars(res) | {"se": res.se})
        for kind in ("event_study", "group"):
            table = fit_table(res, kind)
            table = table[table["event_time"] >= 0] if kind == "event_study" else table
            assert table[["att", "se"]].isna().all().all()

    def test_only_the_affected_cohort_and_horizon_have_no_number(self, cls):
        df = visits_panel()
        ref, _ = fit(cls, df, ["hours"])
        moves = (df["first_treat"] == 5) & (df["time"] >= 5)
        df["shift"] = moves * (1.0 + df["hours"] ** 2)
        table = fit_table(fit(cls, df, ["hours", "shift"])[0], "group").set_index("cohort")
        assert np.isnan(table.loc[5, "att"]) and np.isnan(table.loc[5, "se"])
        want = fit_table(ref, "group").set_index("cohort").loc[4, ["att", "se"]].astype(float)
        np.testing.assert_allclose(table.loc[4, ["att", "se"]].astype(float), want, rtol=1e-8)

        df["late"] = ((df["first_treat"] == 4) & (df["time"] == 6)) * (1.0 + df["hours"] ** 2)
        table = fit_table(fit(cls, df, ["hours", "late"])[0], "event_study").set_index("event_time")
        assert np.isnan(table.loc[2, "att"]) and np.isnan(table.loc[2, "se"])
        assert table.loc[[0, 1], ["att", "se"]].notna().all().all()

    def test_always_treated_units_are_reported_by_the_linkage_warning_only(self, cls):
        df = visits_panel()
        df.loc[df["unit"].isin([47, 48, 49]), "first_treat"] = 1
        df["trend"] = df["unit"] + 0.3 * df["time"]
        _, messages = fit(cls, df, ["hours", "trend"])
        assert not any(COVERAGE in m for m in messages if m.startswith(cls.__name__))
        df["visits"] = df["visits"].where(is_treated(df), 0)
        _, messages = fit(cls, df, ["hours", "visits"])
        linked = is_treated(df) & (df["first_treat"] > 1)
        n_out = int((linked & (df["visits"] > 0)).sum())
        assert any(f": {n_out} of " in m and COVERAGE in m for m in messages)

    @pytest.mark.parametrize("covariates", CODINGS)
    def test_weights_and_bootstrap(self, cls, covariates):
        df = visits_panel()
        kept = self.without_them(df)
        weighted = SurveyDesign(weights="w")
        for design, params in ((weighted, {}), (None, dict(n_bootstrap=50, seed=1))):
            res, _ = fit(cls, df, covariates, design, **params)
            ref, _ = fit(cls, kept, ["hours"], design, **params)
            assert_same(res, ref, skip=["n"])

    def test_rows_of_zero_weight_are_not_reported(self, cls):
        df = visits_panel()
        df["visits"] = df["visits"].where(df["unit"] < 10, 0)
        df["w"] = np.where(df["unit"] < 10, 0.0, 1.0)
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, ["hours", "visits"], design)
        assert not any(COVERAGE in m for m in messages if m.startswith(cls.__name__))
        ref, _ = fit(cls, df, ["hours"], design)
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)

    @pytest.mark.parametrize("action", ["warn", "silent"])
    def test_replicate_weights(self, cls, action):
        df = visits_panel()
        reps = {f"r{j}": np.where(df["unit"] % 20 == j, 0, 20 / 19) for j in range(20)}
        df = df.assign(w=1.0, **reps)
        design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
        ref, _ = fit(cls, self.without_them(df), ["hours"], design)
        for covariates in CODINGS:
            res, _ = fit(cls, df, covariates, design, rank_deficient_action=action)
            assert_same(res, ref, rtol=1e-8, skip=["n"])

    def test_check_that_cannot_be_done_says_so(self, cls, monkeypatch):
        df = visits_panel()
        monkeypatch.setattr(_FixedEffectSystem, "effects", lambda *args, **kwargs: None)
        for action in ("warn", "silent"):
            res, messages = fit(cls, df, ["hours", "visits"], rank_deficient_action=action)
            assert sum("could not check whether" in m for m in messages) == 1
            assert res.treatment_effects["tau_hat"].notna().all()

    def test_replicate_whose_check_cannot_be_done_gives_no_standard_error(self, cls, monkeypatch):
        df = visits_panel()
        # Rounding keeps both covariates in the fit, so each replicate has to check them.
        df["total"] = (2 * df["hours"] + df["visits"]).round(6)
        reps = {f"r{j}": np.where(df["unit"] % 20 == j, 0, 20 / 19) for j in range(20)}
        df = df.assign(w=1.0, **reps)
        design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
        ref, _ = fit(cls, df, ["total", "hours"], design)
        assert ref.se > 0
        effects, n_untreated = _FixedEffectSystem.effects, int((~is_treated(df)).sum())

        def only_in_the_full_sample(self, y, *args, **kwargs):
            return effects(self, y, *args, **kwargs) if len(y) == n_untreated else None

        monkeypatch.setattr(_FixedEffectSystem, "effects", only_in_the_full_sample)
        res, messages = fit(cls, df, ["total", "hours"], design)
        assert res.att == pytest.approx(ref.att, rel=1e-12)
        assert np.isnan(res.se)
        assert any("no observation from which to estimate" in m for m in messages)

    def test_leads_do_not_need_the_check(self, cls, monkeypatch):
        if cls is ImputationDiD:
            pytest.skip("no event study for pretrends with replicate weights")
        df = visits_panel()
        df["total"] = (2 * df["hours"] + df["visits"]).round(6)
        reps = {f"r{j}": np.where(df["unit"] % 20 == j, 0, 20 / 19) for j in range(20)}
        df = df.assign(w=1.0, **reps)
        design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")

        def event_study():
            res, _ = fit(cls, df, ["total", "hours"], design, pretrends=True)
            return fit_table(res, "event_study").set_index("event_time")["se"]

        ref = event_study()
        effects, n_untreated = _FixedEffectSystem.effects, int((~is_treated(df)).sum())

        def only_in_the_full_sample(self, y, *args, **kwargs):
            return effects(self, y, *args, **kwargs) if len(y) == n_untreated else None

        monkeypatch.setattr(_FixedEffectSystem, "effects", only_in_the_full_sample)
        se = event_study()
        leads = ref.index[(ref.index < 0) & ref.notna()]
        assert len(leads) >= 2 and ref.loc[[0, 1]].notna().all()
        np.testing.assert_allclose(se[leads], ref[leads], rtol=1e-12)
        assert se.loc[[0, 1]].isna().all()

    def test_weights_decide_whether_a_covariate_is_absorbed(self, cls):
        """Light controls make ``x`` look absorbed without weights. A redundant constant
        starts the check, which must agree with the first stage."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(30), 2), "time": np.tile([1, 2], 30)})
        treated, light = df["unit"] < 10, df["unit"] >= 20
        df["first_treat"], df["w"] = np.where(treated, 2, 0), np.where(light, 0.01, 1.0)
        wiggle = np.where((df["unit"] + df["time"]) % 2, 4e-11, -4e-11)
        df["x"] = np.where(treated, df["time"] == 2, np.where(light, 1.0, wiggle))
        df["y"], df["one"] = df["x"] + (treated & (df["time"] == 2)), 1.0
        for covariates in (["x"], ["x", "one"]):
            res, messages = fit(cls, df, covariates, SurveyDesign(weights="w"))
            assert res.att == pytest.approx(1.0, rel=1e-9)
            assert res.treatment_effects["tau_hat"].notna().sum() == 10
            assert not any(COVERAGE in m for m in messages)

    @pytest.mark.parametrize("replicates", [False, True])
    def test_weights_decide_which_directions_are_there(self, cls, replicates):
        """``near`` differs from ``hours`` in ten heavy untreated units only: enough for
        the weighted solve (singular values 1.5e-7 apart), not without weights."""
        rng = np.random.default_rng(1)
        df = visits_panel()
        on, heavy = is_treated(df), df["unit"] >= 90
        df["w"] = np.where(heavy, 100.0, 1.0)
        apart = np.where(on, 8.0, np.where(heavy, 1.0, 0.0)) * rng.normal(size=len(df))
        df["apart"] = 3e-7 * apart
        df["near"] = df["hours"] + df["apart"]
        df["y"] -= 0.5 * df["visits"]
        design = SurveyDesign(weights="w")
        if replicates:
            reps = {
                f"r{j}": np.where(df["unit"] % 20 == j, 0, df["w"] * 20 / 19) for j in range(20)
            }
            df = df.assign(**reps)
            design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
        ref, _ = fit(cls, df, ["hours", "apart"], design)
        res, messages = fit(cls, df, ["hours", "near"], design)
        assert not any(COVERAGE in m or "replicates could not" in m for m in messages)
        assert res.treatment_effects["tau_hat"].notna().all()
        assert res.att == pytest.approx(ref.att, rel=1e-6)
        assert res.se == pytest.approx(ref.se, rel=1e-3) and res.se > 0

    @pytest.mark.parametrize("cut_off", [True, False])
    def test_weights_too_far_apart_to_check_say_so(self, cls, cut_off):
        """The light units alone link the periods. Rounding their weights up would change
        which directions are there, either way."""
        block = np.repeat([0, 1, 2, 3], [10, 10, 20, 20])  # treated, period 1 only, two controls
        df = pd.DataFrame({"unit": np.repeat(np.arange(60), 2), "time": np.tile([1, 2], 60)})
        b, second = block[df["unit"]], (df["time"] == 2).to_numpy()
        sign = np.where(df["unit"] % 2, 1.0, -1.0)
        df["first_treat"], df["w"] = np.where(b == 0, 2, 0), np.array([1, 1, 1e-8, 1e-11])[b]
        light = 5e-6 if cut_off else 1.0
        df["h"] = np.where(second & ((b == 2) if cut_off else (b == 3)), sign, 0.0)
        middle = 0.0 if cut_off else 2.5e-8 * sign
        df["x"] = second * np.select([b == 0, b == 2, b == 3], [1.0, middle, light * cut_off], 0.0)
        df["near"], df["y"] = df["h"] + df["x"], df["h"] + 2.0 * df["x"] + (second & (b == 0))
        df = df[(b != 1) | ~second]
        for action in ("warn", "silent"):
            _, messages = fit(
                cls,
                df,
                ["h", "near"],
                SurveyDesign(weights="w"),
                rank_deficient_action=action,
            )
            assert sum("could not check whether" in m for m in messages) == 1

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("apart, covered", [(1.5e-7, False), (3e-7, True)])
    def test_direction_cut_off_among_the_kept_covariates(self, cls, apart, covered, action):
        """Three near-copies. The first stage drops one column and, at 1.5e-7, cuts off a
        direction of the other two that all three together would still show."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(60), 2), "time": np.tile([1, 2], 60)})
        unit, second = df["unit"], (df["time"] == 2).to_numpy()
        df["first_treat"] = np.where(unit < 12, 2, 0)
        df["h"] = second * np.where(unit % 2, 1.0, -1.0)
        small = apart * np.where((unit // 2) % 2, 1.0, -1.0)
        df["z"] = second * np.where(unit < 12, 1.0, small)
        df["a"], df["b"], df["c"] = 1.25 * df["h"], df["h"] + df["z"], 1.05 * (df["h"] - df["z"])
        df["y"] = df["h"] + 2.5 * df["z"] + (second & (unit < 12))
        ref, _ = fit(cls, df, ["h", "z"], rank_deficient_action=action)
        assert ref.att == pytest.approx(1.0, rel=1e-6)
        res, messages = fit(cls, df, ["a", "b", "c"], rank_deficient_action=action)
        assert any(COVERAGE in m for m in messages) == (not covered)
        if covered:
            assert res.att == pytest.approx(1.0, rel=1e-6)
        else:
            assert np.isnan(res.att) and np.isnan(res.se)

    @pytest.mark.parametrize("covariates", [["x"], ["x", "one"]])
    def test_a_covariate_the_first_stage_keeps_is_not_absorbed(self, cls, covariates):
        """Only two units of tiny weight identify ``x``, by little more than the first stage
        needs. The constant is dropped, which starts the check."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(1012), 2), "time": np.tile([1, 2], 1012)})
        unit, second = df["unit"], df["time"] == 2
        df["first_treat"] = np.where(unit < 10, 2, 0)
        treated = second & (unit < 10)
        light = np.where(unit == 1010, 1.0, -1.0) * np.where(second, 1 + 2e-10, 1 - 2e-10)
        df["x"], df["one"] = np.where(unit >= 1010, light, 1.0 * treated), 1.0
        df["w"] = np.where(unit >= 1010, 1e-8, 1.0)
        df["y"] = df["x"] + treated
        res, messages = fit(cls, df, covariates, SurveyDesign(weights="w"))
        assert res.att == pytest.approx(1.0, abs=1e-5)
        assert res.treatment_effects["tau_hat"].notna().sum() == 10
        assert not any(COVERAGE in m for m in messages)

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_one_unit_left_has_no_standard_error(self, cls, n_bootstrap):
        """Several treated units, but only one that the untreated rows cover."""
        df = visits_panel()
        df.loc[is_treated(df), "visits"] = 1.0 + df["unit"] % 3
        df.loc[df["unit"] == 7, "visits"] = 0.0
        kwargs = dict(n_bootstrap=n_bootstrap, seed=1)
        res, messages = fit(cls, df, ["hours", "visits"], **kwargs)
        ref, _ = fit(cls, self.without_them(df), ["hours"], **kwargs)
        assert res.treatment_effects["tau_hat"].notna().sum() == 3
        assert res.att == pytest.approx(ref.att, rel=1e-10)
        assert np.isnan(res.se) and np.isnan(ref.se)
        assert_nan_inference(vars(res) | {"se": res.se})
        assert any("single unit" in m for m in messages)

    @pytest.mark.parametrize("action", ["warn", "silent", "error"])
    def test_failed_replicate_is_judged_by_the_columns_it_kept(self, cls, action):
        """Only PSU 19 tells three near-copies apart. Without it the first stage drops one
        and cuts off a direction of the others, along which every treated row moves."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(60), 2), "time": np.tile([1, 2], 60)})
        unit, second = df["unit"].to_numpy(), (df["time"] == 2).to_numpy()
        df["first_treat"] = np.where(unit < 12, 2, 0)
        apart = np.where(unit < 12, 1.0, 1.5e-7 * np.where((unit // 2) % 2, 1.0, -1.0))
        own = np.zeros(len(df))
        for member, z, c in ((19, 1.0, 1.0), (39, -1.0, 1.0), (59, 0.5, -2.0)):
            apart[unit == member], own[unit == member] = z, c
        h, z = second * np.where(unit % 2, 1.0, -1.0), second * apart
        df["a"], df["b"], df["c"] = 1.25 * h, h + z, 1.05 * (h - z) + second * own
        noise = np.random.default_rng(0).normal(size=len(df))
        df["y"] = h + 2.5 * z + (second & (unit < 12)) + 0.3 * noise
        df["w"] = 1.0
        reps = {f"r{p}": np.where(unit % 20 == p, 0.0, 20 / 19) for p in range(20)}
        df = df.assign(**reps)
        design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
        res, messages = fit(cls, df, ["a", "b", "c"], design, rank_deficient_action=action)
        assert res.treatment_effects["tau_hat"].notna().all()
        assert np.isfinite(res.att) and np.isnan(res.se)
        assert_nan_inference(vars(res) | {"se": res.se})
        assert any("from which to estimate: overall ATT (1 of 20)" in m for m in messages)
        for kind, label, value in (("event_study", "event_time", 0), ("group", "cohort", 2)):
            row = fit_table(res, kind).set_index(label).loc[value]
            assert np.isfinite(row["att"])
            inference = ["se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
            assert row[inference].isna().all()

    def test_cluster_without_covered_rows_stays_in_the_design(self, cls):
        """It has a score of zero, so only the finite-sample factor and the df differ."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(30), 4), "time": np.tile(range(1, 5), 30)})
        treated = (df["unit"] < 12) & (df["time"] >= 3)
        outside = treated & (df["unit"] < 4)
        df["first_treat"] = np.where(df["unit"] < 12, 3, 0)
        df["visits"] = np.where(outside, 1.0 + df["time"], 0.0)
        df["cl"] = np.where(outside, 2, df["unit"] % 2)
        df["y"] = np.random.default_rng(0).normal(size=len(df)) + treated
        df["w"], df["s"] = 1.0, 0
        design = SurveyDesign(weights="w", strata="s")
        res, _ = fit(cls, df, ["visits"], design, cluster="cl")
        ref, _ = fit(cls, df[~outside], ["visits"], design, cluster="cl")
        assert res.att == pytest.approx(ref.att, rel=1e-10)
        assert (res.survey_metadata.df_survey, ref.survey_metadata.df_survey) == (2, 1)
        assert res.se == pytest.approx(ref.se * np.sqrt((3 / 2) / (2 / 1)), rel=1e-8)

    def test_balance_e_judges_cohorts_by_the_rows_in_the_data(self, cls):
        # Cohort 4 is the only one seen at event time 2, where it has no effect.
        df = visits_panel()
        df["late"] = ((df["first_treat"] == 4) & (df["time"] == 6)) * (1.0 + df["hours"] ** 2)
        res, _ = fit(cls, df, ["hours", "late"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = res.aggregate("event_study", balance_e=2).to_dataframe()
        att = table.set_index("event_time")["att"]
        effects = res.treatment_effects.merge(df[["unit", "time", "first_treat"]])
        first = effects[(effects["first_treat"] == 4) & (effects["time"] == 4)]
        assert att[0] == pytest.approx(first["tau_hat"].mean(), rel=1e-10)
        assert np.isnan(att[2])

    def test_pre_treatment_rows_do_not_change(self, cls):
        df = visits_panel()
        tables = []
        for covariates in (["hours", "visits"], ["hours"]):
            res, _ = fit(cls, df, covariates, pretrends=True)
            table = fit_table(res, "event_study")
            tables.append(table[table["event_time"] < -1][["event_time", "att", "se"]])
            if cls is ImputationDiD:
                tables[-1] = tables[-1].assign(f=res.pretrend_test()["f_stat"])
        assert len(tables[0]) > 1
        pd.testing.assert_frame_equal(*tables, rtol=1e-8)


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


@pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
class TestMoreCovariatesThanUntreatedRows:
    """Covariates that the unit effects absorb do not count against the untreated rows (#1474)."""

    @staticmethod
    def _panel(traits):
        rng = np.random.default_rng(1)
        unit, year = np.repeat(np.arange(6), 3), np.tile([1, 2, 3], 6)
        d = pd.DataFrame({"unit": unit, "year": year, "g": np.where(unit < 3, 2, 0)})
        d["x"] = rng.normal(size=18)
        on = (d["g"] > 0) & (d["year"] >= d["g"])
        d["y"] = unit + year**2 + 2 * d["x"] + 4 * on + rng.normal(0, 0.1, 18)
        names = [f"trait_{j}" for j in range(traits)]
        d[names] = rng.integers(1, 10, size=(6, traits))[unit]
        assert (~on).sum() == 12
        return d, names

    @staticmethod
    def _fit(estimator, d, covariates, action="silent"):
        return estimator(rank_deficient_action=action).fit(
            d, "y", "unit", "year", "g", covariates=covariates
        )

    def test_same_fit_as_without_them(self, estimator):
        d, traits = self._panel(14)
        for others in (["x"], []):
            base = self._fit(estimator, d, others or None)
            fit = self._fit(estimator, d, [*others, *traits])
            assert fit.att == pytest.approx(base.att, rel=1e-10)
            assert fit.se == pytest.approx(base.se, rel=1e-10) and fit.se > 0

    def test_warning_counts_the_dropped_columns(self, estimator):
        d, traits = self._panel(13)
        d["nothing"] = 0.0
        with pytest.warns(UserWarning, match="dropping 14 of 15 columns"):
            self._fit(estimator, d, ["x", *traits, "nothing"], "warn")

    def test_refused(self, estimator):
        d, traits = self._panel(14)
        with pytest.raises(ValueError):
            self._fit(estimator, d, ["x", *traits], "error")
        varying = [f"v{j}" for j in range(13)]
        d[varying] = np.random.default_rng(2).normal(size=(18, 13))
        with pytest.raises(ValueError, match="Fewer observations"):
            self._fit(estimator, d, [*varying, *traits])

    def test_rows_of_weight_zero_do_not_count(self, estimator):
        # Unit 6 is outside the domain (weight 0), and only it moves the extra covariates.
        d, _ = self._panel(0)
        extra = d[d["unit"] == 5].assign(unit=6)
        d = pd.concat([d.assign(w=1.0 + d["unit"] % 2), extra.assign(w=0.0)], ignore_index=True)
        names = [f"only_{j}" for j in range(16)]
        d[names] = np.random.default_rng(3).normal(size=(21, 16)) * (d[["unit"]] == 6).to_numpy()
        design = SurveyDesign(weights="w", psu="unit")
        fits = [
            estimator(rank_deficient_action="silent").fit(
                d, "y", "unit", "year", "g", covariates=covariates, survey_design=design
            )
            for covariates in (["x"], ["x", *names])
        ]
        assert fits[1].att == pytest.approx(fits[0].att, rel=1e-10)
        assert fits[1].se == pytest.approx(fits[0].se, rel=1e-10) and fits[1].se > 0


class TestLevelFarAboveTheVariation:
    """The unit and period effects absorb a level, so it must not move any result (#1391)."""

    @staticmethod
    def panel(unbalanced=False):
        """``x`` and ``x2`` are multiples of 2**-10: adding an integer level is exact."""
        rng = np.random.default_rng(9)
        df = absorbed_panel(9)
        for name in ("x", "x2"):
            df[name] = np.round(1024 * (rng.normal(size=len(df)) / 8 + 2 * is_treated(df))) / 1024
        df["y"] += 4 * df["x"] - 2 * df["x2"]
        df["w"] = rng.uniform(0.5, 3, size=90)[df["unit"]]
        df.loc[df["unit"] % 11 == 0, "w"] = 0.0
        df["stratum"] = df["unit"] % 3
        return df[rng.random(len(df)) > 0.2] if unbalanced else df

    @staticmethod
    def raised(df, level):
        rng = np.random.default_rng(1)
        by_unit = np.round(np.exp(rng.normal(17, 1.5, size=90)))[df["unit"]]
        by_period = np.round(rng.normal(scale=1e8, size=5))[df["time"] - 1]
        add = {"shared": 1e8, "unit": by_unit, "period": by_period, "both": by_unit + by_period}
        return df.assign(x=df["x"] + add[level], x2=df["x2"] - add[level])

    @pytest.mark.parametrize("level", ["shared", "unit", "period", "both"])
    @pytest.mark.parametrize("covariates", [["x"], ["x", "x2"]], ids=len)
    @pytest.mark.parametrize("cls", ESTIMATORS)
    def test_same_results_as_without_the_level(self, cls, covariates, level):
        df = self.panel()
        want, _ = fit(cls, df, covariates)
        got, _ = fit(cls, self.raised(df, level), covariates)
        assert want.se > 0.01
        assert_same(got, want, rtol=1e-6)

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("cls", ESTIMATORS)
    def test_unbalanced_panel_and_survey_design(self, cls, weighted):
        df = self.panel(unbalanced=True)
        design = SurveyDesign(weights="w", strata="stratum") if weighted else None
        want, _ = fit(cls, df, ["x", "x2"], design)
        got, _ = fit(cls, self.raised(df, "both"), ["x", "x2"], design)
        assert_same(got, want, rtol=1e-6)

    @pytest.mark.parametrize("cls", ESTIMATORS)
    def test_multiplier_bootstrap(self, cls):
        df = self.panel()
        want, _ = fit(cls, df, ["x"], n_bootstrap=50, seed=1)
        got, _ = fit(cls, self.raised(df, "both"), ["x"], n_bootstrap=50, seed=1)
        np.testing.assert_allclose([got.att, got.se], [want.att, want.se], rtol=1e-6)
