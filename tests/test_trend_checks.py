"""The pre-treatment trend checks against direct calculations, and their error rates (#1206, #1323)."""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from diff_diff import (
    BusinessReport,
    DiagnosticReport,
    DifferenceInDifferences,
    check_parallel_trends,
    check_parallel_trends_robust,
    equivalence_test_trends,
)
from diff_diff.linalg import _compute_cr2_bm

COLS = dict(outcome="y", time="t", treatment_group="treated")
UNIT = dict(COLS, unit="unit")
SLOPE_INFERENCE = ["trend_difference_se", "t_statistic", "p_value", "degrees_of_freedom"]
TOST_INFERENCE = ["lower_t_stat", "upper_t_stat", "lower_p_value", "upper_p_value", "tost_p_value"]
FIT_INFERENCE = ["se_difference", "degrees_of_freedom", *TOST_INFERENCE]


def panel(seed=0, treated=8, control=12, periods=6, missing=0.0, gap=0.0):
    rng = np.random.default_rng(seed)
    n = treated + control
    unit, t = np.divmod(np.arange(n * periods), periods)
    d = pd.DataFrame({"unit": unit, "t": t, "treated": (unit < treated).astype(int)})
    d["y"] = 2 * rng.normal(size=n)[unit] + rng.normal(size=periods)[t] + rng.normal(size=len(d))
    d["y"] += gap * d["treated"] * t
    return d[rng.random(len(d)) >= missing].reset_index(drop=True)


def pre(d):
    return sorted(d["t"].unique())


def quiet(check, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return check(*args, **kw)


def full_dummy_fit(d, time, cluster="unit"):
    """b, SE and df of ``y ~ unit + period dummies + treated * time`` with CR2 by cluster."""
    x = np.column_stack(
        [
            d["treated"] * time,
            pd.get_dummies(d["unit"]).to_numpy(float),
            pd.get_dummies(d["t"]).to_numpy(float)[:, 1:],
        ]
    )
    b = np.linalg.lstsq(x, d["y"], rcond=None)[0]
    vcov, df = _compute_cr2_bm(x, d["y"].to_numpy() - x @ b, d[cluster].to_numpy(), x.T @ x)
    return b[0], np.sqrt(vcov[0, 0]), df[0]


def assert_withheld(slope, equivalence, difference_known=True):
    """All inference of the two regression checks is NaN and neither gives a verdict."""
    assert np.isnan([slope[k] for k in SLOPE_INFERENCE]).all()
    assert slope["parallel_trends_plausible"] is None
    assert np.isnan([equivalence[k] for k in FIT_INFERENCE]).all()
    assert equivalence["equivalent"] is None
    for difference in (slope["trend_difference"], equivalence["mean_difference"]):
        assert np.isfinite(difference) == difference_known


def withheld(d, match, difference_known=True, **kw):
    """Run both regression checks, which must withhold inference for one stated reason."""
    out = []
    for check, extra in (
        (check_parallel_trends, {}),
        (equivalence_test_trends, {"equivalence_margin": 0.5}),
    ):
        with pytest.warns(UserWarning, match=f"^{check.__name__}: ") as caught:
            out.append(check(d, pre_periods=pre(d), **kw, **extra))
        assert sum(bool(pd.Series(str(w.message)).str.contains(match)[0]) for w in caught) == 1
    assert_withheld(*out, difference_known)
    return out


class TestDirectCalculations:
    @pytest.mark.parametrize("missing", [0.0, 0.2])
    @pytest.mark.parametrize("years", [False, True])
    def test_unit_regression_equals_the_full_dummy_fit(self, missing, years):
        d = panel(missing=missing)
        if years:  # uneven spacing: the slope check uses it, the equivalence test counts steps
            d["t"] = d["t"].map(dict(enumerate([2000, 2001, 2003, 2004, 2008, 2009])))
        res = quiet(check_parallel_trends, d, pre_periods=pre(d), **UNIT)
        got = [res[k] for k in ("trend_difference", "trend_difference_se", "degrees_of_freedom")]
        np.testing.assert_allclose(got, full_dummy_fit(d, d["t"] - d["t"].min()), rtol=1e-7)
        assert res["p_value"] == pytest.approx(2 * stats.t.sf(abs(got[0] / got[1]), got[2]))

        res = quiet(equivalence_test_trends, d, pre_periods=pre(d), equivalence_margin=0.3, **UNIT)
        got = [res[k] for k in ("mean_difference", "se_difference", "degrees_of_freedom")]
        steps = d["t"].rank(method="dense")
        np.testing.assert_allclose(got, full_dummy_fit(d, steps), rtol=1e-7)
        tails = stats.t.sf((got[0] + 0.3) / got[1], got[2]), stats.t.cdf(
            (got[0] - 0.3) / got[1], got[2]
        )
        assert (res["lower_p_value"], res["upper_p_value"]) == pytest.approx(tails)
        assert res["tost_p_value"] == max(res["lower_p_value"], res["upper_p_value"])

    def test_balanced_panel_equals_welch_on_unit_slopes(self):
        d = panel(1)
        slopes = d.groupby("unit")[["t", "y"]].apply(lambda g: np.polyfit(g["t"], g["y"], 1)[0])
        welch = stats.ttest_ind(slopes[:8], slopes[8:], equal_var=False)
        res = check_parallel_trends(d, pre_periods=pre(d), **UNIT)
        assert res["trend_difference"] == pytest.approx(slopes[:8].mean() - slopes[8:].mean())
        assert res["t_statistic"] == pytest.approx(welch.statistic, rel=1e-9)
        for name, group in (("treated", slopes[:8]), ("control", slopes[8:])):
            assert res[f"{name}_trend"] == pytest.approx(group.mean())
            assert res[f"{name}_trend_se"] == pytest.approx(stats.sem(group))
        assert res["treated_trend"] - res["control_trend"] == pytest.approx(res["trend_difference"])

    def test_without_units_equals_the_regression_of_the_gap(self):
        d = panel(2, missing=0.2)
        means = d.groupby(["treated", "t"])["y"].mean().unstack(0)
        line = stats.linregress(means.index, means[1] - means[0])
        with pytest.warns(UserWarning, match="independent across periods"):
            res = check_parallel_trends(d, pre_periods=pre(d), **COLS)
        got = [res[k] for k in ("trend_difference", "trend_difference_se", "p_value")]
        np.testing.assert_allclose(got, [line.slope, line.stderr, line.pvalue], rtol=1e-9)
        assert res["degrees_of_freedom"] == 4
        for name, group in (("treated", 1), ("control", 0)):
            own = stats.linregress(means.index, means[group])
            assert (res[f"{name}_trend"], res[f"{name}_trend_se"]) == pytest.approx(
                (own.slope, own.stderr)
            )
        with pytest.warns(UserWarning, match="independent across periods"):
            res = equivalence_test_trends(d, pre_periods=pre(d), equivalence_margin=0.4, **COLS)
        assert res["lower_p_value"] == pytest.approx(
            stats.t.sf((line.slope + 0.4) / line.stderr, 4)
        )
        assert res["upper_p_value"] == pytest.approx(
            stats.t.cdf((line.slope - 0.4) / line.stderr, 4)
        )

    def test_default_margin(self):
        d = panel(3)
        changes = d.assign(change=d.groupby("unit")["y"].diff()).dropna()
        cells = changes.groupby(["treated", "t"])["change"]
        squares = (cells.transform("mean") - changes["change"]).pow(2).sum()
        res = equivalence_test_trends(d, pre_periods=pre(d), **UNIT)
        margin = 0.5 * np.sqrt(squares / (len(changes) - cells.ngroups))
        assert res["equivalence_margin"] == pytest.approx(margin)
        assert res["equivalent"] is True


class TestInvariance:
    """Exact properties; no simulation needed."""

    SHOCK = np.array([0.0, 40.0, -30.0, 55.0, -20.0, 10.0])

    @staticmethod
    def results(d, with_units):
        kw = UNIT if with_units else COLS
        slope = quiet(check_parallel_trends, d, pre_periods=pre(d), **kw)
        out = [slope["trend_difference"], *(slope[k] for k in SLOPE_INFERENCE)]
        margin = {} if with_units else {"equivalence_margin": 0.5}
        tost = quiet(equivalence_test_trends, d, pre_periods=pre(d), **margin, **kw)
        out += [tost[k] for k in ("mean_difference", "equivalence_margin", *FIT_INFERENCE)]
        if with_units:
            keys = "wasserstein_distance wasserstein_p_value ks_statistic ks_p_value".split()
            robust = quiet(check_parallel_trends_robust, d, pre_periods=pre(d), seed=1, **kw)
            out += [robust[k] for k in (*keys, "mean_difference", "variance_ratio")]
        assert np.isfinite(out).all()
        return out

    @pytest.mark.parametrize("with_units", [True, False])
    def test_a_shock_to_both_groups_changes_nothing(self, with_units):
        d = panel(4)
        shocked = d.assign(y=d["y"] + self.SHOCK[d["t"]])
        got, expected = self.results(shocked, with_units), self.results(d, with_units)
        np.testing.assert_allclose(got, expected, rtol=1e-8)

    def test_unit_levels_change_nothing(self):
        d = panel(5, missing=0.1)
        moved = d.assign(y=d["y"] + 10.0 * (d["unit"] % 7))
        np.testing.assert_allclose(self.results(moved, True), self.results(d, True), rtol=1e-8)

    def test_row_order_and_unit_labels_change_nothing(self):
        d = panel(6, missing=0.1)
        other = d.sample(frac=1, random_state=1).assign(unit=lambda x: "u" + x["unit"].astype(str))
        kw = dict(pre_periods=pre(d), **UNIT)
        got, expected = (quiet(check_parallel_trends, x, **kw) for x in (other, d))
        assert got == pytest.approx(expected, rel=1e-9)


class TestIssue1323:
    @staticmethod
    def panel(n_treated=60, leave=False, own=0.0, seed=0):
        rng = np.random.default_rng(seed)
        unit, t = np.divmod(np.arange((n_treated + 60) * 8), 8)
        d = pd.DataFrame({"unit": unit, "t": t, "treated": (unit < n_treated).astype(int)})
        d["y"] = 0.1 * t**2 + own * rng.normal(size=n_treated + 60)[unit] * t
        d["y"] += rng.normal(0, 0.3, len(d))
        return d[(d["treated"] == 0) | (t < 4) | (unit % 3 == 0)] if leave else d

    def test_a_common_curve_cancels_when_treated_units_leave_early(self):
        d = self.panel(leave=True)
        d["y"] = 0.1 * d["t"] ** 2 + d["unit"]
        kw = dict(pre_periods=pre(d), **UNIT)
        slope = quiet(check_parallel_trends, d, **kw)
        assert slope["trend_difference"] == pytest.approx(0, abs=1e-12)
        assert quiet(equivalence_test_trends, d, **kw)["mean_difference"] == pytest.approx(
            0, abs=1e-12
        )
        with pytest.warns(UserWarning, match="40 of 120 units are left out"):
            robust = check_parallel_trends_robust(d, seed=1, **kw)
        assert robust["wasserstein_distance"] == pytest.approx(0, abs=1e-12)

    def test_one_treated_unit_gives_no_inference(self):
        d = self.panel(n_treated=1, own=0.5)
        slope, _ = withheld(d, "a group has fewer than two units", **UNIT)
        assert np.isnan(slope["treated_trend_se"]) and slope["control_trend_se"] > 0
        with pytest.warns(UserWarning, match="fewer than two units per group"):
            robust = check_parallel_trends_robust(d, pre_periods=pre(d), **UNIT)
        assert np.isnan([robust["wasserstein_p_value"], robust["ks_p_value"]]).all()
        assert robust["wasserstein_distance"] > 0
        assert robust["parallel_trends_plausible"] is None


ALL_CHECKS = [
    check_parallel_trends,
    lambda d, **kw: equivalence_test_trends(d, equivalence_margin=0.5, **kw),
    lambda d, **kw: check_parallel_trends_robust(d, seed=3, n_permutations=99, **kw),
]


class TestSample:
    """The checks equal those on data cleaned by hand, and say what they left out."""

    CLEAN = panel(7, treated=6, control=7)

    def dirty(self, case):
        clean = self.CLEAN
        extra = clean.iloc[[0, 9, 60]]
        if case == "missing outcome":
            return pd.concat([clean, extra.assign(y=np.nan, unit=[90, 91, 92])]), "3 row.*'y'"
        if case == "missing group":
            return pd.concat([clean, extra.assign(treated=np.nan)]), "3 row.*'treated'"
        if case == "missing unit":
            return pd.concat([clean, extra.assign(unit=np.nan)]), "3 row.*'unit'"
        if case == "period of one group":
            more = clean[(clean["t"] == 5) & (clean["treated"] == 1)].assign(t=6, y=50.0)
            return pd.concat([clean, more]), "1 of 7 periods have outcomes for only one group.*: 6"
        if case == "duplicate rows":
            split = [clean.assign(y=clean["y"] + s) for s in (1.0, -1.0)]
            return pd.concat(split), "averaged .*156 rows, 78 units"
        # A unit seen once in a shared period, and once in a period that only it has.
        lone = extra.iloc[:2].assign(unit=99, t=[2, 6], y=70.0)
        return pd.concat([clean, lone]), "1 unit.* fewer than two"

    CASES = [
        "missing outcome",
        "missing group",
        "missing unit",
        "period of one group",
        "duplicate rows",
        "unit left with one row",
    ]

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("check", ALL_CHECKS, ids=["slope", "equivalence", "robust"])
    def test_equals_hand_cleaned_data(self, check, case):
        dirty, message = self.dirty(case)
        dirty = dirty.sample(frac=1, random_state=0)
        with pytest.warns(UserWarning, match=message):
            got = check(dirty, pre_periods=list(range(7)), **UNIT)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            expected = check(self.CLEAN, pre_periods=list(range(6)), **UNIT)
        assert got.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_allclose(
                np.asarray(got[key], float), np.asarray(value, float), rtol=1e-9, err_msg=key
            )

    @pytest.mark.parametrize("unit", [None, "unit"])
    @pytest.mark.parametrize("check", ALL_CHECKS, ids=["slope", "equivalence", "robust"])
    def test_other_group_values_are_refused(self, check, unit):
        for bad in (2, "1", 0.5):
            d = self.CLEAN.assign(treated=self.CLEAN["treated"].astype(object))
            d.loc[0, "treated"] = bad
            with pytest.raises(ValueError, match="'treated' must hold 0 and 1"):
                check(d, unit=unit, pre_periods=pre(d), **COLS)
        # after the pre-periods the column is not read
        later = pd.concat([self.CLEAN, d.iloc[:1].assign(t=9)])
        quiet(check, later, unit=unit, pre_periods=pre(d), **COLS)

    @pytest.mark.parametrize("dtype", [bool, float, "Int64", "boolean", "category", object])
    def test_group_dtypes(self, dtype):
        kw = dict(pre_periods=pre(self.CLEAN), **UNIT)
        d = self.CLEAN.assign(treated=self.CLEAN["treated"].astype(dtype))
        assert check_parallel_trends(d, **kw) == check_parallel_trends(self.CLEAN, **kw)

    @pytest.mark.parametrize("dtype", ["float16", "uint8", ">i4", "Int64", object])
    def test_time_and_unit_dtypes(self, dtype):
        kw = dict(pre_periods=pre(self.CLEAN), **UNIT)
        d = self.CLEAN.astype({"t": dtype, "unit": dtype})
        for check in ALL_CHECKS:
            got, expected = check(d, **kw), check(self.CLEAN, **kw)
            np.testing.assert_equal(list(got.values()), list(expected.values()))

    @pytest.mark.parametrize("check", ALL_CHECKS, ids=["slope", "equivalence", "robust"])
    def test_a_group_that_varies_within_a_unit_is_refused(self, check):
        d = self.CLEAN.copy()
        d.loc[0, "treated"] = 0
        with pytest.raises(ValueError, match="'treated' changes within a unit of 'unit'"):
            check(d, pre_periods=pre(d), **UNIT)
        assert np.isfinite(_first_number(quiet(check, d, pre_periods=pre(d), **COLS)))

    @pytest.mark.parametrize("column", ["unit", "t", "treated", "y", "unused"])
    def test_big_endian_columns(self, column):
        d = panel(5, missing=0.1).assign(unused=1.0)
        for check in (check_parallel_trends, check_parallel_trends_robust, equivalence_test_trends):
            kw = dict(pre_periods=range(4), **UNIT)
            want = _first_number(quiet(check, d, **kw))
            stored = d.assign(**{column: d[column].astype(d[column].dtype.newbyteorder(">"))})
            assert _first_number(quiet(check, stored, **kw)) == pytest.approx(want, rel=1e-12)

    @pytest.mark.parametrize("unit", ["unit", None])
    def test_the_time_origin_does_not_matter(self, unit):
        """Large labels such as Unix seconds, with a gap that is exactly linear and with noise."""
        exact = pd.DataFrame([(t, g, g * t) for t in (0, 1, 3) for g in (0, 1)] * 3)
        exact.columns = ["t", "treated", "y"]
        exact["unit"] = np.arange(len(exact)) // 6 * 2 + exact["treated"]
        for d in (exact, self.CLEAN):
            kw = dict(COLS, pre_periods=sorted(d["t"].unique()), unit=unit)
            want = quiet(check_parallel_trends, d, **kw)
            later = d.assign(t=d["t"] + 1_700_000_000)
            kw["pre_periods"] = sorted(later["t"].unique())
            got = quiet(check_parallel_trends, later, **kw)
            np.testing.assert_equal(list(got.values()), list(want.values()))
            assert np.isnan(want["p_value"]) == (d is exact)

    def test_a_large_outcome_level_does_not_merge_the_changes(self):
        """Changes 0 to 39, each closer to the next than the rounding level of 2e12."""
        d = pd.DataFrame([(u, t, int(u >= 20), u * t) for u in range(40) for t in (0, 1)])
        d.columns = ["unit", "t", "treated", "y"]
        kw = dict(pre_periods=[0, 1], seed=0, **UNIT)
        want = check_parallel_trends_robust(d, **kw)
        got = check_parallel_trends_robust(d.assign(y=d["y"] + 2e12), **kw)
        assert got["ks_statistic"] == pytest.approx(want["ks_statistic"]) == 1
        assert got["ks_p_value"] == want["ks_p_value"] < 0.01
        # Both groups have the same changes, many of them equal, in whatever order.
        same = np.array([0, 1, *[2] * 15, 3, 4, 30])
        for change in (np.tile(same, 2), np.append(same, same[::-1])):
            y = 2e12 + change[d["unit"]] * d["t"]
            got = check_parallel_trends_robust(d.assign(y=y), **kw)
            assert got["ks_statistic"] == pytest.approx(0, abs=1e-12) and got["ks_p_value"] == 1

    def test_bad_arguments(self):
        for bad in (0, -5, 99.0, True, "100", None):
            with pytest.raises(ValueError, match="n_permutations"):
                check_parallel_trends_robust(self.CLEAN, n_permutations=bad, **UNIT)
        for bad in (0, -0.5, np.nan, np.inf, "0.5"):
            with pytest.raises(ValueError, match="equivalence_margin"):
                equivalence_test_trends(self.CLEAN, equivalence_margin=bad, **UNIT)

    def test_dates(self):
        d = self.CLEAN.assign(t=pd.Timestamp("2020-01-01") + pd.to_timedelta(self.CLEAN["t"], "D"))
        got, expected = (
            equivalence_test_trends(x, pre_periods=pre(x), **UNIT) for x in (d, self.CLEAN)
        )
        assert got == pytest.approx(expected)
        with pytest.raises(TypeError, match="time column 't' must be numeric or an ordered cat"):
            check_parallel_trends(d, pre_periods=pre(d), **UNIT)


def _first_number(result):
    return next(v for v in result.values() if isinstance(v, float))


class TestShuffle:
    @pytest.mark.parametrize("ties", [False, True])
    def test_distances_equal_scipy(self, ties):
        d = panel(8, treated=5, control=11)
        if ties:
            d["y"] = d["y"].round()
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
        d["change"] = d.groupby("unit")["y"].diff()
        d = d.dropna()
        d["adjusted"] = d["change"] - d.groupby("t")["change"].transform("mean")
        # rounding keeps ties of different periods equal for scipy
        a, b = (d.loc[d["treated"] == g, "adjusted"].round(9) for g in (1, 0))
        assert res["wasserstein_distance"] == pytest.approx(stats.wasserstein_distance(a, b))
        assert res["ks_statistic"] == pytest.approx(stats.ks_2samp(a, b).statistic)
        assert res["mean_difference"] == pytest.approx(a.mean() - b.mean())
        assert res["variance_ratio"] == pytest.approx(a.var() / b.var())
        np.testing.assert_allclose(res["treated_changes"], d.loc[d["treated"] == 1, "change"])

    def test_p_values_equal_full_enumeration(self):
        """Three treated of eight units have 56 assignments."""
        d = panel(9, treated=3, control=5, periods=4, gap=0.6)
        wide = d.pivot(index="unit", columns="t", values="y").diff(axis=1).iloc[:, 1:]
        x = (wide - wide.mean()).to_numpy()

        def distances(members):
            a, b = x[list(members)].ravel(), np.delete(x, members, axis=0).ravel()
            return stats.wasserstein_distance(a, b), stats.ks_2samp(a, b).statistic

        table = np.array([distances(m) for m in combinations(range(8), 3)])
        exact = (table >= table[0] - 1e-9).mean(axis=0)
        n = 20000
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, n_permutations=n, **UNIT)
        got = np.array([res["wasserstein_p_value"], res["ks_p_value"]])
        assert (np.abs(got - exact) <= 4 * np.sqrt(exact * (1 - exact) / n) + 1 / n).all()

    def test_labels_move_only_within_the_same_periods(self):
        d = panel(10, treated=10, control=10)
        early = d["unit"].isin([0, 1, 10, 11])  # two of each group leave after period 2
        d = d[~early | (d["t"] < 3)]
        # one more pattern that only treated units have
        d = d[~((d["unit"] == 2) & (d["t"] == 4))]
        with pytest.warns(UserWarning, match="1 of 20 units are left out"):
            got = check_parallel_trends_robust(d, pre_periods=pre(d), seed=5, **UNIT)
        clean = d[d["unit"] != 2]
        expected = check_parallel_trends_robust(clean, pre_periods=pre(d), seed=5, **UNIT)
        assert got["n_treated"] == 7 * 5 + 2 * 2 and got["n_control"] == 8 * 5 + 2 * 2
        for key in ("wasserstein_p_value", "ks_p_value", "wasserstein_distance"):
            assert got[key] == pytest.approx(expected[key], rel=1e-9)

    def test_stratified_enumeration(self):
        """Two strata of 2 + 2 and 2 + 3 units: 6 x 10 assignments, not C(9, 4) = 126."""
        d = panel(11, treated=4, control=5, periods=5, gap=0.5)
        short = [0, 1, 4, 5]
        d = d[~d["unit"].isin(short) | (d["t"] < 3)]
        change = d.assign(c=d.groupby("unit")["y"].diff()).dropna()
        # Each group weighs n_t * n_c / (n_t + n_c) per period in each stratum.
        share = np.where(change["unit"].isin(short), 2 / 4, 2 / 5)
        both = pd.Series(share * (1 - share), index=change.index)
        change["c"] -= (both * change["c"]).groupby(change["t"]).transform("sum") / both.groupby(
            change["t"]
        ).transform("sum")

        def distance(members):
            a = change["unit"].isin(members).to_numpy()
            c = change["c"].to_numpy()
            return stats.wasserstein_distance(c[a], c[~a], (1 - share)[a], share[~a])

        table = [
            distance(a + b)
            for a in combinations(short, 2)
            for b in combinations((2, 3, 6, 7, 8), 2)
        ]
        exact = np.mean(np.array(table) >= distance((0, 1, 2, 3)) - 1e-9)
        n = 20000
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, n_permutations=n, **UNIT)
        assert res["wasserstein_p_value"] == pytest.approx(
            exact, abs=4 * np.sqrt(exact * (1 - exact) / n) + 1 / n
        )
        assert res["wasserstein_distance"] == pytest.approx(distance((0, 1, 2, 3)))
        a, c = change["unit"].to_numpy() < 4, change["c"].to_numpy()
        means = np.average(c[a], weights=(1 - share)[a]), np.average(c[~a], weights=share[~a])
        assert res["mean_difference"] == pytest.approx(means[0] - means[1])

    def test_uneven_exits_are_not_a_difference(self):
        """Early leavers have other changes than stayers, but the same ones in both groups."""
        d = panel(treated=20, control=20)
        early = d["unit"].isin([*range(18), 20, 21])
        d["y"] = np.where(early, 3.0, 1.0) * d["t"] + 0.1 * (d["unit"] % 2) * d["t"]
        d = d[~early | (d["t"] < 3)]
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=1, **UNIT)
        for key in ("wasserstein_distance", "ks_statistic", "mean_difference"):
            assert res[key] == pytest.approx(0, abs=1e-12)
        assert res["wasserstein_p_value"] == res["ks_p_value"] == 1.0
        assert res["parallel_trends_plausible"] is True
        d["y"] += 0.5 * d["treated"] * d["t"]
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=1, **UNIT)
        assert res["mean_difference"] == pytest.approx(0.5)

    def test_changes_across_a_gap_are_left_out(self):
        d = panel(12)
        d = d[~(d["unit"].isin([0, 8]) & (d["t"] == 3))]
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
        assert (res["n_treated"], res["n_control"]) == (7 * 5 + 3, 11 * 5 + 3)


class TestWithheld:
    def test_two_periods_without_units(self):
        d = panel(13, periods=2)
        _, tost = withheld(d, r"Pass unit= or more pre-periods", **COLS)
        assert "Insufficient data" in tost["error"]

    @pytest.mark.parametrize("kw", [COLS, UNIT], ids=["no units", "units"])
    def test_one_shared_period(self, kw):
        d = panel(14)
        d = d[(d["treated"] == 0) | (d["t"] == 2)]
        slope, tost = withheld(d, "fewer than two periods|no two periods", False, **kw)
        assert np.isnan([slope["treated_trend"], slope["control_trend"]]).all()
        assert "Insufficient data" in tost["error"]

    @pytest.mark.parametrize("kw", [COLS, UNIT], ids=["no units", "units"])
    @pytest.mark.parametrize("trend_gap", [0.0, 0.3])
    def test_no_noise(self, kw, trend_gap):
        d = panel(15)
        d["y"] = 0.1 * d["t"] ** 2 + trend_gap * d["treated"] * d["t"] + 0.1 * d["unit"]
        slope, tost = withheld(d, "zero or at the rounding level", **kw)
        assert slope["trend_difference"] == pytest.approx(trend_gap, abs=1e-12)
        assert "Zero variance" in tost["error"]
        if kw is UNIT:
            default = quiet(equivalence_test_trends, d, pre_periods=pre(d), **kw)
            assert np.isnan(default["equivalence_margin"]) and default["equivalent"] is None

    @staticmethod
    def loop(extra=None):
        """Treated units are seen in periods 0-1 and 2-3, comparison units in 0-2 and 1-3.

        Every period has both groups, but going 0-1-3-2-0 the trend gap cancels.
        """
        seen = [(1, 0, 1), (1, 2, 3), (0, 0, 2), (0, 1, 3)] * 2 + ([extra] if extra else [])
        rows = [(u, g, t) for u, (g, *ts) in enumerate(seen) for t in ts]
        d = pd.DataFrame(rows, columns=["unit", "treated", "t"])
        return d.assign(y=np.random.default_rng(16).normal(size=len(d)))

    def test_a_difference_that_is_not_identified(self):
        withheld(self.loop(), "do not overlap in time", False, **UNIT)

    def test_a_difference_that_rests_on_one_unit(self):
        withheld(self.loop(extra=(1, 0, 2)), "rests on a single unit", **UNIT)

    def test_undefined_degrees_of_freedom(self, monkeypatch):
        import diff_diff.utils as utils

        core = utils._compute_cr2_bm_vcov_and_dof
        monkeypatch.setattr(
            utils,
            "_compute_cr2_bm_vcov_and_dof",
            lambda *a, **kw: (core(*a, **kw)[0], np.array([np.nan])),
        )
        withheld(panel(17), "degrees of freedom of the standard error are not defined", **UNIT)

    @pytest.mark.parametrize(
        "kw, match",
        [
            (dict(treated=3, control=3), "only 20 ways .* too few for a reliable test"),
            (dict(treated=2, control=7), "only 36 ways .* too few for a reliable test"),
            (dict(treated=1, control=12), "fewer than two units per group"),
        ],
    )
    def test_robust_with_few_units(self, kw, match):
        d = panel(20, **kw)
        with pytest.warns(UserWarning, match=match):
            res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
        self.assert_no_p_values(res)

    @staticmethod
    def assert_no_p_values(res):
        assert np.isnan([res["wasserstein_p_value"], res["ks_p_value"]]).all()
        assert res["parallel_trends_plausible"] is None

    def test_robust_with_too_few_shuffles(self):
        d = panel(21, gap=2.0)
        with pytest.warns(UserWarning, match="fewer than 19"):
            res = check_parallel_trends_robust(d, pre_periods=pre(d), n_permutations=18, **UNIT)
        self.assert_no_p_values(res)
        res = check_parallel_trends_robust(d, pre_periods=pre(d), n_permutations=19, seed=0, **UNIT)
        assert res["wasserstein_p_value"] == pytest.approx(0.05)
        assert res["parallel_trends_plausible"] is False

    def test_robust_without_noise(self):
        d = panel(22)
        d["y"] = 0.1 * d["t"] ** 2 + 0.3 * d["unit"]
        with pytest.warns(UserWarning, match="do not vary"):
            self.assert_no_p_values(
                check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
            )
        d["y"] += 0.3 * d["treated"] * d["t"]  # no noise, but a trend gap
        res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
        assert res["wasserstein_p_value"] < 0.01

    def test_robust_variance_ratio_without_variation(self):
        """Eight treated changes 1 to 8 and three comparison changes of 0."""
        d = pd.DataFrame({"unit": np.repeat(np.arange(11), 2), "t": np.tile([0, 1], 11)})
        d["treated"] = (d["unit"] < 8).astype(int)
        d["y"] = d["treated"] * d["t"] * (d["unit"] + 1.0)
        res = check_parallel_trends_robust(d, pre_periods=[0, 1], seed=0, **UNIT)
        assert np.isnan(res["variance_ratio"])
        assert res["mean_difference"] == pytest.approx(4.5)
        assert 0 < res["wasserstein_p_value"] < 0.05

    def test_robust_tolerance_ignores_outcomes_that_are_not_used(self):
        d = panel(24)
        expected = quiet(check_parallel_trends_robust, d, pre_periods=range(6), seed=0, **UNIT)
        margin = quiet(equivalence_test_trends, d, pre_periods=range(6), **UNIT)
        # A comparison unit without a counterpart, at a level at which these changes are rounding.
        other = pd.DataFrame({"unit": 99, "t": [0, 1], "treated": 0, "y": 3e13})
        d = pd.concat([d, other])
        res = quiet(check_parallel_trends_robust, d, pre_periods=range(6), seed=0, **UNIT)
        for key in ("variance_ratio", "wasserstein_normalized", "ks_statistic", "ks_p_value"):
            assert np.isfinite(expected[key]) and res[key] == pytest.approx(expected[key])
        # The same for one unit's period without a neighbour.
        d = d[d["unit"] != 99]
        d.loc[(d["unit"] == 9) & (d["t"] == 5), "y"] = 3e13
        d = d[~((d["unit"] == 9) & (d["t"] == 4))]
        res = quiet(equivalence_test_trends, d, pre_periods=range(6), **UNIT)
        assert res["equivalence_margin"] == pytest.approx(margin["equivalence_margin"], rel=0.1)

    def test_robust_with_units_that_have_no_usable_change(self):
        """Every treated unit is seen in every second period only."""
        d = panel(23)
        d = d[(d["treated"] == 0) | (d["t"] % 2 == d["unit"] % 2)]
        with pytest.warns(UserWarning, match="8 unit.* without two consecutive periods"):
            res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
        self.assert_no_p_values(res)
        assert res["error"] == "Insufficient data for comparison"

    def test_without_units(self):
        d = panel(24)
        with pytest.warns(UserWarning, match="only the distances are reported"):
            res = check_parallel_trends_robust(d, pre_periods=pre(d), **COLS)
        self.assert_no_p_values(res)
        changes = d.groupby(["treated", "t"])["y"].mean().unstack(0).diff().dropna()
        assert res["wasserstein_distance"] == pytest.approx(
            stats.wasserstein_distance(changes[1], changes[0])
        )
        with pytest.warns(UserWarning, match="no verdict without a margin"):
            res = equivalence_test_trends(d, pre_periods=pre(d), **COLS)
        assert res["se_difference"] > 0 and res["degrees_of_freedom"] == 4
        assert np.isnan([res["equivalence_margin"], *(res[k] for k in TOST_INFERENCE)]).all()
        assert res["equivalent"] is None

    def test_infinite_outcomes(self):
        d = panel(25)
        d.loc[3, "y"] = np.inf
        with np.errstate(invalid="ignore"):
            withheld(d, "infinite", False, **UNIT)
            withheld(d, "infinite", False, **COLS)
            with pytest.warns(UserWarning, match="infinite"):
                res = check_parallel_trends_robust(d, pre_periods=pre(d), seed=0, **UNIT)
        self.assert_no_p_values(res)


def in_states(d, size=2):
    """Neighbouring units form a state; state codes are not in the order of the units."""
    return d.assign(state=(d["unit"] // size).map(lambda s: f"s{s * 7 % 23}"))


class TestCluster:
    """``cluster=``: unit effects by unit, CR2 and degrees of freedom by a coarser level."""

    COLS = dict(UNIT, cluster="state")

    @staticmethod
    def values(res):
        return [res[k] for k in ("trend_difference", "trend_difference_se", "degrees_of_freedom")]

    @pytest.mark.parametrize("missing", [0.0, 0.2])
    @pytest.mark.parametrize("size", [2, 3])  # 3: a state has units of both groups
    def test_equals_the_full_dummy_fit(self, missing, size):
        d = in_states(panel(30, missing=missing), size)
        assert (d.groupby("state")["treated"].nunique().max() == 2) == (size == 3)
        res = quiet(check_parallel_trends, d, pre_periods=pre(d), **self.COLS)
        by_state = full_dummy_fit(d, d["t"], "state")
        np.testing.assert_allclose(self.values(res), by_state, rtol=1e-7)
        assert abs(by_state[2] / full_dummy_fit(d, d["t"])[2] - 1) > 0.1
        p = 2 * stats.t.sf(abs(by_state[0] / by_state[1]), by_state[2])
        assert res["p_value"] == pytest.approx(p)

        for name, group in (("treated", 1), ("control", 0)):
            g = d[d["treated"] == group]
            x = np.column_stack([g["t"], pd.get_dummies(g["unit"]).to_numpy(float)])
            y, state = g["y"].to_numpy(), g["state"].to_numpy()
            b = np.linalg.lstsq(x, y, rcond=None)[0]
            vcov, _ = _compute_cr2_bm(x, y - x @ b, state, x.T @ x)
            assert res[f"{name}_trend"] == pytest.approx(b[0], rel=1e-7)
            assert res[f"{name}_trend_se"] == pytest.approx(np.sqrt(vcov[0, 0]), rel=1e-7)

    @pytest.mark.parametrize("missing", [0.0, 0.2])
    def test_the_unit_as_cluster_changes_nothing(self, missing):
        d = panel(31, missing=missing)
        d["same"] = d["unit"]
        expected = quiet(check_parallel_trends, d, pre_periods=pre(d), **UNIT)
        for cluster in ("unit", "same"):
            got = quiet(check_parallel_trends, d, pre_periods=pre(d), cluster=cluster, **UNIT)
            assert got == expected

    def test_row_order(self):
        d = in_states(panel(32, missing=0.1))
        shuffled = d.sample(frac=1, random_state=0)
        results = [check_parallel_trends(x, pre_periods=pre(d), **self.COLS) for x in (d, shuffled)]
        np.testing.assert_allclose(*map(self.values, results), rtol=1e-9)

    @pytest.mark.parametrize(
        "states",
        [
            lambda unit: np.where(unit < 8, 0, unit // 3),  # one treated state
            lambda unit: np.where(unit < 8, unit // 2, 9),  # one comparison state
            lambda unit: np.where(unit < 10, 0, unit // 3),  # the treated one has both groups
        ],
    )
    def test_fewer_than_two_clusters_in_a_group(self, states):
        d = panel(33)
        d["state"] = states(d["unit"].to_numpy())
        with pytest.warns(UserWarning, match="a group has fewer than two 'state' clusters"):
            res = check_parallel_trends(d, pre_periods=pre(d), **self.COLS)
        assert np.isfinite(res["trend_difference"])
        assert np.isnan([res[k] for k in SLOPE_INFERENCE]).all()
        assert res["parallel_trends_plausible"] is None

    def test_two_states_with_both_groups_are_enough(self):
        d = panel(34)
        d["state"] = d["unit"] % 2
        res = check_parallel_trends(d, pre_periods=pre(d), **self.COLS)
        assert res["degrees_of_freedom"] == pytest.approx(1)
        assert np.isfinite(res["p_value"])

    def test_a_single_cluster_links_the_periods(self):
        """Without state 0 no treated unit is seen when a comparison unit is."""
        d = panel(35, treated=6, control=6)
        d["state"] = d["unit"].map([0, 0, 1, 1, 2, 2, 0, 0, 3, 3, 4, 4].__getitem__)
        early, late = d["state"].isin([1, 2]), d["state"].isin([3, 4])
        d = d[~(early & (d["t"] >= 3)) & ~(late & (d["t"] < 3))]
        with pytest.warns(UserWarning, match="rests on a single 'state' cluster"):
            res = check_parallel_trends(d, pre_periods=pre(d), **self.COLS)
        assert np.isfinite(res["trend_difference"]) and np.isnan(res["p_value"])
        assert np.isfinite(quiet(check_parallel_trends, d, pre_periods=pre(d), **UNIT)["p_value"])

    def test_missing_cluster(self):
        d = in_states(panel(36))
        gone = d["unit"].isin([0, 1]) | (d.index == 100)
        with pytest.warns(
            UserWarning, match=r"left out 13 row\(s\) with a missing value in 'state'"
        ):
            res = check_parallel_trends(
                d.assign(state=d["state"].mask(gone)), pre_periods=pre(d), **self.COLS
            )
        assert res == check_parallel_trends(d[~gone], pre_periods=pre(d), **self.COLS)

    def test_errors(self):
        d = in_states(panel(37))
        with pytest.raises(ValueError, match="cluster= needs unit="):
            check_parallel_trends(d, cluster="state", **COLS)
        with pytest.raises(ValueError, match="cluster column 'region' not found"):
            check_parallel_trends(d, cluster="region", **UNIT)

    @pytest.mark.parametrize("within_period", [False, True])
    def test_a_cluster_must_contain_whole_units(self, within_period):
        d = in_states(panel(38))
        if within_period:  # two rows of a unit in a period, in different states
            d = pd.concat([d, d.iloc[[3]].assign(state="other")], ignore_index=True)
        else:
            d.loc[3, "state"] = "other"
        with pytest.raises(ValueError, match="'state' changes within a unit of 'unit'"):
            quiet(check_parallel_trends, d, pre_periods=pre(d), **self.COLS)
        # Only the rows used count.
        res = check_parallel_trends(d, pre_periods=[0, 1, 2], **self.COLS)
        assert np.isfinite(res["p_value"])


class TestReports:
    """The reports use the units when the data have them, and never turn "no test" into a pass."""

    @staticmethod
    def report(d, unit, cls=DiagnosticReport):
        d = d.assign(post=(d["t"] >= 6).astype(int))
        fit = DifferenceInDifferences().fit(d, outcome="y", treatment="treated", post="post")
        cols = dict(outcome="y", time="t", treatment="treated", unit=unit)
        # The fit does not store when treatment began (period 6 here).
        return cls(fit, data=d, **cols, pre_periods=range(6))

    def section(self, d, unit):
        return self.report(d, unit).run_all().schema["parallel_trends"]

    @staticmethod
    def compare(section, result):
        assert section["joint_p_value"] == pytest.approx(result["p_value"], rel=1e-9)
        assert section["trend_difference"] == pytest.approx(result["trend_difference"], rel=1e-9)

    def test_panel(self):
        d = panel(26, periods=12)
        section = self.section(d, "unit")
        self.compare(section, check_parallel_trends(d, pre_periods=range(6), **UNIT))
        assert "warnings" not in section

    @staticmethod
    def clustered(d, data=None, cls=DiagnosticReport, cluster="state", unit="unit", **options):
        d = d.assign(post=(d["t"] >= 6).astype(int))
        did = DifferenceInDifferences(cluster=cluster, **options)
        fit = did.fit(d, outcome="y", treatment="treated", post="post")
        cols = dict(outcome="y", time="t", treatment="treated", unit=unit)
        return cls(fit, data=d if data is None else data, **cols, pre_periods=range(6))

    @pytest.mark.parametrize("name", ["state", ""])
    @pytest.mark.parametrize(
        "options", [{}, dict(inference="wild_bootstrap", n_bootstrap=99, seed=1)]
    )
    def test_the_clusters_of_the_fit(self, name, options):
        d = in_states(panel(26, periods=12)).rename(columns={"state": name})
        expected = check_parallel_trends(d, pre_periods=range(6), cluster=name, **UNIT)
        by_unit = check_parallel_trends(d, pre_periods=range(6), **UNIT)
        assert abs(expected["p_value"] - by_unit["p_value"]) > 1e-3
        report = quiet(self.clustered, d, cluster=name, **options)
        self.compare(quiet(report.run_all).schema["parallel_trends"], expected)
        report = quiet(self.clustered, d, cluster=name, cls=BusinessReport, **options)
        joint_p = quiet(report.to_dict)["pre_trends"]["joint_p_value"]
        assert joint_p == pytest.approx(expected["p_value"], rel=1e-9)

    def test_a_fit_clustered_by_unit(self):
        d = panel(26, periods=12)
        section = self.clustered(d, cluster="unit").run_all().schema["parallel_trends"]
        self.compare(section, check_parallel_trends(d, pre_periods=range(6), **UNIT))

    def test_no_clusters_without_units(self):
        d = in_states(panel(26, periods=12))
        section = self.clustered(d, unit=None).run_all().schema["parallel_trends"]
        self.compare(section, quiet(check_parallel_trends, d, pre_periods=range(6), **COLS))

    @pytest.mark.parametrize("case", ["no column", "changes", "one treated cluster"])
    def test_no_verdict_with_unusable_clusters(self, case):
        d = in_states(panel(26, periods=12))
        data, reason = d, "a group has fewer than two 'state' clusters"
        if case == "one treated cluster":
            d = d.assign(state=d["state"].where(d["unit"] >= 8, "one"))
            data = d
        if case == "no column":
            data, reason = d.drop(columns="state"), "clustered by 'state', and the data have no"
        if case == "changes":
            data = d.assign(state=d["state"].where(d["t"] != 2, "other"))
            reason = "'state', which changes within a unit of 'unit'"
        section = self.clustered(d, data).run_all().schema["parallel_trends"]
        assert (section["status"], section["verdict"]) == ("ran", "inconclusive")
        assert reason in section["reason"]
        report = self.clustered(d, data, BusinessReport)
        assert report.to_dict()["pre_trends"]["verdict"] == "inconclusive"
        assert reason in report.full_report()

    @pytest.mark.parametrize("cls", [DiagnosticReport, BusinessReport])
    def test_no_verdict_for_a_conley_fit(self, cls):
        """The check has no spatial variance; a result of the user's own is taken."""
        d = panel(26, periods=12).assign(lat=lambda x: 30 + 0.2 * x["unit"], lon=-90.0)
        d["post"] = (d["t"] >= 6).astype(int)
        fit = DifferenceInDifferences(
            vcov_type="conley",
            conley_coords=("lat", "lon"),
            conley_cutoff_km=50.0,
            conley_lag_cutoff=0,
        )
        fit = fit.fit(d, outcome="y", treatment="treated", post="post", unit="unit", time="t")
        key = "parallel_trends" if cls is DiagnosticReport else "pre_trends"

        def section(unit="unit", **kw):
            cols = dict(outcome="y", time="t", treatment="treated", unit=unit)
            return quiet(cls(fit, data=d, **cols, pre_periods=range(6), **kw).to_dict)[key]

        assert section()["verdict"] == "inconclusive" and section()["joint_p_value"] is None
        assert "Conley" in section()["reason"] and "precomputed=" in section()["reason"]
        own = section(precomputed={"parallel_trends": {"p_value": 0.4}})
        assert own["joint_p_value"] == 0.4 and own["verdict"] == "no_detected_violation"
        # The gap between the group means does not rest on independent units.
        gap = quiet(check_parallel_trends, d, pre_periods=range(6), **COLS)
        assert section(unit=None)["joint_p_value"] == pytest.approx(gap["p_value"], rel=1e-9)

    def test_one_treated_unit_is_a_panel(self):
        d = panel(26, treated=1, control=20, periods=12)
        section = self.section(d, "unit")
        assert section["verdict"] == "inconclusive"
        assert np.isnan(section["joint_p_value"])
        assert not any("pass unit=" in w for w in section["warnings"])

    @pytest.mark.parametrize(
        "treated_once, control_once, is_panel",
        [(4, 11, True), (5, 10, True), (8, 0, True), (5, 11, False)],
    )
    def test_half_of_a_group_must_be_seen_twice(self, treated_once, control_once, is_panel):
        d = panel(26, treated=8, control=20, periods=12)
        once = (d["unit"] < treated_once) | d["unit"].between(8, 7 + control_once)
        d = d[~once | (d["t"] == d["unit"] % 6) | (d["t"] >= 6)]
        cols = UNIT if is_panel else COLS
        expected = quiet(check_parallel_trends, d, pre_periods=range(6), **cols)
        section = self.section(d, "unit")
        if treated_once == 8:
            assert section["verdict"] == "inconclusive"
        else:
            self.compare(section, expected)

    def test_one_treated_unit_and_many_units_seen_once(self):
        d = panel(26, treated=1, control=41, periods=12)
        d = d[(d["unit"] <= 20) | (d["t"] == d["unit"] % 6) | (d["t"] >= 6)]
        section = self.section(d, "unit")
        assert section["verdict"] == "inconclusive" and np.isnan(section["joint_p_value"])
        assert any("fewer than two units" in w for w in section["warnings"])
        report = self.report(d, "unit", BusinessReport)
        assert report.to_dict()["pre_trends"]["verdict"] == "inconclusive"
        assert "fewer than two units" in report.full_report()

    @pytest.mark.parametrize(
        "ids", ["unique", "reused", "one repeated", "some repeated", "few treated", "none"]
    )
    def test_repeated_cross_sections(self, ids):
        rng = np.random.default_rng(27)
        d = pd.DataFrame({"t": np.repeat(np.arange(12), 40), "treated": rng.integers(0, 2, 480)})
        d["y"] = rng.normal(size=480)
        d["unit"] = np.arange(480)
        if ids == "reused":
            d["unit"] %= 40
        if ids == "one repeated":
            again = d.index[(d["t"] == 1) & (d["treated"] == d.loc[0, "treated"])][0]
            d.loc[again, "unit"] = 0
        if ids == "few treated":  # 3 per wave, and 2 of their IDs occur twice
            d["treated"] = (d.groupby("t").cumcount() < 3).astype(int)
            d.loc[[40, 41], "unit"] = [0, 1]
        if ids == "some repeated":
            for group in (0, 1):
                first, second = (
                    d.index[(d["t"] == t) & (d["treated"] == group)][:5] for t in (0, 1)
                )
                d.loc[second, "unit"] = d.loc[first, "unit"].to_numpy()
        section = self.section(d, None if ids == "none" else "unit")
        self.compare(section, quiet(check_parallel_trends, d, pre_periods=range(6), **COLS))
        assert len(section["warnings"]) == 1
        why = {
            "none": "With panel data, pass unit=",
            "reused": "do not look like a panel: the group changes within units",
        }.get(ids, "do not look like a panel: in both groups most units are observed in fewer")
        assert why in section["warnings"][0]
        assert ("pass unit=" in section["warnings"][0]) == (ids == "none")
        text = self.report(d, None if ids == "none" else "unit", BusinessReport).full_report()
        assert "independent across periods" in text

    @pytest.mark.parametrize("unit", ["unit", None])
    def test_no_test_is_not_a_pass(self, unit):
        d = panel(28, periods=12)
        d["y"] = 0.5 * d["t"] + d["unit"]
        d.loc[d["t"] >= 6, "y"] += np.random.default_rng(0).normal(size=(d["t"] >= 6).sum())
        section = self.section(d, unit)
        assert section["verdict"] == "inconclusive"
        assert "rounding level" in section["warnings"][0]
        for cls in (DiagnosticReport, BusinessReport):
            report = self.report(d, unit, cls)
            for text in (report.summary(), report.full_report()):
                assert "inconclusive" in text and "rounding level" in text

    def test_unused_unit_is_always_explained(self):
        d = panel(28, periods=12)
        d["y"] = 0.5 * d["t"] + d["unit"]  # no noise: the check warns about something else
        d.loc[d["t"] >= 6, "y"] += np.random.default_rng(0).normal(size=(d["t"] >= 6).sum())
        d["unit"] = np.arange(len(d))
        section = self.section(d, "unit")
        assert "rounding level" in section["warnings"][0]
        assert "do not look like a panel" in section["warnings"][1]
        assert "do not look like a panel" in self.report(d, "unit", BusinessReport).full_report()


class TestReportPrePeriods:
    """Which periods the reports test: 15 + 15 units, equal trends, a large effect from period 4."""

    @staticmethod
    def data(start=4, periods=12):
        d = panel(31, treated=15, control=15, periods=periods)
        d["post"] = (d["t"] >= start).astype(int)
        d["y"] += 8 * d["treated"] * d["post"]
        d["first"] = np.where(d["treated"] == 1, float(start), 0.0)
        return d

    @staticmethod
    def report(d, cls=DiagnosticReport, unit="unit", **kw):
        fit = DifferenceInDifferences().fit(d, outcome="y", treatment="treated", post="post")
        cols = dict(outcome="y", time="t", treatment="treated", unit=unit)
        return cls(fit, data=d, **cols, **kw)

    def section(self, d, **kw):
        return self.report(d, **kw).to_dict()["parallel_trends"]

    @pytest.mark.parametrize("cls", [DiagnosticReport, BusinessReport])
    def test_unknown_start_of_treatment_gives_no_verdict(self, cls):
        report = self.report(self.data(), cls)
        schema = report.to_dict()
        section = schema["parallel_trends" if cls is DiagnosticReport else "pre_trends"]
        assert section["status"] == ("ran" if cls is DiagnosticReport else "computed")
        assert section["verdict"] == "inconclusive" and section["joint_p_value"] is None
        assert "does not store when treatment began" in section["reason"]
        for text in (report.summary(), report.full_report()):
            assert "Pass pre_periods=" in text
            assert "consistent with parallel" not in text and "do not reject" not in text
            assert "diverge" not in text and "violat" not in text.lower()
        assert "unassessed" in report.summary()
        # The step is still open.
        assert any("parallel trends" in step["label"].lower() for step in schema["next_steps"])

    @pytest.mark.parametrize(
        "kw", [dict(pre_periods=[0, 1, 2, 3]), dict(first_treat="first")], ids=["periods", "column"]
    )
    def test_only_periods_before_treatment_are_tested(self, kw):
        d = self.data()
        expected = check_parallel_trends(d, pre_periods=range(4), **UNIT)
        assert expected["p_value"] > 0.05
        section = self.section(d, **kw)
        assert section["joint_p_value"] == pytest.approx(expected["p_value"], rel=1e-9)
        assert section["verdict"] == "no_detected_violation"
        assert "warnings" not in section and "reason" not in section
        business = self.report(d, BusinessReport, **kw)
        lifted = business.to_dict()["pre_trends"]
        assert lifted["joint_p_value"] == section["joint_p_value"]
        assert "do not reject parallel trends" in business.summary()
        assert business.to_dict()["next_steps"] == self.report(d, **kw).to_dict()["next_steps"]

    @pytest.mark.parametrize("never", [0.0, np.inf, np.nan, None, pd.NA])
    def test_never_treated_codes(self, never):
        d = self.data()
        expected = self.section(d, first_treat="first")["joint_p_value"]
        d["first"] = [4 if g else never for g in d["treated"]]
        assert self.section(d, first_treat="first")["joint_p_value"] == expected
        # A treated group without a first treatment says nothing about the periods.
        d["first"] = pd.Series([never] * len(d), index=d.index)
        section = self.section(d, first_treat="first")
        assert section["verdict"] == "inconclusive" and "never treated" in section["reason"]
        # Nor does one in which some treated units have none, even if others have a date.
        d["first"] = [4 if u in (0, 1) else never for u in d["unit"]]
        count = "156 of 180 rows of the treated group"
        for unit in ("unit", None):
            section = self.section(d, unit=unit, first_treat="first")
            assert section["verdict"] == "inconclusive" and section["joint_p_value"] is None
            assert count in section["reason"] and "Pass pre_periods=" in section["reason"]
            business = self.report(d, BusinessReport, unit=unit, first_treat="first")
            assert count in business.summary()

    @pytest.mark.parametrize("ids", ["reused", "missing"])
    def test_ids_do_not_hide_missing_dates(self, ids):
        """Respondents of the first waves have no date; later ones with their ID have one."""
        d = self.data()
        d["first"] = np.where(d["treated"] == 1, np.where(d["t"] < 6, np.nan, 8.0), 0.0)
        if ids == "missing":
            d["unit"] = d["unit"].where((d["treated"] == 0) | (d["t"] >= 6))
        for cls, key in ((DiagnosticReport, "parallel_trends"), (BusinessReport, "pre_trends")):
            report = self.report(d, cls, first_treat="first")
            section = report.to_dict()[key]
            assert section["verdict"] == "inconclusive" and section["joint_p_value"] is None
            assert "90 of 180 rows of the treated group" in section["reason"]
            assert section["reason"] in report.summary()

    def test_unusable_rows_need_no_date(self):
        d = self.data()
        fit = self.report(d)._results
        d.loc[(d["unit"] == 2) & (d["t"] == 1), ["y", "first"]] = np.nan
        cols = dict(outcome="y", time="t", treatment="treated", unit="unit")
        report = DiagnosticReport(fit, data=d, **cols, first_treat="first")
        section = report.to_dict()["parallel_trends"]
        assert section["joint_p_value"] == pytest.approx(
            quiet(check_parallel_trends, d, pre_periods=range(4), **UNIT)["p_value"], rel=1e-9
        )

    @pytest.mark.parametrize("column", ["unit", "t", "first", "treated"])
    @pytest.mark.parametrize("dtype", ["category", "float16", ">i8", "Int64"])
    def test_column_types(self, column, dtype):
        d = self.data()
        kw = [dict(first_treat="first"), dict(first_treat="first", pre_periods=range(6))]
        expected = [self.section(d, **k) for k in kw]
        report = self.report(d)
        d[column] = d[column].astype(dtype)
        for k, want in zip(kw, expected):
            cols = dict(outcome="y", time="t", treatment="treated", unit="unit")
            for cls, key in ((DiagnosticReport, "parallel_trends"), (BusinessReport, "pre_trends")):
                got = cls(report._results, data=d, **cols, **k).to_dict()[key]
                assert got["verdict"] == want["verdict"]
                assert got["joint_p_value"] == pytest.approx(want["joint_p_value"], rel=1e-9)
                if cls is DiagnosticReport:
                    assert len(got.get("warnings", [])) == len(want.get("warnings", []))

    @pytest.mark.parametrize("column", ["unit", "t", "treated", "y"])
    def test_storage_never_turns_a_panel_into_group_means(self, column):
        """One treated unit: no verdict, whatever the byte order of the columns."""
        d = self.data()
        d = d[(d["treated"] == 0) | (d["unit"] == d["unit"].min())]
        d[column] = d[column].astype(d[column].dtype.newbyteorder(">"))
        for cls, key in ((DiagnosticReport, "parallel_trends"), (BusinessReport, "pre_trends")):
            cols = dict(outcome="y", time="t", treatment="treated", unit="unit")
            fit = self.report(self.data())._results
            section = cls(fit, data=d, **cols, pre_periods=range(4)).to_dict()[key]
            assert section["verdict"] == "inconclusive" and pd.isna(section["joint_p_value"])
            assert "is not used" not in str(section)

    def test_only_a_changing_group_leads_to_group_means(self):
        d = self.data()
        fit = self.report(d)._results
        d["treated"] = d["treated"].replace({0: 2})
        cols = dict(outcome="y", time="t", treatment="treated", unit="unit")
        report = DiagnosticReport(fit, data=d, **cols, pre_periods=range(4))
        section = report.to_dict()["parallel_trends"]
        assert section["status"] == "error" and "must hold 0 and 1" in section["reason"]

    def test_treated_periods_given_as_text(self):
        """pandas matches ISO strings with the dates of an ordered categorical."""
        d = self.data()
        days = pd.date_range("2024-01-01", periods=d["t"].nunique())
        d["t"] = pd.Categorical(days[d["t"]], days, ordered=True)
        d["first"] = pd.Series([days[4]] * len(d)).where(d["treated"].eq(1).to_numpy()).to_numpy()
        text = [str(day.date()) for day in days[:6]]
        section = self.section(d, first_treat="first", pre_periods=text)
        assert "'first': 2024-01-05 00:00:00, 2024-01-06" in section["warnings"][0]

    def test_treated_periods_of_an_unordered_categorical(self):
        d = self.data(start=1)
        d["t"] = d["t"].astype("category")
        section = self.section(d, first_treat="first", pre_periods=[False, True])
        assert "'first': 1. The test" in section["warnings"][0]

    def test_a_column_name_is_not_read_as_the_reason(self):
        d = self.data().assign(y=lambda x: 1.0 * x["t"]).rename(columns={"y": "y is NaN: name"})
        d.loc[0, "y is NaN: name"] = np.nan
        fit = self.report(self.data())._results
        cols = dict(outcome="y is NaN: name", time="t", treatment="treated", unit="unit")
        section = DiagnosticReport(fit, data=d, **cols, pre_periods=range(4)).to_dict()[
            "parallel_trends"
        ]
        assert section["verdict"] == "inconclusive" and "name" not in section["reason"]

    @pytest.mark.parametrize("group", [1, 0])
    def test_the_earliest_unit_of_either_group_counts(self, group):
        d = self.data(start=6)
        early = d["unit"] == (3 if group else 20)
        d.loc[early, "first"] = 3.0
        d.loc[early & d["t"].between(3, 5), "y"] += 8
        expected = check_parallel_trends(d, pre_periods=range(3), **UNIT)["p_value"]
        section = self.section(d, first_treat="first")
        assert section["joint_p_value"] == pytest.approx(expected, rel=1e-9)
        business = self.report(d, BusinessReport, first_treat="first").to_dict()["pre_trends"]
        assert business["joint_p_value"] == section["joint_p_value"]
        # The caveat on given periods uses the same date, also when other dates are missing.
        d.loc[d["unit"] == 5, "first"] = np.nan
        late = self.section(d, first_treat="first", pre_periods=range(6))["warnings"][0]
        assert "'first': 3, 4, 5. The test" in late

    def test_ordered_categorical_time(self):
        """The declared order counts, not the alphabetical one."""
        d = self.data()
        names = [f"m{i}" for i in range(12, 0, -1)]
        d["t"] = pd.Categorical(d["t"].map(lambda t: names[t]), names, ordered=True)
        d["first"] = [names[4] if g else None for g in d["treated"]]
        section = self.section(d, first_treat="first")
        expected = check_parallel_trends(d, pre_periods=names[:4], **UNIT)
        assert section["joint_p_value"] == pytest.approx(expected["p_value"], rel=1e-9)

    @pytest.mark.parametrize(
        "start, unit, match",
        [
            (-1, "unit", "no period before the first treatment"),
            (1, "unit", "leaves 1 period"),
            (2, None, "leaves 2 period"),
        ],
    )
    def test_too_few_periods_before_treatment(self, start, unit, match):
        d = self.data(max(start, 1))
        d.loc[d["treated"] == 1, "first"] = start
        section = self.section(d, unit=unit, first_treat="first")
        assert section["verdict"] == "inconclusive" and section["joint_p_value"] is None
        assert match in section["reason"]
        assert match in self.report(d, BusinessReport, unit=unit, first_treat="first").summary()

    @pytest.mark.parametrize("first", ["no such column", "text"])
    def test_unreadable_first_treat(self, first):
        d = self.data().assign(text="May")
        section = self.section(d, first_treat=first)
        assert section["verdict"] == "inconclusive" and "Pass pre_periods=" in section["reason"]
        assert "warnings" not in self.section(d, first_treat=first, pre_periods=range(4))

    @pytest.mark.parametrize("start", [4, -1])
    def test_pre_periods_that_include_treated_periods(self, start):
        """They are used as given, and every rendering says so."""
        d = self.data()
        d.loc[d["treated"] == 1, "first"] = start
        kw = dict(pre_periods=range(6), first_treat="first")
        section = self.section(d, **kw)
        expected = check_parallel_trends(d, pre_periods=range(6), **UNIT)
        assert section["joint_p_value"] == pytest.approx(expected["p_value"], rel=1e-9)
        late = "4, 5" if start == 4 else "0, 1, 2, 3, 4, ..."
        assert f"'first': {late}. The test uses them as given" in section["warnings"][0]
        for cls in (DiagnosticReport, BusinessReport):
            report = self.report(d, cls, **kw)
            for text in (report.summary(), report.full_report()):
                assert "from the first treatment on" in text

    def test_another_caveat_does_not_hide_treated_periods(self):
        d = self.data()
        d.loc[d["treated"] == 1, "first"] = 4
        report = self.report(d, BusinessReport, pre_periods=range(6), first_treat="first")
        report._results.n_treated = 3
        text = report.summary()
        assert "from the first treatment on" in text and "Only 3 treated" in text

    def test_diagnostics_object_wins(self):
        d = self.data()
        given = self.report(d, pre_periods=range(4))
        report = self.report(d, BusinessReport, diagnostics=given, pre_periods=range(6))
        assert report.to_dict()["pre_trends"]["joint_p_value"] == (
            given.to_dict()["parallel_trends"]["joint_p_value"]
        )

    def test_precomputed_result(self):
        d = self.data()
        result = check_parallel_trends(d, pre_periods=range(4), **UNIT)
        section = self.section(d, precomputed={"parallel_trends": result})
        assert section["joint_p_value"] == result["p_value"]
        assert section["verdict"] == "no_detected_violation"


@pytest.mark.slow
class TestErrorRates:
    """Rejection rates at 5%, 400 panels per case."""

    RUNS = 400

    def rates(self, make, margin=0.15):
        rows = []
        for seed in range(self.RUNS):
            d = make(seed)
            kw = dict(pre_periods=pre(d), **UNIT)
            slope = quiet(check_parallel_trends, d, **kw)
            tost = quiet(equivalence_test_trends, d, equivalence_margin=margin, **kw)
            robust = quiet(check_parallel_trends_robust, d, n_permutations=99, seed=1, **kw)
            p = [slope["p_value"], tost["tost_p_value"], robust["wasserstein_p_value"]]
            rows.append([*p, robust["ks_p_value"]])
        return dict(zip(["slope", "tost", "wasserstein", "ks"], (np.array(rows) <= 0.05).mean(0)))

    @staticmethod
    def persistent(seed, n=100, treated=50, periods=8, leave=False, grow=False, gap=0.0):
        """AR(1) errors of 0.7, shared shocks; optionally half of the treated leave early."""
        rng = np.random.default_rng(seed)
        e = rng.normal(size=(n, periods))
        for t in range(1, periods):
            e[:, t] = 0.7 * e[:, t - 1] + np.sqrt(1 - 0.49) * e[:, t]
        if grow:
            e = rng.normal(size=(n, periods)) * np.linspace(1, 3, periods)
        unit, t = np.divmod(np.arange(n * periods), periods)
        d = pd.DataFrame({"unit": unit, "t": t, "treated": (unit < treated).astype(int)})
        d["y"] = (e + rng.normal(size=periods) + 2 * rng.normal(size=n)[:, None]).ravel()
        d["y"] += gap * d["treated"] * t
        leaves = rng.random(n) < np.where(np.arange(n) < treated, 0.5, 0.1)
        return d[~(leaves[unit] & (t >= periods // 2))] if leave else d

    @pytest.mark.parametrize(
        "options",
        [{}, {"n": 60, "treated": 12}, {"leave": True}, {"leave": True, "grow": True}],
        ids=["balanced", "few treated", "uneven exits", "uneven exits, growing noise"],
    )
    def test_equal_trends(self, options):
        rates = self.rates(lambda s: self.persistent(s, **options))
        for name in ("slope", "wasserstein", "ks"):
            assert 0.02 <= rates[name] <= 0.09, (name, rates)

    def test_two_treated_units(self):
        assert self.rates(lambda s: self.persistent(s, n=60, treated=2))["slope"] <= 0.09

    @pytest.mark.parametrize(
        "options", [{}, {"leave": True}, {"own": 0.5}], ids=["complete", "leave", "own trends"]
    )
    def test_panels_of_1323(self, options):
        rates = self.rates(lambda s: TestIssue1323.panel(seed=s, **options), margin=0.5)
        for name in ("slope", "wasserstein", "ks"):
            assert 0.02 <= rates[name] <= 0.09, (name, rates)
        assert rates["tost"] > 0.95

    def test_a_gap_as_large_as_the_margin_is_not_equivalent(self):
        assert self.rates(lambda s: self.persistent(s, gap=0.15))["tost"] <= 0.09

    @pytest.mark.parametrize("states", [6, 20])
    @pytest.mark.parametrize("both_groups", [False, True])
    def test_state_trends(self, states, both_groups):
        """The trends of a state's units differ from the group's in the same way."""
        state, unit, t = (i.ravel() for i in np.indices((states, 10, 6)))
        treated = (unit < 5 if both_groups else state < states // 2).astype(int)
        cols = {"unit": 10 * state + unit, "state": state, "t": t, "treated": treated}
        p = []
        for seed in range(self.RUNS):
            rng = np.random.default_rng(seed)
            own = 0.2 * rng.normal(size=(states, 2))[state, treated]
            d = pd.DataFrame(dict(cols, y=own * t + rng.normal(size=len(t))))
            kw = dict(pre_periods=range(6), **UNIT)
            p.append(
                [check_parallel_trends(d, cluster=c, **kw)["p_value"] for c in ("state", "unit")]
            )
        by_state, by_unit = (np.array(p) <= 0.05).mean(0)
        assert 0.02 <= by_state <= 0.09
        assert by_unit > (0.15 if both_groups else 0.3)

    def test_power(self):
        """On the version before #1206 the slope check found this gap in 2% of the panels."""
        make = lambda s: panel(s, treated=50, control=50, periods=10, gap=0.06)  # noqa: E731
        rates = self.rates(make)
        assert rates["slope"] > 0.6 and rates["tost"] > 0.9
