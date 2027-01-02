"""Comparison units that do not cover the covariates of the treated units (#1269, #1313).

The rule itself, then every estimator that applies it: an uncovered estimate is
withheld under every coding of the covariate, everything else is unchanged.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff._covariate_support import (
    ComparisonSupport,
    may_lack_directions,
    share_outside_range,
    treatment_is_combination,
    uncovered_after_effects,
    uncovered_covariates,
)
from diff_diff.lwdid_randomization import randomization_inference
from diff_diff.lwdid_wild_bootstrap import wild_cluster_bootstrap
from diff_diff.utils import _FixedEffectSystem, _linked_through_untreated
from tests.conftest import assert_nan_inference

UNCOVERED = "uncovered_covariates"
METHODS = ("reg", "dr", "ipw")


def _region(rng, n, levels):
    return rng.permutation(np.resize(levels, n))


def _dummies(values, levels):
    return np.column_stack([(values == k) * 1.0 for k in levels])


def _regions(comparison, dummies):
    """Treated in regions 0-2, comparison units in ``comparison``."""

    def make(rng, n):
        return tuple(_dummies(_region(rng, n, lv), dummies) for lv in ([0, 1, 2], comparison))

    return make


def _numeric(columns):
    return lambda rng, n: tuple(np.column_stack(columns(rng, n, side)) for side in ("t", "c"))


def _shares(rng, n, side):
    a, b = rng.uniform(0, 0.5, (2, n))
    return a, b, 1 - a - b


def _units(rng, n, side):
    x = rng.normal(170, 10, n)
    return x, x / 2.54, x * 1e9


def _calendar(rng, n, side):
    year = rng.integers(1990, 2020, n).astype(float)
    return year, year**2


def _one_far(rng, n, side):
    x = rng.normal(size=n)
    if side == "t":
        x[0] = 1e10
    return x, 2 * x


def _with_small_part(part):
    """Two covariates and their sum, in which the second one is a small part."""

    def columns(rng, n, side):
        x, z = rng.integers(-1, 2, n).astype(float), rng.choice([-1.0, 1.0], n)
        return x, z, x + part * z

    return columns


COVERED = {
    "sum with a part of 1e-2": _numeric(_with_small_part(1e-2)),
    "sum with a part of 1e-4": _numeric(_with_small_part(1e-4)),
    "sum with a part of 1e-6": _numeric(_with_small_part(1e-6)),
    "regions": _regions([0, 1, 2], (1, 2)),
    "all region dummies": _regions([0, 1, 2], (0, 1, 2)),
    "shares that add up to one": _numeric(_shares),
    "one variable in three units": _numeric(_units),
    "year and its square": _numeric(_calendar),
    "level of 1e7": _numeric(lambda r, n, s: (1e7 + r.normal(size=n), r.normal(size=n))),
    "level of 1e12": _numeric(lambda r, n, s: (1e12 + r.normal(size=n),)),
    "one treated value of 1e10": _numeric(_one_far),
    "constant for everyone": _numeric(lambda r, n, s: (np.full(n, 0.1), r.normal(size=n))),
}
NOT_COVERED = {
    "region missing, own dummy": _regions([0, 2], (1, 2)),
    "region missing, omitted dummy": _regions([0, 2], (0, 2)),
    "constant among comparison units": _numeric(
        lambda r, n, s: (r.normal(size=n), r.normal(size=n) if s == "t" else np.full(n, 0.1))
    ),
    "constant at a level of 1e7": _numeric(
        lambda r, n, s: (1e7 + (r.integers(0, 2, n) if s == "t" else np.zeros(n)),)
    ),
    "proportional among comparison units only": _numeric(
        lambda r, n, s: (lambda x: (x, r.normal(size=n) if s == "t" else 0.1 * x))(r.normal(size=n))
    ),
}


def _with_duplicate(make, factor):
    """Add an unrelated covariate, entered twice, with one far treated value."""

    def wrapped(rng, n):
        out = []
        for side, X in enumerate(make(rng, n)):
            z = rng.normal(size=len(X))
            if side == 0:
                z[0] *= factor
            out.append(np.column_stack([X, z, 3 * z]))
        return tuple(out)

    return wrapped


@pytest.mark.parametrize("n", [12, 40, 3000])
@pytest.mark.parametrize("extra", [None, 1.0, 1e10], ids=["alone", "duplicate", "far duplicate"])
class TestRule:
    @staticmethod
    def _found(make, extra, n):
        make = make if extra is None else _with_duplicate(make, extra)
        return [uncovered_covariates(*make(np.random.default_rng(s), n)) for s in range(5)]

    @pytest.mark.parametrize("kind", COVERED)
    def test_covered(self, kind, extra, n):
        assert self._found(COVERED[kind], extra, n) == [None] * 5

    @pytest.mark.parametrize("kind", NOT_COVERED)
    def test_not_covered(self, kind, extra, n):
        assert None not in self._found(NOT_COVERED[kind], extra, n)


class TestRuleDetails:
    def test_only_the_covariates_involved_are_named(self):
        rng = np.random.default_rng(0)
        treated, comparison = _with_duplicate(NOT_COVERED["region missing, own dummy"], 1.0)(
            rng, 60
        )
        names = ["r1", "r2", "z", "z3"]
        assert uncovered_covariates(treated, comparison, names) == ("r1",)
        assert uncovered_covariates(treated, comparison) == ("#1",)

    @pytest.mark.parametrize("group", ["regions", "region missing, own dummy"])
    def test_order_shift_and_scale_of_columns(self, group):
        make = {**COVERED, **NOT_COVERED}[group]
        treated, comparison = make(np.random.default_rng(1), 60)
        expected = uncovered_covariates(treated, comparison) is None
        for scale, shift in ((1e-9, 0.0), (1e9, 0.0), (-3.0, 100.0)):
            recoded = [(X * scale + shift)[:, ::-1] for X in (treated, comparison)]
            assert (uncovered_covariates(*recoded) is None) == expected

    @pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("part", [2.0**-27, 1e-4, 1e-2])
    def test_sum_with_a_small_part(self, part, scale):
        grid = np.array([(x, z, scale * (x + part * z)) for x in (-1, 0, 1) for z in (-1, 1)])
        comparison = np.tile(grid, (5, 1))
        assert uncovered_covariates(grid, comparison) is None
        # The third covariate is the sum in every comparison unit, but not here.
        assert uncovered_covariates(np.array([[0.0, 1.0, 0.0]]), comparison) is not None

    @pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
    def test_a_far_unrelated_covariate_does_not_hide_a_violation(self, scale):
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * 3)).reshape(3, -1)
        x, z, w = np.tile(signs, 10)
        part = 2.0**-21 * w
        comparison = np.column_stack([x, scale * x, z, z + part])
        far = 2.0**24 * z
        treated = np.column_stack([x, scale * (x + 1), far, far + part])
        assert uncovered_covariates(treated, comparison, "abcd")[:2] == ("a", "b")
        treated[:, 1] = scale * x
        assert uncovered_covariates(treated, comparison) is None

    @pytest.mark.parametrize("far", [1.0, 1e4, 1e8, 1e10])
    @pytest.mark.parametrize("own_dummy", [True, False])
    def test_missing_region_next_to_a_near_copy(self, far, own_dummy):
        # Regions 0 and 1 among comparison units, region 2 for the treated unit.
        a, z, u = np.array(np.meshgrid([0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0])).reshape(3, -1)
        a, z, u = np.tile([a, z, u], 5)
        dummies = [a, 0 * a] if own_dummy else [a, 1 - a]
        comparison = np.column_stack([*dummies, z, z + 4e-7 * u])
        treated = np.array([[0.0, 1.0 if own_dummy else 0.0, 0.0, far]])
        assert uncovered_covariates(treated, comparison) is not None

    def test_copies_of_comparison_units_are_covered(self):
        rng = np.random.default_rng(0)
        for noise in (1e-12, 1e-9, 1e-8, 3e-8, 1e-7, 1e-6):
            x = rng.normal(size=(400, 2))
            X = np.column_stack([x, x.sum(axis=1) + noise * rng.standard_t(2, 400)])
            assert uncovered_covariates(X, X) is None

    def test_more_covariates_than_comparison_units(self):
        rng = np.random.default_rng(2)
        comparison = rng.normal(size=(4, 8))
        assert uncovered_covariates(rng.normal(size=(5, 8)), comparison) is not None
        # A treated unit equal to a comparison unit, or to their mean, is covered.
        copies = np.vstack([comparison, comparison.mean(axis=0)])
        assert uncovered_covariates(copies, comparison) is None

    def test_rows_of_zero_weight_do_not_count(self):
        treated, comparison = np.array([[0.0], [1.0]]), np.array([[0.0], [0.0], [1.0]])
        off = np.array([1.0, 1.0, 0.0])
        assert uncovered_covariates(treated, comparison) is None
        assert uncovered_covariates(treated, comparison, w_comparison=off) == ("#1",)
        zero = np.array([1.0, 0.0])
        assert uncovered_covariates(treated, comparison, ["x"], zero, off) is None

    def test_non_finite_values_and_empty_groups_are_left_to_the_estimator(self):
        X = np.array([[0.0], [0.0]])
        assert ComparisonSupport(np.array([[np.nan], [0.0]])).uncovered(X + 1) == []
        assert ComparisonSupport(X[:0]).uncovered(X + 1) == []
        assert ComparisonSupport(X).uncovered(np.array([[np.inf]])) == []


def _staggered_panel(seed, missing=0.0):
    """60 units, 7 periods, cohorts 4 and 6 and never-treated.

    ``h`` and ``e`` vary everywhere, ``a`` between units only, and ``v`` is a count
    that is zero until treatment.
    """
    rng = np.random.default_rng(seed)
    n, periods = 60, 7
    d = pd.DataFrame(
        {"unit": np.repeat(np.arange(n), periods), "time": np.tile(np.arange(1, 8), n)}
    )
    d["g"] = np.where(d["unit"] < 20, 4, np.where(d["unit"] < 30, 6, 0))
    d["on"] = (d["g"] > 0) & (d["time"] >= d["g"])
    d["h"], d["e"] = rng.normal(size=(2, len(d)))
    d["v"] = np.where(d["on"], rng.poisson(1, len(d)), 0).astype(float)
    d["a"] = rng.normal(size=n)[d["unit"]]
    return d[rng.uniform(size=len(d)) >= missing].reset_index(drop=True)


def _three_shares(d):
    total = np.exp(d.h) + np.exp(d.e) + 1
    first, second = np.exp(d.h) / total, np.exp(d.e) / total
    return first, second, 1 - first - second


def _with_far_treated_value(d):
    x = d.h.where(~(d.on & (d.unit == 0) & (d.time == d.time.max())), 1e8)
    return x, 2 * x


# Per kind the covariates; no treated row is outside.
COVERED_AFTER_EFFECTS = {
    "scaled copy": lambda d: (d.h, 3 * d.h + 7),
    "copy plus unit effect": lambda d: (d.h, d.h + d.a),
    "copy plus period": lambda d: (d.h, d.h + d.time),
    "unit trait": lambda d: (d.h, d.a),
    "unit number at 1e9": lambda d: (d.h, d.unit + 1e9),
    "period and its square": lambda d: (d.h, d.time, d.time**2),
    "age": lambda d: (d.h, d.time - np.floor(1950 + 20 * d.a)),
    "shares that add up to one": _three_shares,
    "constant": lambda d: (d.h, 0 * d.h + 5),
    "sum of two": lambda d: (d.h, d.e, d.h - 2 * d.e + d.a),
    "unit conversion": lambda d: (d.h, d.h * 1e9 / 3.7),
    "near copy, 1e-9": lambda d: (d.h, d.h + 1e-9 * d.e),
    "copies at 1e7": lambda d: (d.h + 1e7, 2 * d.h + 3e7),
    "level of 1e11": lambda d: (d.h + 1e11, d.e),
    "timestamp": lambda d: (1.7e9 + 86400 * d.h, d.h),
    "one far treated value": _with_far_treated_value,
}
# Here the rows with a positive count are outside.
NOT_COVERED_AFTER_EFFECTS = {
    "count": lambda d: (d.h, d.v),
    "count alone": lambda d: (d.v,),
    "sum first": lambda d: (d.h + d.v, d.h),
    "count first": lambda d: (d.v, d.h + d.v),
    "count times 1e6": lambda d: (d.h, d.v * 1e6),
    "count times 1e-6": lambda d: (d.h, d.v * 1e-6),
    "count plus unit effect": lambda d: (d.h, d.v + d.a),
    "count plus unit and period": lambda d: (d.h, d.v + 40 * d.a + d.time),
    "next to a spread of 1e8": lambda d: (d.h * 1e8, d.v),
    "small part of a sum": lambda d: (d.h * 1e4 + d.v, d.h),
    "count at a level of 1e6": lambda d: (d.h, d.v + 1e6),
    "share": lambda d: (d.h, d.v / 100 + 0.3),
    "two combinations": lambda d: (d.h + d.v, d.e, d.h - d.e),
    "shared part at a level of 1e10": lambda d: (d.h + d.v + 1e10, d.h + 1e10),
    "three near copies": lambda d: (d.h, d.h + d.v + 1e-9 * d.e, d.h - 1e-9 * d.e),
    "rounded to 7 decimals": lambda d: ((d.h + d.v).round(7), d.h),
}


def _outside(d, columns, weights=None):
    """Judged treated rows and, per covariate, whether they are outside."""
    X = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    on = d["on"].to_numpy()
    found = uncovered_after_effects(X, d["unit"].values, d["time"].values, ~on, weights).outside
    assert not found[~on].any()
    linked = _linked_through_untreated(d["unit"].values, d["time"].values, ~on, weights)
    return on & linked, found


@pytest.mark.parametrize("missing", [0.0, 0.15], ids=["balanced", "unbalanced"])
class TestRuleAfterEffects:
    """Unit and time effects are fitted on untreated rows too (ImputationDiD, TwoStageDiD)."""

    @pytest.mark.parametrize("kind", COVERED_AFTER_EFFECTS)
    def test_covered(self, kind, missing):
        for seed in range(5):
            d = _staggered_panel(seed, missing)
            judged, found = _outside(d, COVERED_AFTER_EFFECTS[kind](d))
            assert judged.sum() > 50 and not found[judged].any()

    @pytest.mark.parametrize("kind", NOT_COVERED_AFTER_EFFECTS)
    def test_not_covered(self, kind, missing):
        for seed in range(5):
            d = _staggered_panel(seed, missing)
            columns = NOT_COVERED_AFTER_EFFECTS[kind](d)
            for order in (columns, columns[::-1]):
                judged, found = _outside(d, order)
                np.testing.assert_array_equal(found.any(axis=1)[judged], (d.v > 0)[judged])

    def test_names_and_order_shift_and_scale(self, missing):
        d = _staggered_panel(1, missing)
        for columns, named in (
            ((d.h, d.v, d.e), [False, True, False]),
            ((d.h + d.v, d.h, d.e), [True, True, False]),
            ((d.v, d.e, d.h + d.v), [True, False, False]),
        ):
            judged, found = _outside(d, columns)
            np.testing.assert_array_equal(found[judged].any(axis=0), named)
            changed = [c * f + s for c, f, s in zip(columns, (-1e3, 1e-3, 7), (5, 0.1, -2))]
            np.testing.assert_array_equal(_outside(d, changed)[1][judged], found[judged])

    def test_rows_of_zero_weight_do_not_count(self, missing):
        d = _staggered_panel(2, missing)
        x = d.v.where(d.on | (d.unit < 57), d.e)
        judged, found = _outside(d, (d.h, x))
        assert not found[judged].any()
        weights = np.where(d.unit < 57, 1.0, 0.0)
        judged, found = _outside(d, (d.h, x), weights)
        np.testing.assert_array_equal(found.any(axis=1)[judged], (d.v > 0)[judged])

    def test_light_rows_count_unless_the_weights_are_too_far_apart(self, missing):
        d = _staggered_panel(2, missing)
        on, light = d["on"].to_numpy(), (~d.on & (d.unit >= 57)).to_numpy()
        x = d.v.where(~light, d.e)
        judged, found = _outside(d, (d.h, d.h + x), np.where(light, 1e-8, 1.0))
        assert not found[judged].any()
        X = np.column_stack([d.h, d.h + x])
        weights = np.where(light, 1e-10, 1.0)
        found = uncovered_after_effects(X, d["unit"].values, d["time"].values, ~on, weights)
        assert found.outside is None

    def test_movement_far_below_the_spread_counts_as_covered(self, missing):
        # The documented limit: relative to the variation between units.
        d = _staggered_panel(3, missing)
        judged, found = _outside(d, (d.h, 1e9 * d.a + d.v))
        assert not found[judged].any()


class TestWhenTheRuleRuns:
    def test_directions(self):
        rng = np.random.default_rng(0)
        x, z = rng.normal(size=(2, 200))
        both, kept = np.column_stack([x, z]), np.array([True, True])
        assert not may_lack_directions(both, kept)
        assert not may_lack_directions(both * [1e9, 1e-9], kept)
        assert may_lack_directions(both, np.array([True, False]))
        assert may_lack_directions(np.column_stack([x, x + 1e-7 * z]), kept)
        assert may_lack_directions(np.column_stack([x, 0 * x]), kept)

    def test_weights_decide(self):
        rng = np.random.default_rng(0)
        x, z = rng.normal(size=(2, 200))
        few = np.arange(200) < 5
        X, kept = np.column_stack([x, np.where(few, z, x)]), np.array([True, True])
        assert not may_lack_directions(X, kept)
        assert not may_lack_directions(X, kept, np.ones(200))
        assert may_lack_directions(X, kept, np.where(few, 0.0, 1.0))
        assert may_lack_directions(X, kept, np.where(few, 1e-13, 1.0))

    def test_effects_that_cannot_be_computed_leave_the_question_open(self, monkeypatch):
        d = _staggered_panel(0)
        monkeypatch.setattr(_FixedEffectSystem, "effects", lambda *args, **kwargs: None)
        X = d[["h", "v"]].to_numpy()
        found = uncovered_after_effects(X, d["unit"].values, d["time"].values, ~d["on"].to_numpy())
        assert found.outside is None

    def test_no_untreated_or_no_treated_rows(self):
        d = _staggered_panel(0)
        X, unit, time = d[["h", "v"]].to_numpy(), d["unit"].values, d["time"].values
        for untreated in (np.zeros(len(d), bool), np.ones(len(d), bool)):
            assert not uncovered_after_effects(X, unit, time, untreated).outside.any()


# --------------------------------------------------------------------------
# Estimators. Regions 0-2; the omitted region defines the coding.
# --------------------------------------------------------------------------


def _panel(regions, n_per=30, periods=6, seed=0):
    """``regions`` maps cohort (0 = never treated) to the regions of its units."""
    rng = np.random.default_rng(seed)
    cohort = np.repeat(list(regions), n_per)
    region = np.concatenate([np.resize(r, n_per) for r in regions.values()])
    n = len(cohort)
    df = pd.DataFrame(
        {"unit": np.repeat(np.arange(n), periods), "time": np.tile(np.arange(1, periods + 1), n)}
    )
    df["g"], df["region"] = cohort[df.unit], region[df.unit]
    df["d"] = ((df.g > 0) & (df.time >= df.g)).astype(int)
    df["treated"], df["post"] = (df.g > 0).astype(int), (df.time >= 4).astype(int)
    noise = rng.normal(size=n)[df.unit] + 0.5 * rng.normal(size=len(df))
    df["y"] = 0.4 * df.time * df.region + df.d + noise
    return df


def _coded(df, omitted, scale=1.0):
    names = [f"r{k}" for k in range(3) if k != omitted]
    return df.assign(**{f"r{k}": scale * (df.region == k) for k in range(3) if k != omitted}), names


def _fit(fit, df, omitted=0):
    """Result and the texts of the new warning."""
    coded, names = _coded(df, omitted)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit(coded, names)
    return result, [str(w.message) for w in caught if "do not cover" in str(w.message)]


PARTLY = {0: [0, 2], 3: [0, 2], 4: [0, 1, 2]}  # cohort 4 has units in region 1
NOWHERE = {0: [0, 2], 4: [0, 1, 2]}


def _cs(**kwargs):
    fit_kwargs = {k: kwargs.pop(k) for k in ("survey_design",) if k in kwargs}
    kwargs = {"control_group": "never_treated", **kwargs}
    return lambda df, x: dd.CallawaySantAnna(**kwargs).fit(
        df, "y", "unit", "time", "g", covariates=x, **fit_kwargs
    )


class TestCallawaySantAnna:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("panel", [True, False], ids=["panel", "rc"])
    def test_uncovered_cohort_is_withheld_and_the_rest_unchanged(self, method, panel):
        df = _panel(PARTLY, n_per=30 + 3 * (not panel))
        if not panel:
            df["unit"] = np.arange(len(df))
        fit = _cs(estimation_method=method, panel=panel)
        alone, none = _fit(fit, df[df.g != 4])
        assert none == []
        for omitted in range(3):
            res, texts = _fit(fit, df, omitted)
            assert len(texts) == 1 and "(4, 4)" in texts[0] and "averages" in texts[0]
            for (g, t), cell in res.group_time_effects.items():
                if g == 4:
                    assert cell["skip_reason"] == UNCOVERED
                    assert np.isnan(cell["effect"]) and np.isnan(cell["se"])
                    assert_nan_inference(cell)
                    assert cell["n_treated"] > 0 and cell["n_control"] > 0
                else:
                    other = alone.group_time_effects[(g, t)]
                    assert cell["skip_reason"] is None
                    assert cell["effect"] == pytest.approx(other["effect"], abs=1e-10)
                    assert cell["se"] == pytest.approx(other["se"], abs=1e-10)
            assert res.att == pytest.approx(alone.att, abs=1e-10)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("action", ["warn", "error"])
    def test_thin_comparison_waves_give_no_number(self, method, action):
        # Two comparison rows per period, three regression parameters: "reg" and
        # "dr" skip the cell for its size first, "ipw" names the coverage.
        df = _panel(NOWHERE)
        never = df.loc[df.g == 0, "unit"].unique()
        df = df[~df.unit.isin(never[2:])]
        df = df.assign(unit=np.arange(len(df)))
        fit = _cs(estimation_method=method, rank_deficient_action=action, panel=False)
        cause = "do not cover the covariates" if method == "ipw" else "Could not estimate any"
        with pytest.raises(ValueError, match=cause):
            _fit(fit, df)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("constant", [False, True])
    def test_jackknife_refit_that_loses_coverage_keeps_the_other_cells(self, method, constant):
        # In period 2, the base of cohort 3, x = 1 has one never-treated unit. In
        # period 3, the base of cohort 4, it has many.
        rng = np.random.default_rng(0)
        g, x = np.repeat([0, 3, 4], 12), np.tile([1.0, 0.0], 18)
        early = np.where(g == 0, 0.0, x)
        early[0] = 1.0
        if constant:
            # Without unit 0 the covariate is redundant for cohort 3 (all at 0) and
            # not covered for cohort 4.
            x = np.where(g == 4, x, 0.0)
            x[0] = 1.0
            early = x
        df = pd.DataFrame({"unit": np.repeat(range(36), 5), "time": np.tile(range(1, 6), 36)})
        df["g"], df["x"] = g[df.unit], np.where(df.time < 3, early[df.unit], x[df.unit])
        df["y"] = (df.g > 0) * (df.time >= df.g) + rng.normal(size=36)[df.unit]
        df["y"] += 0.5 * rng.normal(size=len(df))

        def fit(data, action, **kwargs):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return dd.CallawaySantAnna(
                    estimation_method=method,
                    rank_deficient_action=action,
                    base_period="universal",
                    **kwargs,
                ).fit(data, "y", "unit", "time", "g", covariates=["x"])

        warn, error = [fit(df, action, vcov_type="jackknife") for action in ("warn", "error")]
        assert np.isfinite(error.se) and error.se == pytest.approx(warn.se, rel=1e-12)
        kept = (3, 3) if constant else (4, 4)
        cell = error.group_time_effects[kept]
        deleted = [
            fit(df[df.unit != u], "warn").group_time_effects[kept]["effect"] for u in range(36)
        ]
        by_hand = np.sqrt(35 / 36 * np.sum((np.array(deleted) - cell["effect"]) ** 2))
        assert cell["se"] == pytest.approx(by_hand, rel=1e-8)
        # On the full sample "error" still raises (first for the redundant covariate).
        cause = "ank-deficient" if constant else "do not cover the covariates"
        with pytest.raises(ValueError, match=cause):
            fit(df[df.unit != 0], "error")

    @pytest.mark.parametrize("method", METHODS)
    def test_averages_use_the_kept_cells(self, method):
        # Cohort 5 (region 1) is covered by the not-yet-treated cohort 6 only before period 6.
        df = _panel({0: [0, 2], 3: [0, 2], 5: [0, 1, 2], 6: [0, 1, 2]})
        df = df[~df.unit.isin(df.unit[df.g == 3].unique()[:12])]  # unequal cohort sizes
        res, texts = _fit(_cs(estimation_method=method, control_group="not_yet_treated"), df)
        cells = {k: v for k, v in res.group_time_effects.items() if k[1] >= k[0]}
        kept = {k: v for k, v in cells.items() if np.isfinite(v["effect"])}
        assert (5, 5) in kept and cells[(5, 6)]["skip_reason"] == UNCOVERED and len(texts) == 1
        size = df.drop_duplicates("unit").groupby("g").size()
        weights = np.array([size[g] for g, _ in kept], dtype=float)
        expected = np.average([v["effect"] for v in kept.values()], weights=weights)
        assert res.att == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("panel", [True, False], ids=["panel", "rc"])
    @pytest.mark.parametrize("method", METHODS)
    def test_nothing_left_names_the_cause(self, method, panel):
        df = _panel(NOWHERE)
        if not panel:
            df["unit"] = np.arange(len(df))
        with pytest.raises(ValueError, match="Could not estimate any.*do not cover the covariates"):
            _fit(_cs(estimation_method=method, panel=panel), df)

    @pytest.mark.parametrize("method", METHODS)
    def test_rank_deficient_action(self, method):
        df = _panel(PARTLY)
        res, texts = _fit(_cs(estimation_method=method, rank_deficient_action="silent"), df)
        assert len(texts) == 1 and np.isnan(res.group_time_effects[(4, 4)]["effect"])
        with pytest.raises(ValueError, match=r"\(4, 2\).*r1"):
            _fit(_cs(estimation_method=method, rank_deficient_action="error"), _panel(NOWHERE))

    def test_region_missing_among_the_treated_of_one_period(self):
        df = _panel({0: [0, 1, 2], 4: [0, 1, 2]}, n_per=60, periods=4)
        df = df[~((df.g == 4) & (df.time == 3) & (df.region == 1))]
        df["unit"] = np.arange(len(df))
        for method in ("reg", "ipw"):
            fits = [_fit(_cs(estimation_method=method, panel=False), df, k) for k in range(3)]
            assert all(texts == [] for _, texts in fits)
            assert np.ptp([res.att for res, _ in fits]) < 1e-8
            assert np.ptp([res.se for res, _ in fits]) < 1e-8
        # "dr" also fits outcome regressions on the treated units of each period.
        res, texts = _fit(_cs(estimation_method="dr", panel=False), df)
        assert len(texts) == 1 and np.isfinite(res.group_time_effects[(4, 2)]["effect"])
        assert res.group_time_effects[(4, 4)]["skip_reason"] == UNCOVERED

    def test_covered_redundant_covariate_is_estimated(self):
        df = _panel({0: [0, 1, 2], 4: [0, 1, 2]})
        base, _ = _fit(_cs(), df)
        coded = df.assign(**{f"r{k}": (df.region == k) * 1.0 for k in range(3)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _cs()(coded, ["r0", "r1", "r2"])
        texts = [str(w.message) for w in caught]
        assert any("Rank-deficient" in t for t in texts)
        assert not any("do not cover" in t for t in texts)
        assert res.att == pytest.approx(base.att, abs=1e-8)
        assert res.se == pytest.approx(base.se, abs=1e-8)

    @pytest.mark.parametrize("method", METHODS)
    def test_survey_weights_can_remove_the_covering_units(self, method):
        df = _panel({0: [0, 1, 2], 3: [0, 2], 4: [0, 1, 2]})
        df["w"] = np.where((df.g == 0) & (df.region == 1), 0.0, 1.0)
        design = dd.SurveyDesign(weights="w")
        res, texts = _fit(_cs(estimation_method=method, survey_design=design), df)
        assert len(texts) == 1
        assert res.group_time_effects[(4, 4)]["skip_reason"] == UNCOVERED
        assert np.isfinite(res.group_time_effects[(3, 3)]["effect"])

    def test_attgt_weights(self):
        df = _panel(PARTLY)
        res, _ = _fit(_cs(base_period="universal"), df)
        frame = res.to_dataframe("group_time")
        panel = dict(data=df, unit="unit", time="time", first_treat="g")
        for type_ in ("overall", "simple"):
            for source, kwargs in ((res, {}), (frame, panel)):
                with pytest.warns(UserWarning, match=UNCOVERED):
                    table = dd.attgt_weights(source, type=type_, **kwargs)
                assert table.implied_att == pytest.approx(res.att, abs=1e-10)
        with pytest.raises(ValueError, match="without covariates"):
            dd.attgt_weights(frame, type="twfe", **panel)


def _ddd(df, omitted, method, **kwargs):
    return _fit(
        lambda d, x: dd.TripleDifference(estimation_method=method, **kwargs).fit(
            d, "y", group="treated", partition="q", post="post", covariates=x
        ),
        df,
        omitted,
    )


class TestTripleDifference:
    @staticmethod
    def _data(**missing):
        """2x2x2 rows, without region 1 where ``missing`` (treated, q, post) says so."""
        df = _panel({0: [0, 1, 2], 4: [0, 1, 2]}, n_per=120, periods=4)
        df["q"] = df.unit % 2
        if missing:
            cell = np.logical_and.reduce([df[k] == v for k, v in missing.items()])
            df = df[~(cell & (df.region == 1))]
        return df

    @pytest.mark.parametrize("post", [0, 1])
    @pytest.mark.parametrize("group", [(1, 0), (0, 1), (0, 0)])
    @pytest.mark.parametrize("method", METHODS)
    def test_uncovered_comparison_group(self, method, group, post):
        df = self._data(treated=group[0], q=group[1], post=post)
        for omitted in range(3):
            res, texts = _ddd(df, omitted, method)
            assert len(texts) == 1 and ("after" if post else "before") in texts[0]
            assert np.isnan(res.att) and np.isnan(res.se)
            assert_nan_inference(vars(res))
        with pytest.raises(ValueError, match="do not cover the covariates"):
            _ddd(df, 0, method, rank_deficient_action="error")

    @pytest.mark.parametrize("post", [0, 1])
    def test_region_missing_among_the_treated_eligible(self, post):
        df = self._data(treated=1, q=1, post=post)
        for method in ("reg", "ipw"):
            fits = [_ddd(df, omitted, method) for omitted in range(3)]
            assert all(texts == [] for _, texts in fits)
            assert np.ptp([res.att for res, _ in fits]) < 1e-8
            assert np.ptp([res.se for res, _ in fits]) < 1e-8
        res, texts = _ddd(df, 0, "dr")
        assert np.isnan(res.att) and len(texts) == 1

    @pytest.mark.parametrize("method", METHODS)
    def test_covered(self, method):
        res, texts = _ddd(self._data(), 0, method)
        assert texts == [] and np.isfinite(res.att) and np.isfinite(res.se)

    @staticmethod
    def _staggered(df, omitted, method, **kwargs):
        return _fit(
            lambda d, x: dd.TripleDifference(estimation_method=method, **kwargs).fit(
                d, "y", partition="q", unit="unit", time="time", first_treat="g", covariates=x
            ),
            df,
            omitted,
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_staggered_keeps_the_covered_comparison_cohorts(self, method):
        # Never-enabled units lack region 1, cohort 6 has it.
        df = _panel({0: [0, 2], 3: [0, 1, 2], 6: [0, 1, 2]}, n_per=120)
        df["q"] = (df.unit // 3) % 2
        res = [self._staggered(df, omitted, method) for omitted in range(3)]
        for fit, texts in res:
            assert len(texts) == 1 and "never-enabled" in texts[0]
            cells = {(int(g), int(t)) for g, t in fit.group_time_effects}
            assert {(3, 3), (3, 4), (3, 5)} <= cells
            assert (3, 6) not in cells  # only never-enabled units are left at period 6
        for name in ("att", "se"):
            assert np.ptp([getattr(fit, name) for fit, _ in res]) < 1e-8
        with pytest.raises(ValueError, match="do not cover the covariates"):
            self._staggered(df, 0, method, rank_deficient_action="error")

    def test_staggered_own_ineligible_units(self):
        df = _panel({0: [0, 1, 2], 3: [0, 1, 2]}, n_per=120)
        df["q"] = (df.unit // 3) % 2
        df = df[~((df.g == 3) & (df.q == 0) & (df.region == 1))]
        message = "No valid group-time effects.*its own ineligible units.*do not cover"
        with pytest.raises(ValueError, match=message):
            self._staggered(df, 0, "dr")


class TestLPDiD:
    @staticmethod
    def _run(df, omitted=0, **kwargs):
        kwargs = {"reweight": True, "control_group": "never_treated", **kwargs}
        return _fit(
            lambda d, x: dd.LPDiD(pre_window=2, post_window=2, **kwargs).fit(
                d, "y", "unit", "time", "d", covariates=x
            ),
            df,
            omitted,
        )

    def test_uncovered(self):
        for omitted in range(3):
            res, texts = self._run(_panel(NOWHERE), omitted)
            assert len(texts) == 1
            assert "horizon 0" in texts[0] and "averages" not in texts[0]
            rows = res.event_study[res.event_study.horizon != -1]
            fields = ["coefficient", "se", "t_stat", "p_value", "conf_low", "conf_high"]
            assert rows[fields].isna().all().all() and res.pooled[fields].isna().all().all()
            assert np.isnan(res.att) and np.isnan(res.se)
            assert "uncovered" not in res.event_study and "uncovered" not in res.pooled

    def test_covered_and_direct_inclusion_are_unaffected(self):
        covered, texts = self._run(_panel({0: [0, 1, 2], 4: [0, 1, 2]}))
        assert texts == [] and np.isfinite(covered.att) and np.isfinite(covered.se)
        fits = [self._run(_panel(NOWHERE), k, reweight=False) for k in range(3)]
        assert all(texts == [] for _, texts in fits)
        assert np.ptp([res.att for res, _ in fits]) < 1e-8

    def test_error(self):
        with pytest.raises(ValueError, match=r"do not cover the covariates.*\(r1\)"):
            self._run(_panel(NOWHERE), rank_deficient_action="error")


def _lwdid(df, omitted=0, staggered=False, **kwargs):
    extra = {"first_treat": "g"} if staggered else {}
    return _fit(
        lambda d, x: dd.LWDiD(**kwargs).fit(d, "y", "unit", "time", "d", covariates=x, **extra),
        df,
        omitted,
    )


class TestLWDiD:
    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    @pytest.mark.parametrize("method", METHODS)
    def test_common_timing(self, method, n_bootstrap):
        for omitted in range(3):
            res, texts = _lwdid(
                _panel(NOWHERE), omitted, estimation_method=method, n_bootstrap=n_bootstrap, seed=1
            )
            assert len(texts) == 1 and "the overall ATT" in texts[0] and "event time 0" in texts[0]
            assert np.isnan(res.att) and np.isnan(res.se)
            assert_nan_inference(vars(res))
            effects = res.event_study_effects or {}
            assert not any(np.isfinite(v["effect"]) and h >= 0 for h, v in effects.items())
        if method == "reg":
            for call in (res.randomization_test, res.wild_cluster_bootstrap):
                with pytest.raises(ValueError, match="do not cover the covariates"):
                    call()

    @pytest.mark.parametrize("method", METHODS)
    def test_staggered(self, method):
        df = _panel(PARTLY)
        options = {"estimation_method": method, "control_group": "never_treated"}
        alone, _ = _lwdid(df[df.g != 4], staggered=True, **options)
        for omitted in range(3):
            res, texts = _lwdid(df, omitted, staggered=True, **options)
            assert len(texts) == 1 and "(4, 4)" in texts[0]
            for (g, t), cell in res.cohort_time_effects.items():
                if g == 4:
                    assert cell["skip_reason"] == UNCOVERED and np.isnan(cell["att"])
                    assert_nan_inference(cell)
                else:
                    assert cell["att"] == pytest.approx(
                        alone.cohort_time_effects[(g, t)]["att"], abs=1e-10
                    )
            assert res.att == pytest.approx(alone.att, abs=1e-10)
        with pytest.raises(ValueError, match="No supported.*do not cover the covariates"):
            _lwdid(_panel(NOWHERE), staggered=True, **options)

    @pytest.mark.parametrize("n_bootstrap", [0, 20])
    @pytest.mark.parametrize("method", METHODS)
    def test_single_treated_unit_without_coverage_gives_one_warning(self, method, n_bootstrap):
        # No estimate, so nothing to say about its standard error.
        df = _panel(NOWHERE)
        treated = df.loc[(df.g == 4) & (df.region == 1), "unit"].iloc[0]
        df = df[(df.g == 0) | (df.unit == treated)]
        coded, names = _coded(df, 0)
        est = dd.LWDiD(estimation_method=method, n_bootstrap=n_bootstrap, vcov_type="hc1", seed=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(coded, "y", "unit", "time", "d", covariates=names)
        assert ["do not cover the covariates" in str(w.message) for w in caught] == [True]
        assert np.isnan(res.att)
        assert_nan_inference(vars(res))

    def test_staggered_single_unit_next_to_an_uncovered_cohort(self):
        # Cohort 4 is not covered, so the averages rest on the one unit of cohort 3.
        df = _panel(PARTLY)
        single = df.loc[df.g == 3, "unit"].iloc[0]
        df = df[(df.g != 3) | (df.unit == single)]
        coded, names = _coded(df, 0)
        est = dd.LWDiD(estimation_method="dr", control_group="never_treated", vcov_type="hc1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(coded, "y", "unit", "time", "d", covariates=names, first_treat="g")
        texts = [str(w.message) for w in caught]
        (gap,) = [t for t in texts if "do not cover the covariates" in t]
        (lone,) = [t for t in texts if "the overall ATT" in t and t != gap]
        assert "(4, 4)" in gap and "g=4" not in lone
        assert np.isfinite(res.att) and np.isnan(res.se)

    def test_staggered_labels_are_the_users(self):
        df = _panel(PARTLY)
        dates = pd.date_range("2020-01-01", periods=6, freq="YS")
        df["g"] = [dates[g - 1] if g else pd.NaT for g in df.g]
        df["time"] = dates[df.time.to_numpy() - 1]
        _, texts = _lwdid(df, staggered=True, control_group="never_treated")
        assert len(texts) == 1 and "2023-01-01" in texts[0]

    def test_methods_without_extrapolation_are_unaffected(self):
        fits = [_lwdid(_panel(NOWHERE), k, estimation_method="psm") for k in range(3)]
        assert all(texts == [] for _, texts in fits)
        assert np.ptp([res.att for res, _ in fits]) < 1e-10
        # Three treated units and two dummies: one slope for both groups.
        df = _panel(NOWHERE)
        df = df[(df.g == 0) | df.unit.isin(df.unit[df.g == 4].unique()[:3])]
        fits = [_lwdid(df, k) for k in range(3)]
        assert all(texts == [] for _, texts in fits)
        assert np.isfinite(fits[0][0].att) and np.ptp([res.att for res, _ in fits]) < 1e-8

    @pytest.mark.parametrize("n_jobs", [1, 2])
    def test_bootstrap_draws_that_lose_coverage_fail(self, n_jobs):
        # Two control units in region 1: about one in eight draws loses both.
        df = _panel({0: [0, 2], 4: [0, 1, 2]})
        df.loc[df.unit <= 1, "region"] = 1
        errors = []
        for omitted in range(3):
            coded, names = _coded(df, omitted)
            with pytest.warns(UserWarning, match="did not cover.*can be too small") as caught:
                res = dd.LWDiD(n_bootstrap=120, seed=1, n_jobs=n_jobs).fit(
                    coded, "y", "unit", "time", "d", covariates=names
                )
            (text,) = [str(w.message) for w in caught if "did not cover" in str(w.message)]
            n_failed = int(text.split("bootstrap: ")[1].split("/")[0])
            assert 6 <= n_failed < 30 and f"In {n_failed} of them" in text
            errors.append(res.se)
        assert np.isfinite(errors).all() and np.ptp(errors) < 1e-10

    @pytest.mark.parametrize("n_treated", [1, 2, 3])
    @pytest.mark.parametrize("omitted", [0, 1, 2])
    def test_small_sample_with_covariates_equal_to_treatment(self, n_treated, omitted):
        # One common slope, and all treated units in region 2, which has no controls.
        df = _panel({0: [0, 1], 4: [2]})
        treated = df.loc[df.g > 0, "unit"].unique()
        df = df[~df.unit.isin(treated[n_treated:])]
        coded, names = _coded(df, omitted)
        with pytest.warns(UserWarning, match="LWDiD: .*do not cover the covariates"):
            res = dd.LWDiD(vcov_type="classical").fit(
                coded, "y", "unit", "time", "d", covariates=names
            )
        assert np.isnan(res.att)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )
        assert not res.event_study_effects
        with pytest.raises(ValueError):
            res.randomization_test(n_reps=50, seed=1)

    @pytest.mark.parametrize("n", [6, 8, 12])
    def test_redundant_covariates_of_a_tiny_sample_do_not_equal_treatment(self, n):
        # Rounding of the large level must not be read as a combination.
        treatment = np.arange(n) < 2
        for seed in range(100):
            rng = np.random.default_rng(seed)
            z = rng.normal(size=(n, 2))
            level = 10.0 ** rng.integers(0, 13)
            X = np.column_stack([z, z @ rng.normal(size=(2, 4)), z[:, 0] * 0.1 + level])
            assert not treatment_is_combination(treatment, X)

    @pytest.mark.parametrize("part", [1.0, 1e-3, 2.0**-21, 2.0**-23, 2.0**-29, 2.0**-40])
    def test_treatment_in_the_difference_of_two_covariates(self, part):
        treatment = np.r_[1.0, 1.0, np.zeros(62)]
        x = np.tile([-1.0, 1.0], 32)
        y = np.random.default_rng(0).normal(size=64)
        X = np.column_stack([x, x + part * treatment])
        assert treatment_is_combination(treatment, X)
        with pytest.raises(ValueError, match="do not cover the covariates"):
            randomization_inference(y=y, treatment=treatment, controls=X, n_reps=50, seed=1)
        with pytest.raises(ValueError, match="not identified"):
            wild_cluster_bootstrap(y, treatment, np.arange(64) // 4, controls=X, n_bootstrap=9)

    def test_near_duplicates_are_not_a_combination(self):
        rng = np.random.default_rng(0)
        treatment = np.r_[np.ones(3), np.zeros(27)]
        x = rng.normal(size=30)
        for noise in (0.0, 1e-15, 1e-12, 1e-9, 1e-6):
            X = np.column_stack([x, x + noise * rng.normal(size=30), 1e7 + x])
            assert not treatment_is_combination(treatment, X)

    def test_common_slope_permutations_equal_to_a_covariate_fail(self):
        rng = np.random.default_rng(0)
        y, treatment = rng.normal(size=12), np.r_[1, 1, np.zeros(10)]
        flag = np.r_[1, 0, 1, np.zeros(9)][:, None]  # 1 of the 66 assignments equals it
        res = [
            randomization_inference(
                y=y, treatment=treatment, controls=k * flag, n_reps=2000, seed=1
            )
            for k in (0.5, 2.0)
        ]
        assert 5 < res[0].n_failed < 100
        assert res[0].n_failed == res[1].n_failed
        assert res[0].pvalue == res[1].pvalue

    def test_randomization_inference_refuses_an_uncovered_assignment(self):
        rng = np.random.default_rng(3)
        treatment = np.repeat([1, 0], 15)
        region = np.r_[[2] * 4, rng.integers(0, 2, 26)]
        for omitted in range(3):
            X = _dummies(region, [k for k in range(3) if k != omitted])
            with pytest.raises(ValueError, match="do not cover the covariates"):
                randomization_inference(
                    y=rng.normal(size=30), treatment=treatment, controls=X, design="ra_interacted"
                )

    @pytest.mark.parametrize("separate", [True, False], ids=["separate", "common"])
    def test_bootstrap_draws_keep_the_slopes_of_the_fit(self, separate):
        # The size of a cluster draw could switch between one and two slopes. The
        # effect varies with x, so that the two models differ.
        controls = [(0, 1), (0, 1)] if separate else [(0,), (1,)]
        rows = [(c, 0, r) for c in (0, 1) for r in controls[c]]
        rows += [(c, 1, r) for c in (1, 2, 3) for r in (0, 1, 1)]
        units = pd.DataFrame(rows, columns=["cluster", "treated", "x"])
        df = units.loc[units.index.repeat(4)].assign(time=np.tile(range(4), len(units)))
        df = df.rename_axis("unit").reset_index()
        df["d"] = df.treated * (df.time >= 2)
        rng = np.random.default_rng(0)
        df["y"] = df.d * (1 + 3 * df.x) + rng.normal(size=len(df))
        est = dd.LWDiD(n_bootstrap=200, seed=1, cluster="cluster")
        seen = []
        fit_reg = est._estimate_reg

        def spy(y, treatment, X, cluster_ids, n_obs, separate_slopes=None):
            out = fit_reg(y, treatment, X, cluster_ids, n_obs, separate_slopes)
            seen.append((y, treatment, X, separate_slopes, out[0]))
            return out

        est._estimate_reg = spy
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = est.fit(df, "y", "unit", "time", "d", covariates=["x"])
        draws = [s for s in seen if s[3] is not None]
        assert len(draws) > 100 and {s[3] for s in draws} == {separate}
        atts = []
        for y, treatment, X, _, att in draws:
            D = treatment[:, None]
            parts = [np.ones_like(D), D, X] + [D * (X - X[treatment == 1].mean())] * separate
            design = np.hstack(parts)
            if np.linalg.matrix_rank(design) == design.shape[1]:
                assert att == pytest.approx(np.linalg.lstsq(design, y, rcond=None)[0][1])
            atts.append(att)
        assert res.se == pytest.approx(np.nanstd(atts, ddof=1), rel=1e-8)

    def test_bootstrap_keeps_identified_draws_with_redundant_columns(self):
        # Draws of clusters 0 and 1 only: eight units, all in region 0, eight columns.
        # Their effect is 10, that of clusters 2 and 3 is 0. Only the draws of a single
        # cluster (1 in 64) fail.
        rows = [(c, d, 0) for c in (0, 1) for d in (0, 1)]
        rows += [(c, d, r) for c in (2, 3) for d in (0, 1) for r in (0, 0, 1, 1, 2, 3)]
        units = pd.DataFrame(rows, columns=["cluster", "treated", "region"])
        df = units.loc[units.index.repeat(4)].assign(time=np.tile(range(4), len(units)))
        df = df.rename_axis("unit").reset_index()
        df["d"] = df.treated * (df.time >= 2)
        df["y"] = 10.0 * df.d * (df.cluster < 2)
        df["y"] += 0.01 * np.random.default_rng(0).normal(size=len(df))
        coded = df.assign(**{f"r{k}": 1.0 * (df.region == k) for k in (1, 2, 3)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = dd.LWDiD(n_bootstrap=400, seed=1, cluster="cluster").fit(
                coded, "y", "unit", "time", "d", covariates=["r1", "r2", "r3"]
            )
        (text,) = [str(w.message) for w in caught if "replication(s) failed" in str(w.message)]
        assert int(text.split("bootstrap: ")[1].split("/")[0]) == pytest.approx(400 / 64, abs=6)
        # 2.213: standard deviation over the 252 equally likely other draws.
        assert res.se == pytest.approx(2.213, rel=0.1)

    def test_cluster_draws_do_not_switch_to_one_common_slope(self):
        # Clusters 0 and 3 have all controls of region 1. Many draws without them have at most
        # two controls, too few for separate slopes; their common-slope number is far off.
        rows = [(c, 0, r) for c in (0, 3) for r in (0, 0, 1, 1)] + [(1, 0, 0)]
        rows += [(c, 1, r) for c in (1, 2) for r in (0, 1, 1)]
        units = pd.DataFrame(rows, columns=["cluster", "treated", "x"])
        df = units.loc[units.index.repeat(4)].assign(time=np.tile(range(4), len(units)))
        df = df.rename_axis("unit").reset_index()
        df["d"] = df.treated * (df.time >= 2)
        rng = np.random.default_rng(0)
        df["y"] = df.d + 5.0 * df.x * (df.time >= 2) + 0.01 * rng.normal(size=len(df))
        with pytest.warns(UserWarning, match="did not cover"):
            res = dd.LWDiD(n_bootstrap=100, seed=1, cluster="cluster").fit(
                df, "y", "unit", "time", "d", covariates=["x"]
            )
        assert res.att == pytest.approx(1.0, abs=0.05)
        assert res.se < 0.05

    def test_permutations_that_lose_coverage_fail(self):
        # Region 1 has four units, so some permutations treat all of them.
        df = _panel({0: [0, 2], 4: [0, 2]}, n_per=12)
        df.loc[df.unit.isin([0, 1, 12, 13]), "region"] = 1
        tests = [_lwdid(df, k)[0].randomization_test(n_reps=400, seed=1) for k in range(3)]
        assert len({t.pvalue for t in tests}) == 1
        assert 0 < tests[0].n_failed < 200


class TestChangesInChanges:
    @staticmethod
    def _run(df, method, omitted=0, n_bootstrap=0):
        df = df[df.time.isin([3, 4])]
        return _fit(
            lambda d, x: dd.ChangesInChanges(
                method=method, n_bootstrap=n_bootstrap, quantiles=[0.25, 0.5, 0.75], seed=1
            ).fit(d, "y", "treated", "post", covariates=x),
            df,
            omitted,
        )

    @pytest.mark.parametrize("period", [3, 4])
    @pytest.mark.parametrize("method", ["cic", "qdid"])
    def test_uncovered(self, method, period):
        df = _panel({0: [0, 1, 2], 4: [0, 1, 2]})
        df = df[~((df.g == 0) & (df.time == period) & (df.region == 1))]
        for omitted in range(3):
            res, texts = self._run(df, method, omitted, n_bootstrap=20)
            assert len(texts) == 1
            assert np.isnan(res.att) and np.isnan(res.se)
            assert_nan_inference(vars(res))
            frame = res.to_dataframe("quantiles")
            assert frame.drop(columns="quantile").select_dtypes("number").isna().all().all()

    @pytest.mark.parametrize("method", ["cic", "qdid"])
    def test_covered(self, method):
        res, texts = self._run(_panel({0: [0, 1, 2], 4: [0, 1, 2]}), method)
        assert texts == [] and np.isfinite(res.att)

    @pytest.mark.parametrize("method", ["cic", "qdid"])
    def test_bootstrap_draws_that_lose_coverage_fail(self, method):
        # One comparison unit in region 1: about a third of the draws lose it.
        df = _panel({0: [0, 2], 4: [0, 1, 2]})
        df.loc[df.unit == 0, "region"] = 1
        res, texts = self._run(df, method, n_bootstrap=30)
        assert texts == [] and np.isfinite(res.att)
        assert 10 <= res.n_bootstrap_valid < 30


def _overlap_panel(comparison_x, treated_x=(-1.0, -0.25, 0.25, 1.0), n_per=40):
    """Untreated trends move with x squared, which a logit linear in x cannot show."""
    rows = []
    unit = 0
    for g, values in ((2, treated_x), (0, comparison_x)):
        for x in values:
            for k in range(n_per):
                change = 4 * x * x + (0.5 if k % 2 else -0.5) + (g > 0)
                rows += [(unit, 1, g, x, 0.0), (unit, 2, g, x, change)]
                unit += 1
    return pd.DataFrame(rows, columns=["unit", "time", "g", "x", "y"])


class TestPoorOverlap:
    """Treated units outside the range of the comparison units (REGISTRY, CallawaySantAnna)."""

    MARK = "poor overlap in"

    def _fit(self, df, method="ipw", design=None, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = dd.CallawaySantAnna(estimation_method=method, **kwargs).fit(
                df, "y", "unit", "time", "g", covariates=["x"], survey_design=design
            )
        return res, [str(w.message) for w in caught if self.MARK in str(w.message)]

    def test_share(self):
        treated = np.array([[0.0, 5.0], [2.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
        comparison = np.array([[0.0, 0.0], [1.0, 1.0], [9.0, 9.0]])
        assert share_outside_range(treated, comparison) == 0.0
        # The third comparison unit has no weight: one covariate outside is enough.
        w_c = np.array([1.0, 2.0, 0.0])
        assert share_outside_range(treated, comparison, None, w_c) == 0.5
        w_t = np.array([3.0, 0.0, 1.0, 0.0])
        assert share_outside_range(treated, comparison, w_t, w_c) == 0.75
        assert share_outside_range(treated[:0], comparison) == 0.0
        assert share_outside_range(treated * np.nan, comparison) == 0.0

    def test_share_ignores_rounding(self):
        assert share_outside_range(np.array([[0.1 + 0.2]]), np.array([[0.0], [0.3]])) == 0.0

    @pytest.mark.parametrize("panel", [True, False])
    @pytest.mark.parametrize("method", ["ipw", "dr"])
    def test_named_whether_units_left_or_never_were_there(self, method, panel):
        full = _overlap_panel((-1.0, -0.25, 0.25, 1.0))
        far = (full.g == 0) & (full.x.abs() == 1)
        results = []
        for df in (full, full[~far], full.assign(x=full.x.where(~far))):
            if not panel:
                df = df.assign(unit=np.arange(len(df)))
            results.append(self._fit(df, method, panel=panel))
        (complete, none), (absent, m_absent), (blank, m_blank) = results
        assert none == []
        assert complete.att == pytest.approx(1.0)
        for res, messages in ((absent, m_absent), (blank, m_blank)):
            assert res.att == pytest.approx(2.875)  # the true effect is 1
            assert len(messages) == 1
            assert "1 ATT(g,t) cell(s): (2, 2) (50%)" in messages[0]
            assert "may be wrong" in messages[0]

    def test_below_half_and_reg_are_silent(self):
        fewer = _overlap_panel((-0.25, 0.25), treated_x=(-0.25, 0.25, 1.0))
        assert self._fit(fewer)[1] == []
        half = _overlap_panel((-0.25, 0.25))
        assert self._fit(half, "reg")[1] == []
        assert len(self._fit(half)[1]) == 1

    def test_survey_weights_decide_the_share(self):
        df = _overlap_panel((-0.25, 0.25), treated_x=(-0.25, 0.25, 1.0))
        design = dd.SurveyDesign(weights="w")
        assert self._fit(df.assign(w=1.0), design=design)[1] == []
        heavy = df.assign(w=np.where(df.x == 1.0, 4.0, 1.0))
        (message,) = self._fit(heavy, design=design)[1]
        assert "(2, 2) (67%)" in message
        assert "by their survey weight" in message

    def test_repeated_cross_sections_compare_within_a_period(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"unit": np.arange(400)})
        df["time"] = 1 + df.unit % 2
        df["g"] = np.where(df.unit % 4 < 2, 2, 0)
        df["x"] = rng.integers(0, 2, 400) + 2.0 * (df.time == 2)
        df["y"] = rng.normal(size=400)
        # Both groups move from {0, 1} to {2, 3}: they overlap in each period.
        assert self._fit(df, panel=False)[1] == []
        df.loc[(df.g == 2) & (df.time == 2), "x"] += 5.0
        (message,) = self._fit(df, panel=False)[1]
        assert "(2, 2) (100%)" in message
        assert "within each of the two periods" in message

    def test_jackknife_reports_it_once(self):
        df = _overlap_panel((-0.25, 0.25), n_per=10)
        df["c"] = df.unit % 5
        messages = self._fit(df, vcov_type="jackknife", cluster="c")[1]
        assert len(messages) == 1


NEAR, EVERYWHERE = (-0.25, 0.25), (-1.0, -0.25, 0.25, 1.0)


def _overlap_ddd(comparison_x):
    """``_overlap_panel`` with ineligible units (q = 0) that have the comparison units' x."""
    eligible = _overlap_panel(comparison_x).assign(q=1)
    other = _overlap_panel(comparison_x, treated_x=comparison_x).assign(q=0)
    other["unit"] += len(eligible)
    other["y"] -= (other.g > 0) & (other.time == 2)  # only eligible units have the effect
    return pd.concat([eligible, other], ignore_index=True)


def _poor_overlap(fit, df):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit(df)
    found = [w for w in caught if "poor overlap in" in str(w.message)]
    assert all(w.filename == __file__ for w in found)  # points at the call of fit()
    return res, [str(w.message) for w in found]


def _chained(df):
    return dd.ChainedDiD().fit(df, "y", "unit", "time", "g", covariates=["x"])


def _lwdid_overlap(method, staggered=False):
    def fit(df):
        d = df.assign(d=((df.g > 0) & (df.time >= 2)) * 1)
        cohort = {"first_treat": "g"} if staggered else {}
        est = dd.LWDiD(estimation_method=method)
        return est.fit(d, "y", "unit", "time", "d", covariates=["x"], **cohort)

    return fit


def _ddd_overlap(method, staggered=False, design=None):
    def fit(df):
        d = df.assign(treated=(df.g > 0) * 1, post=(df.time >= 2) * 1)
        if staggered:
            roles = {"unit": "unit", "time": "time", "first_treat": "g", "partition": "q"}
        else:
            roles = {"group": "treated", "partition": "q", "post": "post"}
        est = dd.TripleDifference(estimation_method=method)
        return est.fit(d, "y", covariates=["x"], survey_design=design, **roles)

    return fit


class TestPoorOverlapInOtherEstimators:
    """The same rule in ChainedDiD, LWDiD and TripleDifference (#1478)."""

    @pytest.mark.parametrize(
        "fit, panel, named",
        [(_chained, _overlap_panel, ["1 ATT(g,t) cell(s): (2, 2) (50%)"])]
        + [
            case
            for method in ("ipw", "dr")
            for case in (
                (
                    _lwdid_overlap(method),
                    _overlap_panel,
                    ["2 estimate(s): event time 0 (50%), the overall ATT (50%)"],
                ),
                (
                    _lwdid_overlap(method, staggered=True),
                    _overlap_panel,
                    ["1 cohort-time cell(s): (2, 2) (50%)"],
                ),
                (
                    _ddd_overlap(method),
                    _overlap_ddd,
                    [
                        "3 comparison(s)",
                        "against the untreated, ineligible units (50%)",
                        "against the untreated, eligible units (50%)",
                        "against the treated, ineligible units (50%)",
                    ],
                ),
                (
                    _ddd_overlap(method, staggered=True),
                    _overlap_ddd,
                    [
                        "2 ATT(g,t) comparison(s)",
                        "against its own ineligible units (50%)",
                        "against never-enabled units (50%)",
                    ],
                ),
            )
        ],
    )
    def test_named(self, fit, panel, named):
        res, messages = _poor_overlap(fit, panel(EVERYWHERE))
        assert res.att == pytest.approx(1.0) and messages == []
        res, messages = _poor_overlap(fit, panel(NEAR))
        assert res.att == pytest.approx(2.875)  # the true effect is 1
        (message,) = messages
        assert all(text in message for text in named)

    @pytest.mark.parametrize("staggered", [False, True])
    def test_methods_without_a_propensity_weight_are_silent(self, staggered):
        for method in ("reg", "psm"):
            fit = _lwdid_overlap(method, staggered)
            assert _poor_overlap(fit, _overlap_panel(NEAR))[1] == []
        assert _poor_overlap(_ddd_overlap("reg", staggered), _overlap_ddd(NEAR))[1] == []

    def test_chained_names_the_cells_that_use_the_pair(self):
        df = _overlap_panel(EVERYWHERE)
        third = df[df.time == 2].assign(time=3)
        df = pd.concat([df, third], ignore_index=True)
        df["g"] = np.where(df.g > 0, 3, 0)
        # The comparison units at -1 and 1 are not observed at date 3.
        df = df[~((df.g == 0) & (df.x.abs() == 1) & (df.time == 3))]
        (message,) = _poor_overlap(_chained, df)[1]
        assert "1 ATT(g,t) cell(s): (3, 3) (50%)" in message

    def test_lwdid_judges_each_event_time(self):
        df = _overlap_panel(EVERYWHERE)
        df = pd.concat([df, df[df.time == 2].assign(time=3)], ignore_index=True)
        df = df[~((df.g == 0) & (df.x.abs() == 1) & (df.time == 3))]
        (message,) = _poor_overlap(_lwdid_overlap("ipw"), df)[1]
        assert "2 estimate(s): event time 1 (50%), the overall ATT (50%)" in message

    @pytest.mark.parametrize("q, group", [(0, "ineligible"), (1, "eligible")])
    def test_ddd_names_only_the_comparison_group_without_counterparts(self, q, group):
        df = _overlap_ddd(EVERYWHERE)
        df = df[~((df.g == 0) & (df.q == q) & (df.x.abs() == 1))]
        (message,) = _poor_overlap(_ddd_overlap("ipw"), df)[1]
        assert f"1 comparison(s): against the untreated, {group} units (50%)" in message
        (message,) = _poor_overlap(_ddd_overlap("ipw", staggered=True), df)[1]
        assert "1 ATT(g,t) comparison(s)" in message and "never-enabled units (50%)" in message

    @pytest.mark.parametrize("staggered", [False, True])
    def test_ddd_comparison_units_of_weight_zero_do_not_count(self, staggered):
        df = _overlap_ddd(EVERYWHERE).assign(w=1.0)
        fit = _ddd_overlap("dr", staggered, dd.SurveyDesign(weights="w"))
        assert _poor_overlap(fit, df)[1] == []
        df.loc[(df.g == 0) & (df.x.abs() == 1), "w"] = 0.0
        (message,) = _poor_overlap(fit, df)[1]
        assert "by their survey weight" in message

    def test_ddd_compares_within_a_period(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"unit": np.arange(800)})
        df["time"] = 1 + df.unit % 2
        df["g"] = np.where(df.unit % 4 < 2, 2, 0)
        df["q"] = (df.unit % 8 < 4) * 1
        df["x"] = rng.integers(0, 2, 800) + 2.0 * (df.time == 2)
        df["y"] = rng.normal(size=800)
        # All groups move from {0, 1} to {2, 3}: they overlap in each period.
        assert _poor_overlap(_ddd_overlap("ipw"), df)[1] == []
        df.loc[(df.g == 2) & (df.q == 1) & (df.time == 2), "x"] -= 2.0
        (message,) = _poor_overlap(_ddd_overlap("ipw"), df)[1]
        assert "3 comparison(s)" in message and "(100%)" in message
