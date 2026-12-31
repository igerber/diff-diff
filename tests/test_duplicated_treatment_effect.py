"""A treatment effect that a covariate duplicates is not reported (#1241).

With a covariate equal to treated x post, only the sum of the two effects is
identified. The solver leaves one of the two columns out; which one does not matter:
``DifferenceInDifferences`` returns NaN and ``TwoWayFixedEffects`` raises. A column left
out that has nothing to do with the treatment changes nothing.

Expected numbers are worked out by hand from the table below (two units per arm).

=========  ======  ======  ==========  ===========
Arm        before  after   mean        change
=========  ======  ======  ==========  ===========
Control    9, 11   12, 12  10 to 12    3, 1 (2)
Treated    19, 21  25, 23  20 to 24    6, 2 (4)
=========  ======  ======  ==========  ===========

The effect is 4 - 2 = 2. Classical standard errors: the four cells leave a residual sum
of squares of 2 + 0 + 2 + 2 = 6 on 8 - 4 rows, so 1.5 * (4 / 2) = 3 and the SE is sqrt(3).
With unit effects the changes leave 2 + 8 = 10 on 4 - 2 units: 5 * (1/2 + 1/2) = 5, sqrt(5).
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import DifferenceInDifferences, SurveyDesign, TwoWayFixedEffects
from diff_diff.linalg import _unidentified_effects
from tests.conftest import assert_nan_inference

NOT_IDENTIFIED = "Treatment effect cannot be identified due to collinearity"
Y = [9.0, 12.0, 11.0, 12.0, 19.0, 25.0, 21.0, 23.0]
# Unrelated to the design: within-cell variation in every cell
X1 = np.array([1.0, 5.0, 2.0, 3.0, 7.0, 4.0, 6.0, 9.0])
X2 = np.array([2.0, 2.0, 7.0, 1.0, 8.0, 2.0, 8.0, 1.0])


def _table():
    d = pd.DataFrame({"unit": np.repeat(range(4), 2), "post": [0, 1] * 4, "y": Y, "w": 1.0})
    d["treated"] = (d.unit >= 2).astype(int)
    d["policy"] = (d.treated * d.post).astype(float)
    d["x1"], d["x2"] = X1, X2
    return d


def _fit(d, covariates=None, action="warn", survey_design=None, init=None, **kwargs):
    """``DifferenceInDifferences`` results and the warning texts."""
    init = {"vcov_type": "classical", **(init or {})}
    est = DifferenceInDifferences(rank_deficient_action=action, **init)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = est.fit(
            d, "y", "treated", "post", covariates=covariates, survey_design=survey_design, **kwargs
        )
    return res, [str(w.message) for w in caught]


def _fit_twfe(d, covariates=None, action="warn", survey_design=None, **init):
    init = {"vcov_type": "classical", **init}
    est = TwoWayFixedEffects(rank_deficient_action=action, **init)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = est.fit(
            d,
            "y",
            "treated",
            post="post",
            unit="unit",
            covariates=covariates,
            survey_design=survey_design,
        )
    return res, [str(w.message) for w in caught]


def _assert_withheld(res):
    assert np.isnan(res.att) and np.isnan(res.se)
    assert_nan_inference(
        {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
    )
    assert np.isnan(res.coefficients["treated:post"])
    assert np.isnan(res.vcov[3]).all() and np.isnan(res.vcov[:, 3]).all()


# Every way in which a covariate takes part of the effect, given x1 as a covariate too
DUPLICATES = {
    "equal": lambda d: d.policy,
    "half": lambda d: 0.5 * d.policy,
    "double": lambda d: 2.0 * d.policy,
    "minus_post": lambda d: 3.0 * d.policy - d.post,
    "plus_unit_level": lambda d: d.policy + d.treated,
    "plus_covariate": lambda d: d.policy + d.x1,
    "large_level": lambda d: d.policy + 1e6,
}


class TestNotIdentified:
    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("case", DUPLICATES)
    def test_did_withholds_the_effect(self, case, action):
        d = _table()
        d["c"] = DUPLICATES[case](d)
        res, texts = _fit(d, ["x1", "c"], action)
        _assert_withheld(res)
        named = [t for t in texts if t.startswith(NOT_IDENTIFIED)]
        assert len(named) == (action == "warn")
        if action == "silent":
            # Only the level of the covariate is still reported (input contract IC-27)
            assert ["IC-27" in t for t in texts] == [True] * (case == "large_level")
        else:
            left_out = [n for n, v in res.coefficients.items() if np.isnan(v)]
            assert any(f"'{n}'" in named[0].split("The data")[0] for n in left_out)

    @pytest.mark.parametrize("vcov_type", ["classical", "hc1", "hc2"])  # hc2: explicit dummies
    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("case", DUPLICATES)
    def test_twfe_raises(self, case, action, vcov_type):
        d = _table()
        d["c"] = DUPLICATES[case](d)
        covariates = ["x1", "c"] if case == "plus_covariate" else ["c"]
        with pytest.raises(ValueError, match=NOT_IDENTIFIED):
            _fit_twfe(d, covariates, action, vcov_type=vcov_type)

    def test_error_mode_still_raises(self):
        with pytest.raises(ValueError, match="rank-deficient"):
            _fit(_table(), ["policy"], "error")
        with pytest.raises(ValueError, match="rank-deficient"):
            _fit_twfe(_table(), ["policy"], "error")

    @pytest.mark.parametrize("effects", [{"fixed_effects": ["unit"]}, {"absorb": ["unit"]}])
    def test_with_unit_effects(self, effects):
        res, texts = _fit(_table(), ["policy"], **effects)
        _assert_withheld(res)
        assert sum(t.startswith(NOT_IDENTIFIED) for t in texts) == 1

    @pytest.mark.parametrize("vcov_type", ["hc1", "hc2", "hc2_bm", "hc3"])
    def test_every_variance_option(self, vcov_type):
        _assert_withheld(_fit(_table(), ["policy"], init={"vcov_type": vcov_type})[0])

    @pytest.mark.parametrize("effects", [{}, {"absorb": ["unit"]}])
    def test_wild_bootstrap(self, effects):
        init = dict(vcov_type="hc1", cluster="unit", inference="wild_bootstrap")
        init.update(n_bootstrap=20, seed=1)
        res, texts = _fit(_table(), ["policy"], init=init, **effects)
        _assert_withheld(res)
        assert not any("point estimates are unaffected" in t for t in texts)
        with pytest.raises(ValueError, match=NOT_IDENTIFIED):
            _fit_twfe(_table(), ["policy"], **{**init, "cluster": None})

    @pytest.mark.parametrize("effects", [{}, {"absorb": ["unit"]}])
    def test_replicate_weights_that_keep_every_unit(self, effects):
        """Fay replicates leave no unit out, so every one of them returns the sum."""
        d = _table()
        signs = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
        reps = [f"r{j}" for j in range(4)]
        d[reps] = (1 + 0.5 * signs)[d.unit]
        design = SurveyDesign(
            weights="w", replicate_weights=reps, replicate_method="Fay", fay_rho=0.5
        )
        init = {"vcov_type": "hc1"}
        _assert_withheld(_fit(d, ["policy"], survey_design=design, init=init, **effects)[0])
        with pytest.raises(ValueError, match=NOT_IDENTIFIED):
            _fit_twfe(d, ["policy"], survey_design=design, vcov_type="hc1")
        res, _ = _fit(d, survey_design=design, init=init, **effects)
        assert res.att == pytest.approx(2.0, abs=1e-10)

    @pytest.mark.parametrize("inference", ["analytical", "wild_bootstrap"])
    def test_outcome_without_noise(self, inference):
        """No second warning, that only the standard error is at the rounding level."""
        d = _table()
        d["y"] = (10.0 + 10 * d.treated + 2 * d.post + 2 * d.policy) / 3 + 0.1 * d.unit
        init = dict(vcov_type="hc1", cluster="unit", inference=inference, n_bootstrap=20, seed=1)
        without, texts = _fit(d, init=init, absorb=["unit"])
        assert without.att == pytest.approx(2 / 3, abs=1e-12) and np.isnan(without.p_value)
        assert any("rounding level" in t for t in texts)
        res, texts = _fit(d, ["policy"], init=init, absorb=["unit"])
        _assert_withheld(res)
        assert not any("rounding level" in t for t in texts)

    def test_fixed_effect_that_equals_the_effect(self):
        d = _table()
        d["wave"] = np.where(d.policy == 1, "b", "a")
        _assert_withheld(_fit(d, fixed_effects=["wave"])[0])

    def test_one_treated_cluster_adds_no_second_warning(self):
        d = _table()
        d["state"] = [0, 0, 1, 1, 2, 2, 2, 2]
        init = {"vcov_type": "hc1", "cluster": "state"}
        # The effect is identified, but the treated side rests on one cluster
        res, texts = _fit(d, init=init)
        assert res.att == pytest.approx(2.0)
        assert np.isnan(res.se)
        assert len(texts) == 1 and "single 'state' cluster" in texts[0]
        # Duplicated, there is no estimate left whose standard error could be withheld
        res, texts = _fit(d, ["policy"], init=init)
        _assert_withheld(res)
        assert sum(NOT_IDENTIFIED in t for t in texts) == 1
        assert not any("rests on" in t for t in texts)


class TestHarmlessDuplicate:
    """The column left out has no part of the effect: the numbers of the table stay."""

    def test_table_without_covariates(self):
        assert _fit(_table())[0].att == pytest.approx(2.0, abs=1e-10)
        assert _fit(_table())[0].se == pytest.approx(np.sqrt(3), rel=1e-10)
        assert _fit_twfe(_table())[0].se == pytest.approx(np.sqrt(5), rel=1e-10)

    @pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("main_effect", ["treated", "post"])
    def test_did_repeated_main_effect(self, main_effect, scale):
        d = _table()
        d["c"] = scale * d[main_effect]
        res, texts = _fit(d, ["c"])
        assert res.att == pytest.approx(2.0, abs=1e-10)
        assert res.se == pytest.approx(np.sqrt(3), rel=1e-10)
        assert len(texts) == 1 and texts[0].startswith("Rank-deficient")

    def test_did_unit_dummies(self):
        """The dummies add up to the treated indicator, so one column is always left out."""
        res, _ = _fit(_table(), fixed_effects=["unit"])
        assert res.att == pytest.approx(2.0, abs=1e-10)
        assert res.se == pytest.approx(np.sqrt(5), rel=1e-10)

    @pytest.mark.parametrize("vcov_type", ["classical", "hc2"])
    def test_twfe_repeated_unit_level(self, vcov_type):
        d = _table()
        d["c"] = 5.0 + 3.0 * d.treated
        res, _ = _fit_twfe(d, ["c"], vcov_type=vcov_type)
        assert res.att == pytest.approx(2.0, abs=1e-10)

    @pytest.mark.parametrize("fit", [_fit, _fit_twfe])
    @pytest.mark.parametrize(
        "copy",
        [
            lambda d: d.x1,
            lambda d: 0.92 * d.x1 + 3,
            lambda d: 1e6 * d.x1,
        ],
        ids=["equal", "other_units", "large_scale"],
    )
    def test_repeated_covariate(self, fit, copy):
        d = _table()
        d["c"] = copy(d)
        one, _ = fit(d, ["x1"])
        both, texts = fit(d, ["x1", "c"])
        assert both.att == pytest.approx(one.att, abs=1e-9)
        assert both.se == pytest.approx(one.se, rel=1e-9)
        assert not any("cannot be identified" in t for t in texts)
        if fit is _fit_twfe:
            assert any("The treatment effect is still identified" in t for t in texts)

    @pytest.mark.parametrize("fit", [_fit, _fit_twfe])
    def test_sum_of_two_covariates(self, fit):
        d = pd.concat([_table(), _table().assign(unit=lambda t: t.unit + 4)], ignore_index=True)
        rng = np.random.default_rng(3)
        d["x1"], d["x2"] = rng.normal(size=16), rng.normal(size=16)
        d["c"] = d.x1 + d.x2
        two, _ = fit(d, ["x1", "x2"])
        three, _ = fit(d, ["x1", "x2", "c"])
        assert three.att == pytest.approx(two.att, abs=1e-9)
        assert three.se == pytest.approx(two.se, rel=1e-9)


class TestNearDuplicate:
    """policy + eps * z, on both sides of the rank tolerance (1e-7).

    ``z`` varies within cells and is orthogonal to the residuals, so its coefficient is 0
    and the effect stays 2. In terms of the covariate, the effect is a - c / eps: its
    variance is that of c over eps squared, plus a term that does not matter here.
    """

    # Control after: +1, -1, where the outcome has no residual. Var(c) = (6 / 3) / 2 = 1
    Z_DID = np.array([0, 1, 0, -1, 0, 0, 0, 0])
    # Changes +2, -2 and -1, +1 against residuals +1, -1 and +2, -2. Var(c) = 10 / 10 = 1
    Z_TWFE = np.array([0, 2, 0, -2, 0, -1, 0, 1])

    @pytest.mark.parametrize("fit, z", [(_fit, Z_DID), (_fit_twfe, Z_TWFE)])
    def test_above_the_tolerance_the_large_se_is_reported(self, fit, z):
        d = _table()
        d["c"] = d.policy + 1e-5 * z
        res, texts = fit(d, ["c"])
        assert texts == []
        assert res.att == pytest.approx(2.0, abs=1e-4)
        assert res.se == pytest.approx(1e5, rel=1e-3)

    def test_below_the_tolerance_the_effect_is_withheld(self):
        d = _table()
        d["c"] = d.policy + 1e-9 * self.Z_DID
        _assert_withheld(_fit(d, ["c"])[0])
        d["c"] = d.policy + 1e-9 * self.Z_TWFE
        with pytest.raises(ValueError, match=NOT_IDENTIFIED):
            _fit_twfe(d, ["c"])


class TestWeights:
    DESIGN = SurveyDesign(weights="w")

    def test_a_row_without_weight_separates_nothing(self):
        """The covariate differs from the policy in one row only, unit 3 after."""
        d = _table()
        last = (d.unit == 3) & (d.post == 1)
        d["c"] = np.where(last, 0.0, d.policy)
        res, _ = _fit(d, ["c"], survey_design=self.DESIGN, init={"vcov_type": "hc1"})
        # The covariate takes the row of unit 2, which leaves 23 - 20 - 2 for the effect
        assert res.att == pytest.approx(1.0, abs=1e-9)
        d.loc[last, "w"] = 0.0
        res, _ = _fit(d, ["c"], survey_design=self.DESIGN, init={"vcov_type": "hc1"})
        _assert_withheld(res)

    def test_a_share_in_a_row_without_weight_does_not_count(self):
        """Without unit 3 after, the covariate repeats the main effect: 25 - 20 - 2 = 3."""
        d = _table()
        last = (d.unit == 3) & (d.post == 1)
        d["c"] = np.where(last, 5.0, d.treated)
        d.loc[last, "w"] = 0.0
        res, texts = _fit(d, ["c"], survey_design=self.DESIGN, init={"vcov_type": "hc1"})
        assert res.att == pytest.approx(3.0, abs=1e-9)
        assert not any("cannot be identified" in t for t in texts)
        # Unit 2 alone is left on the treated side after, so there is no standard error
        assert np.isnan(res.se) and any("treated side" in t for t in texts)

    def test_twfe_unequal_weights(self):
        d = _table()
        d["w"] = 1.0 + d.unit
        with pytest.raises(ValueError, match=NOT_IDENTIFIED):
            _fit_twfe(d, ["policy"], survey_design=self.DESIGN, vcov_type="hc1")

    def test_harmless_duplicate_keeps_the_weighted_effect(self):
        """Unit 2 counts three times after: (3 * 25 + 23) / 4 = 24.5, so 4.5 - 2 = 2.5."""
        d = _table()
        d.loc[(d.unit == 2) & (d.post == 1), "w"] = 3.0
        d["c"] = 2.0 * d.treated
        res, _ = _fit(d, ["c"], survey_design=self.DESIGN, init={"vcov_type": "hc1"})
        assert res.att == pytest.approx(2.5, abs=1e-10)
        assert np.isfinite(res.se) and np.isfinite(res.p_value)


class TestEventStudy:
    """Cell means: control 10, 10, 12, 13 and treated 19, 20, 24, 27; reference period 1.

    Effects: period 0 is (19 - 20) - 0 = -1, period 2 is 4 - 2 = 2, period 3 is 7 - 3 = 4.
    Every cell holds its mean +1 and -1: 16 on 16 - 8 rows, 2 * (4 / 2) = 4, SE 2.
    """

    @staticmethod
    def _panel():
        means = {0: [10, 10, 12, 13], 1: [19, 20, 24, 27]}
        # The sign alternates, so that unit effects leave residuals too
        rows = [
            (2 * a + i, t, a, means[a][t] + (-1) ** (i + t * (t - 1) // 2))
            for a in (0, 1)
            for i in (0, 1)
            for t in range(4)
        ]
        d = pd.DataFrame(rows, columns=["unit", "t", "treated", "y"])
        d["policy"] = d.treated * (d.t >= 2) * 1.0
        return d

    @staticmethod
    def _fit(d, covariates, spec, action="warn"):
        est = TwoWayFixedEffects(vcov_type="classical", rank_deficient_action=action)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(
                d,
                "y",
                "treated",
                time="t",
                unit="unit",
                event_study=True,
                spec=spec,
                reference_period=1,
                post_periods=[2, 3],
                covariates=covariates,
            )
        texts = [str(w.message) for w in caught if "cannot be identified" in str(w.message)]
        rows = dict(zip(np.asarray(res.event_time).tolist(), range(len(res.att))))
        return res, [rows[k] for k in sorted(rows)], texts

    @pytest.mark.parametrize("scale", [0.5, 1.0, 5.0])
    @pytest.mark.parametrize("spec", ["pooled", "within"])
    def test_periods_after_are_withheld_the_one_before_stays(self, spec, scale):
        d = self._panel()
        d["c"] = scale * d.policy
        res, rows, texts = self._fit(d, ["c"], spec)
        assert res.att[rows[0]] == pytest.approx(-1.0, abs=1e-9)
        if spec == "pooled":
            assert res.se[rows[0]] == pytest.approx(2.0, rel=1e-9)
        for r in rows[2:]:
            assert np.isnan(res.att[r])
            assert_nan_inference(
                {
                    "se": res.se[r],
                    "t_stat": res.t_stat[r],
                    "p_value": res.p_value[r],
                    "conf_int": (res.conf_int_lower[r], res.conf_int_upper[r]),
                }
            )
        assert len(texts) == 1
        assert re.match(r"Treatment effects of period\(s\) 2, 3 cannot be identified", texts[0])

    def test_silent(self):
        res, rows, texts = self._fit(self._panel(), ["policy"], "pooled", "silent")
        assert np.isnan(res.att[rows[2:]]).all() and texts == []

    @pytest.mark.parametrize("spec", ["pooled", "within"])
    def test_trend_of_the_treated_group(self, spec):
        """treated x t is a combination of every interaction and the main effect."""
        d = self._panel()
        d["trend"] = 1.0 * d.treated * d.t
        res, rows, _ = self._fit(d, ["trend"], spec)
        assert np.isnan(res.att[[rows[0], *rows[2:]]]).all()

    def test_repeated_main_effect_changes_nothing(self):
        d = self._panel()
        d["c"] = 2.0 * d.treated
        res, rows, texts = self._fit(d, ["c"], "pooled")
        assert texts == []
        np.testing.assert_allclose(res.att[[rows[0], *rows[2:]]], [-1.0, 2.0, 4.0], atol=1e-9)
        np.testing.assert_allclose(res.se[[rows[0], *rows[2:]]], 2.0, rtol=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
def test_unbalanced_panels_do_not_lose_an_identified_effect(weighted):
    """Rounding must not pass for a share of the treatment, whatever the fixed effects."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = 60
        d = pd.DataFrame([(u, t) for u in range(n) for t in range(6)], columns=["unit", "t"])
        d = d[rng.random(len(d)) > 0.2].reset_index(drop=True)
        d["treated"], d["post"] = (d.unit < 25) * 1, (d.t >= 3) * 1
        d["policy"] = 1.0 * d.treated * d.post
        d["x"] = rng.normal(size=len(d)) + 0.5 * d.policy + d.unit / 7
        d["copy"] = 0.92 * d.x + d.unit / 3 + d.t
        d["y"] = d.unit / 5 + 2 * d.policy + d.x + rng.normal(size=len(d))
        d["w"] = rng.uniform(0.2, 5, size=len(d)) if weighted else 1.0
        survey = SurveyDesign(weights="w") if weighted else None
        init = {"vcov_type": "hc1"}
        for effects in ({"absorb": ["unit", "t"]}, {"fixed_effects": ["unit", "t"]}):
            one, _ = _fit(d, ["x"], survey_design=survey, init=init, **effects)
            both, _ = _fit(d, ["x", "copy"], survey_design=survey, init=init, **effects)
            assert both.att == pytest.approx(one.att, abs=1e-7)
            tied, _ = _fit(d, ["x", "policy"], survey_design=survey, init=init, **effects)
            _assert_withheld(tied)


@pytest.mark.parametrize("own", [1e-2, 1e-3, 1e-4])
def test_a_covariate_that_the_fixed_effects_nearly_span_keeps_the_effect(own):
    """Such as log GDP: the state and year dummies explain nearly all of it."""
    for seed in range(15):
        rng = np.random.default_rng(seed)
        d = pd.DataFrame([(s, t) for s in range(40) for t in range(10)], columns=["state", "t"])
        d["treated"], d["post"] = (d.state < 15) * 1, (d.t >= 5) * 1
        level = rng.normal(12, 1, 40)[d.state] + 0.02 * d.t
        d["log_gdp"] = level + own * rng.normal(size=len(d))
        d["y"] = d.state / 9 + 2 * d.treated * d.post + rng.normal(size=len(d))
        dummies, _ = _fit(d, ["log_gdp"], fixed_effects=["state", "t"])
        absorbed, _ = _fit(d, ["log_gdp"], absorb=["state", "t"])
        assert dummies.att == pytest.approx(absorbed.att, abs=1e-6)
        d["policy"] = 1.0 * d.treated * d.post
        _assert_withheld(_fit(d, ["log_gdp", "policy"], fixed_effects=["state", "t"])[0])


def test_rows_without_weight_do_not_change_the_check():
    """Neither the number of such rows nor what they hold plays a role."""
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(40), np.arange(40) % 2, rng.normal(size=40)])
    x = np.column_stack([x, 1e-10 * x[:, 1] + x[:, 2]])
    coefficients = np.array([1.0, 1.0, 1.0, np.nan])
    alone = _unidentified_effects(x, coefficients, [0, 1, 2], np.ones(40))
    padded = np.vstack([x, rng.normal(size=(4000, 4))])
    weights = np.r_[np.ones(40), np.zeros(4000)]
    np.testing.assert_array_equal(
        _unidentified_effects(padded, coefficients, [0, 1, 2], weights), alone
    )
    assert alone.tolist() == [False, True, True]


def test_a_withheld_period_does_not_decide_which_replicates_count():
    """Two of the four half-samples lose ``z``, which matters only next to the lost period.

    The effect at time 0 is 0 and 2 in the PSUs of the first stratum and 1 in the others.
    The half-samples give 0.5, 0.5, 1.5 and 1.5 around 1, so the SE is 0.5.
    """
    d = pd.DataFrame(
        [(p, a, i, t) for p in range(4) for a in (0, 1) for i in (0, 1) for t in range(3)],
        columns=["psu", "treated", "i", "t"],
    )
    d["unit"], sign = d.psu * 4 + d.treated * 2 + d.i, (-1.0) ** d.i
    lead = np.array([0.0, 2.0, 1.0, 1.0])[d.psu]
    d["y"] = d.treated * ((d.t == 0) * lead + 2 * (d.t == 2)) + 0.3 * sign * (-1.0) ** d.t
    d["policy"] = 1.0 * d.treated * (d.t == 2)
    d["z"] = np.where((d.psu == 0) & (d.policy == 1), sign, 0.0)
    d["w"] = 1.0
    reps = [f"r{j}" for j in range(4)]
    for name, half in zip(reps, [(0, 2), (0, 3), (1, 2), (1, 3)]):
        d[name] = 2.0 * d.psu.isin(half)
    design = SurveyDesign(weights="w", replicate_weights=reps, replicate_method="BRR", mse=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = TwoWayFixedEffects(vcov_type="hc1").fit(
            d,
            "y",
            "treated",
            time="t",
            unit="unit",
            event_study=True,
            spec="pooled",
            reference_period=1,
            post_periods=[2],
            covariates=["policy", "z"],
            survey_design=design,
        )
    rows = {int(t): j for j, t in enumerate(res.event_time)}
    assert res.att[rows[0]] == pytest.approx(1.0, abs=1e-9)
    assert res.se[rows[0]] == pytest.approx(0.5, rel=1e-9)
    assert np.isnan(res.att[rows[2]]) and np.isnan(res.se[rows[2]])
    assert not any("replicate solves failed" in str(w.message) for w in caught)
