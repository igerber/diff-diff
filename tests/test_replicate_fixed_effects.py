"""Replicate-weight SEs when a replicate does not identify a nuisance coefficient (#1165).

A replicate counts when its weights identify the reported effect. The dummy of a
fixed-effect level that the replicate leaves out does not matter. A replicate that
does not identify the effect itself is discarded with a warning.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import DifferenceInDifferences, SurveyDesign, TwoWayFixedEffects
from diff_diff.linalg import LinearRegression, solve_ols
from diff_diff.survey import compute_replicate_vcov
from tests.conftest import assert_nan_inference

N_UNITS = 20
FAY_RHO = 0.3
METHODS = ("JK1", "JKn", "BRR", "Fay", "SDR")


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        [(u, t) for u in range(N_UNITS) for t in range(1, 5)], columns=["unit", "time"]
    )
    d["treated"] = (d.unit < 10).astype(int)
    d["post"] = (d.time >= 3).astype(int)
    d["x"] = rng.normal(size=len(d))
    d["y"] = (
        rng.normal(size=N_UNITS)[d.unit] + d.treated * d.post + 0.5 * d.x + rng.normal(size=len(d))
    )
    d["w"] = 1.0 + (d.unit % 3)
    return d


def _factors(method):
    """Unit-level replicate factors. Fay keeps every unit, the others leave some out."""
    units = np.arange(N_UNITS)
    if method in ("JK1", "JKn"):
        n_h = N_UNITS if method == "JK1" else N_UNITS // 2
        F = np.full((N_UNITS, N_UNITS), n_h / (n_h - 1))
        if method == "JKn":
            F[(units[:, None] < 10) != (units[None, :] < 10)] = 1.0
        np.fill_diagonal(F, 0.0)
        return F
    # Half-samples: one unit of each of 10 pairs, five pairs per arm.
    rng = np.random.default_rng(11)
    first = rng.integers(0, 2, size=(N_UNITS // 2, 16))
    F = 2.0 * np.where(units[:, None] % 2 == 0, first[units // 2], 1 - first[units // 2])
    return 1 + (1 - FAY_RHO) * (F - 1) if method == "Fay" else F


def _with_design(d, method, factors=None, weight_type="pweight", combined=True, mse=True):
    F = _factors(method) if factors is None else factors
    reps = [f"r{j}" for j in range(F.shape[1])]
    W = F[d["unit"].to_numpy()]
    if combined:
        W = W * d["w"].to_numpy()[:, None]
    d = pd.concat([d, pd.DataFrame(W, columns=reps, index=d.index)], axis=1)
    kwargs = {}
    if method == "JKn":
        kwargs["replicate_strata"] = [0] * 10 + [1] * 10
    if method == "Fay":
        kwargs["fay_rho"] = FAY_RHO
    design = SurveyDesign(
        weights="w",
        weight_type=weight_type,
        replicate_weights=reps,
        replicate_method=method,
        combined_weights=combined,
        mse=mse,
        **kwargs,
    )
    return d, design


def _fit(d, design, estimator=None, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = (estimator or DifferenceInDifferences()).fit(
            d, outcome="y", treatment="treated", survey_design=design, **kwargs
        )
    failed = [str(w.message) for w in caught if "replicate solves failed" in str(w.message)]
    return res, failed


def _hand_effects(d, columns, effect):
    """Effect of each replicate from a direct refit on the units it keeps."""
    X = np.column_stack(columns).astype(float)
    W = d[[c for c in d.columns if c[0] == "r" and c[1:].isdigit()]].to_numpy()
    out = []
    for r in range(W.shape[1]):
        rows = W[:, r] > 0
        s = np.sqrt(W[rows, r])[:, None]
        beta = np.linalg.pinv(X[rows] * s) @ (d["y"].to_numpy()[rows] * s[:, 0])
        out.append(beta[effect])
    return np.array(out)


def _did_columns(d, *extra):
    dummies = pd.get_dummies(d["unit"], drop_first=True).to_numpy(float)
    return [np.ones(len(d)), d.treated, d.post, d.treated * d.post, *extra, dummies]


class TestAgainstAbsorb:
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("weight_type", ["pweight", "aweight", "fweight"])
    @pytest.mark.parametrize("method", METHODS)
    def test_same_standard_error(self, method, weight_type, covariates):
        d, design = _with_design(_panel(), method, weight_type=weight_type)
        kw = dict(post="post", covariates=covariates)
        dummies, failed = _fit(d, design, fixed_effects=["unit"], **kw)
        absorbed, _ = _fit(d, design, absorb=["unit"], **kw)
        assert failed == []
        assert np.isfinite(dummies.se) and dummies.se > 0
        assert dummies.att == pytest.approx(absorbed.att, rel=1e-10)
        assert dummies.se == pytest.approx(absorbed.se, rel=1e-10)
        assert dummies.p_value == pytest.approx(absorbed.p_value, rel=1e-8)
        assert dummies.survey_metadata.df_survey == absorbed.survey_metadata.df_survey

    @pytest.mark.parametrize("mse", [True, False])
    @pytest.mark.parametrize("combined", [True, False])
    def test_centering_and_combined_weights(self, combined, mse):
        d, design = _with_design(_panel(), "JK1", combined=combined, mse=mse)
        dummies, failed = _fit(d, design, post="post", fixed_effects=["unit"])
        absorbed, _ = _fit(d, design, post="post", absorb=["unit"])
        assert failed == []
        assert dummies.se == pytest.approx(absorbed.se, rel=1e-10)


class TestAgainstHandRefits:
    def test_jk1(self):
        d, design = _with_design(_panel(), "JK1")
        res, failed = _fit(d, design, post="post", fixed_effects=["unit"], covariates=["x"])
        thetas = _hand_effects(d, _did_columns(d, d.x), 3)
        expected = np.sqrt((N_UNITS - 1) / N_UNITS * np.sum((thetas - res.att) ** 2))
        assert failed == []
        assert res.se == pytest.approx(expected, rel=1e-10)

    def test_only_some_replicates_leave_out_a_level(self):
        # Even replicates halve a unit's weight instead of removing it.
        F = _factors("JK1")
        F[np.arange(0, N_UNITS, 2), np.arange(0, N_UNITS, 2)] = 0.5
        d, design = _with_design(_panel(), "JK1", factors=F)
        res, failed = _fit(d, design, post="post", fixed_effects=["unit"])
        thetas = _hand_effects(d, _did_columns(d), 3)
        expected = np.sqrt((N_UNITS - 1) / N_UNITS * np.sum((thetas - res.att) ** 2))
        assert failed == []
        assert res.se == pytest.approx(expected, rel=1e-10)

    def test_covariate_that_a_replicate_does_not_vary(self):
        # No fixed effects: the covariate is zero outside unit 3, so replicate 3 loses it.
        d = _panel()
        d["rare"] = ((d.unit == 3) & d.time.isin([2, 3])).astype(float)
        d, design = _with_design(d, "JK1")
        res, failed = _fit(d, design, post="post", covariates=["rare"])
        X = [np.ones(len(d)), d.treated, d.post, d.treated * d.post, d.rare]
        thetas = _hand_effects(d, X, 3)
        expected = np.sqrt((N_UNITS - 1) / N_UNITS * np.sum((thetas - res.att) ** 2))
        assert failed == []
        assert res.se == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize("covariate_unit", [3, 15])
    def test_event_study_pooled(self, covariate_unit):
        d = _panel()
        d["rare"] = ((d.unit == covariate_unit) & d.time.isin([2, 3])).astype(float)
        d, design = _with_design(d, "JK1")
        res, failed = _fit(
            d,
            design,
            TwoWayFixedEffects(),
            time="time",
            event_study=True,
            spec="pooled",
            reference_period=2,
            post_periods=[3, 4],
            covariates=["rare"],
        )
        assert failed == []
        periods = [1, 3, 4]
        dummies = [(d.time == p).astype(float) for p in periods]
        X = [np.ones(len(d)), d.treated, *dummies, *[d.treated * p for p in dummies], d.rare]
        frame = res.to_dataframe()
        for j, p in enumerate(periods):
            thetas = _hand_effects(d, X, 5 + j)
            full = solve_ols(np.column_stack(X), d.y.to_numpy(), weights=d.w.to_numpy())[0][5 + j]
            expected = np.sqrt((N_UNITS - 1) / N_UNITS * np.sum((thetas - full) ** 2))
            ses = frame.loc[np.isclose(frame["att"], full, rtol=1e-9), "se"]
            assert ses.tolist() == [pytest.approx(expected, rel=1e-10)]


class TestEffectNotIdentified:
    """A replicate without the effect stays out, even if the solver returns a number for it."""

    def _check(self, d, design, n_failed, **kwargs):
        res, failed = _fit(d, design, post="post", fixed_effects=["unit"], **kwargs)
        assert len(failed) >= 1 and failed[0].startswith(f"{n_failed} of ")
        return res

    def test_replicate_without_treated_units(self):
        F = _factors("JK1")
        F[:10, 0] = 0.0
        d, design = _with_design(_panel(), "JK1", factors=F)
        res = self._check(d, design, 1)
        thetas = _hand_effects(d, _did_columns(d), 3)[1:]
        assert res.se == pytest.approx(np.sqrt(0.95 * np.sum((thetas - res.att) ** 2)), rel=1e-10)
        assert res.survey_metadata.df_survey <= len(thetas) - 1

    @pytest.mark.parametrize("offset, scale", [(0.0, 1.0), (0.0, 1e-3), (1e4, 1.0)])
    def test_covariate_equal_to_the_interaction_in_one_replicate(self, offset, scale):
        # Outside unit 3 the covariate is the treated-by-post column. Replicate 3 can
        # only estimate the sum of both effects; the solver leaves one of them out.
        d = _panel()
        c = (d.treated * d.post).astype(float)
        d["c"] = offset + scale * np.where(d.unit == 3, [0, 1, 0, 2] * N_UNITS, c)
        d, design = _with_design(d, "JK1")
        res = self._check(d, design, 1, covariates=["c"])
        columns = _did_columns(d, (d.c - offset) / scale)
        thetas = np.delete(_hand_effects(d, columns, 3), 3)
        expected = np.sqrt(0.95 * np.sum((thetas - res.att) ** 2))
        assert res.se == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize("case", ["alias", "alias_centered", "truncated"])
    def test_nearly_hidden_dependency(self, case, pooled):
        """Without unit 0 the effect is not identified, or the solver truncates it."""
        d = pd.DataFrame([(u, t) for u in range(5) for t in (0, 1)], columns=["unit", "time"])
        d["treated"] = (d.unit < 3).astype(int)
        D = d.treated * d.time
        only_pre = ((d.unit == 0) & (d.time == 0)).astype(float)
        if case == "truncated":
            post_y = [0, 7, 5, 0, 2]
            d["only_pre"] = only_pre
            sign = d.unit.map({0: 0, 1: 1, 2: -1, 3: 0, 4: 0})
            d["x"] = D + 2.0**-23 * sign * d.time + ((d.unit == 0) & (d.time == 1))
        else:
            post_y = [0, 6, 6, 0, 2]
            d["x"] = 2.0**-31 * D + only_pre + (case == "alias")
        d["y"] = np.where(d.time == 1, np.array(post_y, float)[d.unit], 0.0)
        d["w"] = 1.0
        d, design = _with_design(d, "JK1", factors=1.25 * (1 - np.eye(5)))
        covariates = [c for c in ("only_pre", "x") if c in d]
        if pooled:
            event = dict(time="time", event_study=True, spec="pooled")
            event.update(reference_period=0, post_periods=[1])
            res, failed = _fit(d, design, TwoWayFixedEffects(), covariates=covariates, **event)
            se = res.to_dataframe()["se"].iloc[-1]
        else:
            res, failed = _fit(d, design, post="time", covariates=covariates)
            se = res.se
            assert res.survey_metadata.df_survey == 3
        assert len(failed) == 1 and failed[0].startswith("1 of 5 ")
        assert se == pytest.approx(np.sqrt(8.0 if case == "truncated" else 3.2), rel=1e-6)

    @pytest.mark.parametrize("kind", ["did", "unit_effects", "pooled"])
    def test_solver_leaves_out_an_independent_covariate(self, kind):
        # At this level the solver takes the covariate for a second constant without unit 0.
        d = pd.DataFrame([(u, t) for u in range(6) for t in (0, 1)], columns=["unit", "time"])
        d["treated"] = (d.unit < 3).astype(int)
        base = np.array([-400.0, 250, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0])
        d["only_pre"] = ((d.unit == 0) & (d.time == 0)).astype(float)
        d["y"] = np.random.default_rng(4).normal(size=len(d)) + 5 * base
        d["w"] = 1.0
        d, design = _with_design(d, "JK1", factors=1.2 * (1 - np.eye(6)))
        X = [np.ones(len(d)), d.treated, d.time, d.treated * d.time, d.only_pre, base]
        if kind == "unit_effects":
            X.append(pd.get_dummies(d["unit"], drop_first=True).to_numpy(float))
        thetas = _hand_effects(d, X, 3)
        for level in (0.0, 4e6):
            d["x"] = level + base
            covariates = ["only_pre", "x"]
            if kind == "pooled":
                event = dict(time="time", event_study=True, spec="pooled")
                event.update(reference_period=0, post_periods=[1])
                res, failed = _fit(d, design, TwoWayFixedEffects(), covariates=covariates, **event)
                att, se = res.to_dataframe()[["att", "se"]].iloc[-1]
            else:
                fe = {"fixed_effects": ["unit"]} if kind == "unit_effects" else {}
                res, failed = _fit(d, design, post="time", covariates=covariates, **fe)
                att, se = res.att, res.se
            counted = np.ones(6, dtype=bool)
            if level > 0 and kind == "unit_effects":  # no replicate is clear
                assert failed[0].startswith("6 of 6 ") and np.isnan(se)
                continue
            if failed:
                assert failed[0].startswith("1 of 6 ")
                counted[0] = False
            assert bool(failed) == (level > 0)
            expected = np.sqrt(5 / 6 * np.sum((thetas[counted] - att) ** 2))
            assert se == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("exact", [True, False])
    def test_covariate_lost_to_the_unit_effects(self, exact):
        # The covariate varies over time in unit 3 only and has a level per unit elsewhere.
        # Replicate 3 cannot separate it from the unit effects, but identifies the effect.
        # When the levels are equal up to rounding only, that is not clear.
        d = _panel()
        level = np.sqrt(1.0 + d.unit)
        if not exact:
            level = np.where(d.time == 2, np.nextafter(level, 9), level)
        d["c"] = level + np.where(d.unit == 3, d.x, 0.0)
        d, design = _with_design(d, "JK1")
        thetas = _hand_effects(d, _did_columns(d, d.c), 3)
        res, failed = _fit(d, design, post="post", fixed_effects=["unit"], covariates=["c"])
        if not exact:
            assert len(failed) == 1 and failed[0].startswith("1 of 20 ")
            thetas = np.delete(thetas, 3)
        else:
            assert failed == []
        expected = np.sqrt(0.95 * np.sum((thetas - res.att) ** 2))
        assert res.se == pytest.approx(expected, rel=1e-8)

    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize("case", ["half", "difference"])
    def test_effect_collinear_with_a_covariate_in_the_full_sample(self, case, pooled):
        """The full sample left the covariate out: no replicate identifies the effect."""
        d = _panel()
        D = d.treated * d.post
        d["c"] = 0.5 * D if case == "half" else 3.0 * D - d.post
        d, design = _with_design(d, "JK1")
        if pooled:
            dummies = pd.get_dummies(d["unit"], prefix="u", drop_first=True, dtype=float)
            d = pd.concat([d, dummies], axis=1)
            event = dict(time="post", event_study=True, spec="pooled")
            event.update(reference_period=0, post_periods=[1])
            covariates = [*dummies.columns, "c"]
            res, failed = _fit(d, design, TwoWayFixedEffects(), covariates=covariates, **event)
            row = res.to_dataframe().iloc[-1]
            assert failed[0].startswith("20 of 20 ")
            assert np.isnan(row["se"]) and np.isnan(row["p_value"])
        else:
            res = self._check(d, design, N_UNITS, covariates=["c"])
            assert np.isnan(res.se) and np.isnan(res.p_value)

    @pytest.mark.parametrize("pooled", [False, True])
    def test_solver_left_out_an_independent_covariate_in_the_full_sample(self, pooled):
        """The fit is not the specified one, so unit 0's replicate is not added to it.

        The expected SE is the one of the reduced regression that the solver fits, as
        before replicates counted by effect. The specified regression has SE 1.2649.
        """
        d = pd.DataFrame([(u, t) for u in range(5) for t in (0, 1)], columns=["unit", "time"])
        d["treated"] = (d.unit < 3).astype(int)
        first = d.unit == 0
        d["only_pre"] = (first & (d.time == 0)).astype(float)
        d["x"] = d.time / 2 + 2.0**-26 * (first & (d.time == 1))
        d["y"] = np.where(d.time == 1, np.array([6.0, 0, 0, 0, 2])[d.unit], 0.0)
        d["w"] = 1.0
        d, design = _with_design(d, "JK1", factors=1.25 * (1 - np.eye(5)))
        covariates = ["only_pre", "x"]
        if pooled:
            event = dict(time="time", event_study=True, spec="pooled", covariates=covariates)
            event.update(reference_period=0, post_periods=[1])
            res, failed = _fit(d, design, TwoWayFixedEffects(), **event)
            se = res.to_dataframe()["se"].iloc[-1]
        else:
            res, failed = _fit(d, design, post="time", covariates=covariates)
            se = res.se
            assert res.survey_metadata.df_survey == 3
        assert len(failed) == 1 and failed[0].startswith("1 of 5 ")
        assert se == pytest.approx(np.sqrt(3.2), rel=1e-6)

    def test_covariate_constant_within_units(self):
        # The full sample leaves it out; every replicate still identifies the effect.
        d = _panel()
        d["c"] = np.sqrt(1.0 + d.unit)
        d, design = _with_design(d, "JK1")
        res, failed = _fit(d, design, post="post", fixed_effects=["unit"], covariates=["c"])
        base, _ = _fit(d, design, post="post", fixed_effects=["unit"])
        assert failed == []
        assert res.se == pytest.approx(base.se, rel=1e-8)

    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize("prime", [2**31 - 19, 2**31 - 1])
    def test_share_of_the_effect_is_a_multiple_of_a_prime(self, prime, pooled):
        """Without unit 3, c = post / 4 + share * D, and the share is 0 modulo ``prime``."""
        d = _panel()
        D = d.treated * d.post
        d["c"] = np.where(d.unit == 3, d.x, d.post / 4 + prime / 2**33 * D)
        d["y"] += 12 * d.c + 0.3 * D
        d, design = _with_design(d, "JK1")
        thetas = np.delete(_hand_effects(d, [np.ones(len(d)), d.treated, d.post, D, d.c], 3), 3)
        if pooled:
            event = dict(time="post", event_study=True, spec="pooled", covariates=["c"])
            event.update(reference_period=0, post_periods=[1])
            res, failed = _fit(d, design, TwoWayFixedEffects(), **event)
            att, se = res.to_dataframe()[["att", "se"]].iloc[-1]
        else:
            res, failed = _fit(d, design, post="post", covariates=["c"])
            att, se = res.att, res.se
            assert res.survey_metadata.df_survey == 18
        assert len(failed) == 1 and failed[0].startswith("1 of 20 ")
        assert se == pytest.approx(np.sqrt(0.95 * np.sum((thetas - att) ** 2)), rel=1e-8)

    def test_dependency_with_a_tiny_share_of_the_effect(self):
        """Without PSU 0: z_i = -w_i and z_i = z_(i+1) + z_(i+2), so the effect's share is 1e-10."""
        m = 51
        z = [*(f"z{i}" for i in range(m - 1)), "treated"]
        w = [f"w{i}" for i in range(m)]
        tied = [[z[i], w[i]] for i in range(m)]
        tied += [[z[i], *w[i + 1 : i + 3]] for i in range(m - 1)]
        blocks = []
        for psu in range(4):
            ones = tied if psu else [[c] for c in z + w]
            b = pd.DataFrame([{c: float(c in o) for c in z + w} for o in ones])
            corners = pd.DataFrame(0.0, index=range(9), columns=z + w)
            corners["treated"] = [0.0, 1.0, 0.0] * 3
            b["post"], corners["post"] = 1.0, [0.0, 0.0, 1.0] * 3
            blocks.append(pd.concat([b, corners]).assign(unit=psu))
        d = pd.concat(blocks, ignore_index=True)
        noise = np.random.default_rng(1).normal(size=len(d))
        d["y"], d["w"] = noise + d.unit * d.treated * d.post, 1.0
        F = 4 / 3 * (1 - np.eye(4))
        d = d.assign(**{f"r{r}": F[d.unit, r] for r in range(4)})
        design = SurveyDesign(
            weights="w", replicate_weights=[f"r{r}" for r in range(4)], replicate_method="JK1"
        )
        res, failed = _fit(d, design, post="post", covariates=z[:-1] + w)
        assert len(failed) == 1 and failed[0].startswith("1 of 4 ")
        assert res.survey_metadata.df_survey == 2

    def test_no_replicate_identifies_the_effect(self):
        F = _factors("JK1")
        F[:10, ::2] = 0.0
        F[10:, 1::2] = 0.0
        d, design = _with_design(_panel(), "JK1", factors=F)
        res = self._check(d, design, N_UNITS)
        assert np.isfinite(res.att)
        assert_nan_inference(
            {"se": res.se, "t_stat": res.t_stat, "p_value": res.p_value, "conf_int": res.conf_int}
        )


class TestCovarianceMatrix:
    def _design(self, d):
        d, design = _with_design(d, "JK1")
        return d, design.resolve(d)

    def test_nuisance_entries_are_nan_only_where_a_replicate_lacks_them(self):
        d, resolved = self._design(_panel())
        X = np.column_stack(_did_columns(d)).astype(float)
        X = np.delete(X, X.shape[1] - 1, axis=1)  # a treated dummy is redundant otherwise
        y = d["y"].to_numpy()
        coef = solve_ols(X, y, weights=resolved.weights, return_vcov=False)[0]
        assert np.isfinite(coef).all()
        vcov, n_valid = compute_replicate_vcov(X, y, coef, resolved, effect_cols=[3])
        assert n_valid == N_UNITS
        # post and the interaction are identified in every replicate; the constant, the
        # treated dummy and every unit dummy are not in at least one.
        finite = np.zeros(X.shape[1], dtype=bool)
        finite[[2, 3]] = True
        np.testing.assert_array_equal(np.isfinite(vcov), np.outer(finite, finite))

    @pytest.mark.parametrize("offset", [0.0, 2.0**-43, 2.0**-32, 1.0])
    def test_intercept_of_two_dependent_covariates(self, offset):
        # The covariates differ in unit 3 only, apart from the offset. Without it their
        # slopes are lost, and with an offset, however small, so is the intercept.
        d, resolved = self._design(_panel())
        x = 1.0 + (d.unit + d.time) % 2
        X = [np.ones(len(d)), d.treated, d.post, d.treated * d.post, x]
        X = np.column_stack([*X, np.where(d.unit == 3, d.x, x + offset)]).astype(float)
        y = d["y"].to_numpy()
        coef = solve_ols(X, y, weights=resolved.weights, return_vcov=False)[0]
        vcov, n_valid = compute_replicate_vcov(X, y, coef, resolved, effect_cols=[3])
        assert n_valid == N_UNITS
        np.testing.assert_array_equal(np.isfinite(np.diag(vcov)), [offset == 0, 1, 1, 1, 0, 0])
        thetas = _hand_effects(d, [*X[:, :5].T, X[:, 5] - x], 3)
        expected = 0.95 * np.sum((thetas - coef[3]) ** 2)
        assert vcov[3, 3] == pytest.approx(expected, rel=1e-8)

    def test_unchanged_when_every_replicate_identifies_everything(self):
        d, resolved = self._design(_panel())
        X = np.column_stack([np.ones(len(d)), d.treated, d.post, d.treated * d.post, d.x])
        y = d["y"].to_numpy()
        coef = solve_ols(X, y, weights=resolved.weights, return_vcov=False)[0]
        default, n_default = compute_replicate_vcov(X, y, coef, resolved)
        effect, n_effect = compute_replicate_vcov(X, y, coef, resolved, effect_cols=[3])
        assert n_default == n_effect == N_UNITS
        np.testing.assert_array_equal(default, effect)

    def test_linear_regression_default_still_needs_every_coefficient(self):
        d, resolved = self._design(_panel())
        X = np.column_stack(_did_columns(d)).astype(float)
        kw = dict(include_intercept=False, survey_design=resolved, rank_deficient_action="silent")
        with pytest.warns(UserWarning, match="All replicate solves failed"):
            reg = LinearRegression(**kw).fit(X, d["y"].to_numpy())
        assert np.isnan(reg.vcov_).all()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg = LinearRegression(**kw).fit(X, d["y"].to_numpy(), _effect_cols=[3])
        assert np.isfinite(reg.get_inference(3).se)

    def test_results_vcov_agrees_with_se(self):
        d, design = _with_design(_panel(), "JK1")
        res, _ = _fit(d, design, post="post", fixed_effects=["unit"])
        names = list(res.coefficients)
        i = names.index("treated:post")
        assert np.sqrt(res.vcov[i, i]) == pytest.approx(res.se, rel=1e-12)
        assert np.isnan(res.vcov[names.index("unit_2"), names.index("unit_2")])
