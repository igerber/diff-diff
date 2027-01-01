"""API, validation, and behavioral tests for RegressionDiscontinuity."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff
from diff_diff import RDD, RegressionDiscontinuity, RegressionDiscontinuityResults
from tests.conftest import assert_nan_inference


def _df(n=200, seed=0, jump=1.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = 0.5 * x + jump * (x >= 0) + rng.standard_normal(n) * 0.2
    return pd.DataFrame({"x": x, "y": y})


class TestConstructor:
    def test_constructor_defaults_match_rdrobust(self):
        rd = RegressionDiscontinuity()
        params = rd.get_params()
        assert params == {
            "cutoff": 0.0,
            "p": 1,
            "q": None,
            "kernel": "triangular",
            "bwselect": "mserd",
            "h": None,
            "b": None,
            "rho": None,
            "vcov_type": "nn",
            "nnmatch": 3,
            "masspoints": "adjust",
            "bwcheck": None,
            "bwrestrict": True,
            "scaleregul": 1.0,
            "sharpbw": False,
            "covs_drop": True,
            "alpha": 0.05,
        }

    def test_invalid_kernel_raises(self):
        with pytest.raises(ValueError, match="kernel must be one of"):
            RegressionDiscontinuity(kernel="gaussian")

    def test_invalid_bwselect_raises(self):
        with pytest.raises(ValueError, match="bwselect"):
            RegressionDiscontinuity(bwselect="ik")

    def test_vcov_type_hc_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="vcov_type='nn'"):
            RegressionDiscontinuity(vcov_type="hc1")

    def test_invalid_masspoints_raises(self):
        with pytest.raises(ValueError, match="masspoints"):
            RegressionDiscontinuity(masspoints="on")

    def test_q_le_p_raises(self):
        with pytest.raises(ValueError, match="q must be None"):
            RegressionDiscontinuity(p=2, q=2)

    def test_p_q_bounds_match_rdrobust(self):
        # rdrobust.R:47-57: p and q are single integers in 0:20 with q > p;
        # p=0 (local-constant RD) is inside R's accepted surface.
        RegressionDiscontinuity(p=0)  # q resolves to 1 at fit time
        RegressionDiscontinuity(p=0, q=1)
        with pytest.raises(ValueError, match="p must be an integer in 0..20"):
            RegressionDiscontinuity(p=-1)
        with pytest.raises(ValueError, match="p must be an integer in 0..20"):
            RegressionDiscontinuity(p=21)
        with pytest.raises(ValueError, match="q must be None"):
            RegressionDiscontinuity(p=1, q=21)

    def test_p20_default_q_resolution_matches_r_quirk(self):
        # rdrobust.R:53-57 resolves a NULL q to p+1 BEFORE its validation
        # and never re-checks the default: R accepts p=20 (q -> 21) while
        # rejecting an explicit q=21. Deliberately mirrored (REGISTRY p/q
        # surface note).
        RegressionDiscontinuity(p=20)  # accepted; q resolves to 21 at fit
        with pytest.raises(ValueError, match="q must be None"):
            RegressionDiscontinuity(p=20, q=21)

    def test_bool_rejected_for_integer_knobs(self):
        # bool is an int subclass; p=True must not silently fit p=1.
        for kwargs in (
            {"p": True},
            {"p": 0, "q": True},
            {"nnmatch": True},
            {"bwcheck": True},
        ):
            with pytest.raises(ValueError):
                RegressionDiscontinuity(**kwargs)

    def test_non_numeric_scalars_raise_value_error(self):
        # Strings (even numeric-looking ones) and other non-real types must
        # fail with the estimator's ValueError, not NumPy's TypeError.
        for kwargs in (
            {"cutoff": "0"},
            {"h": "0.5"},
            {"b": "0.5", "h": 0.5},
            {"rho": "2"},
            {"scaleregul": "1"},
            {"alpha": "0.05"},
            {"cutoff": True},
        ):
            with pytest.raises(ValueError):
                RegressionDiscontinuity(**kwargs)

    def test_non_bool_bwrestrict_raises(self):
        # A string like "False" must not silently coerce to truthy and
        # flip bandwidth restriction ON (no-silent-failures policy).
        with pytest.raises(ValueError, match="bwrestrict must be a bool"):
            RegressionDiscontinuity(bwrestrict="False")
        with pytest.raises(ValueError, match="bwrestrict must be a bool"):
            RegressionDiscontinuity(bwrestrict=1)

    def test_non_bool_sharpbw_raises(self):
        with pytest.raises(ValueError, match="sharpbw must be a bool"):
            RegressionDiscontinuity(sharpbw="True")
        with pytest.raises(ValueError, match="sharpbw must be a bool"):
            RegressionDiscontinuity(sharpbw=1)

    def test_nonpositive_h_raises(self):
        with pytest.raises(ValueError, match="h must be None or finite"):
            RegressionDiscontinuity(h=0.0)

    def test_alpha_bounds(self):
        with pytest.raises(ValueError, match="alpha"):
            RegressionDiscontinuity(alpha=1.5)

    def test_kernel_r_spellings_accepted(self):
        df = _df()
        a = RegressionDiscontinuity(kernel="tri").fit(df, "y", "x")
        b = RegressionDiscontinuity(kernel="triangular").fit(df, "y", "x")
        assert a.att == b.att
        assert a.kernel == "triangular"


class TestParamsPlumbing:
    def test_set_params_atomic_on_invalid(self):
        rd = RegressionDiscontinuity()
        with pytest.raises(ValueError):
            rd.set_params(kernel="uniform", alpha=7.0)
        # Dry-run failed -> NOTHING mutated, including the valid kernel.
        assert rd.kernel == "triangular"
        assert rd.alpha == 0.05

    def test_set_params_unknown_key_raises(self):
        with pytest.raises(ValueError, match="Unknown parameter"):
            RegressionDiscontinuity().set_params(bandwidth=1.0)

    def test_get_params_roundtrip_q_none(self):
        rd = RegressionDiscontinuity(q=None)
        clone = RegressionDiscontinuity(**rd.get_params())
        assert clone.get_params() == rd.get_params()
        assert clone.q is None

    def test_sklearn_clone(self):
        pytest.importorskip("sklearn")
        from sklearn.base import clone

        rd = RegressionDiscontinuity(cutoff=2.0, kernel="uniform", rho=2.0)
        cloned = clone(rd)
        assert cloned.get_params() == rd.get_params()

    def test_fit_leaves_estimator_stateless(self):
        rd = RegressionDiscontinuity()
        before = rd.get_params()
        rd.fit(_df(), "y", "x")
        assert rd.get_params() == before
        assert set(vars(rd).keys()) == set(before.keys())

    def test_repeat_fit_identical(self):
        rd = RegressionDiscontinuity()
        df = _df()
        r1 = rd.fit(df, "y", "x")
        r2 = rd.fit(df, "y", "x")
        assert r1.att == r2.att and r1.se == r2.se


class TestFitValidation:
    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="not found"):
            RegressionDiscontinuity().fit(_df(), "y", "score")

    def test_nan_rows_warn_and_drop(self):
        df = _df(100)
        df.loc[3, "y"] = np.nan
        df.loc[7, "x"] = np.nan
        with pytest.warns(UserWarning, match="Dropping 2 row"):
            r = RegressionDiscontinuity().fit(df, "y", "x")
        assert r.n_obs == 98
        assert r.n_dropped == 2

    def test_all_obs_one_side_raises(self):
        df = _df(100)
        df["x"] = np.abs(df["x"]) + 1.0
        with pytest.raises(ValueError, match="outside the observed"):
            RegressionDiscontinuity().fit(df, "y", "x")

    def test_cutoff_outside_support_raises(self):
        with pytest.raises(ValueError, match="outside the observed"):
            RegressionDiscontinuity(cutoff=5.0).fit(_df(), "y", "x")

    def test_b_without_h_warns_and_ignored(self):
        df = _df()
        with pytest.warns(UserWarning, match="b= was supplied without h="):
            r = RegressionDiscontinuity(b=0.5).fit(df, "y", "x")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = RegressionDiscontinuity().fit(df, "y", "x")
        assert r.att == ref.att
        assert r.b_left == ref.b_left

    def test_h_with_b_and_rho_warns_rho_wins(self):
        df = _df()
        with pytest.warns(UserWarning, match="rho takes"):
            r = RegressionDiscontinuity(h=0.5, b=0.9, rho=2.0).fit(df, "y", "x")
        assert r.b_left == pytest.approx(0.25)

    def test_rho_without_h_applies_to_selected_bandwidths(self):
        df = _df(500, seed=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = RegressionDiscontinuity().fit(df, "y", "x")
            r = RegressionDiscontinuity(rho=2.0).fit(df, "y", "x")
        assert r.h_left == base.h_left
        assert r.b_left == pytest.approx(base.h_left / 2.0)

    def test_manual_h_alone_sets_b_equal_h(self):
        r = RegressionDiscontinuity(h=0.4).fit(_df(), "y", "x")
        assert r.h_left == 0.4 and r.b_left == 0.4
        assert r.bwselect == "Manual"

    def test_n_below_20_warns_and_overrides_manual_h(self):
        # rdrobust.R:303-307: the full-range override runs AFTER manual-h
        # resolution and therefore overrides even a user-supplied h.
        df = _df(15, seed=1)
        with pytest.warns(UserWarning, match="entire sample"):
            r = RegressionDiscontinuity(h=0.1).fit(df, "y", "x")
        full = max(abs(df.x.min() - 0.0), abs(df.x.max() - 0.0))
        assert r.h_left == pytest.approx(full)
        assert r.b_left == pytest.approx(full)
        assert r.bwselect == "Manual"

    def test_x_equal_cutoff_assigned_treated_side(self):
        df = _df(200, seed=5)
        df.loc[0, "x"] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = RegressionDiscontinuity().fit(df, "y", "x")
        assert r.n_left + r.n_right == 200
        assert r.n_right == int(np.sum(df.x.values >= 0))

    def test_unsorted_input_matches_sorted(self):
        df = _df(300, seed=7)
        shuffled = df.sample(frac=1.0, random_state=11).reset_index(drop=True)
        a = RegressionDiscontinuity().fit(df, "y", "x")
        b = RegressionDiscontinuity().fit(shuffled, "y", "x")
        assert a.att == pytest.approx(b.att, rel=1e-12)
        assert a.se == pytest.approx(b.se, rel=1e-12)

    def test_int_dtype_running_var(self):
        rng = np.random.default_rng(9)
        x = rng.integers(-50, 50, 400)
        y = 0.02 * x + (x >= 0) + rng.standard_normal(400) * 0.3
        df = pd.DataFrame({"x": x, "y": y})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = RegressionDiscontinuity().fit(df, "y", "x")
        assert np.isfinite(r.att)


class TestResults:
    def test_canonical_identities_hold(self):
        r = RegressionDiscontinuity().fit(_df(500, seed=2), "y", "x")
        assert r.t_stat == pytest.approx(r.att / r.se, rel=1e-14)
        lo, hi = r.conf_int
        assert (lo + hi) / 2 == pytest.approx(r.att, rel=1e-12)
        assert r.se == r.se_robust

    def test_att_is_bias_corrected_not_conventional(self):
        r = RegressionDiscontinuity().fit(_df(500, seed=2), "y", "x")
        # The two estimates differ by the (nonzero) estimated bias.
        assert r.att != r.att_conventional

    def test_summary_contains_three_rows(self):
        r = RegressionDiscontinuity().fit(_df(), "y", "x")
        text = r.summary()
        for token in (
            "Conventional",
            "Bias-Corrected",
            "Robust",
            "att_conventional",
        ):
            assert token in text

    def test_to_dict_ci_split(self):
        r = RegressionDiscontinuity().fit(_df(), "y", "x")
        d = r.to_dict()
        assert d["conf_int_lower"] == r.conf_int[0]
        assert d["conf_int_upper"] == r.conf_int[1]
        assert d["conf_int_conventional_lower"] == r.conf_int_conventional[0]
        assert all(not isinstance(v, (np.floating, np.integer)) for v in d.values())

    def test_to_dataframe_single_row(self):
        r = RegressionDiscontinuity().fit(_df(), "y", "x")
        frame = r.to_dataframe()
        assert frame.shape[0] == 1
        assert frame.loc[0, "att"] == r.att

    def test_results_type(self):
        assert isinstance(
            RegressionDiscontinuity().fit(_df(), "y", "x"),
            RegressionDiscontinuityResults,
        )

    def test_config_echoes_reconstruct_fit(self):
        # Every constructor knob that affects fitting is echoed on the
        # results object (and in to_dict), so a saved result suffices to
        # reconstruct the fit configuration. h/b/rho echo RAW inputs
        # (resolved per-side bandwidths live in h_left/right, b_left/right).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = RegressionDiscontinuity(
                h=0.3, rho=1.5, bwcheck=5, bwrestrict=False, scaleregul=0.5
            ).fit(_df(), "y", "x")
        assert r.h_input == 0.3
        assert r.b_input is None
        assert r.rho_input == 1.5
        assert r.bwcheck == 5
        assert r.bwrestrict is False
        assert r.scaleregul == 0.5
        assert r.bwselect == "Manual"  # resolved label (manual h supplied)
        assert r.b_left == pytest.approx(0.3 / 1.5)  # rho applied
        d = r.to_dict()
        for key in (
            "h_input",
            "b_input",
            "rho_input",
            "bwcheck",
            "bwrestrict",
            "scaleregul",
        ):
            assert key in d
        assert d["b_input"] is None
        assert d["rho_input"] == 1.5

    def test_config_echoes_data_driven_defaults(self):
        r = RegressionDiscontinuity().fit(_df(), "y", "x")
        assert r.h_input is None and r.b_input is None and r.rho_input is None
        assert r.bwcheck is None
        assert r.bwrestrict is True
        assert r.scaleregul == 1.0
        assert r.bwselect == "mserd"


class TestAliasAndExports:
    def test_alias_rdd_identity(self):
        assert RDD is RegressionDiscontinuity

    def test_all_exports(self):
        for name in ("RegressionDiscontinuity", "RegressionDiscontinuityResults", "RDD"):
            assert name in diff_diff.__all__
            assert hasattr(diff_diff, name)


def _fuzzy_df(n=1200, seed=5):
    # Strong first stage (0.15 -> 0.85 take-up at n=1200): the weak-ID
    # warning must not fire on this fixture, keeping API tests
    # warning-clean.
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    t = (rng.uniform(size=n) < np.where(x >= 0, 0.85, 0.15)).astype(float)
    y = 0.5 * x + 1.0 * t + rng.standard_normal(n) * 0.2
    return pd.DataFrame({"x": x, "y": y, "t": t})


class TestFuzzyAPI:
    def test_missing_treatment_col_raises(self):
        with pytest.raises(ValueError, match="not found"):
            RegressionDiscontinuity().fit(_fuzzy_df(), "y", "x", takeup="takeup")

    def test_nan_in_treatment_counted_in_drop(self):
        df = _fuzzy_df(200)
        df.loc[3, "t"] = np.nan
        df.loc[7, "y"] = np.nan
        with pytest.warns(UserWarning, match="Dropping 2 row"):
            r = RegressionDiscontinuity().fit(df, "y", "x", takeup="t")
        assert r.n_obs == 198
        assert r.n_dropped == 2

    def test_estimand_echo(self):
        df = _fuzzy_df()
        sharp = RegressionDiscontinuity().fit(df, "y", "x")
        fz = RegressionDiscontinuity().fit(df, "y", "x", takeup="t")
        assert sharp.estimand == "sharp (ATE at the cutoff)"
        assert fz.estimand == "fuzzy (LATE for compliers at the cutoff)"
        assert sharp.takeup is None
        assert fz.takeup == "t"

    def test_estimand_label_non_binary_takeup(self):
        # Dose take-up is accepted (R's fuzzy= semantics) but must NOT be
        # labeled a complier LATE - the label is data-dependent so it
        # never overclaims what att measures.
        df = _fuzzy_df(400)
        rng = np.random.default_rng(6)
        df["dose"] = df["t"] * rng.uniform(0.5, 2.0, size=len(df))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = RegressionDiscontinuity().fit(df, "y", "x", takeup="dose")
        assert r.estimand == "fuzzy (local Wald ratio at the cutoff; non-binary take-up)"
        assert r.first_stage is not None

    def test_first_stage_fields_none_on_sharp(self):
        r = RegressionDiscontinuity().fit(_fuzzy_df(), "y", "x")
        for name in (
            "first_stage",
            "first_stage_se",
            "first_stage_t_stat",
            "first_stage_p_value",
            "first_stage_conf_int",
            "first_stage_conventional",
            "first_stage_se_conventional",
            "first_stage_t_stat_conventional",
            "first_stage_p_value_conventional",
            "first_stage_conf_int_conventional",
            "first_stage_t_stat_bias_corrected",
            "first_stage_p_value_bias_corrected",
            "first_stage_conf_int_bias_corrected",
            "beta_t_p_left",
            "beta_t_p_right",
        ):
            assert getattr(r, name) is None, name
        d = r.to_dict()
        assert d["first_stage"] is None
        assert d["first_stage_conf_int_lower"] is None  # None-safe CI split

    def test_first_stage_populated_and_coherent_on_fuzzy(self):
        r = RegressionDiscontinuity().fit(_fuzzy_df(), "y", "x", takeup="t")
        assert r.first_stage is not None and r.first_stage_se is not None
        assert r.first_stage_t_stat == pytest.approx(r.first_stage / r.first_stage_se, rel=1e-14)
        lo, hi = r.first_stage_conf_int
        assert (lo + hi) / 2 == pytest.approx(r.first_stage, rel=1e-12)
        d = r.to_dict()
        assert d["first_stage_conf_int_lower"] == lo

    def test_sharpbw_on_sharp_fit_warns_and_ignored(self):
        df = _fuzzy_df()
        with pytest.warns(UserWarning, match="sharpbw has no effect"):
            r = RegressionDiscontinuity(sharpbw=True).fit(df, "y", "x")
        ref = RegressionDiscontinuity().fit(df, "y", "x")
        assert r.att == ref.att and r.h_left == ref.h_left

    def test_summary_first_stage_block_fuzzy_only(self):
        df = _fuzzy_df()
        fz = RegressionDiscontinuity().fit(df, "y", "x", takeup="t")
        sharp = RegressionDiscontinuity().fit(df, "y", "x")
        assert "First-stage estimates" in fz.summary()
        assert "Fuzzy Regression Discontinuity" in fz.summary()
        assert "First-stage estimates" not in sharp.summary()
        assert "Sharp Regression Discontinuity" in sharp.summary()
        assert "Estimand:" in sharp.summary()

    def test_canonical_identities_hold_on_fuzzy(self):
        r = RegressionDiscontinuity().fit(_fuzzy_df(), "y", "x", takeup="t")
        assert r.t_stat == pytest.approx(r.att / r.se, rel=1e-14)
        lo, hi = r.conf_int
        assert (lo + hi) / 2 == pytest.approx(r.att, rel=1e-12)
        assert r.se == r.se_robust

    def test_sharpbw_set_params_roundtrip(self):
        rd = RegressionDiscontinuity()
        rd.set_params(sharpbw=True)
        assert rd.sharpbw is True
        with pytest.raises(ValueError):
            rd.set_params(sharpbw="yes")
        assert rd.sharpbw is True  # transactional: unchanged after failure


class TestFuzzyFlatTakeupInPilotWindow:
    """Automatic bandwidths when take-up varies only away from the cutoff (#1451)."""

    @staticmethod
    def _df(seed, left=None, right=None):
        # Everyone within 1 of the cutoff has take-up `left` / `right`; None: as elsewhere
        rng = np.random.default_rng(seed)
        x = rng.uniform(-2, 2, 1200)
        t = rng.binomial(1, np.where(x < 0, 0.35, 0.65)).astype(float)
        if left is not None:
            t[(x < 0) & (x > -1)] = left
        if right is not None:
            t[(x >= 0) & (x < 1)] = right
        y = 2 * t + x + rng.normal(size=1200)
        return pd.DataFrame({"x": x, "t": t, "y": y, "z": rng.normal(size=1200)})

    # On main, seeds 2, 3 and 4 gave a ZeroDivisionError, a huge effect and a misleading error
    @pytest.mark.parametrize("seed", [2, 3, 4])
    @pytest.mark.parametrize("level", [0.0, 0.7, 1.0])
    @pytest.mark.parametrize("bwselect", ["mserd", "cercomb2"])
    def test_same_takeup_on_both_sides(self, seed, level, bwselect):
        rd = RegressionDiscontinuity(bwselect=bwselect)
        with pytest.raises(ValueError, match="does not vary near the cutoff.*no fuzzy effect"):
            rd.fit(self._df(seed, level, level), "y", "x", takeup="t")

    def test_covariates_and_units_of_the_running_variable(self):
        df = self._df(2, 1.0, 1.0)
        df["x"] *= 100
        with pytest.raises(ValueError, match="does not vary near the cutoff") as caught:
            RegressionDiscontinuity().fit(df, "y", "x", takeup="t", covariates=["z"])
        width = float(re.search(r"within ([\d.]+) of it", str(caught.value)).group(1))
        count = int(re.search(r"all (\d+) observations", str(caught.value)).group(1))
        assert 30 < width < 100
        assert count == pytest.approx((df["x"].abs() < width).sum(), abs=1)

    @pytest.mark.parametrize(
        "left, right, where",
        [
            (1.0, None, "on the left have take-up 1"),
            (None, 1.0, "on the right have take-up 1"),
            (0.0, None, "on the left have take-up 0"),
            (0.0, 1.0, "left have take-up 0 and .* right have take-up 1"),
        ],
    )
    def test_a_jump_from_a_flat_side_needs_sharpbw(self, left, right, where):
        df = self._df(4, left, right)
        with pytest.raises(ValueError, match=f"{where}.*sharpbw=True"):
            RegressionDiscontinuity().fit(df, "y", "x", takeup="t")
        result = RegressionDiscontinuity(sharpbw=True).fit(df, "y", "x", takeup="t")
        assert abs(result.att - 2) < 4 * result.se < 4


class TestFuzzyFlatTakeup:
    @staticmethod
    def _flat_df(level):
        df = _fuzzy_df()
        df.loc[df["x"].abs() < 0.375, "t"] = level
        df["z"] = np.random.default_rng(1).standard_normal(len(df))
        return df

    @pytest.mark.parametrize(
        "level, covariates", [(0.0, None), (1.0, None), (0.7, None), (1.0, ["z"])]
    )
    def test_same_takeup_near_cutoff_gives_no_ratio(self, level, covariates):
        rd = RegressionDiscontinuity(h=0.25, b=0.35)
        with pytest.warns(UserWarning, match="first-stage jump is exactly zero") as caught:
            r = rd.fit(self._flat_df(level), "y", "x", takeup="t", covariates=covariates)
        assert not [w for w in caught if w.category is RuntimeWarning]
        assert r.first_stage == 0.0
        assert r.first_stage_conventional == 0.0
        assert r.beta_t_p_left[0] == level and r.beta_t_p_right[0] == level
        assert not np.isfinite(r.att)
        assert not np.isfinite(r.att_conventional)
        for suffix in ("", "_conventional", "_bias_corrected"):
            assert_nan_inference(
                {
                    "se": r.se_conventional if suffix else r.se,
                    "t_stat": getattr(r, "t_stat" + suffix),
                    "p_value": getattr(r, "p_value" + suffix),
                    "conf_int": getattr(r, "conf_int" + suffix),
                }
            )

    def test_bias_window_with_variation_keeps_its_first_stage(self):
        # h sees only the flat take-up, b also reaches rows where it varies.
        rd = RegressionDiscontinuity(h=0.25, b=0.8)
        with pytest.warns(UserWarning, match="first-stage jump is exactly zero"):
            r = rd.fit(self._flat_df(1.0), "y", "x", takeup="t")
        assert r.first_stage_conventional == 0.0
        assert np.isfinite(r.first_stage) and abs(r.first_stage) > 0.01
        assert not np.isfinite(r.att)

    @staticmethod
    def _assert_no_first_stage_inference(r):
        assert r.first_stage_se == 0.0
        assert_nan_inference(
            {
                "se": np.nan,
                "t_stat": r.first_stage_t_stat,
                "p_value": r.first_stage_p_value,
                "conf_int": r.first_stage_conf_int,
            }
        )

    @pytest.mark.parametrize("below, above", [(0.3, 0.7), (0.1, 0.6), (0.2, 0.9), (0.0, 1.0)])
    def test_fixed_share_on_each_side_has_no_first_stage_se(self, below, above):
        df = _fuzzy_df()
        df["t"] = np.where(df["x"] >= 0, above, below)
        r = RegressionDiscontinuity(h=0.5, b=0.8).fit(df, "y", "x", takeup="t")
        assert r.first_stage == pytest.approx(above - below)
        self._assert_no_first_stage_inference(r)
        assert np.isfinite(r.att) and 0 < r.p_value < 1

    def test_zero_jump_without_a_standard_error_still_warns(self):
        # the same shares, in blocks, on both sides: the jump is only rounding error
        side = np.concatenate([a / 7 + np.linspace(0, 0.012, 5) for a in range(1, 7)])
        share = np.repeat([0.3, 0.3, 0.4, 0.9, 0.1, 0.3], 5)
        df = pd.DataFrame({"x": np.r_[-side, side], "t": np.r_[share, share]})
        df["y"] = df["x"] + np.random.default_rng(0).standard_normal(len(df))
        rd = RegressionDiscontinuity(h=1.0, b=1.0, kernel="epanechnikov", p=0, q=1)
        with pytest.warns(UserWarning, match="first.stage"):
            r = rd.fit(df, "y", "x", takeup="t")
        assert abs(r.first_stage_conventional) < 1e-12
        self._assert_no_first_stage_inference(r)

    @pytest.mark.parametrize("level", [0.0, 0.4])
    def test_zero_jump_warns_when_the_bias_window_has_one(self, level):
        side = np.arange(1, 101) / 100
        x = np.r_[-side, side]
        df = pd.DataFrame({"x": x, "t": level + 0.1 * abs(x) + 0.4 * (x > 0.4)})
        df["y"] = x + np.random.default_rng(0).standard_normal(200)
        with pytest.warns(UserWarning, match="first.stage"):
            r = RegressionDiscontinuity(h=0.4, b=0.8).fit(df, "y", "x", takeup="t")
        assert abs(r.first_stage_conventional) < 1e-12
        assert r.first_stage_conf_int[0] > 0 or r.first_stage_conf_int[1] < 0

    def test_takeup_outside_the_window_does_not_make_a_jump_weak(self):
        df = _fuzzy_df()
        df.loc[df["x"].idxmax(), "t"] = 1e13
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = RegressionDiscontinuity(h=0.3, b=0.5).fit(df, "y", "x", takeup="t")
        assert r.first_stage > 0.1

    @pytest.mark.parametrize("outer", [0.3, 0.7])
    def test_fixed_share_beyond_a_flat_window(self, outer):
        # groups of four equal take-ups: every row matches its three neighbors
        x = [s * (a + j / 128) for s in (-1, 1) for a in (0.125, 0.25, 0.75) for j in range(4)]
        df = pd.DataFrame({"x": x, "y": np.random.default_rng(0).standard_normal(24)})
        df["t"] = np.where(df["x"] > 0.5, outer, 1.0)
        rd = RegressionDiscontinuity(h=0.5, b=1.0, kernel="uniform", p=0, q=1)
        with pytest.warns(UserWarning, match="first-stage jump is exactly zero"):
            r = rd.fit(df, "y", "x", takeup="t")
        assert abs(r.first_stage) > 0.01
        self._assert_no_first_stage_inference(r)


def _covs_df(n=600, seed=8):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    zlong = 0.5 * x + rng.normal(size=n)
    zb = rng.binomial(1, 0.4, n).astype(float)
    y = 0.4 * x + 0.9 * (x >= 0) + 0.6 * zlong + 0.3 * zb + rng.standard_normal(n) * 0.2
    return pd.DataFrame({"x": x, "y": y, "zlong": zlong, "zb": zb})


class TestCovariatesAPI:
    def test_missing_covariate_col_raises(self):
        with pytest.raises(ValueError, match="not found"):
            RegressionDiscontinuity().fit(_covs_df(), "y", "x", covariates=["nope"])

    def test_bare_string_covariates_rejected(self):
        # A bare string would silently iterate characters.
        with pytest.raises(ValueError, match="list of column names"):
            RegressionDiscontinuity().fit(_covs_df(), "y", "x", covariates="zlong")

    def test_non_string_entry_rejected(self):
        with pytest.raises(ValueError, match="list of column names"):
            RegressionDiscontinuity().fit(_covs_df(), "y", "x", covariates=["zlong", 3])

    def test_generator_covariates_materialized_not_swallowed(self):
        # A generator must behave exactly like the equivalent list - the
        # validation pass must not consume it into a silent no-adjustment
        # fit (local-review P2).
        df = _covs_df()
        gen = (name for name in ["zlong", "zb"])
        r_gen = RegressionDiscontinuity().fit(df, "y", "x", covariates=gen)
        r_list = RegressionDiscontinuity().fit(df, "y", "x", covariates=["zlong", "zb"])
        assert r_gen.covariates == ["zlong", "zb"]
        assert r_gen.att == r_list.att and r_gen.se == r_list.se

    def test_duplicate_covariate_rejected(self):
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            RegressionDiscontinuity().fit(_covs_df(), "y", "x", covariates=["zlong", "zlong"])

    def test_collision_with_structural_columns_rejected(self):
        df = _covs_df()
        df["t"] = (df["x"] >= 0).astype(float)
        for clash in ("y", "x"):
            with pytest.raises(ValueError, match="collide"):
                RegressionDiscontinuity().fit(df, "y", "x", covariates=[clash])
        with pytest.raises(ValueError, match="collide"):
            RegressionDiscontinuity().fit(df, "y", "x", takeup="t", covariates=["t"])

    def test_echo_fields_adjusted_fit(self):
        df = _covs_df()
        r = RegressionDiscontinuity().fit(df, "y", "x", covariates=["zlong", "zb"])
        assert r.covariates == ["zlong", "zb"]  # as passed, not sorted
        assert r.covariates_dropped == []
        assert r.covs_drop is True
        assert set(r.covariate_coefficients) == {"zlong", "zb"}
        assert all(np.isfinite(v) for v in r.covariate_coefficients.values())
        assert r.first_stage_covariate_coefficients is None  # sharp fit
        # estimand label NEVER changes under adjustment
        assert r.estimand == "sharp (ATE at the cutoff)"

    def test_echo_fields_unadjusted_fit_none_safe(self):
        r = RegressionDiscontinuity().fit(_covs_df(), "y", "x")
        assert r.covariates is None
        assert r.covariates_dropped is None
        assert r.covariate_coefficients is None
        assert r.first_stage_covariate_coefficients is None
        d = r.to_dict()
        assert d["covariates"] is None
        assert d["covariate_coefficients"] is None
        assert d["covs_drop"] is True

    def test_to_dict_adjusted(self):
        r = RegressionDiscontinuity().fit(_covs_df(), "y", "x", covariates=["zlong"])
        d = r.to_dict()
        assert d["covariates"] == ["zlong"]
        assert d["covariates_dropped"] == []
        assert set(d["covariate_coefficients"]) == {"zlong"}

    def test_summary_covariate_lines_only_when_adjusted(self):
        df = _covs_df()
        plain = RegressionDiscontinuity().fit(df, "y", "x").summary()
        adj = RegressionDiscontinuity().fit(df, "y", "x", covariates=["zlong", "zb"]).summary()
        assert "Covariate-adjusted" not in plain
        assert "Covariates" not in plain
        assert "Covariate-adjusted Sharp" in adj
        assert "Covariates (2): zlong, zb" in adj

    def test_canonical_identities_on_adjusted_fit(self):
        r = RegressionDiscontinuity().fit(_covs_df(), "y", "x", covariates=["zlong", "zb"])
        assert r.t_stat == pytest.approx(r.att / r.se, rel=1e-14)
        mid = 0.5 * (r.conf_int[0] + r.conf_int[1])
        assert mid == pytest.approx(r.att, rel=1e-12)

    def test_covs_drop_strict_bool(self):
        with pytest.raises(ValueError, match="covs_drop must be a bool"):
            RegressionDiscontinuity(covs_drop=1)
        with pytest.raises(ValueError, match="covs_drop must be a bool"):
            RegressionDiscontinuity(covs_drop="yes")

    def test_covs_drop_set_params_roundtrip(self):
        est = RegressionDiscontinuity()
        assert est.get_params()["covs_drop"] is True
        est.set_params(covs_drop=False)
        assert est.get_params()["covs_drop"] is False
        with pytest.raises(ValueError, match="covs_drop must be a bool"):
            est.set_params(covs_drop="no")
        # failed set_params must not have mutated
        assert est.get_params()["covs_drop"] is False
