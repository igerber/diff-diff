"""Tests for the LPDiD (Local Projections DiD) estimator.

Validation strategy (B1, pure-Python, no R required):

- ``TestLPDiDAPI`` / ``TestLPDiDEdgeCases``: parameter validation, idempotence,
  NaN-consistent inference, absorbing-path enforcement.
- ``TestLPDiDFormula``: small hand-built panels with analytically-known
  coefficients (true effect derivable by hand).
- ``TestLPDiDMethodology``: DGP-recovery on panels with a known dynamic effect
  path, plus the clean-control / weighting properties.
- ``TestLPDiDCrossEstimator``: the equivalences proved in Dube, Girardi, Jordà &
  Taylor (2025), validated against estimators already in the library
  (point estimates only; SEs are anchored separately by the B2 R-parity layer).

External R-parity (authors' ``danielegirardi/lpdid`` + ``alexCardazzi/lpdid``)
will live in ``tests/test_methodology_lpdid.py`` (added in PR-B2).
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diff_diff.results_base import EVENT_STUDY_SCHEMA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _dgp_utils import make_lpdid_panel  # noqa: E402
from legacy_surface import es_dict  # noqa: E402

from diff_diff import (  # noqa: E402
    CallawaySantAnna,
    ImputationDiD,
    LPDiD,
    LPDiDResults,
)
from tests.conftest import assert_nan_inference  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _make_linear_panel(units):
    """Build a panel from per-unit specs (treat_start=99 => never-treated)."""
    rows = []
    for spec in units:
        for time in spec["times"]:
            rows.append(
                {
                    "unit": spec["unit"],
                    "time": time,
                    "y": spec["y"][time],
                    "treat": int(time >= spec["treat_start"]),
                    **{
                        k: v
                        for k, v in spec.items()
                        if k not in {"unit", "times", "y", "treat_start"}
                    },
                }
            )
    return pd.DataFrame(rows)


def _event_coef(res, horizon=0):
    es = res.event_study
    return es.loc[es["horizon"] == horizon, "coefficient"].iloc[0]


def _event_row(res, horizon=0):
    es = res.event_study
    return es.loc[es["horizon"] == horizon].iloc[0]


# ===========================================================================
# API / validation
# ===========================================================================
class TestLPDiDAPI:
    def test_get_params_round_trip(self):
        est = LPDiD(pre_window=4, post_window=6, reweight=True, no_composition=True)
        params = est.get_params()
        assert params["pre_window"] == 4
        assert params["post_window"] == 6
        assert params["reweight"] is True
        assert params["no_composition"] is True

    def test_set_params_updates_attributes(self):
        est = LPDiD()
        returned = est.set_params(pre_window=5, control_group="never_treated")
        assert returned is est
        assert est.pre_window == 5
        assert est.control_group == "never_treated"

    def test_rejects_invalid_control_group(self):
        with pytest.raises(ValueError, match="control_group"):
            LPDiD(control_group="bad")

    def test_rejects_invalid_rank_deficient_action(self):
        with pytest.raises(ValueError, match="rank_deficient_action"):
            LPDiD(rank_deficient_action="bad")

    def test_rejects_invalid_pmd_value(self):
        with pytest.raises(ValueError, match="pmd"):
            LPDiD(pmd="bad")

    def test_rejects_negative_window(self):
        with pytest.raises(ValueError, match="pre_window"):
            LPDiD(pre_window=-1)
        with pytest.raises(ValueError, match="post_window"):
            LPDiD(post_window=-2)
        with pytest.raises(ValueError, match="pre_window"):
            LPDiD(pre_window=True)  # bool is not a valid int window

    def test_rejects_invalid_alpha(self):
        for bad in (0.0, 1.0, 1.5, -0.1, True):
            with pytest.raises(ValueError, match="alpha"):
                LPDiD(alpha=bad)

    def test_rejects_non_numeric_time(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": ["a", "b", "a", "b"],
                "y": [1.0, 2, 1, 1],
                "treat": [0, 1, 0, 0],
            }
        )
        with pytest.raises(TypeError, match="label column 'time'.*IC-13"):
            LPDiD().fit(df, outcome="y", unit="unit", time="time", treatment="treat")

    def test_rejects_irregular_time_grid(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2],
                "time": [2000, 2002, 2004] * 2,  # spacing 2, not 1
                "y": [1.0, 2, 3, 1, 1, 1],
                "treat": [0, 1, 1, 0, 0, 0],
            }
        )
        with pytest.raises(ValueError, match="integer-spaced"):
            LPDiD(pre_window=1, post_window=1).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat"
            )

    def test_rejects_string_covariates(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [0, 1, 0, 1],
                "y": [1.0, 2, 1, 1],
                "treat": [0, 1, 0, 0],
                "x": [1.0, 2, 3, 4],
            }
        )
        with pytest.raises(ValueError, match="covariates must be a list"):
            LPDiD().fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", covariates="x"
            )

    def test_rejects_reserved_internal_column_names(self):
        # a covariate/absorb colliding with an LPDiD working column (e.g. "_entry")
        # must be rejected, not silently overwrite the internal column.
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [0, 1, 0, 1],
                "y": [1.0, 2, 1, 1],
                "treat": [0, 1, 0, 0],
                "_entry": [0.0, 0.0, 0.0, 0.0],
            }
        )
        with pytest.raises(ValueError, match="reserved"):
            LPDiD().fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", covariates=["_entry"]
            )

    def test_rejects_missing_cluster_labels(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2],
                "time": [0, 1, 2] * 2,
                "y": [1.0, 3, 5, 1, 1, 1],
                "treat": [0, 1, 1, 0, 0, 0],
                "cl": [1, 1, 1, np.nan, 2, 2],
            }
        )
        with pytest.raises(ValueError, match="missing values"):
            LPDiD(pre_window=1, post_window=1, cluster="cl").fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
            )

    def test_set_params_rejects_unknown_key(self):
        with pytest.raises(ValueError, match="Unknown parameter"):
            LPDiD().set_params(nonexistent_param=1)

    def test_set_params_is_transactional(self):
        # An invalid update must roll back ALL fields (snapshot + restore).
        est = LPDiD(pre_window=2)
        with pytest.raises(ValueError, match="control_group"):
            est.set_params(pre_window=7, control_group="bad")
        assert est.pre_window == 2  # rolled back, not left at 7

    def test_requires_core_columns(self):
        df = pd.DataFrame({"y": [1.0], "id": [1], "t": [0]})
        with pytest.raises(ValueError, match="Missing columns"):
            LPDiD().fit(df, outcome="y", unit="id", time="t", treatment="treat")

    def test_rejects_only_event_and_only_pooled_together(self):
        df = pd.DataFrame({"y": [1.0], "id": [1], "t": [0], "treat": [0]})
        with pytest.raises(ValueError, match="only_event"):
            LPDiD().fit(
                df,
                outcome="y",
                unit="id",
                time="t",
                treatment="treat",
                only_event=True,
                only_pooled=True,
            )

    def test_rejects_non_numeric_treatment_values(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [0, 1, 0, 1],
                "y": [1, 2, 1, 1],
                "treat": [0, "treated", 0, 0],
            }
        )
        with pytest.raises(ValueError, match="binary numeric"):
            LPDiD().fit(df, outcome="y", unit="unit", time="time", treatment="treat")

    def test_rejects_non_binary_treatment_values(self):
        df = pd.DataFrame(
            {"unit": [1, 1, 2, 2], "time": [0, 1, 0, 1], "y": [1, 2, 1, 1], "treat": [0, 2, 0, 0]}
        )
        with pytest.raises(ValueError, match="binary numeric"):
            LPDiD().fit(df, outcome="y", unit="unit", time="time", treatment="treat")

    def test_event_dataframe_contains_reference_and_requested_horizons(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "time": [0, 1, 2] * 3,
                "y": [1, 2, 4, 1, 1, 1, 2, 2, 2],
                "treat": [0, 1, 1, 0, 0, 0, 0, 0, 0],
            }
        )
        res = LPDiD(pre_window=2, post_window=1).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        assert list(res.event_study["horizon"]) == [-2, -1, 0, 1]

    def test_pooled_dataframe_has_pre_and_post_rows(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 1, 2, 2, 2, 2],
                "time": [0, 1, 2, 3] * 2,
                "y": [1, 2, 4, 6, 1, 1, 1, 1],
                "treat": [0, 0, 1, 1, 0, 0, 0, 0],
            }
        )
        res = LPDiD(pre_window=2, post_window=1).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        assert set(res.pooled["window"]) == {"pre", "post"}

    def test_rejects_pooled_horizon_outside_supported_window(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2],
                "time": [0, 1, 2, 0, 1, 2],
                "y": [1, 3, 5, 1, 1, 1],
                "treat": [0, 1, 1, 0, 0, 0],
            }
        )
        with pytest.raises(ValueError, match="outside the supported pre window"):
            LPDiD(pre_window=2, post_window=1).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", pre_pooled=(-3, -1)
            )

    def test_results_to_dataframe_and_repr(self):
        # 4.0 (M-093 8b): level="event_study" is the unified EVENT_STUDY_SCHEMA
        # frame built from the native per-horizon frame (horizon -1 = reference).
        df = pd.DataFrame(
            {
                "horizon": [-1, 0],
                "coefficient": [0.0, 1.0],
                "se": [np.nan, 0.1],
                "t_stat": [np.nan, 10.0],
                "p_value": [np.nan, 0.0],
                "conf_low": [np.nan, 0.8],
                "conf_high": [np.nan, 1.2],
                "n_obs": [np.nan, 10],
            }
        )
        results = LPDiDResults(
            event_study=df,
            pooled=None,
            n_obs=10,
            n_treated_units=4,
            n_control_units=6,
            pre_window=2,
            post_window=0,
            control_group="clean",
            reweight=False,
            no_composition=False,
            pmd=None,
        )
        out = results.to_dataframe(level="event_study")
        assert list(out.columns) == list(EVENT_STUDY_SCHEMA)
        assert out["event_time"].tolist() == [-1, 0]
        assert out["is_reference"].tolist() == [True, False]
        assert out["att"].tolist()[1] == 1.0
        with pytest.raises(ValueError, match="not computed"):
            results.to_dataframe(level="pooled")
        with pytest.raises(ValueError, match="level must be"):
            results.to_dataframe(level="bad")
        assert "LPDiDResults" in repr(results)
        absent = LPDiDResults(
            event_study=None,
            pooled=None,
            n_obs=10,
            n_treated_units=4,
            n_control_units=6,
            pre_window=2,
            post_window=0,
            control_group="clean",
            reweight=False,
            no_composition=False,
            pmd=None,
        )
        with pytest.raises(ValueError, match="event_study dataframe was not computed"):
            absent.to_dataframe(level="event_study")

    def test_results_summary_and_to_dict_run(self):
        df = make_lpdid_panel(cohorts=(4,), n_per_cohort=15, n_never=15, n_periods=8, seed=11)
        res = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        assert isinstance(res.summary(), str)
        assert "Local Projections DiD" in res.summary()
        d = res.to_dict()
        assert d["inference_method"] == "cluster_robust"
        assert d["cluster_name"] == "unit"
        assert np.isfinite(d["att"])

    def test_clears_fitted_state_after_failed_refit(self):
        good = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2],
                "time": [0, 1, 2, 0, 1, 2],
                "y": [1, 3, 5, 1, 1, 1],
                "treat": [0, 1, 1, 0, 0, 0],
            }
        )
        bad = good.copy()
        bad["treat"] = [0, "bad", 1, 0, 0, 0]
        est = LPDiD(pre_window=2, post_window=1)
        est.fit(good, outcome="y", unit="unit", time="time", treatment="treat", only_event=True)
        with pytest.raises(ValueError, match="binary numeric"):
            est.fit(bad, outcome="y", unit="unit", time="time", treatment="treat")
        assert est.is_fitted_ is False
        assert est.results_ is None

    def test_fit_is_idempotent_on_config(self):
        # Re-fitting with the same config must give identical results (fit
        # writes no config-mutating state).
        df = make_lpdid_panel(cohorts=(4,), n_per_cohort=12, n_never=12, n_periods=8, seed=7)
        est = LPDiD(pre_window=2, post_window=2)
        r1 = est.fit(df, outcome="y", unit="unit", time="time", treatment="treat")
        params_after = est.get_params()
        r2 = est.fit(df, outcome="y", unit="unit", time="time", treatment="treat")
        assert est.get_params() == params_after
        pd.testing.assert_frame_equal(r1.event_study, r2.event_study)


# ===========================================================================
# Analytical closed-form coefficients (true effect derivable by hand)
# ===========================================================================
class TestLPDiDFormula:
    def test_event_estimation_controls_for_calendar_time(self):
        df = pd.DataFrame(
            {
                "unit": ["c1"] * 3
                + ["c2"] * 3
                + ["t1"] * 3
                + ["t2a"] * 3
                + ["t2b"] * 3
                + ["t2c"] * 3,
                "time": [0, 1, 2] * 6,
                "y": [0, 0, 100, 0, 0, 100, 0, 5, 105, 0, 0, 105, 0, 0, 105, 0, 0, 105],
                "treat": [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
            }
        )
        res = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        assert _event_coef(res, 0) == pytest.approx(5.0, abs=1e-8)

    def test_pmd_max_uses_mean_of_all_available_pre_periods(self):
        df = _make_linear_panel(
            [
                {
                    "unit": "t1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 3,
                    "y": {0: 0, 1: 2, 2: 4, 3: 6},
                },
                {
                    "unit": "t2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 3,
                    "y": {0: 0, 1: 2, 2: 4, 3: 6},
                },
                {
                    "unit": "c1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 1, 2: 2, 3: 3},
                },
                {
                    "unit": "c2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 1, 2: 2, 3: 3},
                },
            ]
        )
        standard = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        pmd_max = LPDiD(pre_window=2, post_window=0, pmd="max").fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        assert _event_coef(standard) == pytest.approx(1.0, abs=1e-8)
        assert _event_coef(pmd_max) == pytest.approx(2.0, abs=1e-8)

    def test_pmd_integer_uses_last_k_pre_periods(self):
        df = _make_linear_panel(
            [
                {
                    "unit": "t1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 3,
                    "y": {0: 0, 1: 2, 2: 4, 3: 6},
                },
                {
                    "unit": "t2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 3,
                    "y": {0: 0, 1: 2, 2: 4, 3: 6},
                },
                {
                    "unit": "c1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 1, 2: 2, 3: 3},
                },
                {
                    "unit": "c2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 1, 2: 2, 3: 3},
                },
            ]
        )
        pmd_two = LPDiD(pre_window=2, post_window=0, pmd=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        assert _event_coef(pmd_two) == pytest.approx(1.5, abs=1e-8)

    def test_covariates_and_absorb_remove_confounding_bias(self):
        df = _make_linear_panel(
            [
                {
                    "unit": "tA1",
                    "times": [0, 1, 2],
                    "treat_start": 1,
                    "y": {0: 0, 1: 6, 2: 12},
                    "x1": 2,
                    "region": "A",
                },
                {
                    "unit": "tA2",
                    "times": [0, 1, 2],
                    "treat_start": 1,
                    "y": {0: 0, 1: 5, 2: 10},
                    "x1": 1,
                    "region": "A",
                },
                {
                    "unit": "tB1",
                    "times": [0, 1, 2],
                    "treat_start": 1,
                    "y": {0: 0, 1: -1, 2: -2},
                    "x1": 1,
                    "region": "B",
                },
                {
                    "unit": "cA1",
                    "times": [0, 1, 2],
                    "treat_start": 99,
                    "y": {0: 0, 1: 4, 2: 8},
                    "x1": 0,
                    "region": "A",
                },
                {
                    "unit": "cB1",
                    "times": [0, 1, 2],
                    "treat_start": 99,
                    "y": {0: 0, 1: -1, 2: -2},
                    "x1": 1,
                    "region": "B",
                },
                {
                    "unit": "cB2",
                    "times": [0, 1, 2],
                    "treat_start": 99,
                    "y": {0: 0, 1: -2, 2: -4},
                    "x1": 0,
                    "region": "B",
                },
            ]
        )
        uncontrolled = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        controlled = LPDiD(pre_window=2, post_window=0).fit(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            covariates=["x1"],
            absorb=["region"],
            only_event=True,
        )
        assert _event_coef(uncontrolled) > 2.5
        assert abs(_event_coef(controlled)) < 1e-8

    def test_ylags_remove_lagged_outcome_bias(self):
        df = _make_linear_panel(
            [
                {
                    "unit": "t1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 2,
                    "y": {0: 8, 1: 4, 2: 2, 3: 1},
                },
                {
                    "unit": "t2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 2,
                    "y": {0: 6, 1: 3, 2: 1.5, 3: 0.75},
                },
                {
                    "unit": "c1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 4, 1: 2, 2: 1, 3: 0.5},
                },
                {
                    "unit": "c2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 2, 1: 1, 2: 0.5, 3: 0.25},
                },
            ]
        )
        uncontrolled = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        with_ylag = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", ylags=1, only_event=True
        )
        assert _event_coef(uncontrolled) < -0.5
        assert abs(_event_coef(with_ylag)) < 1e-8

    def test_dylags_remove_lagged_difference_bias(self):
        df = _make_linear_panel(
            [
                {
                    "unit": "t1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 3,
                    "y": {0: 0, 1: 0, 2: 4, 3: 8},
                },
                {
                    "unit": "t2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 3,
                    "y": {0: 0, 1: 0, 2: 3, 3: 6},
                },
                {
                    "unit": "c1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 0, 2: 2, 3: 4},
                },
                {
                    "unit": "c2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 0, 2: 1, 3: 2},
                },
            ]
        )
        uncontrolled = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        with_dylag = LPDiD(pre_window=2, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", dylags=1, only_event=True
        )
        assert _event_coef(uncontrolled) > 1.5
        assert abs(_event_coef(with_dylag)) < 1e-8


# ===========================================================================
# DGP recovery + methodological properties
# ===========================================================================
class TestLPDiDMethodology:
    def test_single_cohort_exact_dynamic_recovery(self):
        # Noiseless single-cohort DGP: LP-DiD recovers tau_h = 1 + 0.5h exactly,
        # and pre-treatment placebos are zero.
        df = make_lpdid_panel(
            cohorts=(5,),
            n_per_cohort=20,
            n_never=20,
            n_periods=12,
            tau=lambda k: 1.0 + 0.5 * k,
            unit_fe_sd=0.0,
            error_sd=0.0,
            heterogeneous=False,
            seed=1,
        )
        res = LPDiD(pre_window=3, post_window=4).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        for h in range(0, 5):
            assert _event_coef(res, h) == pytest.approx(1.0 + 0.5 * h, abs=1e-8)
        for h in (-3, -2):
            assert _event_coef(res, h) == pytest.approx(0.0, abs=1e-8)

    def test_clean_control_rule_defeats_already_treated_contamination(self):
        # An early cohort with a large ongoing effect would bias a naive
        # long-difference that used it as a control; LP-DiD's clean-control
        # restriction excludes it and recovers the late cohort's true effect.
        df = make_lpdid_panel(
            cohorts=(2, 8),
            n_per_cohort=25,
            n_never=25,
            n_periods=12,
            tau=lambda k: 5.0,
            unit_fe_sd=0.0,
            error_sd=0.0,
            heterogeneous=False,
            seed=2,
        )
        res = LPDiD(pre_window=2, post_window=1).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        # Homogeneous effect 5.0 across cohorts -> h=0 effect is exactly 5.0.
        assert _event_coef(res, 0) == pytest.approx(5.0, abs=1e-8)

    def test_pooled_post_equals_mean_of_event_study(self):
        df = make_lpdid_panel(
            cohorts=(5,),
            n_per_cohort=20,
            n_never=20,
            n_periods=12,
            tau=lambda k: 1.0 + 0.5 * k,
            unit_fe_sd=0.0,
            error_sd=0.0,
            heterogeneous=False,
            seed=3,
        )
        res = LPDiD(pre_window=2, post_window=3).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        es = res.event_study
        post_mean = es.loc[es["horizon"].between(0, 3), "coefficient"].mean()
        post_pooled = res.pooled.loc[res.pooled["window"] == "post", "coefficient"].iloc[0]
        assert post_pooled == pytest.approx(post_mean, abs=1e-8)

    def test_variance_and_equal_weighting_differ_under_heterogeneity(self):
        # With heterogeneous cohort effects and unequal cohort sizes, the
        # variance-weighted (default) and equally-weighted (reweight) ATTs differ.
        df = make_lpdid_panel(
            cohorts=(4, 8), n_per_cohort=20, n_never=20, n_periods=12, heterogeneous=True, seed=4
        )
        vw = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        ew = LPDiD(pre_window=2, post_window=2, reweight=True).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        assert _event_coef(vw, 2) != pytest.approx(_event_coef(ew, 2), abs=1e-6)

    def test_cluster_se_finite_and_nan_consistent(self):
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=20, n_never=20, n_periods=10, seed=5)
        res = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        row0 = _event_row(res, 0)
        assert np.isfinite(row0["se"]) and row0["se"] > 0
        assert np.isfinite(row0["t_stat"]) and np.isfinite(row0["conf_low"])

    def test_single_cluster_yields_nan_inference(self):
        # All obs in one cluster -> cluster vcov undefined -> NaN-consistent.
        df = make_lpdid_panel(cohorts=(2,), n_per_cohort=4, n_never=4, n_periods=4, seed=6)
        df["only"] = 1
        res = LPDiD(pre_window=1, post_window=1, cluster="only").fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        row0 = _event_row(res, 0)
        for col in ("se", "t_stat", "p_value", "conf_low", "conf_high"):
            assert pd.isna(row0[col])


# ===========================================================================
# Cross-estimator equivalences proved in Dube et al. (2025)
# ===========================================================================
class TestLPDiDCrossEstimator:
    def test_ce1_2x2_h0_equals_first_difference_did(self):
        # 2 periods, treated-at-1 vs never: LP-DiD h=0 == the closed-form 2x2
        # DiD = mean(dy | treated) - mean(dy | control)  [paper Appendix A.1].
        df = make_lpdid_panel(
            cohorts=(1,),
            n_per_cohort=60,
            n_never=60,
            n_periods=2,
            tau=lambda k: 3.0,
            heterogeneous=False,
            seed=10,
        )
        lp = LPDiD(pre_window=1, post_window=0).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        wide = df.pivot(index="unit", columns="time", values="y")
        dy = wide[1] - wide[0]
        treated_units = df.loc[df["first_treat"] == 1, "unit"].unique()
        is_t = wide.index.isin(treated_units)
        did_2x2 = dy[is_t].mean() - dy[~is_t].mean()
        assert _event_coef(lp, 0) == pytest.approx(did_2x2, abs=1e-9)

    def test_ce2_reweighted_equals_callaway_santanna(self):
        # Reweighted LP-DiD == Callaway-Sant'Anna event-study effects
        # [paper Section 3.7]. Match CS to LP-DiD's not-yet-treated controls.
        df = make_lpdid_panel(cohorts=(5, 8), n_per_cohort=25, n_never=30, n_periods=12, seed=21)
        lp = LPDiD(pre_window=3, post_window=3, reweight=True).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        cs = CallawaySantAnna(control_group="not_yet_treated").fit(
            df,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        cs_es = es_dict(cs)
        for h in range(0, 4):
            assert _event_coef(lp, h) == pytest.approx(cs_es[h]["effect"], abs=1e-9)

    def test_ce3_pmd_single_cohort_equals_bjs_imputation(self):
        # PMD LP-DiD (k=t-1, "max") with a SINGLE treated cohort == BJS
        # imputation [paper Section 3.4, footnotes 10-11; only single-cohort
        # is an exact equality, multi-cohort is only "very similar"].
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=40, n_never=40, n_periods=12, seed=31)
        assert df.loc[np.isfinite(df["first_treat"]), "first_treat"].nunique() == 1
        lp = LPDiD(pre_window=3, post_window=3, pmd="max").fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        bjs = ImputationDiD().fit(
            df,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        bjs_es = es_dict(bjs)
        for h in range(0, 4):
            assert _event_coef(lp, h) == pytest.approx(bjs_es[h]["effect"], abs=1e-6)

    # CE-4 (variance-weighted LP-DiD == stacked regression) is intentionally
    # omitted: the paper's equivalence is to the Cengiz et al. (2019) stacking
    # scheme, whereas diff-diff's `StackedDiD` implements Wing, Freedman &
    # Hollingsworth (2024) with Q-weights — a different (corrected) scheme that
    # does not numerically coincide. See REGISTRY `## LPDiD`.


# ===========================================================================
# Edge cases
# ===========================================================================
class TestLPDiDEdgeCases:
    def test_rejects_non_absorbing_treatment(self):
        # Treatment that turns off must raise on the DEFAULT (absorbing) path; a
        # non_absorbing mode must accept the same panel (Phase C).
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2],
                "time": [0, 1, 2, 0, 1, 2],
                "y": [1.0, 2, 3, 1, 1, 1],
                "treat": [0, 1, 0, 0, 0, 0],
            }
        )
        with pytest.raises(ValueError, match="absorbing"):
            LPDiD(pre_window=1, post_window=1).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat"
            )
        # first_entry / effect_stabilization accept non-absorbing input (no raise).
        for mode_kw in (
            {"non_absorbing": "first_entry"},
            {"non_absorbing": "effect_stabilization", "stabilization_window": 1},
        ):
            LPDiD(pre_window=1, post_window=1, **mode_kw).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
            )

    def test_no_composition_drops_controls(self):
        df = _make_linear_panel(
            [
                {
                    "unit": "t1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 1,
                    "y": {0: 0, 1: 1, 2: 2, 3: 3},
                },
                {
                    "unit": "t2",
                    "times": [0, 1, 2, 3],
                    "treat_start": 2,
                    "y": {0: 0, 1: 0, 2: 2, 3: 4},
                },
                {
                    "unit": "c1",
                    "times": [0, 1, 2, 3],
                    "treat_start": 99,
                    "y": {0: 0, 1: 0, 2: 0, 3: 0},
                },
            ]
        )
        unrestricted = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        common = LPDiD(pre_window=2, post_window=2, no_composition=True).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        u0 = unrestricted.event_study.loc[unrestricted.event_study["horizon"] == 0, "n_obs"].iloc[0]
        c0 = common.event_study.loc[common.event_study["horizon"] == 0, "n_obs"].iloc[0]
        assert c0 < u0


class TestLPDiDUnbalanced:
    """Unbalanced-panel correctness (review round 1: reweight denominators, RA
    identification, no_composition all computed from the realized sample)."""

    def _unbalanced(self):
        df = make_lpdid_panel(cohorts=(5, 8), n_per_cohort=25, n_never=30, n_periods=12, seed=21)
        drop = (
            (df["first_treat"] == np.inf) & (df["time"].isin([9, 10, 11])) & (df["unit"] % 3 == 0)
        )
        return df.loc[~drop].reset_index(drop=True)

    def test_reweight_matches_cs_on_unbalanced(self):
        # Equal-weighting denominators must come from the realized (post-drop)
        # sample, else the Callaway-Sant'Anna equivalence breaks on missing rows.
        ub = self._unbalanced()
        lp = LPDiD(pre_window=3, post_window=3, reweight=True).fit(
            ub, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        cs = CallawaySantAnna(control_group="not_yet_treated").fit(
            ub,
            outcome="y",
            unit="unit",
            time="time",
            first_treat="first_treat",
        )
        cs_es = es_dict(cs)
        for h in range(0, 4):
            assert _event_coef(lp, h) == pytest.approx(cs_es[h]["effect"], abs=1e-9)

    def test_ra_nan_consistent_on_uncontrolled_event_time(self):
        # An event time with treated units but no clean control is unidentified:
        # the RA path drops those treated (with a warning) and returns jointly
        # NaN inference, never a coef=NaN / se=0 mismatch.
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=10, n_never=10, n_periods=10, seed=3)
        df["x"] = np.arange(len(df)) % 3
        df = df.loc[~((df["first_treat"] == np.inf) & (df["time"] == 5))].reset_index(drop=True)
        with pytest.warns(UserWarning, match="no clean control"):
            res = LPDiD(pre_window=2, post_window=2, reweight=True).fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                treatment="treat",
                covariates=["x"],
                only_event=True,
            )
        row0 = _event_row(res, 0)
        assert pd.isna(row0["coefficient"]) and pd.isna(row0["se"])
        for col in ("t_stat", "p_value", "conf_low", "conf_high"):
            assert pd.isna(row0[col])

    def test_no_composition_holds_post_horizons_fixed(self):
        # no_composition fixes the POST-treatment composition: every post horizon
        # shares the same realized n_obs even on an unbalanced panel.
        ub = self._unbalanced()
        res = LPDiD(pre_window=3, post_window=3, no_composition=True).fit(
            ub, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        post = res.event_study.loc[res.event_study["horizon"].between(0, 3), "n_obs"]
        assert post.nunique() == 1

    def test_pmd_retains_treated_missing_exact_t_minus_1(self):
        # Under PMD the long difference uses the premean baseline, so a treated
        # observation missing the exact t-1 outcome (but with earlier pre-data)
        # must NOT be dropped.
        df = make_lpdid_panel(
            cohorts=(5,),
            n_per_cohort=12,
            n_never=12,
            n_periods=10,
            unit_fe_sd=0.0,
            error_sd=0.0,
            heterogeneous=False,
            tau=lambda k: 2.0,
            seed=1,
        )
        treated = df.loc[df["first_treat"] == 5, "unit"].unique()
        df = df.loc[~(df["unit"].isin(treated[:6]) & (df["time"] == 4))].reset_index(drop=True)
        std = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        pmd = LPDiD(pre_window=2, post_window=2, pmd="max").fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        std_n = std.event_study.loc[std.event_study["horizon"] == 0, "n_obs"].iloc[0]
        pmd_n = pmd.event_study.loc[pmd.event_study["horizon"] == 0, "n_obs"].iloc[0]
        assert pmd_n > std_n  # PMD keeps missing-t-1 treated that first-lag drops
        assert np.isfinite(_event_coef(pmd, 0))

    def test_pre_window_too_small_for_pooled_raises(self):
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=8, n_never=8, n_periods=10, seed=2)
        with pytest.raises(ValueError, match="pooled pre window is empty"):
            LPDiD(pre_window=1, post_window=1).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat"
            )
        # only_event=True does not need a pooled pre window
        r = LPDiD(pre_window=1, post_window=1).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        assert list(r.event_study["horizon"]) == [-1, 0, 1]

    def test_pre_pooled_rejects_reference_horizon(self):
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=8, n_never=8, n_periods=10, seed=3)
        with pytest.raises(ValueError, match="outside the supported pre window"):
            LPDiD(pre_window=3, post_window=1).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", pre_pooled=(-2, -1)
            )

    def test_no_composition_post_fixed_under_nonmonotone_missingness(self):
        # Missing an INTERMEDIATE target (t+1) while the max target (t+2) is
        # observed must still give identical post-horizon n_obs (the common mask
        # requires every post target, not just the maximum horizon).
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=20, n_never=20, n_periods=12, seed=7)
        drop = (df["first_treat"] == np.inf) & (df["time"] == 6) & (df["unit"] % 4 == 0)
        ub = df.loc[~drop].reset_index(drop=True)
        res = LPDiD(pre_window=2, post_window=2, no_composition=True).fit(
            ub, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        post = res.event_study.loc[res.event_study["horizon"].between(0, 2), "n_obs"]
        assert post.nunique() == 1

    def test_rank_deficient_action_propagates_to_results(self):
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=10, n_never=10, n_periods=8, seed=8)
        res = LPDiD(pre_window=2, post_window=2, rank_deficient_action="silent").fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        assert res.rank_deficient_action == "silent"
        assert res.to_dict()["rank_deficient_action"] == "silent"

    def test_ra_path_reports_if_cluster_variance_label(self):
        # The regression-adjustment covariate path uses an influence-function
        # cluster variance, not an OLS CR1 sandwich: the results metadata and the
        # summary label must say so (not "hc1" / "CR1").
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=12, n_never=12, n_periods=8, seed=9)
        df["x"] = np.arange(len(df)) % 3
        ra = LPDiD(pre_window=2, post_window=2, reweight=True).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", covariates=["x"]
        )
        assert ra.to_dict()["vcov_type"] == "if_cluster"
        assert "Influence-function" in ra.summary()
        # the default (non-RA) path stays hc1 / CR1
        base = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        assert base.to_dict()["vcov_type"] == "hc1"
        assert "CR1 cluster-robust" in base.summary()

    def test_pmd_max_excludes_present_but_nan_pretreatment(self):
        # A present-but-NaN pretreatment outcome must not deflate the premean
        # baseline: the denominator counts non-missing prior outcomes, not rows.
        rows = []
        for u in (1, 2):
            for t, y in enumerate([10.0, np.nan, 30.0, 40.0, 50.0]):
                rows.append({"unit": u, "time": t, "y": y, "treat": int(t >= 3)})
        for u, base in {3: 0, 4: 1, 5: 2, 6: 3}.items():
            for t in range(5):
                rows.append({"unit": u, "time": t, "y": float(base + t), "treat": 0})
        df = pd.DataFrame(rows)
        est = LPDiD(pre_window=2, post_window=1, pmd="max")
        est.fit(df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True)
        panel = est._prepare_panel(
            df, outcome="y", unit="unit", time="time", treatment="treat", cluster="unit"
        )
        baseline = panel.loc[(panel["unit"] == 1) & (panel["time"] == 3), "_pmd_all_baseline"].iloc[
            0
        ]
        assert baseline == pytest.approx(20.0, abs=1e-9)  # mean(10, 30); NaN at t=1 excluded

    def test_pmd_max_retains_obs_with_missing_current_outcome(self):
        # The premean baseline uses only PRIOR outcomes, never the base row's own
        # y_t, so a treated entry whose current-period outcome is missing (but
        # priors and the h>0 target are observed) stays identified -- it must not
        # be silently dropped (which would zero out the treatment variation).
        rows = []
        for u in (1, 2):  # treated, entry t=3, entry-period outcome y_3 missing
            for t, y in enumerate([10.0, 11.0, 12.0, np.nan, 14.0, 15.0]):
                rows.append({"unit": u, "time": t, "y": y, "treat": int(t >= 3)})
        for u in (3, 4, 5, 6):
            for t in range(6):
                rows.append({"unit": u, "time": t, "y": float(u + t), "treat": 0})
        df = pd.DataFrame(rows)
        res = LPDiD(pre_window=2, post_window=2, pmd="max").fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        h1 = res.event_study[res.event_study["horizon"] == 1].iloc[0]
        assert np.isfinite(h1["coefficient"])  # treated entry retained -> estimable
        assert h1["n_obs"] > 0

    def test_pooled_post_is_mean_of_event_study_balanced(self):
        # Documented pooled estimand: the pooled-post ATT is the unit-equal-weighted
        # mean of the per-horizon event-study coefficients. On a balanced single-
        # cohort panel (consistent clean-control sample across horizons) this is
        # exact; it pins the fixed-composition pooled definition (REGISTRY Note 6).
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=15, n_never=15, n_periods=12, seed=3)
        res = LPDiD(pre_window=2, post_window=3).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        es_post = res.event_study[res.event_study["horizon"] >= 0]["coefficient"]
        pooled_post = res.pooled.loc[res.pooled["window"] == "post", "coefficient"].iloc[0]
        assert pooled_post == pytest.approx(es_post.mean(), rel=1e-6)

    def test_ra_absorb_overlap_drops_unsupported_treated(self):
        # RA path (reweight=True) with an absorbed factor: a treated unit whose
        # absorbed level has NO clean-control support is dropped with a warning,
        # not extrapolated through a non-identified all-zero dummy.
        rows = []
        for u, region in [(1, "A"), (2, "A"), (7, "B"), (8, "B")]:  # region B = treated-only
            for t in range(5):
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "y": float(t + (2 if t >= 2 else 0)),
                        "treat": int(t >= 2),
                        "region": region,
                    }
                )
        for u in (3, 4, 5, 6):  # clean controls only in region A
            for t in range(5):
                rows.append({"unit": u, "time": t, "y": float(t), "treat": 0, "region": "A"})
        df = pd.DataFrame(rows)
        with pytest.warns(UserWarning, match="absorbed-factor level absent"):
            res = LPDiD(pre_window=1, post_window=1, reweight=True).fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                treatment="treat",
                absorb=["region"],
                only_event=True,
            )
        # region-A treated remain identified -> finite estimate (no extrapolation)
        h0 = res.event_study.loc[res.event_study["horizon"] == 0, "coefficient"].iloc[0]
        assert np.isfinite(h0)

    @staticmethod
    def _unsupported_event_time_panel():
        # cohorts {2, 4}, NO never-treated: cohort B (entry t=4) has no clean control
        # (every other unit treated since t=2). Cohort B gets a HUGE effect (99) so a
        # spurious cross-time identification would visibly contaminate the estimate;
        # cohort A's true effect is +3.
        rows = []
        for u in (1, 2):
            for t in range(6):
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "y": float(t + (3 if t >= 2 else 0)),
                        "treat": int(t >= 2),
                    }
                )
        for u in (3, 4):
            for t in range(6):
                rows.append(
                    {
                        "unit": u,
                        "time": t,
                        "y": float(t + (99 if t >= 4 else 0)),
                        "treat": int(t >= 4),
                    }
                )
        return pd.DataFrame(rows)

    def test_default_path_drops_unsupported_event_time(self):
        # Default (reweight=False) OLS path: a treated event-time with NO clean
        # control must be dropped, not identified via a collinear time-FE drop --
        # even under rank_deficient_action="silent".
        df = self._unsupported_event_time_panel()
        with pytest.warns(UserWarning, match="no clean control"):
            res = LPDiD(
                pre_window=1, post_window=1, control_group="clean", rank_deficient_action="silent"
            ).fit(df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True)
        # cohort A (+3) only; the unidentified cohort B (+99) is dropped, so the
        # estimate is NOT pulled toward 99.
        h0 = res.event_study.loc[res.event_study["horizon"] == 0, "coefficient"].iloc[0]
        assert h0 == pytest.approx(3.0, abs=1e-6)

    def test_pooled_path_drops_unsupported_event_time(self):
        # The same enforcement must apply on the pooled path (pre_window>=2 so the
        # pooled-pre window is non-empty).
        df = self._unsupported_event_time_panel()
        with pytest.warns(UserWarning, match="no clean control"):
            res = LPDiD(pre_window=2, post_window=1, control_group="clean").fit(
                df, outcome="y", unit="unit", time="time", treatment="treat"
            )
        pooled_post = res.pooled.loc[res.pooled["window"] == "post", "coefficient"].iloc[0]
        assert pooled_post == pytest.approx(3.0, abs=1e-6)  # cohort A only, not pulled to 99

    def test_ra_path_drops_redundant_covariate_without_nan(self):
        # RA path: a redundant nuisance column (duplicate / constant covariate) is
        # dropped by solve_ols (its coefficient becomes NaN); the ATT must stay
        # finite and EQUAL the no-redundant-column fit -- the dropped coefficient
        # acts as 0, not NaN (its effect is absorbed by the retained columns).
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=15, n_never=15, n_periods=10, seed=3)
        df["x"] = np.arange(len(df)) % 4
        df["xdup"] = df["x"]  # exact duplicate -> redundant
        df["xc"] = 7.0  # constant -> collinear with the intercept
        kw = dict(outcome="y", unit="unit", time="time", treatment="treat", only_event=True)
        ref = LPDiD(pre_window=2, post_window=2, reweight=True, rank_deficient_action="silent").fit(
            df, covariates=["x"], **kw
        )
        red = LPDiD(pre_window=2, post_window=2, reweight=True, rank_deficient_action="silent").fit(
            df, covariates=["x", "xdup", "xc"], **kw
        )
        ref_h0 = ref.event_study.loc[ref.event_study["horizon"] == 0, "coefficient"].iloc[0]
        red_h0 = red.event_study.loc[red.event_study["horizon"] == 0, "coefficient"].iloc[0]
        assert np.isfinite(red_h0)
        assert red_h0 == pytest.approx(ref_h0, abs=1e-9)
        # rank_deficient_action="error" still raises on the redundant nuisance design
        with pytest.raises(ValueError):
            LPDiD(pre_window=2, post_window=2, reweight=True, rank_deficient_action="error").fit(
                df, covariates=["x", "xdup"], **kw
            )

    def test_ylags_dylags_trigger_direct_inclusion_warning(self):
        # Outcome/first-difference lags are direct-included controls under
        # reweight=False, so they fire the same homogeneity warning as covariates.
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=10, n_never=10, n_periods=10, seed=4)
        with pytest.warns(UserWarning, match="covariate-style controls"):
            LPDiD(pre_window=2, post_window=2).fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                treatment="treat",
                ylags=1,
                only_event=True,
            )
        with pytest.warns(UserWarning, match="covariate-style controls"):
            LPDiD(pre_window=2, post_window=2).fit(
                df,
                outcome="y",
                unit="unit",
                time="time",
                treatment="treat",
                dylags=1,
                only_event=True,
            )

    def test_no_composition_post_fixed_with_present_but_nan_outcome(self):
        # Fixed composition must hold even when a target row exists but its
        # outcome is NaN (value-based availability, not row existence).
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=20, n_never=20, n_periods=12, seed=7)
        df.loc[(df["first_treat"] == np.inf) & (df["time"] == 6) & (df["unit"] % 4 == 0), "y"] = (
            np.nan
        )
        res = LPDiD(pre_window=2, post_window=2, no_composition=True).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", only_event=True
        )
        post = res.event_study.loc[res.event_study["horizon"].between(0, 2), "n_obs"]
        assert post.nunique() == 1

    def test_pooled_rejects_bool_window(self):
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=8, n_never=8, n_periods=10, seed=2)
        with pytest.raises(ValueError, match="not bool"):
            LPDiD(pre_window=3, post_window=1).fit(
                df, outcome="y", unit="unit", time="time", treatment="treat", pre_pooled=True
            )

    def test_ylags_dylags_recorded_in_results(self):
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=10, n_never=10, n_periods=10, seed=4)
        res = LPDiD(pre_window=2, post_window=2, reweight=True).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat", ylags=2, dylags=1
        )
        assert res.ylags == 2 and res.dylags == 1
        d = res.to_dict()
        assert d["ylags"] == 2 and d["dylags"] == 1

    def test_headline_n_clusters_matches_pooled_post(self):
        # The results-level n_clusters (the summary "G") is the realized cluster
        # count of the pooled-post headline row, not the full-panel count.
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=15, n_never=15, n_periods=10, seed=5)
        res = LPDiD(pre_window=2, post_window=2).fit(
            df, outcome="y", unit="unit", time="time", treatment="treat"
        )
        post_g = res.pooled.loc[res.pooled["window"] == "post", "n_clusters"].iloc[0]
        assert res.n_clusters == int(post_g)


class TestLPDiDRegressionAdjustment:
    """Redundant dummies in the clean-control regression (#1392)."""

    @staticmethod
    def _panel(n_never=24):
        df = make_lpdid_panel(cohorts=(1, 2), n_per_cohort=12, n_never=n_never, n_periods=5)
        df["city"] = (df["unit"] - 1) % 24
        df["county"] = df["city"] // 2
        df["state"] = df["city"] // 3
        df["district"] = df["city"]
        return df

    @pytest.mark.parametrize(
        "absorb, cluster, n_never, action",
        [
            (["city", "state"], "state", 24, "warn"),
            (["state", "county", "district", "city"], False, 48, "silent"),
        ],
    )
    def test_nested_effects_match_city_only(self, absorb, cluster, n_never, action):
        # At h=3 and in the pooled post window, only the never-treated remain
        # as controls. The 31 or 65 columns have rank 24 in both cases.
        df = self._panel(n_never)
        est = LPDiD(
            post_window=3,
            reweight=True,
            cluster=cluster,
            rank_deficient_action=action,
            df_convention="residual",
        )
        city = est.fit(df, absorb=["city"], **_FIT_KW)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            nested = est.fit(df, absorb=absorb, **_FIT_KW)
        messages = [str(w.message) for w in caught if "redundant dummy" in str(w.message)]
        if action == "warn":
            assert any("dropped 7 redundant dummy" in message for message in messages)
        else:
            assert not messages
        assert _event_row(nested, 3)["se"] > 0 and nested.se > 0
        pd.testing.assert_frame_equal(nested.event_study, city.event_study, atol=1e-10, rtol=1e-10)
        pd.testing.assert_frame_equal(nested.pooled, city.pooled, atol=1e-10, rtol=1e-10)
        assert nested.event_study_df[3] == nested.pooled_df["post"] == n_never + 12 - 24 - 1

    @pytest.mark.parametrize("coding", [(0, 1), (1, 2), (0.3, -1.1)])
    def test_explicit_dummies_match_absorb(self, coding):
        # The same columns supplied as covariates have the same support.
        df = self._panel(48).query("time <= 1")
        levels = df[["city", "county", "district", "state"]].astype(str)
        dummies = pd.get_dummies(levels, drop_first=True).astype(float)
        dummies = coding[0] + (coding[1] - coding[0]) * dummies
        est = LPDiD(pre_window=0, reweight=True, rank_deficient_action="silent")
        city = est.fit(df, absorb=["city"], only_event=True, **_FIT_KW)
        explicit = est.fit(df.join(dummies), covariates=list(dummies), only_event=True, **_FIT_KW)
        pd.testing.assert_frame_equal(explicit.event_study, city.event_study)
        assert _event_row(explicit)["se"] > 0

    def test_nested_effects_still_raise_on_error(self):
        # Only h=0, with 36 controls for 42 columns.
        df = self._panel().query("time <= 1")
        est = LPDiD(pre_window=0, reweight=True, rank_deficient_action="error")
        with pytest.raises(ValueError, match="Fewer observations"):
            est.fit(df, absorb=["city", "county", "state"], only_event=True, **_FIT_KW)

    def test_check_joint_support_before_dropping_dummies(self):
        df = self._panel().query("time <= 1").copy()
        # Controls have city 0 and state 1, but never together.
        df.loc[df["unit"] == 1, "state"] = 1
        est = LPDiD(pre_window=0, reweight=True)
        with pytest.warns(UserWarning, match="do not cover the covariates"):
            res = est.fit(df, absorb=["city", "county", "state"], only_event=True, **_FIT_KW)
        row = _event_row(res)
        assert np.isnan(row["coefficient"])
        assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})


class TestLPDiDLoneControlOfACity:
    """The regression fits the only control of a city exactly (#1427)."""

    @staticmethod
    def _panel(controls, treated=3):
        """Cities of ``treated`` units that adopt in period 2 and some that never do."""
        rng = np.random.default_rng(3)
        rows, unit = [], 0
        for city, n_controls in enumerate(controls):
            for i in range((treated if city < 4 else 0) + n_controls):
                adopts = city < 4 and i < treated
                for t in range(4):
                    d = int(adopts and t >= 2)
                    rows.append((unit, t, d, d + rng.normal(), city, city // 2))
                unit += 1
        return pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "city", "state"])

    @staticmethod
    def _fit(df, absorb=("city",), **kwargs):
        est = LPDiD(pre_window=2, post_window=1, reweight=True, **kwargs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(df, "y", "unit", "time", "treat", absorb=list(absorb))
        return res, [str(w.message) for w in caught if "rests on" in str(w.message)]

    @pytest.mark.parametrize("pmd", [None, 2])
    @pytest.mark.parametrize("cluster", [None, False])
    @pytest.mark.parametrize("absorb", [("city",), ("city", "state")])
    def test_withheld(self, absorb, cluster, pmd):
        df = self._panel([1, 2, 2, 2])
        res, messages = self._fit(df, absorb, cluster=cluster, pmd=pmd)
        # With the default baseline, treated units are controls at h=0 before they adopt.
        assert np.isfinite(_event_row(res, 0)["se"]) == (pmd is None)
        assert len(messages) == 1
        assert "a single unit for some values of the covariates or absorbed" in messages[0]
        for row in (_event_row(res, 1), res.pooled.iloc[-1]):
            assert np.isfinite(row["coefficient"])
            assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})
        if pmd == 2:
            # By hand at h=1, where all rows are of one period: city by city, treated less
            # control mean. All cities have three treated units.
            y = df.pivot(index="unit", columns="time", values="y")
            change = y[3] - y[[0, 1]].mean(axis=1)
            who = df.groupby("unit")[["city", "treat"]].max()
            means = change.groupby([who["city"], who["treat"]]).mean().unstack()
            by_hand = (means[1] - means[0]).mean()
            assert _event_row(res, 1)["coefficient"] == pytest.approx(by_hand)

    @pytest.mark.parametrize(
        "controls, kwargs",
        [
            ([2, 2, 2, 2], {}),
            ([2, 2, 2, 2, 1], {}),  # no treated entry needs the control of the fifth city
            ([1, 2, 2, 2], {"cluster": "city"}),
            ([1, 1, 1, 1], {"cluster": "state"}),
            ([1, 1, 1, 1], {"treated": 1}),  # matched pairs
            ([1, 1, 1, 1], {"treated": 1, "cluster": False}),
        ],
    )
    def test_not_withheld(self, controls, kwargs):
        kwargs = dict(kwargs)
        df = self._panel(controls, kwargs.pop("treated", 3))
        res, messages = self._fit(df, **kwargs)
        assert not messages
        assert _event_row(res, 0)["se"] > 0 and res.se > 0 and np.isfinite(res.p_value)

    def test_cluster_without_the_treated_entries_of_its_city(self):
        """Both controls of city 0 are in one cluster; its treated entries are in others."""
        df = self._panel([2, 3, 3, 3])
        df["office"] = df["city"].where((df["city"] > 0) | (df["unit"] < 3), 9)
        res, messages = self._fit(df, cluster="office")
        assert not messages and res.se > 0  # all in office 0, whose score has the noise
        df.loc[df["unit"] == 0, "office"] = 1
        res, messages = self._fit(df, cluster="office")
        assert np.isfinite(res.att) and np.isnan(res.se)
        assert "a single 'office' cluster for some values" in messages[0]

    @pytest.mark.parametrize("absorb", [("city",), ("city", "state")])
    def test_cluster_with_the_only_controls_of_two_cities(self, absorb):
        """A shock that both controls share is in the estimate twice, in two scores once each."""
        df = self._panel([1, 1, 2, 2])
        office = df["unit"].where(df["city"] > 1, df["city"])
        df["office"] = office.where((df["city"] > 1) | ~df["unit"].isin([3, 7]), 99)
        res, messages = self._fit(df, absorb, cluster="office", pmd=2)
        for row in (_event_row(res, 0), _event_row(res, 1), res.pooled.iloc[-1]):
            assert np.isfinite(row["coefficient"])
            assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})
        assert "a single 'office' cluster for some values" in messages[0]
        df.loc[df["unit"] == 7, "office"] = 98  # one cluster each: every shock is in one score
        res, messages = self._fit(df, absorb, cluster="office", pmd=2)
        assert not messages and res.se > 0

    @pytest.mark.parametrize("absorb", [("city",), ("city", "state")])
    def test_cluster_with_a_control_and_treated_units_of_another_city(self, absorb):
        """Offices crossed over pairs of cities: each shock is in two scores."""
        df = self._panel([1, 1, 1, 1], treated=2)
        treated = df.groupby("unit")["treat"].transform("max") == 1
        df["office"] = df["city"].where(~treated, df["city"] ^ 1)
        res, messages = self._fit(df, absorb, cluster="office", pmd=2)
        for row in (_event_row(res, 0), _event_row(res, 1), res.pooled.iloc[-1]):
            assert np.isfinite(row["coefficient"])
            assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})
        assert "a single 'office' cluster for some values" in messages[0]
        # Controls in offices without treated units: each shock is in one score.
        df["office"] = df["office"].where(treated, df["city"] + 10)
        res, messages = self._fit(df, absorb, cluster="office", pmd=2)
        assert not messages and res.se > 0

    @pytest.mark.parametrize("absorb", [("city",), ("city", "state")])
    def test_cluster_with_a_lone_control_and_one_of_two(self, absorb):
        """An office with the only control of city 0 and one of the two controls of city 1."""
        df = self._panel([1, 2, 2, 2])
        treated = df.groupby("unit")["treat"].transform("max") == 1
        df["office"] = df["city"].where(treated, 10 + df["unit"])
        res, messages = self._fit(df, absorb, cluster="office", pmd=2)
        assert not messages and res.se > 0
        df.loc[df["unit"] == 7, "office"] = 13  # unit 3 is the control of city 0
        res, messages = self._fit(df, absorb, cluster="office", pmd=2)
        assert "a single 'office' cluster for some values" in messages[0]
        for row in (_event_row(res, 0), _event_row(res, 1), res.pooled.iloc[-1]):
            assert np.isfinite(row["coefficient"])
            assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})

    @pytest.mark.parametrize("cluster", ["row", "city_time", "city", False])
    @pytest.mark.parametrize("absorb", [("city",), ("city", "district", "county")])
    def test_cluster_that_splits_units(self, absorb, cluster):
        """The lone control of a city is used at two dates, in another cluster each time."""
        rng = np.random.default_rng(3)
        rows = [
            (u, t, int(u % 5 > 0 and t >= 2 + u % 2), rng.normal(), u // 5)
            for u in range(45)
            for t in range(5)
        ]
        df = pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "city"])
        df = df.assign(district=df["city"], county=df["city"] // 3)
        df = df.assign(row=np.arange(len(df)), city_time=10 * df["city"] + df["time"])
        res, messages = self._fit(
            df, absorb, cluster=cluster, control_group="never_treated", df_convention="normal"
        )
        for row in (_event_row(res, 0), res.pooled.iloc[-1]):
            assert np.isfinite(row["coefficient"])
            if cluster != "city":
                assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})
            else:
                assert row["se"] > 0
        assert any("a single unit for some values" in m for m in messages) == (cluster != "city")

    @pytest.mark.parametrize("cluster", [None, False, "role"])
    def test_lone_control_that_adopts_later(self, cluster):
        """Unit 1 of a city is its only control in period 2 and a treated entry in period 3."""
        rng = np.random.default_rng(4)
        rows = [
            (4 * c + i, t, int(t >= adopt), rng.normal(), 10 * c + t, 8 * c + 2 * i + (t >= adopt))
            for c in range(6)
            for i, (adopt, first) in enumerate([(2, 0), (3, 0), (9, 2), (9, 2)])
            for t in range(first, 4)
        ]
        df = pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "city_time", "role"])
        est = LPDiD(pre_window=0, post_window=0, reweight=True, cluster=cluster)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(df, "y", "unit", "time", "treat", absorb=["city_time"], only_event=True)
        assert any("a single unit for some values" in str(w.message) for w in caught)
        row = _event_row(res)
        assert np.isfinite(row["coefficient"])
        assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})

    @pytest.mark.parametrize("cluster", [None, False, "unit_time"])
    def test_repeated_entries_with_two_controls_everywhere(self, cluster):
        """Units with several entries and many control rows, but never the only control."""
        rng = np.random.default_rng(6)
        entries = [(3, 7), (11, 15, 19), ()]
        rows = [
            (3 * c + i, t, int(t in entries[i]), rng.normal(), 100 * c + t, 100 * (3 * c + i) + t)
            for c in range(6)
            for i in range(3)
            for t in range(21)
        ]
        df = pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "city_time", "unit_time"])
        est = LPDiD(
            pre_window=2,
            post_window=0,
            reweight=True,
            cluster=cluster,
            non_absorbing="effect_stabilization",
            stabilization_window=1,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(df, "y", "unit", "time", "treat", absorb=["city_time"])
        assert not any("rests on" in str(w.message) for w in caught)
        assert _event_row(res)["se"] > 0 and res.pooled.iloc[-1]["se"] > 0

    def test_shock_that_cancels_in_the_mean_prediction(self):
        """The lone control at (a, b) = (0, 1) moves the predictions at (0, 1) and (1, 0) by
        opposite amounts. Its cluster holds the first of these treated units."""
        rng = np.random.default_rng(2)
        cells = [(0, 0, 0, 1), (0, 0, 0, 2), (1, 1, 0, 3), (1, 1, 0, 4)]  # a, b, treated, office
        cells += [(0, 1, 0, 0), (0, 1, 1, 0), (1, 0, 1, 5)]
        rows = []
        for block in range(6):
            for i, (a, b, treated, office) in enumerate(cells):
                unit = 10 * block + i
                for t in range(4):
                    fixed = (2 * block + a, 2 * block + b, 10 * block + office)
                    rows.append((unit, t, int(treated and t >= 2), rng.normal(), *fixed))
        df = pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "a", "b", "office"])
        res, messages = self._fit(df, ("a", "b"), cluster="office", pmd=2)
        assert "a single 'office' cluster for some values" in messages[0]
        for row in (_event_row(res, 1), res.pooled.iloc[-1]):
            assert np.isfinite(row["coefficient"])
            assert_nan_inference({**row, "conf_int": (row["conf_low"], row["conf_high"])})
        # In a cluster of its own, the control's noise is in the scores with weight 1 + 1,
        # and in the estimate with weight 0.
        df.loc[df["unit"] % 10 == 4, "office"] += 7
        res, messages = self._fit(df, ("a", "b"), cluster="office", pmd=2)
        assert not messages and res.se > 0

    @pytest.mark.parametrize("cluster, withheld", [(None, False), (False, True)])
    def test_unit_that_is_its_own_control(self, cluster, withheld):
        """Unit 0 enters twice and is alone in its city, so it is its own only control."""
        rng = np.random.default_rng(5)
        rows = [
            (u, t, int(u < 4 and t in (3, 7)), rng.normal(), 0 if u == 0 else 1 + u % 2)
            for u in range(12)
            for t in range(9)
        ]
        df = pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "city"])
        est = LPDiD(
            pre_window=0,
            post_window=0,
            reweight=True,
            cluster=cluster,
            non_absorbing="effect_stabilization",
            stabilization_window=1,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(df, "y", "unit", "time", "treat", absorb=["city"], only_event=True)
        assert any("rests on" in str(w.message) for w in caught) == withheld
        row = _event_row(res)
        assert np.isfinite(row["coefficient"])
        assert np.isnan(row["se"]) == np.isnan(row["p_value"]) == withheld

    @pytest.mark.parametrize("action", ["warn", "silent"])
    @pytest.mark.parametrize("within", [1e-5, 2e-8, 1e-9, 0.0])
    def test_covariate_close_to_the_city_effects(self, within, action):
        """More columns than controls give the result of the city effects alone, or an error."""
        unit = np.arange(48)
        city, treated = unit // 4, unit % 4 < 2
        z = np.where(treated | (unit % 2 == 0), 1.0, -1.0)
        change = z + np.random.default_rng(0).normal(size=48)
        wide = pd.DataFrame(
            dict(
                unit=unit,
                city=city,
                district=np.where(city < 6, city, 6 + (city - 6) // 2),
                county=city // 2,
                state=city // 4,
                x=(city // 3) % 2 + within * z,
            )
        )
        df = pd.concat(
            wide.assign(time=t, treat=(treated & (t == 1)).astype(int), y=change * t)
            for t in (0, 1)
        )
        est = LPDiD(pre_window=0, reweight=True, rank_deficient_action=action)
        args = (df, "y", "unit", "time", "treat", ["x"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nested = ["city", "district", "county", "state"]
            if within in (1e-5, 0.0):  # at 0 the covariate is a redundant 0/1 column itself
                city_only, wide_fit = (
                    est.fit(*args, absorb=absorb, only_event=True) for absorb in (["city"], nested)
                )
                pd.testing.assert_frame_equal(wide_fit.event_study, city_only.event_study)
            else:
                with pytest.raises(ValueError, match="more columns .28. than clean controls .24."):
                    est.fit(*args, absorb=nested, only_event=True)


class TestLPDiDInteriorGaps:
    """Interior per-unit time gaps must be handled by calendar-correct feature
    construction (reindex each unit to its interior grid), NOT by the previous-
    observed-row semantics of ``shift()``/``diff()``/``rolling()``."""

    @staticmethod
    def _gapped_panel():
        # unit 1 = never-treated control with an INTERIOR gap at t=2 (observed 0,1,3,4);
        # units 2-4 = regular controls; units 5-6 = treated with a +2 jump from t=2.
        rows = [(1, 0, 10.0, 0), (1, 1, 11.0, 0), (1, 3, 13.0, 0), (1, 4, 14.0, 0)]
        for u in (2, 3, 4):
            for t in range(5):
                rows.append((u, t, float(u + t), 0))
        for u in (5, 6):
            for t in range(5):
                rows.append((u, t, float(10 + u + t + (2.0 if t >= 2 else 0.0)), int(t >= 2)))
        return pd.DataFrame(rows, columns=["unit", "time", "y", "treat"])

    def test_lag_features_are_calendar_correct_across_gap(self):
        df = self._gapped_panel()
        est = LPDiD(pre_window=1, post_window=2)
        panel = est._prepare_panel(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            cluster="unit",
            ylags=1,
            dylags=1,
        )
        u1 = panel[panel["unit"] == 1].set_index("time")
        # calendar t-1 = 2 is a gap -> NaN, NOT the previous-observed value at t=1
        assert np.isnan(u1.loc[3, "_y_lag_1"])
        assert np.isnan(u1.loc[3, "_dy_current"])
        # rows whose calendar t-1 IS observed are unaffected
        assert u1.loc[4, "_y_lag_1"] == 13.0
        assert u1.loc[1, "_y_lag_1"] == 10.0

    def test_pmd_int_baseline_fails_closed_across_gap(self):
        df = self._gapped_panel()
        est = LPDiD(pre_window=1, post_window=2, pmd=2)
        panel = est._prepare_panel(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            cluster="unit",
        )
        u1 = panel[panel["unit"] == 1].set_index("time")
        # the 2-period premean window at t=4 spans the t=2 gap -> NaN (not last-2-observed)
        assert np.isnan(u1.loc[4, "_pmd_k_baseline"])

    def test_gap_rows_dropped_and_no_nan_cluster(self):
        df = self._gapped_panel()
        est = LPDiD(pre_window=1, post_window=2)
        panel = est._prepare_panel(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            cluster="unit",
        )
        # only the 4 observed rows of unit 1 survive; the synthetic t=2 gap row is dropped
        assert int((panel["unit"] == 1).sum()) == 4
        assert len(panel) == len(df)
        # no phantom NaN-cluster row can reach the variance computation
        assert not panel["_cluster"].isna().any()

    def test_fit_on_gapped_panel_recovers_effect_with_finite_clusters(self):
        df = self._gapped_panel()
        res = LPDiD(pre_window=1, post_window=2).fit(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            only_event=True,
        )
        post = res.event_study[res.event_study["horizon"] >= 0]
        assert np.isfinite(post["coefficient"]).all()
        assert (post["n_clusters"].dropna() >= 1).all()  # no NaN-cluster inflation
        assert np.allclose(post["coefficient"], 2.0, atol=1e-6)  # +2 recovered despite the gap

    def test_regular_panel_takes_early_out(self):
        # a contiguous panel returns exactly its input rows (no reindex, no fabricated rows)
        df = make_lpdid_panel(cohorts=(5,), n_per_cohort=8, n_never=8, n_periods=10, seed=1)
        est = LPDiD(pre_window=2, post_window=2)
        panel = est._prepare_panel(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            cluster="unit",
        )
        assert len(panel) == len(df)

    def test_entry_is_first_observed_treated_with_pre_onset_gap(self):
        # unit 1 observed 0,1,4,5 (gap at 2-3), treated from t=4 -> entry = first OBSERVED
        # treated period = 4 (the unobservable pre-onset gap cannot move it earlier).
        rows = [(1, 0, 1.0, 0), (1, 1, 1.0, 0), (1, 4, 5.0, 1), (1, 5, 6.0, 1)]
        for u in (2, 3):
            for t in range(6):
                rows.append((u, t, float(t), 0))
        df = pd.DataFrame(rows, columns=["unit", "time", "y", "treat"])
        est = LPDiD(pre_window=1, post_window=1)
        panel = est._prepare_panel(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treat",
            cluster="unit",
        )
        assert panel.loc[panel["unit"] == 1, "_first_treat"].iloc[0] == 4.0
        ent = panel[(panel["unit"] == 1) & (panel["_entry"] == 1.0)]
        assert ent["time"].tolist() == [4]

    def test_rejects_fractional_time_labels(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 2, 2],
                "time": [0.5, 1.5, 0.5, 1.5],
                "y": [1.0, 2, 1, 1],
                "treat": [0, 1, 0, 0],
            }
        )
        with pytest.raises(ValueError, match="whole numbers.*IC-19"):
            LPDiD().fit(df, outcome="y", unit="unit", time="time", treatment="treat")


# ===========================================================================
# Non-absorbing treatment (Phase C1; Dube, Girardi, Jorda & Taylor 2025 Sec. 4.2)
# ===========================================================================
def _nonabsorbing_homog_panel(
    seed=0, n=200, T=12, tau=2.0, p_switch=0.18, error_sd=0.03, trend=0.4
):
    """Non-absorbing panel with a HOMOGENEOUS, instantly-stabilizing effect ``tau``.

    Each unit follows a random on/off path; ``y = unit_fe + trend*t + tau*D + noise``.
    The level jump is the same for every (re-)entry and is constant while treated, so
    the per-horizon entry effect equals ``tau`` for both estimands and a stabilized
    treated unit differences out (``tau`` cancels) -> a valid Eq.13 control.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n):
        ufe = rng.normal(0.0, 1.0)
        d = 0
        for t in range(T):
            if rng.random() < p_switch:
                d = 1 - d
            y = ufe + trend * t + tau * d + rng.normal(0.0, error_sd)
            rows.append((u + 1, t, d, y))
    return pd.DataFrame(rows, columns=["unit", "time", "treat", "y"])


def _nonabsorbing_het_panel(
    seed=0,
    n_lo=180,
    n_hi=60,
    T=12,
    tau_lo=1.0,
    tau_hi=3.0,
    p_switch=0.16,
    error_sd=0.03,
    trend=0.3,
):
    """Two effect levels (``tau_lo`` for ``n_lo`` units, ``tau_hi`` for ``n_hi``).

    True per-horizon effects live in ``[tau_lo, tau_hi]`` (no-negative-weighting hull).
    The observation-equally-weighted ATT is the unit-count-weighted mean of the two
    levels: ``(n_lo*tau_lo + n_hi*tau_hi)/(n_lo+n_hi)``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_lo + n_hi):
        ufe = rng.normal(0.0, 1.0)
        tau = tau_lo if u < n_lo else tau_hi
        d = 0
        for t in range(T):
            if rng.random() < p_switch:
                d = 1 - d
            y = ufe + trend * t + tau * d + rng.normal(0.0, error_sd)
            rows.append((u + 1, t, d, y))
    return pd.DataFrame(rows, columns=["unit", "time", "treat", "y"])


def _deterministic_panel(specs, tau=2.0, trend=0.5, ufe_step=10.0):
    """Noise-free panel from per-unit binary D paths; ``y = unit_fe + trend*t + tau*D``."""
    rows = []
    for i, d_path in enumerate(specs):
        ufe = ufe_step * (i + 1)
        for t, d in enumerate(d_path):
            rows.append((i + 1, t, int(d), ufe + trend * t + tau * int(d)))
    return pd.DataFrame(rows, columns=["unit", "time", "treat", "y"])


_FIT_KW = dict(outcome="y", unit="unit", time="time", treatment="treat")


class TestLPDiDNonAbsorbingAPI:
    def test_get_params_round_trip(self):
        est = LPDiD(non_absorbing="effect_stabilization", stabilization_window=4)
        p = est.get_params()
        assert p["non_absorbing"] == "effect_stabilization"
        assert p["stabilization_window"] == 4

    def test_rejects_bad_mode(self):
        with pytest.raises(ValueError, match="non_absorbing"):
            LPDiD(non_absorbing="bogus")

    def test_rejects_missing_or_misused_window(self):
        with pytest.raises(ValueError, match="stabilization_window"):
            LPDiD(non_absorbing="effect_stabilization")  # missing L
        with pytest.raises(ValueError, match="stabilization_window"):
            LPDiD(non_absorbing="effect_stabilization", stabilization_window=0)  # not positive
        with pytest.raises(ValueError, match="stabilization_window"):
            LPDiD(non_absorbing="first_entry", stabilization_window=3)  # L without stab mode

    def test_rejects_never_treated_control_group(self):
        with pytest.raises(ValueError, match="never_treated"):
            LPDiD(non_absorbing="first_entry", control_group="never_treated")

    def test_set_params_atomic_rollback(self):
        est = LPDiD(non_absorbing="effect_stabilization", stabilization_window=2)
        with pytest.raises(ValueError):
            est.set_params(non_absorbing="first_entry")  # would leave a dangling window
        # rolled back: still effect_stabilization with its window
        assert est.non_absorbing == "effect_stabilization"
        assert est.stabilization_window == 2


class TestLPDiDNonAbsorbing:
    def test_first_entry_reduces_to_absorbing(self):
        # Eq.12 clean control == absorbing clean control; on an absorbing panel every
        # treated unit trivially "stays treated", so first_entry == absorbing exactly.
        df = make_lpdid_panel(cohorts=(4, 8), n_per_cohort=20, n_never=25, n_periods=12, seed=7)
        r0 = LPDiD(pre_window=3, post_window=4, cluster="unit").fit(df, **_FIT_KW)
        r1 = LPDiD(pre_window=3, post_window=4, cluster="unit", non_absorbing="first_entry").fit(
            df, **_FIT_KW
        )
        np.testing.assert_allclose(
            r1.event_study["coefficient"].to_numpy(dtype=float),
            r0.event_study["coefficient"].to_numpy(dtype=float),
            atol=1e-10,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            r1.event_study["se"].to_numpy(dtype=float),
            r0.event_study["se"].to_numpy(dtype=float),
            atol=1e-10,
            equal_nan=True,
        )
        assert r1.att == pytest.approx(r0.att, abs=1e-10)
        assert r1.se == pytest.approx(r0.se, abs=1e-10)

    def test_effect_stabilization_reduces_on_single_cohort(self):
        # Single cohort + never-treated controls is the one configuration where Eq.13
        # admits exactly the absorbing clean-control set, so all three modes coincide.
        df = make_lpdid_panel(cohorts=(6,), n_per_cohort=30, n_never=40, n_periods=12, seed=11)
        r_ab = LPDiD(pre_window=3, post_window=3, cluster="unit").fit(df, **_FIT_KW)
        r_fe = LPDiD(pre_window=3, post_window=3, cluster="unit", non_absorbing="first_entry").fit(
            df, **_FIT_KW
        )
        r_es = LPDiD(
            pre_window=3,
            post_window=3,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=12,
        ).fit(df, **_FIT_KW)
        for r in (r_fe, r_es):
            np.testing.assert_allclose(
                r.event_study["coefficient"].to_numpy(dtype=float),
                r_ab.event_study["coefficient"].to_numpy(dtype=float),
                atol=1e-10,
                equal_nan=True,
            )
            assert r.att == pytest.approx(r_ab.att, abs=1e-10)

    def test_effect_stabilization_uses_reentry_events(self):
        # Regression guard for the _entry-keyed misclassification (review critical #2):
        # first onsets all exit within the horizon (excluded at h=2); only RE-ENTRY events
        # (which have _entry==0) stay treated. effect_stabilization must identify h=2 off
        # them; first_entry (first onset only) finds no clean treated event -> NaN.
        treated_path = [0, 0, 1, 0, 1, 1, 1, 1, 0, 0]  # enter 2, exit 3, re-enter 4, stay..7
        specs = [treated_path] * 6 + [[0] * 10] * 6 + [[1] * 10] * 4  # + never + always
        df = _deterministic_panel(specs, tau=2.0)
        r_es = LPDiD(
            pre_window=1,
            post_window=2,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=1,
        ).fit(df, only_event=True, **_FIT_KW)
        r_fe = LPDiD(pre_window=1, post_window=2, cluster="unit", non_absorbing="first_entry").fit(
            df, only_event=True, **_FIT_KW
        )
        es_h2 = _event_row(r_es, 2)
        assert np.isfinite(es_h2["coefficient"])
        assert es_h2["coefficient"] == pytest.approx(2.0, abs=1e-9)
        assert not np.isfinite(_event_row(r_fe, 2)["coefficient"])

    def test_boundary_clamp_retains_early_controls(self):
        # An entry at t=2 with L=4 has a window starting at 2-4-1=-3 < min_t=0; the
        # C=0-below-min_t convention must keep the never-treated controls (a NaN-from-
        # below-min_t bug would drop them and unidentify the horizon). Review critical #3.
        specs = [[0, 0, 1, 1, 1, 1, 1, 1]] * 5 + [[0] * 8] * 8
        df = _deterministic_panel(specs, tau=3.0)
        r = LPDiD(
            pre_window=1,
            post_window=2,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=4,
        ).fit(df, only_event=True, **_FIT_KW)
        h0 = _event_row(r, 0)
        assert np.isfinite(h0["coefficient"])
        assert h0["coefficient"] == pytest.approx(3.0, abs=1e-9)
        assert h0["n_obs"] > 5  # 5 treated + retained never-treated controls

    def test_negative_horizon_placebos_are_clean(self):
        # Parallel trends hold -> pre-trend (h<-1) coefficients ~ 0 for both modes. A
        # broken h<0 mask (post-window term spanning the entry) would distort them.
        df = _nonabsorbing_homog_panel(seed=3, n=220, T=12, error_sd=0.02)
        for mode_kw in (
            {"non_absorbing": "first_entry"},
            {"non_absorbing": "effect_stabilization", "stabilization_window": 2},
        ):
            r = LPDiD(pre_window=3, post_window=3, cluster="unit", **mode_kw).fit(df, **_FIT_KW)
            pre = r.event_study[r.event_study["horizon"] < -1]
            assert (pre["coefficient"].abs() < 0.1).all(), (mode_kw, pre)

    def test_no_negative_weighting(self):
        # The central LP-DiD result: non-negative weights -> the estimate stays inside the
        # convex hull [tau_lo, tau_hi] of the true effects (TWFE-style negative weighting
        # would push it outside). Holds for both modes and the headline ATT.
        df = _nonabsorbing_het_panel(seed=5, error_sd=0.03)
        for mode_kw in (
            {"non_absorbing": "first_entry"},
            {"non_absorbing": "effect_stabilization", "stabilization_window": 3},
        ):
            r = LPDiD(pre_window=2, post_window=3, cluster="unit", **mode_kw).fit(df, **_FIT_KW)
            post = r.event_study[r.event_study["horizon"] >= 0]["coefficient"]
            assert (post >= 1.0 - 0.25).all() and (post <= 3.0 + 0.25).all(), (mode_kw, post)
            assert 1.0 - 0.25 <= r.att <= 3.0 + 0.25

    def test_effect_stabilization_admits_stabilized_treated_controls(self):
        # No never-treated units exist; early units are treated-from-start (stabilized).
        # effect_stabilization uses them as clean controls -> identified; first_entry
        # (controls must be untreated through t+h) finds none -> NaN.
        specs = [[1] * 10] * 8 + [[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]] * 6  # stabilized + entrant@4
        df = _deterministic_panel(specs, tau=2.0)
        r_es = LPDiD(
            pre_window=1,
            post_window=2,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=2,
        ).fit(df, only_event=True, **_FIT_KW)
        r_fe = LPDiD(pre_window=1, post_window=2, cluster="unit", non_absorbing="first_entry").fit(
            df, only_event=True, **_FIT_KW
        )
        es0 = _event_row(r_es, 0)
        assert np.isfinite(es0["coefficient"])
        assert es0["coefficient"] == pytest.approx(2.0, abs=1e-9)
        assert not np.isfinite(_event_row(r_fe, 0)["coefficient"])

    def test_reweight_first_entry_reduces_to_absorbing(self):
        # The reweight (equal-weight) path also reduces: on an absorbing panel,
        # reweighted first_entry == reweighted absorbing (== Callaway-Sant'Anna).
        df = make_lpdid_panel(cohorts=(4, 8), n_per_cohort=20, n_never=25, n_periods=12, seed=9)
        r_ab = LPDiD(pre_window=2, post_window=4, reweight=True, cluster="unit").fit(df, **_FIT_KW)
        r_fe = LPDiD(
            pre_window=2, post_window=4, reweight=True, cluster="unit", non_absorbing="first_entry"
        ).fit(df, **_FIT_KW)
        np.testing.assert_allclose(
            r_fe.event_study["coefficient"].to_numpy(dtype=float),
            r_ab.event_study["coefficient"].to_numpy(dtype=float),
            atol=1e-10,
            equal_nan=True,
        )
        assert r_fe.att == pytest.approx(r_ab.att, abs=1e-10)

    def test_reweight_recovers_equal_weight_nonabsorbing(self):
        # Equal weighting on the heterogeneous panel recovers the observation-equally-
        # weighted mean effect = (180*1 + 60*3)/240 = 1.5, distinct from the size of the
        # groups' effects taken alone.
        df = _nonabsorbing_het_panel(
            seed=8, n_lo=180, n_hi=60, tau_lo=1.0, tau_hi=3.0, error_sd=0.02
        )
        r = LPDiD(
            pre_window=1,
            post_window=2,
            reweight=True,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=2,
        ).fit(df, only_event=True, **_FIT_KW)
        assert r.event_study.set_index("horizon").loc[0, "coefficient"] == pytest.approx(
            1.5, abs=0.2
        )

    def test_dgp_recovery_both_modes(self):
        # Homogeneous instant effect tau=2 -> both modes recover ~2 at every post horizon.
        df = _nonabsorbing_homog_panel(seed=2, n=250, T=12, tau=2.0, error_sd=0.04)
        for mode_kw in (
            {"non_absorbing": "first_entry"},
            {"non_absorbing": "effect_stabilization", "stabilization_window": 2},
        ):
            r = LPDiD(pre_window=2, post_window=3, cluster="unit", **mode_kw).fit(df, **_FIT_KW)
            post = r.event_study[r.event_study["horizon"] >= 0]
            for _, row in post.iterrows():
                assert row["coefficient"] == pytest.approx(2.0, abs=0.2), (mode_kw, row.to_dict())

    def test_effect_stabilization_pooled_pre_window_clean(self):
        # Pooled-pre placebo must be clean over the DEEPEST reach-back, not just
        # [t-L, t-1] (codex P1). With L=1 and pre_window=3 the pooled pre window is
        # [-3, -2], so a unit with a treated spell at t-3 contaminates the placebo even
        # though [t-1] is clean; the pooled mask must use the most-negative horizon. The
        # "spell" entrants (treated at t=3, re-enter at t=5) must be excluded from the
        # pooled-pre sample, leaving the clean entrants' ~0 placebo. A horizon=0 pooled
        # mask would leak the spell rows and bias the estimate to ~tau/2.
        clean_entrant = [0, 0, 0, 0, 0, 1, 1, 1]  # enter t=5, no prior spell
        spell_entrant = [0, 0, 0, 1, 0, 1, 1, 1]  # treated spell at t=3, re-enter t=5
        specs = [clean_entrant] * 5 + [spell_entrant] * 5 + [[0] * 8] * 6 + [[1] * 8] * 4
        df = _deterministic_panel(specs, tau=2.0)
        r = LPDiD(
            pre_window=3,
            post_window=1,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=1,
        ).fit(df, **_FIT_KW)
        pre = r.pooled.loc[r.pooled["window"] == "pre", "coefficient"].iloc[0]
        assert abs(pre) < 1e-6, f"pooled pre placebo contaminated by a prior spell: {pre}"

    def test_interior_gap_raises(self):
        df = pd.DataFrame(
            {
                "unit": [1, 1, 1, 2, 2, 2, 2],
                "time": [0, 1, 3, 0, 1, 2, 3],  # unit 1 missing t=2 (interior gap)
                "y": [1.0, 2, 3, 1, 1, 1, 1],
                "treat": [0, 1, 0, 0, 0, 0, 0],
            }
        )
        with pytest.raises(ValueError, match="gap-free"):
            LPDiD(pre_window=1, post_window=1, non_absorbing="first_entry").fit(df, **_FIT_KW)

    def test_one_off_treatment_runs(self):
        # Natural-disaster style: a single treated period then off forever.
        specs = [[0, 0, 1, 0, 0, 0, 0, 0]] * 8 + [[0] * 8] * 8
        df = _deterministic_panel(specs, tau=2.0)
        r = LPDiD(
            pre_window=1,
            post_window=2,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=1,
        ).fit(df, only_event=True, **_FIT_KW)
        # h=0 (the treated period itself) is identified off the entry jump.
        assert np.isfinite(_event_row(r, 0)["coefficient"])

    def test_no_clean_control_is_nan_consistent(self):
        # All units switch on at t=2 -> no clean controls at that event time; the horizon
        # is unidentified and ALL inference fields are NaN together.
        specs = [[0, 0, 1, 1, 1, 1]] * 6
        df = _deterministic_panel(specs, tau=2.0)
        with pytest.warns(UserWarning):
            r = LPDiD(
                pre_window=1,
                post_window=1,
                cluster="unit",
                non_absorbing="effect_stabilization",
                stabilization_window=1,
            ).fit(df, only_event=True, **_FIT_KW)
        row = _event_row(r, 0)
        assert_nan_inference(
            {
                "se": row["se"],
                "t_stat": row["t_stat"],
                "p_value": row["p_value"],
                "conf_int": (row["conf_low"], row["conf_high"]),
            }
        )

    def test_results_metadata_records_mode(self):
        df = _nonabsorbing_homog_panel(seed=1, n=60, T=10)
        r = LPDiD(
            pre_window=1,
            post_window=2,
            cluster="unit",
            non_absorbing="effect_stabilization",
            stabilization_window=3,
        ).fit(df, only_event=True, **_FIT_KW)
        assert r.to_dict()["non_absorbing"] == "effect_stabilization"
        assert r.to_dict()["stabilization_window"] == 3
        assert "non-absorbing" in r.summary()
        # absorbing results omit the keys
        r_ab = LPDiD(pre_window=1, post_window=2, cluster="unit").fit(
            make_lpdid_panel(n_periods=8, seed=1), only_event=True, **_FIT_KW
        )
        assert "non_absorbing" not in r_ab.to_dict()


# ===========================================================================
# Survey-design support (Phase D1): pweight + stratified-PSU TSL variance
# ===========================================================================
from diff_diff import SurveyDesign  # noqa: E402


def _attach_survey_design(
    df,
    *,
    n_strata=4,
    psu_per_stratum=(2, 2, 3, 3),
    fpc_values=(100.0, 150.0, 200.0, 250.0),
):
    """Attach a unit-constant complex-survey design (stratum / PSU / FPC / weight)
    to an LP-DiD panel. Weights vary across strata (``w_h = fpc_h / n_h``) so survey
    weighting moves the point estimate. Mirrors ``benchmark_survey_estimators.R``.
    With ``psu_per_stratum=(1, 1, 1, 1)`` every stratum is a single-PSU (lonely)
    stratum, used to exercise the lonely-PSU paths."""
    units = np.sort(df["unit"].unique())
    splits = np.array_split(units, n_strata)
    stratum, psu, fpc, weight = {}, {}, {}, {}
    global_psu = 0
    for h, block in enumerate(splits):
        n_h = len(block)
        n_psu_h = psu_per_stratum[h]
        fpc_h = fpc_values[h]
        w_h = fpc_h / n_h
        for i, u in enumerate(block):
            stratum[u] = h + 1
            psu[u] = global_psu + (i % n_psu_h) + 1
            fpc[u] = fpc_h
            weight[u] = w_h
        global_psu += n_psu_h
    out = df.copy()
    out["stratum"] = out["unit"].map(stratum)
    out["psu"] = out["unit"].map(psu)
    out["fpc"] = out["unit"].map(fpc)
    out["weight"] = out["unit"].map(weight)
    return out


def _survey_panel(seed=21):
    df = make_lpdid_panel(cohorts=(5, 8), n_per_cohort=25, n_never=30, n_periods=12, seed=seed)
    return _attach_survey_design(df)


def _full_design():
    return SurveyDesign(weights="weight", strata="stratum", psu="psu", fpc="fpc")


class TestLPDiDSurvey:
    # ``survey_design`` is a fit()-time argument (data-binding), matching the
    # library-wide convention (CallawaySantAnna / SpilloverDiD / ...).

    @pytest.mark.parametrize("positive_cohort", [5, np.inf])
    def test_no_positive_weight_comparison(self, positive_cohort):
        df = make_lpdid_panel(cohorts=(3, 5), n_per_cohort=8, n_never=8, n_periods=8)
        df["weight"] = df["first_treat"].eq(positive_cohort).astype(float)
        # Either only the last cohort has weight, or only the never-treated do.
        with pytest.warns(UserWarning, match="positive weight.*5"):
            result = LPDiD(pre_window=2, post_window=1, rank_deficient_action="silent").fit(
                df, survey_design=SurveyDesign(weights="weight"), **_FIT_KW
            )
        assert np.isnan([result.att, result.se, result.p_value]).all()
        estimated = result.event_study.query("horizon != -1")
        assert estimated["coefficient"].isna().all()

    def test_zero_weight_controls_leave_supported_cohort(self):
        df = make_lpdid_panel(cohorts=(3, 5), n_per_cohort=8, n_never=8, n_periods=8)
        # Cohort 5 can still serve as a control for cohort 3, but not vice versa.
        df["weight"] = np.isfinite(df["first_treat"]).astype(float)
        design = SurveyDesign(weights="weight")
        model = LPDiD(pre_window=2, post_window=1, rank_deficient_action="silent")
        with pytest.warns(UserWarning, match="positive weight.*5"):
            result = model.fit(df, survey_design=design, **_FIT_KW)
        with pytest.warns(UserWarning, match="positive weight.*5"):
            expected = model.fit(df[df["weight"] > 0], survey_design=design, **_FIT_KW)
        assert np.isfinite(result.att)
        assert result.att == pytest.approx(expected.att)
        np.testing.assert_allclose(
            result.event_study["coefficient"], expected.event_study["coefficient"]
        )

    def test_cohort_outside_the_domain_stays_in_the_design(self):
        # Cohort 1 has weight zero. With one period before it, its units are in the
        # sample only as treated entries, and their PSUs still count.
        df = make_lpdid_panel(cohorts=(1, 4), n_per_cohort=8, n_never=8, n_periods=7)
        df["weight"] = df["first_treat"].ne(1).astype(float)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = LPDiD(pre_window=2, post_window=1).fit(
                df, survey_design=SurveyDesign(weights="weight"), **_FIT_KW
            )
        assert not [w for w in caught if "unidentified" in str(w.message)]
        assert np.isfinite([result.att, result.se]).all()
        post = result.event_study.query("horizon == 0")
        assert post["n_clusters"].tolist() == [df["unit"].nunique()]

    @staticmethod
    def _census_of_16():
        # Four units each: cohorts 3 and 5, controls of weight one (observed through
        # period 4) and of weight zero. Period 5 has no control of positive weight, and
        # with never-treated controls the units of cohort 5 are in the sample only there.
        rows = []
        for unit in range(16):
            group = unit // 4
            cohort = (3, 5, np.inf, np.inf)[group]
            for time in range(2, 5 if group == 2 else 6):
                change = (3 if group == 0 else 0) + 2 * (unit % 2)
                rows.append((unit, time, int(time >= cohort), change * (time >= 3), group))
        df = pd.DataFrame(rows, columns=["unit", "time", "treat", "y", "group"])
        df["weight"] = df["group"].ne(3).astype(float)
        df["stratum"] = df["weight"]
        df["region"] = np.where(df["unit"] == 4, "only in period 5", "elsewhere")
        df["population"] = 16.0
        return df

    @staticmethod
    def _census_fit(design, **kwargs):
        model = LPDiD(
            pre_window=2,
            post_window=0,
            control_group="never_treated",
            rank_deficient_action="error",
        )
        with pytest.warns(UserWarning, match=r"positive weight at event time\(s\) \[5\]"):
            result = model.fit(
                TestLPDiDSurvey._census_of_16(),
                survey_design=SurveyDesign(weights="weight", psu="unit", **design),
                only_event=True,
                **kwargs,
                **_FIT_KW,
            )
        row = result.event_study.query("horizon == 0").iloc[0]
        assert row["coefficient"] == pytest.approx(3)
        assert row["n_clusters"] == 16
        return row

    def test_unsupported_entries_keep_their_psus(self):
        # All 16 of 16 units were sampled: no sampling error, whatever the period.
        row = self._census_fit({"fpc": "population"})
        assert row["se"] == pytest.approx(0, abs=1e-12)

    def test_strata_do_not_follow_the_weights_of_left_out_entries(self):
        shared = self._census_fit({"strata": "weight"})
        separate = self._census_fit({"strata": "stratum"})
        assert shared["se"] == pytest.approx(separate["se"])
        assert shared["se"] > 0

    def test_absorbed_level_of_left_out_entries_gets_no_dummy(self):
        plain = self._census_fit({})
        absorbed = self._census_fit({}, absorb=["region"])
        assert absorbed["se"] == pytest.approx(plain["se"])

    # --- reduction / clustering ---
    def test_weights_only_clusters_at_unit(self):
        # Constant weights + weights-only design injects the unit as the PSU, so the
        # survey path clusters at the unit just like the default HC1 path: identical
        # point estimate and G, SE within the small-sample-factor neighborhood.
        df = _survey_panel()
        df["weight"] = 1.0  # constant -> WLS point == OLS point
        plain = LPDiD(pre_window=2, post_window=2).fit(df, **_FIT_KW)
        surv = LPDiD(pre_window=2, post_window=2).fit(
            df, survey_design=SurveyDesign(weights="weight"), **_FIT_KW
        )
        assert surv.vcov_type == "survey_tsl"
        assert surv.n_clusters == plain.n_clusters  # injected unit-PSU == unit cluster
        assert surv.att == pytest.approx(plain.att, rel=1e-10)
        assert np.isfinite(surv.se)
        assert surv.se == pytest.approx(plain.se, rel=0.25)  # CR1 vs TSL factor

    # --- FPC ---
    def test_fpc_reduces_se(self):
        df = _survey_panel()
        with_fpc = LPDiD(post_window=2).fit(df, survey_design=_full_design(), **_FIT_KW)
        no_fpc = LPDiD(post_window=2).fit(
            df,
            survey_design=SurveyDesign(weights="weight", strata="stratum", psu="psu"),
            **_FIT_KW,
        )
        assert np.isfinite(with_fpc.se) and np.isfinite(no_fpc.se)
        assert with_fpc.se < no_fpc.se

    # --- stratification ---
    def test_stratification_changes_se(self):
        df = _survey_panel()
        strat = LPDiD(post_window=2).fit(
            df,
            survey_design=SurveyDesign(weights="weight", strata="stratum", psu="psu"),
            **_FIT_KW,
        )
        nostrat = LPDiD(post_window=2).fit(
            df, survey_design=SurveyDesign(weights="weight", psu="psu"), **_FIT_KW
        )
        assert np.isfinite(strat.se) and np.isfinite(nostrat.se)
        assert strat.se != pytest.approx(nostrat.se, rel=1e-6)

    # --- weighting moves the point estimate ---
    def test_weighting_moves_point_estimate(self):
        df = _survey_panel()  # unequal weights across strata
        plain = LPDiD(post_window=2).fit(df, **_FIT_KW)
        surv = LPDiD(post_window=2).fit(df, survey_design=_full_design(), **_FIT_KW)
        assert np.isfinite(surv.att)
        assert surv.att != pytest.approx(plain.att, rel=1e-6)

    def test_survey_with_covariates_direct_inclusion_runs(self):
        # reweight=False + covariates => direct-inclusion OLS path, survey-supported
        # (the RA path, which is rejected, requires reweight=True).
        df = _survey_panel()
        df["x"] = (np.arange(len(df)) % 7).astype(float)
        with pytest.warns(UserWarning):  # direct-inclusion homogeneity warning
            res = LPDiD(post_window=2).fit(
                df, covariates=["x"], survey_design=_full_design(), **_FIT_KW
            )
        assert res.vcov_type == "survey_tsl"
        assert np.isfinite(res.se)

    def test_survey_rank_deficient_covariate_keeps_treatment_finite(self):
        # A redundant direct-inclusion covariate (duplicate + constant) is dropped by
        # the rank handler; the survey TSL SE must stay FINITE for the identified
        # treatment effect -- the Binder sandwich is built on the kept-column design,
        # not the singular full design -- and must match the non-redundant reference
        # fit. rank_deficient_action="error" must raise.
        df = _survey_panel()
        df["x"] = np.linspace(-1.0, 1.0, len(df))
        df["xdup"] = df["x"]  # exact duplicate -> collinear with x
        df["xc"] = 1.0  # constant -> collinear with the intercept
        sd = _full_design()
        with pytest.warns(UserWarning):  # direct-inclusion homogeneity warning
            ref = LPDiD(post_window=2).fit(df, covariates=["x"], survey_design=sd, **_FIT_KW)
        with pytest.warns(UserWarning):
            red = LPDiD(post_window=2, rank_deficient_action="silent").fit(
                df, covariates=["x", "xdup", "xc"], survey_design=sd, **_FIT_KW
            )
        assert np.isfinite(ref.se)
        assert np.isfinite(red.se)  # dropped nuisance cols must NOT NaN the treatment SE
        assert red.att == pytest.approx(ref.att, rel=1e-9)  # same identified effect
        assert red.se == pytest.approx(ref.se, rel=1e-9)  # same identified SE
        # error mode raises on the rank-deficient design
        with pytest.warns(UserWarning):
            with pytest.raises((ValueError, np.linalg.LinAlgError)):
                LPDiD(post_window=2, rank_deficient_action="error").fit(
                    df, covariates=["x", "xdup", "xc"], survey_design=sd, **_FIT_KW
                )

    def test_rejects_non_survey_design_object(self):
        # A non-SurveyDesign argument raises TypeError (not an incidental AttributeError)
        df = _survey_panel()
        with pytest.raises(TypeError):
            LPDiD(post_window=2).fit(df, survey_design={"weights": "weight"}, **_FIT_KW)

    # --- metadata + idempotence ---
    def test_metadata_populated(self):
        df = _survey_panel()
        res = LPDiD(post_window=2).fit(df, survey_design=_full_design(), **_FIT_KW)
        assert res.vcov_type == "survey_tsl"
        assert res.cluster_name == "psu"
        assert res.n_strata == 4
        assert res.n_psu == 10  # (2 + 2 + 3 + 3) PSUs in the panel design
        assert res.survey_metadata is not None
        d = res.to_dict()
        assert d["inference_method"] == "survey_tsl"
        assert d["weight_type"] == "pweight"
        assert d["n_strata"] == 4 and d["n_psu"] == 10
        assert "Survey Design" in res.summary()
        assert "Taylor-linearization" in res.summary()

    def test_fit_idempotent(self):
        df = _survey_panel()
        est = LPDiD(post_window=2)
        a = est.fit(df, survey_design=_full_design(), **_FIT_KW)
        b = est.fit(df, survey_design=_full_design(), **_FIT_KW)  # repeat, same args
        assert a.att == pytest.approx(b.att, rel=1e-12)
        assert a.se == pytest.approx(b.se, rel=1e-12)
        # A re-fit WITHOUT survey_design reverts to the plain (HC1) path: survey_design
        # is a fit()-time binding, not sticky config.
        plain = est.fit(df, **_FIT_KW)
        assert plain.vcov_type == "hc1"

    def test_get_params_excludes_survey_design(self):
        # survey_design is a fit()-time argument, not a get_params() config field.
        est = LPDiD(post_window=2)
        assert "survey_design" not in est.get_params()
        clone = LPDiD(**est.get_params())  # config-only clone
        c = clone.fit(_survey_panel(), survey_design=_full_design(), **_FIT_KW)
        assert c.vcov_type == "survey_tsl"  # survey applies because passed to fit()

    def test_only_event_survey_headline_g_is_psu_count(self):
        # only_event=True (pooled is None) must still report the survey PSU count as the
        # headline G, matching cluster_name=PSU -- not the unit count. The panel design
        # has 10 PSUs across ~80 units (n_psu != n_units).
        df = _survey_panel()
        n_units = df["unit"].nunique()
        res = LPDiD(pre_window=2, post_window=2).fit(
            df, survey_design=_full_design(), only_event=True, **_FIT_KW
        )
        assert res.pooled is None
        assert res.cluster_name == "psu"
        assert res.n_psu == 10
        assert n_units != 10
        assert res.n_clusters == 10  # headline G == PSU count, NOT n_units
        assert "G=10" in res.summary()

    # --- NaN-consistency: every stratum singleton + lonely_psu="remove" ---
    def test_all_singleton_strata_remove_is_nan(self):
        base = _survey_panel().drop(columns=["stratum", "psu", "fpc", "weight"])
        df = _attach_survey_design(base, psu_per_stratum=(1, 1, 1, 1))
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu", lonely_psu="remove")
        res = LPDiD(post_window=2).fit(df, survey_design=sd, **_FIT_KW)
        row = res._pooled_row("post")
        assert_nan_inference(
            {
                "se": row["se"],
                "t_stat": row["t_stat"],
                "p_value": row["p_value"],
                "conf_int": (row["conf_low"], row["conf_high"]),
            }
        )

    # --- PSUs without a row at a horizon (#1465) ---
    @staticmethod
    def _panel_with_absent_psus():
        """20 strata of 2 PSUs, 10 treated from period 5. In 12 strata the second PSU is
        interviewed in periods 4 and 5 only, so it has no row at horizon 1."""
        rng = np.random.default_rng(3)
        shock = rng.normal(size=(40, 9))
        rows = []
        for p in range(40):
            s = p // 2
            for u in range(4):
                level = rng.normal()
                for t in range(1, 9):
                    if p % 2 and s % 10 < 6 and t not in (4, 5):
                        continue
                    d = int(s < 10 and t >= 5)
                    y = level + shock[p, t] + 2 * d + 0.3 * rng.normal()
                    rows.append((4 * p + u, p, s, t, d, y, 1.0))
        return pd.DataFrame(rows, columns=["unit", "psu", "stratum", "time", "treat", "y", "w"])

    @pytest.mark.parametrize("lonely_psu", ["remove", "certainty", "adjust"])
    @pytest.mark.parametrize("weights", ["w", None])
    @pytest.mark.parametrize("nest", [False, True])
    def test_absent_psus_stay_in_the_design(self, lonely_psu, weights, nest):
        df = self._panel_with_absent_psus()
        if nest:
            df["psu"] %= 2
        design = SurveyDesign(
            weights=weights, strata="stratum", psu="psu", lonely_psu=lonely_psu, nest=nest
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no stratum has a single PSU
            warnings.filterwarnings("ignore", message="Both survey_design.psu and cluster")
            res = LPDiD(pre_window=2, post_window=2).fit(df, survey_design=design, **_FIT_KW)
        row = res.event_study.set_index("horizon").loc[1]

        # By hand: the regression of the rows at horizon 1, with a score of zero elsewhere
        y = df.pivot(index="unit", columns="time", values="y")
        unit = df.drop_duplicates("unit").set_index("unit")
        stratum = unit["stratum"].reindex(y.index)
        rows = []
        for t in range(2, 8):
            diff = (y[t + 1] - y[t - 1]).dropna()
            treated = stratum.loc[diff.index] < 10
            keep = ~treated | (t == 5)  # clean controls, and the entry of the treated
            rows += [(u, t, float(treated[u]), diff[u]) for u in diff.index[keep]]
        sample = pd.DataFrame(rows, columns=["unit", "t", "d", "dy"])
        x = pd.get_dummies(sample["t"]).assign(d=sample["d"]).to_numpy(dtype=float)
        bread = np.linalg.inv(x.T @ x)
        beta = bread @ x.T @ sample["dy"].to_numpy()
        score = (x @ bread)[:, -1] * (sample["dy"].to_numpy() - x @ beta)
        by_psu = np.zeros((20, 2))
        np.add.at(by_psu, (sample["unit"] // 8, sample["unit"] // 4 % 2), score)
        variance = 2 * ((by_psu - by_psu.mean(axis=1, keepdims=True)) ** 2).sum()

        assert row["coefficient"] == pytest.approx(beta[-1], abs=1e-10)
        assert row["se"] == pytest.approx(np.sqrt(variance), rel=1e-10)
        assert row["n_clusters"] == 28

    def test_census_stays_a_census_without_some_of_its_psus(self):
        """Full enumeration leaves no sampling variance, also where a PSU has no row."""
        df = self._panel_with_absent_psus().assign(fpc=2)
        design = SurveyDesign(weights="w", strata="stratum", psu="psu", fpc="fpc")
        res = LPDiD(pre_window=2, post_window=2).fit(df, survey_design=design, **_FIT_KW)
        rows = res.event_study.set_index("horizon")
        np.testing.assert_allclose(rows.loc[[0, 1, 2], "se"], 0.0, atol=1e-12)

    def test_absent_psus_with_strata_in_the_weight_column(self):
        df = self._panel_with_absent_psus()
        df["w"] = df["stratum"] + 1.0
        fits = [
            LPDiD(pre_window=2, post_window=2).fit(
                df, survey_design=SurveyDesign(weights="w", strata=strata, psu="psu"), **_FIT_KW
            )
            for strata in ("w", "stratum")
        ]
        pd.testing.assert_frame_equal(fits[0].event_study, fits[1].event_study)

    def test_absent_psus_with_a_period_outside_the_domain(self):
        """Entries without a control of positive weight leave the domain, not the design."""
        df = self._panel_with_absent_psus()
        late = df["stratum"].eq(9) & df["time"].eq(5)
        df.loc[late, "treat"] = 0  # stratum 9 enters in period 6
        df.loc[df["stratum"].eq(19), "w"] = 0.0
        design = SurveyDesign(weights="w", strata="stratum", psu="psu")
        never = df["stratum"].ge(10) & df["time"].eq(7)
        rows = []
        # The controls of period 7 that are left have weight zero, or there are none
        for gone in (never & df["stratum"].ne(19), never):
            with pytest.warns(UserWarning, match="no clean control"):
                res = LPDiD(pre_window=2, post_window=2).fit(
                    df[~gone], survey_design=design, **_FIT_KW
                )
            rows.append(res.to_dataframe("event_study").set_index("event_time").loc[1])
        for column in ("att", "se", "df"):
            assert rows[0][column] == pytest.approx(rows[1][column], rel=1e-10), column
        assert np.isfinite(rows[0]["se"]) and rows[0]["df"] == 20

    def test_labels_above_2_53_stay_apart_in_a_panel_with_gaps(self):
        df = self._panel_with_absent_psus()
        df = df[~(df["unit"].eq(159) & df["time"].eq(3))]  # a gap inside one unit's periods
        fits = []
        for offset in (0, 2**53):
            shifted = df.assign(psu=df["psu"] + offset, stratum=df["stratum"] + offset)
            design = SurveyDesign(weights="w", strata="stratum", psu="psu")
            fits.append(
                LPDiD(pre_window=2, post_window=2).fit(shifted, survey_design=design, **_FIT_KW)
            )
        pd.testing.assert_frame_equal(
            fits[0].to_dataframe("event_study"), fits[1].to_dataframe("event_study")
        )
        assert fits[0].se == fits[1].se

    @pytest.mark.parametrize("noise", [0.0, 0.1])
    def test_rounding_level_survey_se_is_withheld(self, noise):
        """Without noise and effect, the standard errors are only rounding error."""
        df = self._panel_with_absent_psus()
        eps = np.random.default_rng(0).normal(size=len(df))
        df["y"] = df["unit"] + df["time"] ** 2 + noise * eps
        design = SurveyDesign(weights="w", strata="stratum", psu="psu")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = LPDiD(pre_window=2, post_window=2).fit(df, survey_design=design, **_FIT_KW)
        messages = [str(w.message) for w in caught if "rounding level" in str(w.message)]
        rows = res.event_study[res.event_study["horizon"] != -1]
        inference = ["se", "t_stat", "p_value", "conf_low", "conf_high"]
        for table in (rows, res.pooled):
            if noise:
                assert np.isfinite(table[inference].to_numpy()).all()
            else:
                assert np.abs(table["coefficient"]).max() < 1e-10
                assert np.isnan(table[inference].to_numpy()).all()
        assert len(messages) == (0 if noise else 1)
        if not noise:
            assert "horizon 1" in messages[0] and np.isnan(res.p_value)

    def test_pooled_window_keeps_absent_psus(self):
        df = self._panel_with_absent_psus()
        design = dict(weights="w", strata="stratum", psu="psu")
        fits = [
            LPDiD(pre_window=2, post_window=2).fit(
                df, survey_design=SurveyDesign(**design, lonely_psu=rule), **_FIT_KW
            )
            for rule in ("remove", "adjust")
        ]
        # The rule is for strata with one PSU, and the design has none
        assert fits[0].se == fits[1].se
        assert fits[0].n_clusters == 28

    # --- rejection paths ---
    def test_rejects_survey_with_reweight(self):
        # The reweight (equally-weighted / RA) path has no validated survey reference.
        df = _survey_panel()
        with pytest.raises(NotImplementedError):
            LPDiD(post_window=2, reweight=True).fit(
                df, survey_design=SurveyDesign(weights="weight"), **_FIT_KW
            )

    def test_rejects_survey_with_reweight_and_covariates(self):
        # RA path (reweight + covariates) is a strict subset of reweight; same guard.
        df = _survey_panel()
        df["x"] = (np.arange(len(df)) % 5).astype(float)
        with pytest.raises(NotImplementedError):
            LPDiD(post_window=2, reweight=True).fit(
                df, covariates=["x"], survey_design=_full_design(), **_FIT_KW
            )

    def test_rejects_non_pweight(self):
        df = _survey_panel()
        sd = SurveyDesign(weights="weight", weight_type="aweight")
        with pytest.raises(ValueError):
            LPDiD(post_window=2).fit(df, survey_design=sd, **_FIT_KW)

    def test_rejects_replicate_weights(self):
        df = _survey_panel()
        for j in range(1, 5):
            df[f"rw{j}"] = df["weight"] * (1.0 + 0.1 * ((j + df["unit"]) % 2))
        sd = SurveyDesign(
            weights="weight",
            replicate_weights=[f"rw{j}" for j in range(1, 5)],
            replicate_method="JK1",
        )
        with pytest.raises(NotImplementedError):
            LPDiD(post_window=2).fit(df, survey_design=sd, **_FIT_KW)

    def test_rejects_survey_column_varying_within_unit(self):
        df = _survey_panel().copy()
        df.loc[df.index[0], "weight"] = df["weight"].iloc[0] + 1.0  # break constancy
        sd = SurveyDesign(weights="weight", strata="stratum", psu="psu")
        with pytest.raises(ValueError):
            LPDiD(post_window=2).fit(df, survey_design=sd, **_FIT_KW)

    def test_accepts_underscore_and_horizon_survey_column_names(self):
        base = LPDiD(post_window=2).fit(_survey_panel(), survey_design=_full_design(), **_FIT_KW)
        for col_name in ("_weight", "horizon"):
            df = _survey_panel().rename(columns={"weight": col_name})
            sd = SurveyDesign(weights=col_name, strata="stratum", psu="psu", fpc="fpc")
            res = LPDiD(post_window=2).fit(df, survey_design=sd, **_FIT_KW)
            assert res.att == pytest.approx(base.att, rel=1e-12, abs=1e-12)
            assert res.se == pytest.approx(base.se, rel=1e-12, abs=1e-12)
            pd.testing.assert_frame_equal(res.event_study, base.event_study)


class TestLPDiDDfConvention:
    """The three-value df_convention knob on LPDiD (3.9 / M-127).

    LPDiD's DEFAULT is "cluster" — the pre-existing Stata lpdid t(G-1)
    reference, adopted at 3.9 ahead of the library-wide 4.0 flip — so the
    3.9 knob introduction moved NOTHING here. "residual"/"normal" are
    opt-ins; the degenerate lanes
    (unclustered refit, RA G<=1, saturated early return) keep literal
    df=None under every value.
    """

    @staticmethod
    def _panel(seed=21):
        rng = np.random.default_rng(seed)
        rows = []
        for u in range(60):
            entry = 6 if u % 3 == 0 else (8 if u % 3 == 1 else 99)
            for t in range(1, 13):
                d = int(entry <= t)
                rows.append(
                    dict(
                        unit=u,
                        time=t,
                        treat=d,
                        outcome=0.2 * u / 60 + 0.1 * t + 0.5 * d + rng.standard_normal() * 0.5,
                    )
                )
        return pd.DataFrame(rows)

    _kw = dict(outcome="outcome", unit="unit", time="time", treatment="treat")

    @staticmethod
    def _t_p(t_stat, df):
        from scipy import stats

        return 2 * stats.t.sf(abs(t_stat), df)

    def test_default_cluster_is_todays_g_minus_1(self):
        res = LPDiD(pre_window=2, post_window=2).fit(self._panel(), **self._kw)
        assert res.df_convention == "cluster"
        row = res.event_study.dropna(subset=["p_value"]).iloc[-1]
        G = row["n_clusters"]
        assert row["p_value"] == pytest.approx(self._t_p(row["t_stat"], G - 1), rel=1e-12)
        # provenance carries exactly G-1 per row
        finite = {v for v in res.event_study_df.values() if np.isfinite(v)}
        assert finite and all(v > 0 for v in finite)

    def test_residual_optin_moves_off_g_minus_1(self):
        data = self._panel()
        r0 = LPDiD(pre_window=2, post_window=2).fit(data, **self._kw)
        rr = LPDiD(pre_window=2, post_window=2, df_convention="residual").fit(data, **self._kw)
        row0 = r0.event_study.dropna(subset=["p_value"]).iloc[-1]
        roww = rr.event_study.dropna(subset=["p_value"]).iloc[-1]
        assert roww["coefficient"] == row0["coefficient"] and roww["se"] == row0["se"]
        assert roww["p_value"] != row0["p_value"]
        # residual df = n_eff - k_kept of the per-horizon design
        match = [
            d for d in range(2, 3000) if abs(roww["p_value"] - self._t_p(roww["t_stat"], d)) < 1e-13
        ]
        assert len(match) == 1 and match[0] > row0["n_clusters"] - 1

    def test_ra_path_residual_df_is_n_minus_k0_minus_1(self):
        """The RA (reweight) lane's 'residual' df = n_total - k0_kept - 1 (the
        pooled M-estimator's parameter count: kept nuisance coefficients plus
        the ATT). Pinned via the 'df' provenance the row carries."""
        data = self._panel()
        rr = LPDiD(pre_window=2, post_window=2, reweight=True, df_convention="residual").fit(
            data, **self._kw
        )
        # RA rows carry a df provenance entry; reconstruct one horizon's df
        assert rr.pooled_df is not None
        post_df = rr.pooled_df.get("post")
        assert post_df is not None and np.isfinite(post_df) and post_df > 0
        row = rr.pooled.loc[rr.pooled["window"] == "post"].iloc[0]
        # n_total - k0_kept - 1 < n_obs (sanity: subtracts at least the ATT)
        assert post_df < row["n_obs"]
        assert row["p_value"] == pytest.approx(self._t_p(row["t_stat"], post_df), rel=1e-12)

    def test_default_cluster_bit_identical_to_pre_knob_values(self):
        """Regression lock: the knob default reproduces the historical G-1
        inference bit-for-bit (LPDiD zero-movement guarantee)."""
        data = self._panel()
        res = LPDiD(pre_window=2, post_window=2).fit(data, **self._kw)
        ev = res.event_study.dropna(subset=["p_value"])
        for _, row in ev.iterrows():
            assert row["p_value"] == pytest.approx(
                self._t_p(row["t_stat"], row["n_clusters"] - 1), rel=1e-12
            )

    def test_normal_optin_is_z(self):
        from scipy import stats

        rn = LPDiD(pre_window=2, post_window=2, df_convention="normal").fit(
            self._panel(), **self._kw
        )
        row = rn.event_study.dropna(subset=["p_value"]).iloc[-1]
        assert row["p_value"] == pytest.approx(2 * stats.norm.sf(abs(row["t_stat"])), rel=1e-14)
        assert all(np.isnan(v) for v in rn.event_study_df.values())

    def test_survey_df_precedence_over_knob(self):
        """The survey lane keeps its own df under EVERY knob value: the
        three fits' event studies are bit-identical (the knob is never
        consulted on surveyed fits)."""
        df = _survey_panel()
        fits = {
            conv: LPDiD(pre_window=2, post_window=2, df_convention=conv).fit(
                df, survey_design=_full_design(), **_FIT_KW
            )
            for conv in ("cluster", "residual", "normal")
        }
        base = fits["cluster"]  # the default
        for conv in ("residual", "normal"):
            pd.testing.assert_frame_equal(fits[conv].event_study, base.event_study)

    def test_validation_and_transactional_set_params(self):
        with pytest.raises(ValueError, match="df_convention"):
            LPDiD(df_convention="bogus")
        est = LPDiD()
        with pytest.raises(ValueError, match="df_convention"):
            est.set_params(df_convention="bogus", alpha=0.10)
        assert est.df_convention == "cluster" and est.alpha == 0.05
        # Valid value + unknown key: the unknown-key rejection must also
        # leave the estimator fully unchanged (no partial application).
        before = est.get_params()
        with pytest.raises(ValueError, match="Unknown parameter"):
            est.set_params(df_convention="normal", nonexistent_param=1)
        assert est.get_params() == before
        assert LPDiD().get_params()["df_convention"] == "cluster"


def test_survey_subpopulation_weight_column_accepted():
    """LPDiD.fit accepts the _subpop_weight column created by SurveyDesign.subpopulation() (#1304)."""
    from diff_diff.survey import SurveyDesign

    rng = np.random.default_rng(0)
    u = np.repeat(np.arange(30), 8)
    t = np.tile(np.arange(8), 30)
    g = np.repeat([3, 5, 0], 10)[u]
    d = pd.DataFrame(
        {
            "unit": u,
            "t": t,
            "on": ((g > 0) & (t >= g)).astype(int),
            "y": rng.normal(size=240),
            "w": 1.0 + u % 2,
            "age": u % 3,
        }
    )
    design, sub = SurveyDesign(weights="w").subpopulation(d, d.age > 0)
    assert design.weights == "_subpop_weight"

    res_subpop = LPDiD(pre_window=2, post_window=1).fit(
        sub, "y", "unit", "t", "on", survey_design=design
    )
    res_renamed = LPDiD(pre_window=2, post_window=1).fit(
        sub.rename(columns={design.weights: "w_sub"}),
        "y",
        "unit",
        "t",
        "on",
        survey_design=SurveyDesign(weights="w_sub"),
    )

    assert res_subpop.att == pytest.approx(res_renamed.att, rel=1e-12, abs=1e-12)
    assert res_subpop.se == pytest.approx(res_renamed.se, rel=1e-12, abs=1e-12)
    pd.testing.assert_frame_equal(res_subpop.event_study, res_renamed.event_study)


def _nested_effects_panel():
    """48 units: each city lies in one county and in one state (#1283)."""
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"unit": np.repeat(np.arange(48), 5), "time": np.tile(np.arange(1, 6), 48)})
    first = np.where(np.arange(48) % 2, np.where(np.arange(48) < 24, 2, 3), 0)[d["unit"]]
    d["treated"] = ((first > 0) & (d["time"] >= first)).astype(int)
    d["city"] = d["unit"] // 2
    d["county"] = d["city"] // 2
    d["state"] = d["city"] // 3
    d["y"] = 0.1 * d["unit"] + d["time"] + d["treated"] + rng.normal(size=len(d))
    d["w"] = 1.0 + d["unit"] % 3
    return d


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "init_kwargs, fit_kwargs",
    [
        pytest.param({"cluster": "state"}, {}, id="clustered"),
        pytest.param({"cluster": False}, {}, id="unclustered"),
        pytest.param({}, {"survey_design": SurveyDesign(weights="w")}, id="survey"),
    ],
)
@pytest.mark.parametrize(
    "absorb",
    [
        pytest.param(["city", "county", "state"], id="fewer-rows-than-columns"),
        pytest.param(["state", "county", "city"], id="finest-effect-last"),
    ],
)
def test_absorbed_nested_effects_do_not_count_as_parameters(init_kwargs, fit_kwargs, absorb):
    d = _nested_effects_panel()

    def fit(columns):
        est = LPDiD(pre_window=2, post_window=3, **init_kwargs)
        return est.fit(
            d,
            outcome="y",
            unit="unit",
            time="time",
            treatment="treated",
            absorb=columns,
            **fit_kwargs,
        ).event_study

    finest_only = fit(["city"])
    nested = fit(absorb)

    for column in ("coefficient", "se", "n_obs"):
        np.testing.assert_allclose(nested[column], finest_only[column], rtol=1e-8)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("absorb", [["city"], ["city", "county"]])
@pytest.mark.parametrize("survey", [None, SurveyDesign(weights="w")])
def test_no_residual_row_gives_no_standard_error(absorb, survey):
    # 8 rows and rank 8: only units 0 and 1 share a city, and one of them is treated.
    d = pd.DataFrame({"unit": np.repeat(np.arange(8), 2), "time": np.tile([1, 2], 8), "w": 1.0})
    d["city"] = np.array([0, 0, 1, 2, 3, 4, 5, 6])[d["unit"]]
    d["county"] = d["city"] // 2
    d["treated"] = (d["unit"].isin([1, 5, 6, 7]) & (d["time"] == 2)).astype(int)
    d["y"] = np.random.default_rng(0).normal(size=16) + 3 * d["treated"]

    fit = LPDiD(pre_window=0, post_window=0).fit(
        d, "y", "unit", "time", "treated", absorb=absorb, survey_design=survey, only_event=True
    )

    row = fit.event_study.set_index("horizon").loc[0]
    assert np.isfinite(row["coefficient"])
    assert row[["se", "t_stat", "p_value", "conf_low", "conf_high"]].isna().all()


def test_redundant_dummies_stay_when_they_span_the_treatment():
    # The third column repeats the treatment column: no drop can identify the effect.
    design = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    names = ["intercept", "treatment_entry", "city_1"]

    kept, kept_names = LPDiD()._without_redundant_dummies(design, names, 2, 0, None)

    assert kept_names == names
    np.testing.assert_array_equal(kept, design)


def test_close_covariate_does_not_replace_an_absorbed_dummy():
    # (x - city) / 2**-29 is the treatment column: without the dummies x would hide that.
    d = pd.DataFrame({"unit": np.repeat(np.arange(4), 3), "time": np.tile([1, 2, 3], 4)})
    treated = d["unit"] % 2
    d["city"] = d["county"] = d["unit"] // 2
    d["x"] = d["city"] + 2.0**-29 * treated
    d["treated"] = treated * (d["time"] >= 2)
    d["y"] = np.array([0.0, 20.0, 0.0, 22.0])[d["unit"]] * (d["time"] == 3)

    with pytest.warns(UserWarning, match="Treatment effect cannot be identified"):
        fit = LPDiD(pre_window=0, post_window=0).fit(
            d,
            "y",
            "unit",
            "time",
            "treated",
            absorb=["city", "county"],
            covariates=["x"],
            only_event=True,
        )

    assert fit.event_study[["coefficient", "se", "p_value"]].isna().all(axis=None)
