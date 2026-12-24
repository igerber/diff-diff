"""Removing two-way fixed effects precisely when a fit has covariates.

The alternating projections stop at an absolute tolerance. On an unbalanced panel
that let a covariate exactly tied to the treatment pass the rank check (TWFE gave
2.4572 with an SE above 1,000 and no warning), and let a covariate's units and level move
the estimate. Fits with covariates now repeat the projections on columns
rescaled to size 1, to 1e-12 (REGISTRY "Absorbed Fixed Effects with Survey
Weights"). ``WooldridgeDiD`` does this in its own code; its cases here are guards.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff.utils
from diff_diff import DifferenceInDifferences, SurveyDesign, TwoWayFixedEffects, WooldridgeDiD
from tests.helpers.ragged_panel import first_difference_att, ragged

NOT_IDENTIFIED = r"cannot be identified|not identified"


def _fit(kind, d, covariates, survey_design=None):
    """``(results, warning texts)``; raises what the fit raises."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if kind == "twfe":
            res = TwoWayFixedEffects(cluster="c").fit(
                d,
                "y",
                "treated",
                post="post",
                unit="unit",
                covariates=covariates,
                survey_design=survey_design,
            )
        elif kind == "wooldridge":
            res = WooldridgeDiD(cluster="c").fit(
                d, "y", "unit", "t", "g", exovar=covariates, survey_design=survey_design
            )
        else:
            res = DifferenceInDifferences(cluster="c").fit(
                d,
                "y",
                "treated",
                "post",
                covariates=covariates,
                absorb=["unit", "t"],
                survey_design=survey_design,
            )
    return res, [str(w.message) for w in caught]


class TestTiedCovariate:
    @pytest.mark.parametrize("python_backend", [False, True])
    @pytest.mark.parametrize("unit_of_x", [1.0, 0.5])
    @pytest.mark.parametrize("kind", ["twfe", "wooldridge"])
    def test_a_covariate_tied_to_the_treatment_is_caught(
        self, kind, unit_of_x, python_backend, monkeypatch
    ):
        if python_backend:
            monkeypatch.setattr(diff_diff.utils, "HAS_RUST_BACKEND", False)
        # x is the treatment minus the period effect, times unit_of_x
        d = ragged(59, unit_of_x=unit_of_x)
        try:
            res, texts = _fit(kind, d, ["x"])
        except ValueError as exc:
            assert re.search(NOT_IDENTIFIED, str(exc)), str(exc)
            return
        # Otherwise one of the tied columns is dropped, with the rank warning
        assert any("collinear" in t or "Rank-deficient" in t for t in texts), texts
        assert np.isfinite(res.att) and np.isfinite(res.se)
        # The column dropped is the covariate (the twin of the treatment)
        without, _ = _fit(kind, d, None)
        assert res.att == pytest.approx(without.att, rel=1e-9)
        assert res.se == pytest.approx(without.se, rel=1e-6)


class TestUnitsOfACovariate:
    @staticmethod
    def _panel(weighted, unit_of_x=1.0, shift=0.0):
        d = ragged(60, separate=(59,))
        d["w"] = 1.0 + d["c"] % 3 if weighted else 1.0
        unscaled = d["x"].copy()
        d["x"] = unit_of_x * unscaled + shift
        return d, unscaled

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("kind", ["twfe", "did_absorb", "wooldridge"])
    def test_the_units_and_level_of_a_covariate_do_not_change_the_fit(self, kind, weighted):
        survey = SurveyDesign(weights="w") if weighted else None
        d, unscaled = self._panel(weighted)
        base, _ = _fit(kind, d, ["x"], survey)
        assert base.att == pytest.approx(first_difference_att(d, unscaled), abs=1e-8)
        assert base.se > 0
        for unit_of_x, shift in (
            (1e-6, 0.0),
            (1e-9, 0.0),
            (1e-12, 0.0),
            (1e6, 0.0),
            (1.0, 1e6),
            (1e-6, 1.0),
        ):
            d, unscaled = self._panel(weighted, unit_of_x, shift)
            res, texts = _fit(kind, d, ["x"], survey)
            assert not any("collinear with the absorbed" in t and "'x'" in t for t in texts)
            # The reference uses the unscaled covariate
            assert res.att == pytest.approx(first_difference_att(d, unscaled), abs=1e-8)
            np.testing.assert_allclose(
                [res.se, *res.conf_int], [base.se, *base.conf_int], atol=1e-7, rtol=0
            )

    @pytest.mark.parametrize("kind", ["twfe", "did_absorb"])
    def test_replicate_refits_do_not_depend_on_the_units_of_a_covariate(self, kind):
        """JK1 by cluster: every refit removes the fixed effects as precisely."""
        separate = (56, 57, 58, 59)  # dropping one still leaves the covariate identified
        d = ragged(60, separate=separate)
        unscaled, d["x"] = d["x"].copy(), 1e-10 * d["x"]
        reps = {f"r{c}": np.where(d["c"] == c, 0.0, 60 / 59) for c in range(60)}
        d = pd.concat([d, pd.DataFrame(reps, index=d.index)], axis=1)
        survey = SurveyDesign(
            weights="w", replicate_weights=list(reps), replicate_method="JK1", mse=True
        )
        res, _ = _fit(kind, d, ["x"], survey)
        att = first_difference_att(d, unscaled)
        refits = [first_difference_att(d.assign(w=w), unscaled) for w in reps.values()]
        se = np.sqrt(59 / 60 * np.sum((np.array(refits) - att) ** 2))
        assert se > 1e-4
        assert res.att == pytest.approx(att, abs=1e-8)
        assert res.se == pytest.approx(se, rel=1e-6)

    def test_a_level_far_above_the_variation_is_still_absorbed(self):
        # The stated limit: outside SunAbraham draws the snap is relative to the
        # raw norm, so a level 1e12 times the variation looks absorbed (as before).
        d, _ = self._panel(False, 1e-9, 1e3)
        res, texts = _fit("twfe", d, ["x"])
        assert any("['x'] are collinear with the absorbed" in t for t in texts), texts
        without, _ = _fit("twfe", d, None)
        assert res.att == pytest.approx(without.att, rel=1e-9)
