"""HeterogeneousAdoptionDiD when units are untreated or few doses lie near 0 (#1271)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import HeterogeneousAdoptionDiD, SurveyDesign, bias_corrected_local_linear

ARGS = ("y", "dose", "period", "unit")
GAP = "do not start near 0"
FEW = "too few distinct doses near 0"


def _sample(n, untreated, lowest, seed=0, response=lambda d: 2 * d):
    rng = np.random.default_rng(seed)
    dose = rng.uniform(lowest, 1, n)
    dose[:untreated] = 0
    return dose, 0.5 + response(dose) + rng.normal(0, 0.1, n)


def _panel(dose, change, event_study=False, **unit_columns):
    """Two periods, or four with adoption in period 3 (event times -2, 0 and 1)."""
    n = len(dose)
    zero = np.zeros(n)
    noise = np.random.default_rng(99).normal(0, 0.1, n)
    doses, outcomes = [zero, dose], [zero, change]
    if event_study:
        doses, outcomes = [zero, zero, dose, dose], [noise, zero, change, change + noise]
    k = len(doses)
    frame = {
        "unit": np.tile(np.arange(n), k),
        "period": np.repeat(np.arange(1, k + 1), n),
        "dose": np.concatenate(doses),
        "y": np.concatenate(outcomes),
        **{name: np.tile(values, k) for name, values in unit_columns.items()},
    }
    return pd.DataFrame(frame)


def _fit(panel, survey_design=None, **config):
    """The results and the messages of the warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = HeterogeneousAdoptionDiD(**config).fit(panel, *ARGS, survey_design=survey_design)
    return result, [str(w.message) for w in caught]


def _iv(dose, change, weights=None, cluster=None):
    """Weighted mean difference over mean dose, and its HC1 / CR1 2SLS standard error."""
    n = len(dose)
    w = np.ones(n) if weights is None else weights
    estimate = np.average(change, weights=w) - np.average(change[dose == 0], weights=w[dose == 0])
    estimate /= np.average(dose, weights=w)
    intercept = np.average(change - estimate * dose, weights=w)
    x, z = np.c_[np.ones(n), dose], np.c_[np.ones(n), dose > 0]
    scores = z * (w * (change - intercept - estimate * dose))[:, None]
    factor = n / (n - 2)
    if cluster is not None:
        scores = np.array([scores[cluster == c].sum(axis=0) for c in np.unique(cluster)])
        g = len(scores)
        factor = g / (g - 1) * (n - 1) / (n - 2)
    bread = np.linalg.inv(z.T @ (w[:, None] * x))
    return estimate, np.sqrt((bread @ (factor * scores.T @ scores) @ bread.T)[1, 1])


class TestTooFewDoses:
    @pytest.mark.parametrize("event_study", [False, True])
    @pytest.mark.parametrize("design", ["auto", "continuous_at_zero"])
    def test_untreated_units_and_a_gap(self, design, event_study):
        dose, change = _sample(2000, 60, 0.5)
        with pytest.raises(ValueError, match=FEW) as error:
            _fit(_panel(dose, change, event_study), design=design)
        text = str(error.value)
        assert "60 of 2000 units have dose 0" in text
        assert f"the next dose is {dose[dose > 0].min():.6g}" in text
        assert "design='mass_point'" in text
        assert "widen" not in text and "bandwidth, or" not in text
        assert "qrXXinv" in str(error.value.__cause__)

    def test_mostly_untreated(self):
        with pytest.raises(ValueError, match="1600 of 2000 units have dose 0.*mass_point"):
            _fit(_panel(*_sample(2000, 1600, 0.0)))

    def test_rounded_doses_do_not_blame_untreated_units(self):
        dose, change = _sample(2000, 0, 0.0)
        dose = np.ceil(dose * 10) / 10
        dose[0] = 0
        with pytest.raises(ValueError, match=FEW) as error:
            _fit(_panel(dose, change))
        text = str(error.value)
        assert "1 of 2000 units has dose 0 and the next dose is 0.1" in text
        assert "untreated" not in text and "mass_point" not in text
        assert "use the unrounded doses" in text

    def test_complex_bandwidth_is_the_same_error(self):
        """Rounding in a near-singular pilot fit can turn the bandwidth complex."""
        seen = set()
        for seed in range(12):
            dose, change = _sample(500, 15, 0.5, seed)
            try:
                _fit(_panel(dose, change))
            except ValueError as error:
                assert FEW in str(error)
                seen.add(type(error.__cause__))
        assert seen <= {ValueError, TypeError} and seen

    def test_zero_weight_units_do_not_count(self):
        dose, change = _sample(2000, 60, 0.5)
        weight = np.r_[np.zeros(20), np.ones(1980)]
        with pytest.raises(ValueError, match="40 of 1980 units have dose 0"):
            _fit(_panel(dose, change, w=weight), survey_design=SurveyDesign(weights="w"))

    def test_other_errors_keep_their_message(self, monkeypatch):
        def stop(*args, **kwargs):
            raise ValueError("another cause")

        monkeypatch.setattr("diff_diff.had._bias_corrected_fit", stop)
        with pytest.raises(ValueError, match="another cause"):
            _fit(_panel(*_sample(500, 0, 0.0)), design="continuous_at_zero")

    def test_refused_inputs_keep_their_message(self):
        """No dose near 0 at all: the check of the inputs says so, and that stays."""
        with pytest.raises(ValueError) as error:
            _fit(_panel(*_sample(2000, 0, 0.5)), design="continuous_at_zero")
        assert FEW not in str(error.value)

    @pytest.mark.parametrize("event_study", [False, True])
    @pytest.mark.parametrize("shift", [0.0, 1e12])
    @pytest.mark.parametrize("error", [ZeroDivisionError, TypeError])
    def test_a_pilot_that_fails_from_rounding_names_the_doses(
        self, monkeypatch, error, shift, event_study
    ):
        """Rounding error can let the pilot run and then make the bandwidth formula divide by 0
        or give a complex number. Which one happens differs between platforms, so it is forced."""

        def fail(**kwargs):
            raise error

        monkeypatch.setattr("diff_diff.had._bias_corrected_fit", fail)
        dose, change = _sample(50, 2, 0.0, seed=10)
        with pytest.raises(ValueError, match=FEW):
            _fit(_panel(np.round(dose / 0.125) * 0.125, change + shift, event_study))

    @pytest.mark.parametrize("event_study", [False, True])
    @pytest.mark.parametrize("untreated", [1, 5])
    def test_fewer_than_21_units(self, untreated, event_study):
        dose, change = _sample(19, untreated, 0.0)
        with pytest.raises(ValueError, match="at least 21 units.*this sample has 19") as error:
            _fit(_panel(dose, change, event_study))
        assert "bwcheck" not in str(error.value)
        assert ("mass_point" in str(error.value)) == (untreated > 1)

    def test_direct_calls_keep_their_message(self):
        dose, change = _sample(2000, 60, 0.5)
        with pytest.raises(ValueError, match="qrXXinv.*widen the bandwidth"):
            bias_corrected_local_linear(dose, change)

    @pytest.mark.parametrize("units", [12, 60])
    def test_an_unknown_kernel_is_named_first(self, units):
        """The dose advice must not replace the error about the kernel."""
        with pytest.raises(ValueError, match="Unknown kernel 'epanechnikof'"):
            _fit(
                _panel(*_sample(units, 1, 0.0)), design="continuous_at_zero", kernel="epanechnikof"
            )


class TestGapWarning:
    @pytest.mark.parametrize("event_study", [False, True])
    @pytest.mark.parametrize("design", ["auto", "continuous_at_zero"])
    def test_once_per_fit(self, design, event_study):
        dose, change = _sample(500, 5, 0.25, response=lambda d: 2 * np.sqrt(d))
        result, messages = _fit(_panel(dose, change, event_study), design=design)
        assert np.all(np.isfinite(result.att))
        (message,) = [m for m in messages if GAP in m]
        assert f"The lowest is {dose[dose > 0].min():.6g}" in message
        assert "5 units have dose 0" in message and "mass_point" in message

    @pytest.mark.parametrize("n", [50, 500])
    @pytest.mark.parametrize("draw", ["uniform", "beta", "exponential", "rounded"])
    def test_silent_on_ordinary_doses(self, n, draw):
        rng = np.random.default_rng(3)
        dose = {
            "uniform": lambda: rng.uniform(0, 1, n),
            "beta": lambda: rng.beta(2, 2, n),
            "exponential": lambda: rng.exponential(1, n),
            "rounded": lambda: np.round(rng.uniform(0, 1, n), 2),
        }[draw]()
        dose[: n // 10] = 0
        _, messages = _fit(_panel(dose, 2 * dose + rng.normal(0, 0.1, n)))
        assert not [m for m in messages if GAP in m]

    def test_zero_weight_units_do_not_fill_the_gap(self):
        dose, change = _sample(500, 5, 0.25)
        dose[5:45] = np.linspace(0.005, 0.2, 40)
        weight = np.r_[np.ones(5), np.zeros(40), np.ones(455)]
        _, all_units = _fit(_panel(dose, change))
        assert not [m for m in all_units if GAP in m]
        _, messages = _fit(_panel(dose, change, w=weight), SurveyDesign(weights="w"))
        assert len([m for m in messages if GAP in m]) == 1

    def test_not_on_the_mass_point_design(self):
        _, messages = _fit(_panel(*_sample(500, 5, 0.25)), design="mass_point")
        assert messages == []


class TestFewerDosesThanCoefficients:
    """Rounded doses with too few distinct values for a pilot fit.

    Rounding error decides whether such a fit runs, which differs between platforms. So the
    fit is replaced by the one on the doses before rounding, which runs everywhere.
    """

    @staticmethod
    def _rounded(monkeypatch):
        """Rounded doses, the outcome changes, and the fit on the unrounded doses."""
        dose, change = _sample(50, 2, 0.0)
        direct = bias_corrected_local_linear(dose, change)

        def fit(d, y, **kwargs):
            if np.ptp(y) == 0:
                raise ZeroDivisionError  # an outcome without variation has no bandwidth
            return direct

        monkeypatch.setattr("diff_diff.had._bias_corrected_fit", fit)
        return np.round(dose / 0.125) * 0.125, change, direct

    @pytest.mark.parametrize("level", [0.0, 5.0])
    def test_a_pre_period_without_changes_does_not_stop_the_fit(self, monkeypatch, level):
        """Only that horizon is NaN; its outcome has no bandwidth at any doses."""
        dose, change, _ = self._rounded(monkeypatch)
        panel = _panel(dose, change)
        first = panel[panel.period == 1]
        panel = pd.concat([first.assign(period=0, y=level), panel])
        result, _ = _fit(panel, design="continuous_at_zero")
        assert list(result.event_times) == [-2, 0]
        assert np.isnan(result.att[0]) and np.isfinite(result.att[1])

    @pytest.mark.parametrize("event_study", [False, True])
    def test_warns_once_and_keeps_the_fit(self, monkeypatch, event_study):
        dose, change, direct = self._rounded(monkeypatch)
        panel = _panel(dose, change)
        if event_study:  # adoption in period 2, the same outcome in period 3
            panel = pd.concat([panel, panel[panel.period == 2].assign(period=3)])
        result, messages = _fit(panel, design="continuous_at_zero")
        att = (change.mean() - direct.estimate_bias_corrected) / dose.mean()
        np.testing.assert_allclose(result.att, att, rtol=1e-12)
        (message,) = [m for m in messages if "distinct doses" in m]
        assert "too few distinct doses near 0 to select a bandwidth reliably" in message
        assert "rounding error" in message and "unrounded doses" in message

    def test_silent_when_the_grid_is_fine_enough(self):
        dose, change = _sample(100, 10, 0.0)
        _, messages = _fit(_panel(np.round(dose * 20) / 20, change))
        assert not [m for m in messages if "distinct doses" in m]


class TestUntreatedMassPoint:
    @pytest.mark.parametrize("d_lower", [None, 0.0, 1e-14])
    @pytest.mark.parametrize("untreated", [5, 60, 1600])
    def test_estimate_and_se(self, untreated, d_lower):
        """Without ``vcov_type``: HC1 is the default at d_lower = 0."""
        dose, change = _sample(2000, untreated, 0.5, response=np.sin)
        result, messages = _fit(_panel(dose, change), design="mass_point", d_lower=d_lower)
        assert result.vcov_type == "hc1"
        estimate, se = _iv(dose, change)
        assert result.att == pytest.approx(estimate, rel=1e-12)
        by_hand = (change.mean() - change[dose == 0].mean()) / dose.mean()
        assert result.att == pytest.approx(by_hand, rel=1e-12)
        assert result.se == pytest.approx(se, rel=1e-10)
        assert (result.design, result.target_parameter, result.d_lower) == ("mass_point", "WAS", 0)
        assert (result.n_mass_point, result.n_above_d_lower) == (untreated, 2000 - untreated)
        assert "WAS_d_lower" not in result.summary()
        assert messages == []  # no Assumption 5/6, no advice to use untreated units

    @pytest.mark.parametrize("event_study", [False, True])
    def test_default_variance_depends_on_d_lower(self, event_study):
        dose, change = _sample(600, 60, 0.5, response=np.sin)
        for shift, default in ((0.0, "hc1"), (0.2, "classical")):
            panel = _panel(dose + shift, change, event_study)
            estimator = HeterogeneousAdoptionDiD(design="mass_point")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = estimator.fit(panel, *ARGS)
            fits = {
                v: _fit(panel, design="mass_point", vcov_type=v)[0] for v in ("classical", "hc1")
            }
            assert result.vcov_type == default
            assert {v: fits[v].vcov_type for v in fits} == {"classical": "classical", "hc1": "hc1"}
            np.testing.assert_array_equal(result.se, fits[default].se)
            assert np.all(fits["classical"].se != fits["hc1"].se)
            assert estimator.get_params()["vcov_type"] is None

    def test_cluster(self):
        dose, change = _sample(600, 60, 0.5)
        state = np.arange(600) % 30
        result, _ = _fit(_panel(dose, change, state=state), design="mass_point", cluster="state")
        assert result.se == pytest.approx(_iv(dose, change, cluster=state)[1], rel=1e-10)

    def test_survey_weights(self):
        dose, change = _sample(600, 60, 0.5)
        weight = np.random.default_rng(1).uniform(0.5, 2, 600)
        result, _ = _fit(
            _panel(dose, change, w=weight),
            SurveyDesign(weights="w"),
            design="mass_point",
        )
        estimate, se = _iv(dose, change, weights=weight)
        assert result.att == pytest.approx(estimate, rel=1e-12)
        assert result.se == pytest.approx(se, rel=1e-8)
        assert result.target_parameter == "WAS"

    def test_event_study(self):
        dose, change = _sample(600, 60, 0.5)
        panel = _panel(dose, change, True, state=np.arange(600) % 30)
        result, _ = _fit(panel, design="mass_point")
        assert result.vcov_type == "hc1"
        wide = panel.pivot(index="unit", columns="period", values="y").to_numpy()
        assert list(result.event_times) == [-2, 0, 1]
        for at, period in enumerate([0, 2, 3]):
            estimate, se = _iv(dose, wide[:, period] - wide[:, 1])
            assert result.att[at] == pytest.approx(estimate, rel=1e-10)
            assert result.se[at] == pytest.approx(se, rel=1e-10)
        assert result.target_parameter == "WAS"
        clustered, _ = _fit(panel, design="mass_point", cluster="state", seed=1)
        assert np.isfinite(clustered.cband_crit_value)

    @pytest.mark.parametrize("event_study", [False, True])
    @pytest.mark.parametrize("ratio", [1e-16, 1e16])
    def test_very_unequal_weights(self, ratio, event_study):
        """Each arm is scaled by its own weight total, so neither gets lost."""
        dose, change = _sample(100, 5, 0.5, seed=7)
        weight, cluster = np.where(dose == 0, ratio, 1.0), np.arange(100) % 20
        panel = _panel(dose, change, event_study, w=weight, psu=cluster)
        wide = panel.pivot(index="unit", columns="period", values="y").to_numpy()
        changes = [wide[:, k] - wide[:, 1] for k in (0, 2, 3)] if event_study else [change]
        treated = dose > 0
        share = np.where(treated, 1 / treated.sum(), -1 / (~treated).sum())
        scores = []
        for dy in changes:
            slope = (dy[treated].mean() - dy[~treated].mean()) / dose[treated].mean()
            residual = dy - dy[~treated].mean() - slope * dose
            scores.append(share * residual / dose[treated].mean())
        by_unit = [np.sqrt(100 / 98 * (s**2).sum()) for s in scores]
        totals = [np.bincount(cluster, weights=s) for s in scores]
        by_psu = [np.sqrt(20 / 19 * 99 / 98 * (t**2).sum()) for t in totals]
        for design, expected in (
            (SurveyDesign(weights="w"), by_unit),
            (SurveyDesign(weights="w", psu="psu"), by_psu),
        ):
            result, _ = _fit(panel, design, design="mass_point", seed=1)
            np.testing.assert_allclose(result.se, np.squeeze(expected), rtol=1e-10)
            if event_study:
                assert 1.9 < result.cband_crit_value < 3.5
                half = result.cband_crit_value * np.array(expected)
                np.testing.assert_allclose(result.cband_high - result.att, half, rtol=1e-8)

    def test_event_study_refuses_a_change_of_treatment_status(self):
        rng = np.random.default_rng(0)
        dose = np.r_[np.zeros(20), np.full(40, 1e-13), rng.uniform(0.5, 1, 40)]
        panel = _panel(dose, 2 * dose + rng.normal(0, 0.1, 100), True)
        constant, _ = _fit(panel, design="mass_point")
        assert np.all(np.isfinite(constant.se))
        middle = panel.unit.between(20, 59)
        for period in (3, 4):
            switch = panel.assign(dose=panel.dose.mask(middle & (panel.period == period), 0.0))
            if period == 3:  # treated from period 4 only: two adoption dates
                with pytest.raises(ValueError, match="Staggered"):
                    _fit(switch, design="mass_point")
                continue
            with pytest.raises(ValueError, match=r"40 unit\(s\).*periods \(3, 4\)"):
                _fit(switch, design="mass_point")

    def test_event_study_refuses_a_small_dose_that_changes(self):
        """The shared check allows a change of 1e-12 times the largest dose with positive weight."""
        rng = np.random.default_rng(0)
        dose = np.r_[np.zeros(20), rng.uniform(0.5, 1, 80)]
        change = 2 * dose + rng.normal(0, 0.1, 100)
        tiny = _panel(1e-13 * dose, change, True)
        huge = _panel(np.r_[dose, 1e12], np.r_[change, 0.0], True).assign(w=1.0)
        huge.loc[huge.unit == 100, "w"] = 0.0
        for panel, design, message in (
            (tiny, None, r"80 unit\(s\) differs"),
            # The huge dose has weight 0, so the shared check already sees the change.
            (huge, SurveyDesign(weights="w"), "requires constant dose within unit"),
        ):
            constant, _ = _fit(panel, design="mass_point", survey_design=design)
            assert np.all(np.isfinite(constant.se))
            doubled = panel.assign(
                dose=panel.dose.mask((panel.period == 4) & (panel.unit < 100), 2 * panel.dose)
            )
            with pytest.raises(ValueError, match=message):
                _fit(doubled, design="mass_point", survey_design=design)

    def test_event_study_ignores_the_dose_of_a_unit_with_zero_weight(self):
        rng = np.random.default_rng(0)
        dose = np.r_[np.zeros(30), rng.uniform(0.5, 1, 70), 1e-13]
        panel = _panel(dose, 2 * dose + rng.normal(0, 0.1, 101), True)
        panel["w"] = (panel.unit < 100).astype(float)
        ends = panel.assign(dose=panel.dose.mask((panel.unit == 100) & (panel.period == 4), 0.0))
        design = SurveyDesign(weights="w")
        expected, _ = _fit(panel, design="mass_point", survey_design=design, seed=1)
        result, _ = _fit(ends, design="mass_point", survey_design=design, seed=1)
        assert np.all(np.isfinite(result.se))
        for field in ("att", "se", "p_value", "cband_low"):
            np.testing.assert_array_equal(getattr(result, field), getattr(expected, field))

    @pytest.mark.parametrize("config", ["hc1", "classical", "cluster", "survey"])
    @pytest.mark.parametrize("dose_unit", [1e-9, 1.0, 1e9])
    @pytest.mark.parametrize("event_study", [False, True])
    def test_a_standard_error_at_rounding_level_is_withheld(self, event_study, dose_unit, config):
        """Every unit changes by 0.1, so the effect and its standard error are 0."""
        panel = _panel(np.r_[0.0, 0.0, np.ones(6)] * dose_unit, np.zeros(8), event_study)
        post = panel.period >= (3 if event_study else 2)
        panel["y"] = np.where(post, 0.1, 0.0)
        panel["w"], panel["c"] = 1.0, panel.unit
        options = {
            "cluster": {"cluster": "c"},
            "survey": {"survey_design": SurveyDesign(weights="w")},
        }.get(config, {"vcov_type": config})
        result, messages = _fit(panel, design="mass_point", **options)
        later = np.asarray(result.event_times) >= 0 if event_study else np.array([True])
        assert np.all(np.abs(np.atleast_1d(result.att)[later]) * dose_unit < 1e-15)
        for field in ("se", "t_stat", "p_value"):
            assert np.all(np.isnan(np.atleast_1d(getattr(result, field))[later]))
        assert sum("rounding level" in m for m in messages) == 1

        noisy = panel.assign(y=panel.y + np.random.default_rng(0).normal(0, 1e-6, len(panel)))
        result, messages = _fit(noisy, design="mass_point", **options)
        assert np.all(np.isfinite(result.se)) and not any("rounding level" in m for m in messages)

    def test_rounding_level_is_judged_by_the_periods_of_each_horizon(self):
        rng = np.random.default_rng(0)
        dose = np.r_[np.zeros(30), rng.uniform(0.5, 1, 70)]
        panel = _panel(dose, 2 * dose + rng.normal(0, 0.1, 100), True)
        shifted = panel.assign(y=panel.y + 1e12 * (panel.period == 4))
        expected, _ = _fit(panel, design="mass_point", cluster="unit", seed=1)
        result, messages = _fit(shifted, design="mass_point", cluster="unit", seed=1)
        assert list(result.event_times) == [-2, 0, 1]
        np.testing.assert_array_equal(result.se[:2], expected.se[:2])
        assert np.isnan(result.se[2]) and np.isnan(result.cband_low[2])
        assert np.all(np.isfinite(result.cband_low[:2]))
        assert sum("event time 1" in m for m in messages) == 1

    @pytest.mark.parametrize("event_study", [False, True])
    def test_no_treated_unit_with_positive_weight(self, event_study):
        panel = _panel(*_sample(100, 30, 0.5), event_study)
        panel["w"] = (panel.dose.groupby(panel.unit).transform("max") == 0).astype(float)
        with pytest.raises(ValueError, match="no unit with positive weight is treated"):
            _fit(panel, design="mass_point", survey_design=SurveyDesign(weights="w"))

    @pytest.mark.parametrize("labels", ["integer", "object", "date", "elapsed", "ordered"])
    @pytest.mark.parametrize("lowest", [0.0, 0.5])
    def test_a_panel_in_which_treatment_ends_is_refused(self, lowest, labels):
        dose, change = _sample(100, 30, 0.5)
        panel = _panel(np.maximum(dose, lowest), change)
        periods = {
            "integer": [1, 2],
            "object": [1, 2],
            "elapsed": list(pd.to_timedelta([1, 2], unit="D")),
            "date": list(pd.to_datetime(["2020-01-01", "2021-01-01"])),
            "ordered": ["z", "a"],
        }[labels]

        def relabel(first, second):
            period = panel.period.map({1: first, 2: second})
            if labels == "object":
                period = period.astype(object)
            if labels == "ordered":
                period = period.astype(pd.CategoricalDtype(periods, ordered=True))
            return panel.assign(period=period)

        result, _ = _fit(relabel(*periods), design="mass_point")
        assert np.isfinite(result.se)
        with pytest.raises(ValueError, match="treatment ends"):
            _fit(relabel(*periods[::-1]), design="mass_point")

    def test_event_study_linear_trends(self):
        dose, change = _sample(600, 60, 0.5)
        panel = _panel(dose, change, True)
        result = HeterogeneousAdoptionDiD(design="mass_point", vcov_type="hc1").fit(
            panel, *ARGS, trends_lin=True
        )
        wide = panel.pivot(index="unit", columns="period", values="y").to_numpy()
        trend = wide[:, 1] - wide[:, 0]
        estimate, _ = _iv(dose, wide[:, 2] - wide[:, 1] - trend)
        assert result.att[list(result.event_times).index(0)] == pytest.approx(estimate, rel=1e-10)

    def test_auto_never_selects_it(self):
        result, _ = _fit(_panel(*_sample(500, 5, 0.25)))
        assert result.design == "continuous_at_zero"

    @pytest.mark.parametrize("event_study", [False, True])
    def test_override_above_the_minimum_is_refused_next_to_a_huge_dose(self, event_study):
        dose, change = _sample(100, 20, 0.5)
        dose[-1] = 1e12
        with pytest.raises(ValueError, match="d_lower to equal the support infimum"):
            _fit(_panel(dose, change, event_study), design="mass_point", d_lower=0.5)

    def test_counts_use_the_same_zero_as_the_estimate(self):
        dose = np.r_[np.zeros(10), np.full(10, 1e-13), np.linspace(1, 2, 30)]
        change = 2 * dose + np.random.default_rng(0).normal(0, 0.1, 50)
        result, _ = _fit(_panel(dose, change), design="mass_point")
        assert (result.n_control, result.n_mass_point, result.n_treated) == (10, 10, 40)
        assert result.att == pytest.approx(_iv(dose, change)[0], rel=1e-12)

    @pytest.mark.parametrize("event_study", [False, True])
    def test_dose_unit_does_not_matter(self, event_study):
        dose, change = _sample(50, 10, 1.0)
        dose[10:] = np.linspace(1, 2, 40)
        usual, _ = _fit(_panel(dose, change, event_study), design="mass_point")
        tiny, _ = _fit(_panel(dose * 1e-13, change, event_study), design="mass_point")
        np.testing.assert_allclose(tiny.att, usual.att * 1e13, rtol=1e-9)
        np.testing.assert_allclose(tiny.se, usual.se * 1e13, rtol=1e-9)

    def test_near_zero_doses_are_not_untreated(self):
        dose, change = _sample(500, 50, 0.5)
        dose[:50] = 1e-14
        with pytest.raises(ValueError, match="no unit has a dose of exactly 0"):
            _fit(_panel(dose, change), design="mass_point", d_lower=0.0)


class TestOneUnitOrClusterOnASide:
    @staticmethod
    def _withheld(result, messages, side, level):
        assert np.all(np.isfinite(result.att))
        for name in ("se", "t_stat", "p_value"):
            assert np.all(np.isnan(getattr(result, name)))
        (message,) = [m for m in messages if "side of" in m]
        assert f"the {side} side of design='mass_point' at d_lower=0 rests on" in message
        assert level in message

    @pytest.mark.parametrize("event_study", [False, True])
    @pytest.mark.parametrize("untreated,side", [(1, "comparison"), (199, "treated")])
    def test_unit(self, untreated, side, event_study):
        dose, change = _sample(200, untreated, 0.5)
        result, messages = _fit(_panel(dose, change, event_study), design="mass_point")
        self._withheld(result, messages, side, "a single unit")

    @pytest.mark.parametrize("event_study", [False, True])
    def test_cluster(self, event_study):
        dose, change = _sample(200, 10, 0.5)
        panel = _panel(dose, change, event_study, state=np.arange(200) // 10)
        result, messages = _fit(panel, design="mass_point", cluster="state")
        self._withheld(result, messages, "comparison", "a single 'state' cluster")
        if event_study:
            assert np.isnan(result.cband_crit_value) and result.cband_low is None

    @pytest.mark.parametrize("event_study", [False, True])
    def test_sampled_psu(self, event_study):
        dose, change = _sample(200, 10, 0.5)
        panel = _panel(dose, change, event_study, w=np.ones(200), psu=np.arange(200) // 10)
        design = SurveyDesign(weights="w", psu="psu")
        result, messages = _fit(panel, design, design="mass_point", vcov_type="hc1")
        self._withheld(result, messages, "comparison", "a single sampled cluster (PSU)")
        if event_study:
            assert np.isnan(result.cband_crit_value) and result.cband_low is None

    @pytest.mark.parametrize(
        "lonely_psu, level",
        [("remove", "that the variance uses"), ("certainty", None), ("adjust", None)],
    )
    def test_psus_that_the_variance_leaves_out(self, lonely_psu, level):
        """The untreated units are two PSUs, each alone in its stratum."""
        dose, change = _sample(200, 20, 0.5)
        psu = np.arange(200) // 10
        panel = _panel(dose, change, w=np.ones(200), psu=psu, s=np.minimum(psu, 2))
        design = SurveyDesign(weights="w", strata="s", psu="psu", lonely_psu=lonely_psu)
        result, messages = _fit(panel, design, design="mass_point", vcov_type="hc1")
        if level is None:
            assert result.se > 0 and not any("side of" in m for m in messages)
        else:
            self._withheld(result, messages, "comparison", level)

    def test_two_untreated_units_keep_inference(self):
        result, messages = _fit(_panel(*_sample(200, 2, 0.5)), design="mass_point")
        assert result.se > 0 and messages == []


# auto design, seed 0, main at 9e3cf3644: (untreated of 500, lowest dose) -> att, se, h
UNCHANGED = {
    (0, 0.0): (1.8875223194544855, 0.06966861950291278, 0.17260713989674137),
    (5, 0.0): (1.90945841442524, 0.05201410110229198, 0.1817915356172116),
    (50, 0.0): (1.9477920363124483, 0.026651894803020305, 0.2909577559696973),
    (150, 0.1): (1.9810372793174484, 0.01863611297642781, 0.9973092637652426),
    (5, 0.25): (1.9568398480374045, 0.04273676175907508, 0.9979074518419082),
}


@pytest.mark.parametrize("case", sorted(UNCHANGED))
def test_working_fits_are_unchanged(case):
    result, _ = _fit(_panel(*_sample(500, *case)))
    got = (result.att, result.se, result.bandwidth_diagnostics.h_mse)
    assert got == pytest.approx(UNCHANGED[case], rel=1e-9)
