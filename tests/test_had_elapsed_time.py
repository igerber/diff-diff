"""HeterogeneousAdoptionDiD event studies measure elapsed time (input contract IC-14, #1324).

Event times and the ``trends_lin`` adjustment are differences of the period labels, not
positions in the list of periods.
"""

import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from diff_diff import HeterogeneousAdoptionDiD, SurveyDesign
from diff_diff.had_pretests import (
    did_had_pretest_workflow,
    joint_homogeneity_test,
    joint_pretrends_test,
)

ARGS = ("y", "dose", "period", "unit")
UNEVEN = "not evenly spaced"


def _panel(periods, start, trend=0.0, lowest=0.5, seed=0, n=200):
    """Treatment from ``start`` without an effect; unit ``i`` has slope ``trend * g(dose_i)``.

    ``g`` is not linear in the dose, so a trend left in the outcome also fails the
    homogeneity test. The noise does not depend on ``periods`` or ``trend``.
    """
    rng = np.random.default_rng(seed)
    dose = np.r_[np.full(60, lowest), rng.uniform(1, 2, n - 60)]
    noise = rng.normal(0, 0.1, (n, len(periods)))
    slope = trend * (dose + np.sin(6 * dose))
    return pd.DataFrame(
        [
            (i, t, dose[i] if k >= periods.index(start) else 0.0, slope[i] * t + noise[i, k])
            for i in range(n)
            for k, t in enumerate(periods)
        ],
        columns=["unit", "period", "dose", "y"],
    )


def _relabel(panel, kind):
    """``panel`` with its periods 1 to 4 as labels that have no elapsed time."""
    labels = {
        "yearly dates": pd.to_datetime([f"20{y}-01-01" for y in (21, 22, 23, 24)]),
        "uneven dates": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-06-01", "2020-07-01"]),
        "time zone": pd.date_range("2020-01-01", periods=4, tz="Europe/Berlin"),
        "categories": pd.Categorical(list("zbxa"), list("zbcxa"), ordered=True),
        "even categories": pd.Categorical(list("zbxa"), list("zbxa"), ordered=True),
    }[kind]
    return panel.assign(period=labels.take(panel["period"].to_numpy() - 1))


def _call(function, *args, **kwargs):
    """The result and the IC-14 warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return result, [w for w in caught if UNEVEN in str(w.message)]


def _fit(panel, trends_lin=False, **config):
    config = {"design": "mass_point", **config}
    return _call(HeterogeneousAdoptionDiD(**config).fit, panel, *ARGS, trends_lin=trends_lin)


class TestFit:
    @pytest.mark.parametrize(
        "periods, start, labels, detrended",
        [
            ([1, 2, 3, 4], 3, [-2, 0, 1], [0, 1]),
            ([1, 2, 3, 5], 3, [-2, 0, 2], [0, 2]),
            ([1, 3, 4, 5], 4, [-3, 0, 1], [0, 1]),
            ([1, 2, 4, 7, 9], 7, [-6, -5, 0, 2], [-6, 0, 2]),
        ],
    )
    def test_unit_trends_do_not_reach_the_estimates(self, periods, start, labels, detrended):
        """A linear trend of each unit leaves nothing once it is removed, on any spacing."""
        plain, _ = _fit(_panel(periods, start))
        assert plain.event_times.tolist() == labels
        flat, _ = _fit(_panel(periods, start), trends_lin=True)
        steep, _ = _fit(_panel(periods, start, trend=3.0), trends_lin=True)
        assert steep.event_times.tolist() == detrended
        np.testing.assert_allclose(steep.att, flat.att, atol=1e-10)
        np.testing.assert_allclose(steep.se, flat.se, atol=1e-10)

    @pytest.mark.parametrize("trends_lin", [False, True])
    @pytest.mark.parametrize(
        "design, lowest",
        [
            ("mass_point", 0.5),
            ("mass_point", 0.0),  # judges each horizon by the scale of its own periods
            ("continuous_at_zero", None),
        ],
    )
    def test_even_spacing_only_scales_the_labels(self, design, lowest, trends_lin):
        near, far = [1, 2, 3, 4, 5], [2006, 2008, 2010, 2012, 2014]
        panel = _panel(near, 4, trend=0.1, lowest=lowest or 0.0)
        if lowest is None:
            dose = np.linspace(0, 1, 200)
            panel["dose"] = np.where(panel["period"] >= 4, dose[panel["unit"]], 0.0)
        one, warned = _fit(panel, trends_lin, design=design)
        spread = panel.assign(period=panel["period"].map(dict(zip(near, far))))
        two, warned_two = _fit(spread, trends_lin, design=design)
        assert not warned and not warned_two
        assert one.event_times.tolist() == ([-3, 0, 1] if trends_lin else [-3, -2, 0, 1])
        assert two.event_times.tolist() == [2 * e for e in one.event_times]
        np.testing.assert_array_equal(two.att, one.att)
        np.testing.assert_array_equal(two.se, one.se)
        assert np.isfinite(two.se).all()

    @pytest.mark.parametrize("trends_lin", [False, True])
    def test_uneven_periods_warn_once(self, trends_lin):
        _, warned = _fit(_panel([1, 2, 3, 5], 3), trends_lin)
        assert len(warned) == 1
        assert str(warned[0].message).startswith("HeterogeneousAdoptionDiD: ")

    @pytest.mark.parametrize("kind", ["uneven dates", "categories"])
    def test_periods_without_a_number_count_positions(self, kind):
        """Also with a gap: June follows February, and category "c" has no rows."""
        panel = _panel([1, 2, 3, 4], 3, trend=0.2)
        expected, _ = _fit(panel)
        result, warned = _fit(_relabel(panel, kind))
        assert not warned
        assert result.event_times.tolist() == expected.event_times.tolist()
        np.testing.assert_array_equal(result.att, expected.att)

    @pytest.mark.parametrize("trends_lin", [False, True])
    @pytest.mark.parametrize("number", [int, float])
    def test_whole_numbers_stored_as_objects(self, number, trends_lin):
        """IC-13: such a column is read as a numeric one."""
        panel = _panel([1, 2, 3, 5], 3, trend=1.0)
        want, _ = _fit(panel, trends_lin)
        stored = panel.assign(period=panel["period"].map(number).astype(object))
        got, warned = _fit(stored, trends_lin)
        assert len(warned) == 1
        np.testing.assert_array_equal(got.event_times, want.event_times)
        np.testing.assert_array_equal(got.att, want.att)
        np.testing.assert_array_equal(got.se, want.se)

    def test_text_periods_have_no_order(self):
        panel = _panel([1, 2, 3, 4], 3)
        with pytest.raises(ValueError, match="ordered time column"):
            _fit(panel.assign(period=panel["period"].astype(str).astype(object)))

    def test_fractional_periods(self):
        """Refused where they would be event times; two periods are only told apart."""
        panel = _panel([1, 2, 3, 4], 3)
        halves = panel.assign(period=panel["period"] / 2)
        with pytest.raises(ValueError, match="must be whole numbers.*IC-19"):
            _fit(halves)
        two = halves[halves["period"].isin([1.0, 1.5])]
        result, _ = _fit(two)
        assert np.isfinite(result.att)

    def test_narrow_unsigned_periods(self):
        """uint8 differences below zero would wrap around."""
        panel = _panel([1, 2, 3, 4], 3)
        result, _ = _fit(panel.assign(period=panel["period"].astype("uint8")))
        assert result.event_times.tolist() == [-2, 0, 1]

    def test_one_pre_period_has_no_trend(self):
        with pytest.raises(ValueError, match="at least two pre-treatment periods"):
            _fit(_panel([2, 5, 8], 5), trends_lin=True)


@pytest.mark.parametrize(
    "periods, start, earlier",
    [
        ([1, 2, 3, 4, 5], 4, [1]),
        ([2, 4, 6, 8, 10], 8, [2]),
        ([1, 2, 3, 4, 7], 4, [1]),
        ([1, 3, 4, 5, 6], 5, [1]),
        ([1, 2, 5, 6, 7], 6, [1]),
    ],
)
class TestJointTests:
    """With ``trends_lin=True`` the statistics do not depend on the units' linear trends."""

    OPTIONS = dict(n_bootstrap=99, seed=1, trends_lin=True)

    def _data(self, periods, start):
        before = [t for t in periods if t < start]
        after = [t for t in periods if t >= start]
        panels = (_panel(periods, start), _panel(periods, start, trend=3.0))
        return panels, before[-1], after, len(set(np.diff(periods))) > 1

    def test_pretrends(self, periods, start, earlier):
        panels, base, _, uneven = self._data(periods, start)
        (flat, _), (steep, warned) = (
            _call(joint_pretrends_test, p, *ARGS, earlier, base, **self.OPTIONS) for p in panels
        )
        assert steep.cvm_stat_joint == pytest.approx(flat.cvm_stat_joint, rel=1e-8)
        assert steep.p_value == flat.p_value
        assert len(warned) == uneven

    def test_homogeneity(self, periods, start, earlier):
        panels, base, after, uneven = self._data(periods, start)
        (flat, _), (steep, warned) = (
            _call(joint_homogeneity_test, p, *ARGS, after, base, **self.OPTIONS) for p in panels
        )
        assert steep.cvm_stat_joint == pytest.approx(flat.cvm_stat_joint, rel=1e-8)
        assert steep.p_value == flat.p_value
        assert len(warned) == uneven

    def test_workflow(self, periods, start, earlier):
        panels, _, _, uneven = self._data(periods, start)
        (flat, _), (steep, warned) = (
            _call(did_had_pretest_workflow, p, *ARGS, **self.OPTIONS) for p in panels
        )
        for name in ("pretrends_joint", "homogeneity_joint"):
            a, b = getattr(steep, name), getattr(flat, name)
            assert a.cvm_stat_joint == pytest.approx(b.cvm_stat_joint, rel=1e-8)
        assert len(warned) == uneven
        assert all(w.filename == __file__ for w in warned)

    def test_no_warning_without_the_trend(self, periods, start, earlier):
        """Without ``trends_lin`` the tests only order the periods."""
        panels, _, _, _ = self._data(periods, start)
        _, warned = _call(did_had_pretest_workflow, panels[0], *ARGS, n_bootstrap=99, seed=1)
        assert not warned


def _surfaces(panel, **kwargs):
    """The four entry points that take ``trends_lin``, as calls without arguments."""
    first, last, treated = (panel["period"][k] for k in range(3))
    fit = HeterogeneousAdoptionDiD(design="mass_point", vcov_type="hc1").fit
    options = dict(n_bootstrap=99, seed=1, trends_lin=True, **kwargs)
    return {
        "HeterogeneousAdoptionDiD": lambda: fit(panel, *ARGS, trends_lin=True, **kwargs),
        "joint_pretrends_test": lambda: joint_pretrends_test(
            panel, *ARGS, [first], last, **options
        ),
        "joint_homogeneity_test": lambda: joint_homogeneity_test(
            panel, *ARGS, [treated], last, **options
        ),
        "did_had_pretest_workflow": lambda: did_had_pretest_workflow(panel, *ARGS, **options),
    }


SURFACES = [
    "HeterogeneousAdoptionDiD",
    "joint_pretrends_test",
    "joint_homogeneity_test",
    "did_had_pretest_workflow",
]


@pytest.mark.parametrize("surface", SURFACES)
class TestTrendNeedsNumericPeriods:
    """Dates and categories have no elapsed time, so ``trends_lin=True`` refuses them."""

    @pytest.mark.parametrize(
        "kind, clause",
        [
            ("yearly dates", "IC-12"),
            ("uneven dates", "IC-12"),
            ("time zone", "IC-12"),
            ("categories", "IC-13"),
            ("even categories", "IC-13"),
        ],
    )
    def test_refused_whatever_the_spacing(self, surface, kind, clause):
        call = _surfaces(_relabel(_panel([1, 2, 3, 4], 3), kind))[surface]
        with pytest.raises(TypeError, match=rf"^{surface}: .*Number the periods.*{clause}"):
            call()

    @pytest.mark.parametrize("kind", [None, "yearly dates", "categories"])
    def test_a_survey_design_keeps_its_own_error(self, surface, kind):
        panel = _panel([1, 2, 3, 4], 3).assign(w=1.0)
        panel = panel if kind is None else _relabel(panel, kind)
        call = _surfaces(panel, survey_design=SurveyDesign(weights="w"))[surface]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(NotImplementedError, match="survey"):
                call()

    @pytest.mark.parametrize("kind", [None, "yearly dates", "categories"])
    def test_two_periods_keep_their_own_error(self, surface, kind):
        panel = _panel([1, 2, 3, 4], 3)
        panel = panel if kind is None else _relabel(panel, kind)
        labels = [panel["period"][k] for k in (1, 2)]
        two = panel[panel["period"].isin(labels)]
        options = dict(n_bootstrap=99, trends_lin=True)
        calls = {
            "HeterogeneousAdoptionDiD": lambda: _fit(two, trends_lin=True),
            "joint_pretrends_test": lambda: joint_pretrends_test(
                two, *ARGS, labels[:1], labels[1], **options
            ),
            "joint_homogeneity_test": lambda: joint_homogeneity_test(
                two, *ARGS, labels[1:], labels[0], **options
            ),
            "did_had_pretest_workflow": lambda: did_had_pretest_workflow(two, *ARGS, **options),
        }
        with pytest.raises(
            (NotImplementedError, ValueError), match="multi-period|at least 3 distinct"
        ):
            calls[surface]()


@pytest.mark.parametrize(
    "periods, start",
    [([1, 5, 8, 15, 16], 15), ([1, 2, 3, 4, 5], 4), ([3, 10, 21, 28, 41], 28)],
)
class TestExactTrends:
    """Outcomes exactly linear in time, in whole numbers, leave exactly nothing.

    A rounded ratio of the periods (7 / 3) left about 7e-15, which the tests then found
    significant.
    """

    def _data(self, periods, start):
        panel = _panel(periods, start)
        steep = 9 * (panel["unit"] >= 60)
        return panel.assign(y=panel["unit"] % 11 + steep * panel["period"])

    def test_fit(self, periods, start):
        result, _ = _fit(self._data(periods, start), trends_lin=True)
        assert result.att.tolist() == [0.0, 0.0, 0.0]
        for name in ("t_stat", "p_value", "conf_int_low", "conf_int_high"):
            assert np.isnan(getattr(result, name)).all()

    def test_joint_tests_and_workflow(self, periods, start):
        panel = self._data(periods, start)
        options = dict(n_bootstrap=99, seed=1, trends_lin=True)
        before, _ = _call(joint_pretrends_test, panel, *ARGS, periods[:1], periods[2], **options)
        after, _ = _call(joint_homogeneity_test, panel, *ARGS, periods[3:], periods[2], **options)
        report, _ = _call(did_had_pretest_workflow, panel, *ARGS, **options)
        for test in (before, after, report.pretrends_joint, report.homogeneity_joint):
            assert test.cvm_stat_joint == 0.0
            assert test.p_value == 1.0


@pytest.mark.parametrize("dtype", ["i8", "f8"])
def test_byte_order_of_the_periods(dtype):
    """Periods in the other byte order give the results of the native order (IC-10)."""
    panel = _panel([1, 2, 4, 7, 9], 7, trend=1.0)
    native = panel["period"].to_numpy().astype(np.dtype(dtype).newbyteorder("="))
    swapped = native.astype(native.dtype.newbyteorder("S"))
    options = dict(n_bootstrap=99, seed=1, trends_lin=True)
    fits, reports = [], []
    for periods in (native, swapped):
        data = panel.assign(period=periods)
        fits.append(_fit(data, trends_lin=True)[0])
        report, _ = _call(did_had_pretest_workflow, data, *ARGS, **options)
        joint = (
            _call(joint_pretrends_test, data, *ARGS, [1], 4, **options)[0],
            _call(joint_homogeneity_test, data, *ARGS, [7, 9], 4, **options)[0],
        )
        tests = (report.pretrends_joint, report.homogeneity_joint, *joint)
        reports.append([(t.cvm_stat_joint, t.p_value) for t in tests])
    np.testing.assert_array_equal(fits[1].att, fits[0].att)
    np.testing.assert_array_equal(fits[1].se, fits[0].se)
    assert reports[1] == reports[0]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_run_end_encoded_periods(dtype, surface):
    """Encoded Arrow periods give the results of the plain column (IC-10)."""
    pa = pytest.importorskip("pyarrow")
    pc = pytest.importorskip("pyarrow.compute")
    if not hasattr(pc, "run_end_encode"):
        pytest.skip("pyarrow < 12 has no run-end encoding")
    panel = _panel([1, 2, 3, 5, 6], 5, trend=1.0)
    array = pc.run_end_encode(pa.array(panel["period"].astype(dtype)))
    encoded = panel.assign(period=pd.arrays.ArrowExtensionArray(pa.chunked_array([array])))
    options = dict(n_bootstrap=99, seed=1, trends_lin=True)

    def run(data):
        if surface == "HeterogeneousAdoptionDiD":
            fit = _fit(data, trends_lin=True)[0]
            return [*fit.event_times, *fit.att, *fit.se]
        if surface == "did_had_pretest_workflow":
            report = _call(did_had_pretest_workflow, data, *ARGS, **options)[0]
            tests = [report.pretrends_joint, report.homogeneity_joint]
            return [t.p_value for t in tests if t is not None]
        if surface == "joint_pretrends_test":
            return [_call(joint_pretrends_test, data, *ARGS, [1], 3, **options)[0].p_value]
        return [_call(joint_homogeneity_test, data, *ARGS, [5, 6], 3, **options)[0].p_value]

    expected = run(panel)
    assert expected and run(encoded) == expected


@pytest.mark.parametrize("trends_lin", [False, True])
@pytest.mark.parametrize("labels", [["1.00", "2.00", "3.25", "3.75"], ["1", "2", "3", "4"]])
def test_arrow_decimal_periods_are_refused(labels, trends_lin):
    """Cut to integers, 3.25 and 3.75 would share one event time (IC-13)."""
    pa = pytest.importorskip("pyarrow")
    panel = _panel([1, 2, 3, 4], 3)
    decimals = panel["period"].map(dict(zip([1, 2, 3, 4], map(Decimal, labels))))
    column = pd.array(decimals.tolist(), dtype=pd.ArrowDtype(pa.decimal128(6, 2)))
    with pytest.raises(TypeError, match="IC-13"):
        _fit(panel.assign(period=column), trends_lin=trends_lin)
