"""Plotly-only visualization tests — no matplotlib dependency.

This file tests the plotly backend without requiring matplotlib,
exercising the advertised ``pip install diff-diff[plotly]`` path.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest
from event_study_surface_builders import calendar_surface

go = pytest.importorskip("plotly.graph_objects")


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def cs_results():
    """Mock CallawaySantAnnaResults."""
    results = MagicMock()
    results.groups = [2004, 2006]
    results.time_periods = [2003, 2004, 2005, 2006, 2007]
    results.group_time_effects = {
        (2004, 2003): {
            "effect": 0.02,
            "se": 0.1,
            "p_value": 0.84,
            "n_treated": 50,
            "n_control": 100,
        },
        (2004, 2004): {
            "effect": 0.5,
            "se": 0.12,
            "p_value": 0.001,
            "n_treated": 50,
            "n_control": 100,
        },
        (2006, 2006): {
            "effect": 0.4,
            "se": 0.12,
            "p_value": 0.001,
            "n_treated": 30,
            "n_control": 100,
        },
    }
    return results


@pytest.fixture
def sensitivity_results():
    """Mock SensitivityResults."""
    results = MagicMock()
    results.M_values = np.array([0, 0.5, 1.0, 1.5, 2.0])
    results.bounds = [(0.3, 0.7), (0.2, 0.8), (0.1, 0.9), (0.0, 1.0), (-0.1, 1.1)]
    results.robust_cis = [(0.1, 0.9), (0.0, 1.0), (-0.1, 1.1), (-0.2, 1.2), (-0.3, 1.3)]
    results.original_estimate = 0.5
    results.breakdown_M = 1.5
    return results


@pytest.fixture
def honest_results():
    """Mock HonestDiDResults."""
    results = MagicMock()
    results.alpha = 0.05
    results.M = 1.0
    # Calendar labels 1-5: pre 1, 2; reference 3 (the last pre-period, as the
    # calendar route requires); post 4, 5. The original results are a hand-built
    # TWFE event-study surface (4.0 cut, PR 4c-i) whose STORED intervals the
    # container branch plots as the original CIs.
    results.event_study_bounds = {
        1: {"ci_lb": -0.3, "ci_ub": 0.3},
        2: {"ci_lb": -0.2, "ci_ub": 0.2},
        4: {"ci_lb": 0.1, "ci_ub": 0.9},
        5: {"ci_lb": 0.2, "ci_ub": 1.0},
    }
    results.original_results = calendar_surface(
        {1: (0.05, 0.1), 2: (0.0, 0.1), 4: (0.5, 0.12), 5: (0.6, 0.13)},
        reference=3,
        post_periods=[4, 5],
    )
    return results


@pytest.fixture
def bacon_results():
    """Mock BaconDecompositionResults."""
    results = MagicMock()
    results.comparisons = [
        MagicMock(comparison_type="treated_vs_never", estimate=1.0, weight=0.5),
        MagicMock(comparison_type="earlier_vs_later", estimate=0.8, weight=0.3),
        MagicMock(comparison_type="later_vs_earlier", estimate=0.6, weight=0.2),
    ]
    results.twfe_estimate = 0.85
    results.effect_by_type.return_value = {
        "treated_vs_never": 1.0,
        "earlier_vs_later": 0.8,
        "later_vs_earlier": 0.6,
    }
    results.weight_by_type.return_value = {
        "treated_vs_never": 0.5,
        "earlier_vs_later": 0.3,
        "later_vs_earlier": 0.2,
    }
    return results


# ── Color Parser (no matplotlib needed) ──────────────────────────────────────


class TestColorParser:
    """_color_to_rgba must work without matplotlib installed."""

    def test_hex_6digit(self):
        from diff_diff.visualization._common import _color_to_rgba

        assert _color_to_rgba("#2563eb", 0.5) == "rgba(37, 99, 235, 0.5)"

    def test_hex_3digit(self):
        from diff_diff.visualization._common import _color_to_rgba

        assert _color_to_rgba("#abc", 0.3) == "rgba(170, 187, 204, 0.3)"

    def test_named_common(self):
        from diff_diff.visualization._common import _color_to_rgba

        assert _color_to_rgba("red", 1.0) == "rgba(255, 0, 0, 1.0)"
        assert _color_to_rgba("lightgray", 0.5) == "rgba(211, 211, 211, 0.5)"

    def test_named_css_extended(self):
        """Colors outside the original hand-maintained subset."""
        from diff_diff.visualization._common import _color_to_rgba

        assert _color_to_rgba("lightblue", 0.3) == "rgba(173, 216, 230, 0.3)"
        assert _color_to_rgba("cornflowerblue", 0.5) == "rgba(100, 149, 237, 0.5)"
        assert _color_to_rgba("tomato", 1.0) == "rgba(255, 99, 71, 1.0)"

    def test_rgb_string(self):
        from diff_diff.visualization._common import _color_to_rgba

        assert _color_to_rgba("rgb(100, 200, 50)", 0.7) == "rgba(100, 200, 50, 0.7)"

    def test_rgba_string_alpha_override(self):
        from diff_diff.visualization._common import _color_to_rgba

        result = _color_to_rgba("rgba(100, 200, 50, 0.9)", 0.3)
        assert result == "rgba(100, 200, 50, 0.3)"

    def test_unknown_color_raises(self):
        from diff_diff.visualization._common import _color_to_rgba

        with pytest.raises(ValueError, match="Cannot parse color"):
            _color_to_rgba("not_a_real_color")


# ── Plotly Smoke Tests (no matplotlib) ────────────────────────────────────────


class TestPlotlySensitivity:
    """Plotly backend for plot_sensitivity."""

    def test_basic(self, sensitivity_results):
        from diff_diff.visualization import plot_sensitivity

        fig = plot_sensitivity(sensitivity_results, backend="plotly", show=False)
        assert isinstance(fig, go.Figure)

    def test_named_color(self, sensitivity_results):
        from diff_diff.visualization import plot_sensitivity

        fig = plot_sensitivity(
            sensitivity_results,
            bounds_color="cornflowerblue",
            ci_color="tomato",
            backend="plotly",
            show=False,
        )
        assert isinstance(fig, go.Figure)


class TestPlotlyHonestEventStudy:
    """Plotly backend for plot_honest_event_study."""

    def test_basic(self, honest_results):
        from diff_diff.visualization import plot_honest_event_study

        fig = plot_honest_event_study(honest_results, backend="plotly", show=False)
        assert isinstance(fig, go.Figure)

    def test_named_color(self, honest_results):
        from diff_diff.visualization import plot_honest_event_study

        fig = plot_honest_event_study(
            honest_results,
            original_color="lightblue",
            honest_color="steelblue",
            backend="plotly",
            show=False,
        )
        assert isinstance(fig, go.Figure)


class TestPlotlyBaconBar:
    """Plotly backend for plot_bacon with plot_type='bar'."""

    def test_bar_basic(self, bacon_results):
        from diff_diff.visualization import plot_bacon

        fig = plot_bacon(bacon_results, plot_type="bar", backend="plotly", show=False)
        assert isinstance(fig, go.Figure)

    def test_scatter_weighted_avg(self, bacon_results):
        from diff_diff.visualization import plot_bacon

        fig = plot_bacon(bacon_results, show_weighted_avg=True, backend="plotly", show=False)
        assert isinstance(fig, go.Figure)
        # Should have shapes from weighted avg + TWFE + zero vlines
        assert len(fig.layout.shapes) >= 4


class TestPlotlyEventStudyExtended:
    """Extended plotly event study coverage."""

    def test_css_color_outside_original_subset(self):
        from diff_diff import plot_event_study

        effects = {-1: 0.0, 0: 0.5, 1: 0.6}
        se = {-1: 0.0, 0: 0.15, 1: 0.15}
        fig = plot_event_study(
            effects=effects,
            se=se,
            color="steelblue",
            shade_color="lavender",
            pre_periods=[-1],
            post_periods=[0, 1],
            shade_pre=True,
            backend="plotly",
            show=False,
        )
        assert isinstance(fig, go.Figure)


class TestPlotlyHeatmapMasking:
    """Regression: mask_insignificant must grey out, not NaN-ify cells."""

    def test_mask_preserves_values(self, cs_results):
        from diff_diff.visualization import plot_group_time_heatmap

        fig = plot_group_time_heatmap(
            cs_results, mask_insignificant=True, backend="plotly", show=False
        )
        assert isinstance(fig, go.Figure)
        # Should have 2 traces: main heatmap + grey overlay
        assert len(fig.data) == 2
        # Main heatmap should NOT have NaN where cells were insignificant
        import numpy as np

        main_z = fig.data[0].z
        assert np.any(np.isfinite(main_z))

    def test_no_mask_single_trace(self, cs_results):
        from diff_diff.visualization import plot_group_time_heatmap

        fig = plot_group_time_heatmap(
            cs_results, mask_insignificant=False, backend="plotly", show=False
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1  # Only main heatmap, no overlay

    def test_cmap_not_swapped(self, cs_results):
        """RdBu_r should not be swapped — last color should be warm (red)."""
        from diff_diff.visualization import plot_group_time_heatmap

        fig = plot_group_time_heatmap(cs_results, cmap="RdBu_r", backend="plotly", show=False)
        assert isinstance(fig, go.Figure)
        # Plotly resolves named colorscales to tuples. RdBu_r ends with red.
        cs = fig.data[0].colorscale
        # Last entry should be a reddish color (high R value)
        last_color = cs[-1][1]  # e.g. "rgb(103,0,31)"
        assert "103" in last_color or "178" in last_color  # dark red end of RdBu_r


class TestTopLevelExports:
    """Regression: new plot functions must be in diff_diff.__all__."""

    def test_all_plots_in_all(self):
        import diff_diff

        for name in [
            "plot_bacon",
            "plot_event_study",
            "plot_group_effects",
            "plot_sensitivity",
            "plot_honest_event_study",
            "plot_power_curve",
            "plot_pretrends_power",
            "plot_synth_weights",
            "plot_staircase",
            "plot_dose_response",
            "plot_group_time_heatmap",
        ]:
            assert name in diff_diff.__all__, f"{name} missing from diff_diff.__all__"

    def test_no_duplicates_in_all(self):
        import diff_diff

        seen = set()
        for name in diff_diff.__all__:
            assert name not in seen, f"Duplicate in __all__: {name}"
            seen.add(name)


class TestPlotlyEventStudyHover:
    """Regression: plotly event study must preserve period labels in hover."""

    def test_string_periods_in_customdata(self):
        from diff_diff import plot_event_study

        effects = {"pre": 0.0, "post": 0.5}
        se = {"pre": 0.1, "post": 0.15}
        fig = plot_event_study(effects=effects, se=se, backend="plotly", show=False)
        # At least one point trace should have customdata with original labels
        point_traces = [t for t in fig.data if t.mode == "markers"]
        assert len(point_traces) > 0
        for trace in point_traces:
            assert trace.customdata is not None, "Missing customdata on point trace"
            assert trace.hovertemplate is not None, "Missing hovertemplate"


# ── Marker Mapping ──────────────────────────────────────────────────────────


class TestMarkerMapping:
    """Unit tests for _mpl_marker_to_plotly_symbol."""

    def test_common_markers(self):
        from diff_diff.visualization._common import _mpl_marker_to_plotly_symbol

        assert _mpl_marker_to_plotly_symbol("o") == "circle"
        assert _mpl_marker_to_plotly_symbol("s") == "square"
        assert _mpl_marker_to_plotly_symbol("D") == "diamond"
        assert _mpl_marker_to_plotly_symbol("^") == "triangle-up"
        assert _mpl_marker_to_plotly_symbol("v") == "triangle-down"
        assert _mpl_marker_to_plotly_symbol("+") == "cross"
        assert _mpl_marker_to_plotly_symbol("x") == "x"
        assert _mpl_marker_to_plotly_symbol("*") == "star"

    def test_dot_marker(self):
        from diff_diff.visualization._common import _mpl_marker_to_plotly_symbol

        assert _mpl_marker_to_plotly_symbol(".") == "circle"

    def test_unknown_marker_returns_circle(self):
        from diff_diff.visualization._common import _mpl_marker_to_plotly_symbol

        assert _mpl_marker_to_plotly_symbol("Z") == "circle"
        assert _mpl_marker_to_plotly_symbol("???") == "circle"


# ── Plotly Styling Kwargs ───────────────────────────────────────────────────


class TestPlotlyEventStudyStyling:
    """Verify styling kwargs reach plotly traces."""

    def test_marker_and_size_threaded(self):
        from diff_diff import plot_event_study

        effects = {-1: 0.0, 0: 0.5, 1: 0.6}
        se = {-1: 0.1, 0: 0.15, 1: 0.15}
        fig = plot_event_study(
            effects=effects,
            se=se,
            marker="s",
            markersize=12,
            backend="plotly",
            show=False,
        )
        point_traces = [t for t in fig.data if t.mode == "markers"]
        assert len(point_traces) > 0
        for trace in point_traces:
            assert trace.marker.size == 12
            assert trace.marker.symbol == "square"

    def test_default_marker_values(self):
        from diff_diff import plot_event_study

        effects = {0: 0.5}
        se = {0: 0.1}
        fig = plot_event_study(effects=effects, se=se, backend="plotly", show=False)
        point_traces = [t for t in fig.data if t.mode == "markers"]
        assert len(point_traces) > 0
        # Default: marker="o" -> circle, markersize=8
        for trace in point_traces:
            assert trace.marker.size == 8
            assert trace.marker.symbol == "circle"


class TestPlotlyHonestEventStudyStyling:
    """Verify styling kwargs reach honest event study plotly traces."""

    def test_marker_symbol_threaded(self, honest_results):
        from diff_diff.visualization import plot_honest_event_study

        fig = plot_honest_event_study(
            honest_results, marker="D", markersize=14, backend="plotly", show=False
        )
        point_traces = [t for t in fig.data if t.mode == "markers"]
        assert len(point_traces) > 0
        for trace in point_traces:
            assert trace.marker.size == 14
            assert trace.marker.symbol == "diamond"


class TestPlotlySensitivityStyling:
    """Verify ci_linewidth reaches plotly CI line traces."""

    def test_ci_linewidth_threaded(self, sensitivity_results):
        from diff_diff.visualization import plot_sensitivity

        fig = plot_sensitivity(sensitivity_results, ci_linewidth=3.0, backend="plotly", show=False)
        # CI traces are lines (not fills) with name "Robust CI"
        ci_traces = [t for t in fig.data if t.mode == "lines" and t.name == "Robust CI"]
        assert len(ci_traces) > 0
        for trace in ci_traces:
            assert trace.line.width == 3.0


class TestPlotlyBaconStyling:
    """Verify marker/markersize reach Bacon scatter plotly traces."""

    def test_marker_and_size_threaded(self, bacon_results):
        from diff_diff.visualization import plot_bacon

        fig = plot_bacon(
            bacon_results,
            marker="^",
            markersize=100,
            backend="plotly",
            show=False,
        )
        scatter_traces = [t for t in fig.data if t.mode == "markers"]
        assert len(scatter_traces) > 0
        for trace in scatter_traces:
            assert trace.marker.symbol == "triangle-up"
            # sqrt(100) = 10
            assert trace.marker.size == 10


class TestPlotlyPowerCurveStyling:
    """Verify linewidth and show_grid reach plotly power curve."""

    def test_linewidth_threaded(self):
        from diff_diff.visualization import plot_power_curve

        fig = plot_power_curve(
            effect_sizes=[0.1, 0.2, 0.3],
            powers=[0.3, 0.6, 0.9],
            linewidth=3.5,
            backend="plotly",
            show=False,
        )
        line_traces = [t for t in fig.data if t.mode == "lines"]
        assert len(line_traces) > 0
        assert line_traces[0].line.width == 3.5

    def test_show_grid_false(self):
        from diff_diff.visualization import plot_power_curve

        fig = plot_power_curve(
            effect_sizes=[0.1, 0.2, 0.3],
            powers=[0.3, 0.6, 0.9],
            show_grid=False,
            backend="plotly",
            show=False,
        )
        assert fig.layout.xaxis.showgrid is False
        assert fig.layout.yaxis.showgrid is False

    @pytest.mark.parametrize("mde", [0.7, -0.7])
    @pytest.mark.parametrize("effects", [[0.0, -0.5, -1.0], [-1.0, 0.0, 1.0]])
    def test_mde_line_at_the_value_given(self, effects, mde):
        """The side is the caller's: a grid of decreases does not make the test one-sided."""
        from diff_diff.visualization import plot_power_curve

        fig = plot_power_curve(
            effect_sizes=effects, powers=[0.05, 0.5, 0.95], mde=mde, backend="plotly", show=False
        )
        assert mde in [shape.x0 for shape in fig.layout.shapes]

    def test_show_grid_true(self):
        from diff_diff.visualization import plot_power_curve

        fig = plot_power_curve(
            effect_sizes=[0.1, 0.2, 0.3],
            powers=[0.3, 0.6, 0.9],
            show_grid=True,
            backend="plotly",
            show=False,
        )
        assert fig.layout.xaxis.showgrid is True
        assert fig.layout.yaxis.showgrid is True


class TestPlotlyPretrendsPowerStyling:
    """Verify linewidth and show_grid reach plotly pretrends power curve."""

    def test_linewidth_threaded(self):
        from diff_diff.visualization import plot_pretrends_power

        fig = plot_pretrends_power(
            M_values=[0.0, 0.5, 1.0],
            powers=[0.1, 0.5, 0.8],
            linewidth=4.0,
            backend="plotly",
            show=False,
        )
        line_traces = [t for t in fig.data if t.mode == "lines"]
        assert len(line_traces) > 0
        assert line_traces[0].line.width == 4.0

    def test_show_grid_false(self):
        from diff_diff.visualization import plot_pretrends_power

        fig = plot_pretrends_power(
            M_values=[0.0, 0.5, 1.0],
            powers=[0.1, 0.5, 0.8],
            show_grid=False,
            backend="plotly",
            show=False,
        )
        assert fig.layout.xaxis.showgrid is False
        assert fig.layout.yaxis.showgrid is False


class TestPlotEventStudyZeroSEPlotly:
    """The plotly CI band omits zero-SE non-reference rows entirely."""

    def test_zero_se_row_absent_from_ci_band(self):
        from diff_diff.visualization import plot_event_study

        nan = float("nan")

        class _Fake:
            anticipation = 0

        res = _Fake()
        res.event_study_effects = {
            -1: {"effect": 0.0, "se": 0.0, "conf_int": (0.0, 0.0), "is_reference": True},
            0: {"effect": 1.5, "se": 0.0, "conf_int": (nan, nan), "n_obs": 8},
            1: {"effect": 1.0, "se": 0.5, "conf_int": (0.02, 1.98), "n_obs": 8},
        }
        fig = plot_event_study(res, show=False, backend="plotly")
        band_traces = [t for t in fig.data if getattr(t, "fill", None) == "toself"]
        assert band_traces, "CI band trace missing"
        band_x = set()
        for t in band_traces:
            band_x.update(float(x) for x in t.x if x is not None)
        # ordinal x: -1 -> 0.0 (reference, retained), 0 -> 1.0 (gated), 1 -> 2.0
        assert 1.0 not in band_x, "zero-SE non-reference row still in the CI band"
        assert 0.0 in band_x and 2.0 in band_x


def _runs_and_bars(fig, name=None):
    """x positions of each closed band, and (x, low, high) of each interval bar."""
    bands, bars = [], []
    for trace in fig.data:
        if name is not None and trace.name != name:
            continue
        if trace.fill == "toself":
            runs = [[]]
            for x in trace.x:
                runs.append([]) if x is None else runs[-1].append(x)
            assert all(run == run[::-1] for run in runs)  # out and back: each is closed
            bands += [run[: len(run) // 2] for run in runs]
        elif trace.mode == "lines" and trace.hoverinfo == "skip":
            bars += list(zip(trace.x[::3], trace.y[::3], trace.y[1::3]))
    return bands, bars


class TestPlotlyBandsStopAtMissingIntervals:
    """One band per run of finite intervals, and a bar for a run of one."""

    def test_sun_abraham_withheld_event_time(self):
        import pandas as pd

        from diff_diff import SunAbraham, plot_event_study

        rng = np.random.default_rng(3)
        data = pd.DataFrame(
            [(u, 2 if u < 8 else 0, t) for u in range(28) for t in range(1, 5)],
            columns=["unit", "g", "t"],
        )
        data["y"] = rng.normal(size=len(data))
        data = data[(data["g"] == 0) | (data["t"] != 3) | (data["unit"] == 0)]
        with pytest.warns(UserWarning, match="Without one of the 'unit' clusters"):
            res = SunAbraham().fit(data, outcome="y", unit="unit", time="t", first_treat="g")
        effects = res.event_study_effects
        assert np.isfinite(effects[1]["effect"]) and np.isnan(effects[1]["se"])
        fig = plot_event_study(res, backend="plotly", show=False)
        at = {label: x for x, label in enumerate(fig.layout.xaxis.ticktext)}
        bands, bars = _runs_and_bars(fig)
        assert not any(at["1"] in band for band in bands)
        assert not any(min(b) < at["1"] < max(b) for b in bands)
        assert {at["0"], at["2"]} <= {x for band in bands for x in band}
        (bar,) = [b for b in bars if b[0] == at["2"]]
        assert bar[1] < effects[2]["effect"] < bar[2]

    def test_every_run_of_an_event_study(self):
        from diff_diff import plot_event_study

        se = {0: 0.1, 1: 0.1, 2: np.nan, 3: 0.2, 4: np.nan, 5: 0.1, 6: 0.1}
        fig = plot_event_study(
            effects={e: 1.0 * e for e in se}, se=se, backend="plotly", show=False
        )
        bands, bars = _runs_and_bars(fig)
        assert bands == [[0, 1], [3], [5, 6]]
        assert bars == [(3, pytest.approx(3 - 0.392, abs=1e-3), pytest.approx(3.392, abs=1e-3))]

    def test_honest_bounds(self, honest_results):
        import copy

        from diff_diff.visualization import plot_honest_event_study

        fig = plot_honest_event_study(honest_results, backend="plotly", show=False)
        name = next(t.name for t in fig.data if t.fill and t.name.startswith("Honest"))
        labels = dict(zip(fig.layout.xaxis.tickvals, map(int, fig.layout.xaxis.ticktext)))
        periods = [
            labels[x] for x in sorted(x for band in _runs_and_bars(fig, name)[0] for x in band)
        ]
        assert len(periods) >= 4
        gapped = copy.copy(honest_results)
        gapped.event_study_bounds = {
            p: {"ci_lb": -1.0, "ci_ub": np.nan if p == periods[1] else 1.0} for p in periods
        }
        fig = plot_honest_event_study(gapped, periods=periods, backend="plotly", show=False)
        bands, bars = _runs_and_bars(fig, name)
        positions = dict(zip(map(int, fig.layout.xaxis.ticktext), fig.layout.xaxis.tickvals))
        first, missing = positions[periods[0]], positions[periods[1]]
        assert [first] in bands and bars[0] == (first, -1.0, 1.0)
        assert not any(min(b) <= missing <= max(b) for b in bands)

    def test_sensitivity_bounds(self, sensitivity_results):
        import copy

        plt = pytest.importorskip("matplotlib.pyplot")

        from diff_diff.visualization import plot_sensitivity

        gapped = copy.copy(sensitivity_results)
        gapped.M_values = np.array([0.0, 1.0, 2.0, 3.0])
        gapped.bounds = [(-1.0, 1.0), (np.nan, np.nan), (-2.0, 2.0), (-3.0, 3.0)]
        gapped.robust_cis = [(-4.0, 4.0)] * 4
        fig = plot_sensitivity(gapped, backend="plotly", show=False)
        bands, bars = _runs_and_bars(fig, "Identified set")
        assert bands == [[0.0], [2.0, 3.0]] and bars == [(0.0, -1.0, 1.0)]
        ax = plot_sensitivity(gapped, show=False)
        segments = [s.tolist() for c in ax.collections for s in getattr(c, "get_segments", list)()]
        assert segments == [[[0.0, -1.0], [0.0, 1.0]]]
        plt.close("all")


# ── Dose-response band tests (plotly backend) ────────────────────────────────


class TestPlotDoseResponsePlotly:
    """The toself band polygon must never carry a non-finite vertex, must
    vanish entirely when all rows are masked, and must state the confidence
    level only where it is knowable."""

    @staticmethod
    def _band_traces(fig):
        return [t for t in fig.data if getattr(t, "fill", None) == "toself"]

    def test_masked_se_rows_filtered_from_band(self):
        import pandas as pd

        from diff_diff import plot_dose_response

        df = pd.DataFrame(
            {
                "dose": [1.0, 2.0, 3.0, 4.0],
                "effect": [0.1, 0.2, 0.3, 0.4],
                "se": [0.05, 0.0, np.nan, 0.06],
            }
        )
        with pytest.warns(UserWarning, match="2 row"):
            fig = plot_dose_response(data=df, backend="plotly", show=False)
        (band,) = self._band_traces(fig)
        # None separates the closed polygon of each run of finite intervals.
        xs = [float(x) for x in band.x if x is not None]
        ys = np.asarray([y for y in band.y if y is not None], dtype=float)
        assert np.isfinite(ys).all()
        assert 2.0 not in xs and 3.0 not in xs
        assert 1.0 in xs and 4.0 in xs
        assert list(band.x).count(None) == 1  # 1.0 and 4.0 are not joined

    def test_explicit_ci_nan_and_inf_rows_filtered(self):
        import pandas as pd

        from diff_diff import plot_dose_response

        df = pd.DataFrame(
            {
                "dose": [1.0, 2.0, 3.0, 4.0],
                "effect": [0.1, 0.2, 0.3, 0.4],
                "conf_int_lower": [0.0, np.nan, 0.2, -np.inf],
                "conf_int_upper": [0.2, 0.3, 0.4, 0.5],
            }
        )
        fig = plot_dose_response(data=df, backend="plotly", show=False)
        (band,) = self._band_traces(fig)
        xs = [float(x) for x in band.x if x is not None]
        ys = [y for y in band.y if y is not None]
        assert np.isfinite(np.asarray(ys, dtype=float)).all()  # isfinite, not isnan
        assert 2.0 not in xs and 4.0 not in xs

    def test_string_dose_still_renders(self):
        import pandas as pd

        from diff_diff import plot_dose_response

        df = pd.DataFrame(
            {
                "dose": ["low", "mid", "high"],
                "effect": [0.1, 0.2, 0.3],
                "conf_int_lower": [0.0, 0.1, 0.2],
                "conf_int_upper": [0.2, 0.3, 0.4],
            }
        )
        fig = plot_dose_response(data=df, backend="plotly", show=False)
        (band,) = self._band_traces(fig)
        assert band.name == "CI"
        assert set(band.x) == {"low", "mid", "high"}

    def test_all_masked_se_no_band_trace(self):
        import pandas as pd

        from diff_diff import plot_dose_response

        df = pd.DataFrame({"dose": [1.0, 2.0], "effect": [0.1, 0.2], "se": [0.0, np.nan]})
        with pytest.warns(UserWarning, match="2 row"):
            fig = plot_dose_response(data=df, backend="plotly", show=False)
        assert self._band_traces(fig) == []
        assert [t.name for t in fig.data] == ["Effect"]

    def test_band_labels(self):
        import pandas as pd

        from diff_diff import plot_dose_response

        df_se = pd.DataFrame({"dose": [1.0, 2.0], "effect": [0.1, 0.2], "se": [0.05, 0.06]})
        fig = plot_dose_response(data=df_se, alpha=0.10, backend="plotly", show=False)
        assert self._band_traces(fig)[0].name == "90% CI"
        results = MagicMock()
        results.alpha = 0.05
        curve = MagicMock()
        curve.dose_grid = np.array([1.0, 2.0])
        curve.effects = np.array([0.1, 0.2])
        curve.conf_int_lower = np.array([0.0, 0.1])
        curve.conf_int_upper = np.array([0.2, 0.3])
        curve.target = "att"
        results.dose_response_att = curve
        fig_r = plot_dose_response(results, backend="plotly", show=False)
        assert self._band_traces(fig_r)[0].name == "95% CI"
        results.alpha = np.float32(0.05)  # numpy scalar fit alpha labels too
        fig_r32 = plot_dose_response(results, backend="plotly", show=False)
        assert self._band_traces(fig_r32)[0].name == "95% CI"
        fig_c = plot_dose_response(curve=curve, backend="plotly", show=False)
        assert self._band_traces(fig_c)[0].name == "CI"
        fig_frac = plot_dose_response(data=df_se, alpha=0.025, backend="plotly", show=False)
        assert self._band_traces(fig_frac)[0].name == "97.5% CI"
        results.alpha = 0.025
        fig_r_frac = plot_dose_response(results, backend="plotly", show=False)
        assert self._band_traces(fig_r_frac)[0].name == "97.5% CI"


class TestPlotlyTWFEWeights:
    """Plotly backend for plot_twfe_weights (both views)."""

    @staticmethod
    def _panel_and_fit():
        import pandas as pd

        import diff_diff

        rng = np.random.RandomState(11)
        first_treat = np.repeat(np.array([0, 3, 4]), 30)
        rows = []
        for t in range(1, 6):
            treated = (first_treat != 0) & (t >= first_treat)
            rows.append(
                pd.DataFrame(
                    {
                        "unit": np.arange(len(first_treat)),
                        "period": t,
                        "first_treat": first_treat,
                        "outcome": rng.normal(size=len(first_treat)) + treated * 1.0,
                        "x": rng.normal(size=len(first_treat)),
                    }
                )
            )
        df = pd.concat(rows, ignore_index=True)
        fit = diff_diff.CallawaySantAnna(
            control_group="never_treated", base_period="universal"
        ).fit(df, outcome="outcome", unit="unit", time="period", first_treat="first_treat")
        return df, fit

    def test_weights_view(self):
        import diff_diff

        _, fit = self._panel_and_fit()
        fig = diff_diff.plot_twfe_weights(
            diff_diff.attgt_weights(fit), backend="plotly", show=False
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2  # post + pre traces
        assert len(fig.layout.shapes) >= 2  # zero lines

    def test_balance_view(self):
        import diff_diff

        df, _ = self._panel_and_fit()
        dec = diff_diff.decompose_twfe_weights(
            df,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            covariates=["x"],
            balance_covariates=["x"],
        )
        fig = diff_diff.plot_twfe_weights(dec, backend="plotly", show=False)
        assert isinstance(fig, go.Figure)
        assert any(trace.name == "no improvement" for trace in fig.data)

    def test_signed_balance_reference_line_spans_negative(self):
        import diff_diff

        df, _ = self._panel_and_fit()
        dec = diff_diff.decompose_twfe_weights(
            df,
            outcome="outcome",
            unit="unit",
            time="period",
            first_treat="first_treat",
            covariates=["x"],
            balance_covariates=["x"],
        )
        fig = diff_diff.plot_twfe_weights(
            dec, kind="balance", absolute_value=False, backend="plotly", show=False
        )
        line = next(trace for trace in fig.data if trace.name == "no improvement")
        assert min(line.x) < 0

    def test_hover_labels_do_not_need_annotation(self):
        """Item 18: `text` feeds the hover template even when it is not drawn."""
        import diff_diff

        _, fit = self._panel_and_fit()
        fig = diff_diff.plot_twfe_weights(
            diff_diff.attgt_weights(fit), backend="plotly", annotate=False, show=False
        )
        assert fig.data[0].mode == "markers"
        assert len(fig.data[0].text) > 0
