"""plot_honest_event_study draws the robust interval at its own target (#1160)."""

import dataclasses
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from legacy_surface import legacy_standin

from diff_diff import (
    CallawaySantAnna,
    ChaisemartinDHaultfoeuille,
    HonestDiD,
    SurveyDesign,
    TwoWayFixedEffects,
    generate_reversible_did_data,
    generate_staggered_data,
    plot_honest_event_study,
)

BLUE, GRAY = "#2563eb", "#6b7280"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]


def _twfe(labels, order=False):
    n = len(labels)
    rng = np.random.default_rng(0)
    df = pd.DataFrame([(u, t) for u in range(60) for t in range(n)], columns=["unit", "t"])
    df["treated"] = (df["unit"] < 30).astype(int)
    df["y"] = df["treated"] * (df["t"] - n // 2 + 1).clip(lower=0) + rng.normal(size=len(df))
    when = [labels[t] for t in df["t"]]
    df["when"] = pd.Categorical(when, categories=labels, ordered=True) if order else when
    return TwoWayFixedEffects().fit(
        df,
        outcome="y",
        treatment="treated",
        time="when",
        unit="unit",
        event_study=True,
        post_periods=labels[n // 2 :],
    )


def _dcdh(survey=False, **config):
    df = generate_reversible_did_data(n_groups=80, n_periods=9, pattern="single_switch", seed=2)
    kw = {}
    if survey:  # eight equal replicates carry no degrees of freedom: intervals are withheld
        df["w"] = 1.0
        for k in range(8):
            df[f"rep{k}"] = 1.0 + 0.3 * np.cos(df["group"])
        kw["survey_design"] = SurveyDesign(
            weights="w",
            replicate_weights=[f"rep{k}" for k in range(8)],
            replicate_method="BRR",
            mse=True,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ChaisemartinDHaultfoeuille(**config).fit(
            df,
            outcome="outcome",
            unit="group",
            time="period",
            treatment="treatment",
            L_max=3,
            **kw,
        )


def _surface(source):
    if source == "calendar":
        return _twfe(list(range(2001, 2007)))
    if source == "ordered":
        return _twfe(MONTHS, order=True)
    if source == "cs":
        df = generate_staggered_data(n_units=120, n_periods=8, cohort_periods=[4, 6], seed=1)
        fit = CallawaySantAnna(base_period="universal").fit(
            df, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        return fit.aggregate("event_study")
    return _dcdh()


def _honest(surface, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HonestDiD(method="relative_magnitude", M=1.0, **kw).fit(surface)


def _drawn(honest, backend, **kw):
    """What the figure shows: intervals and points by color, tick labels, legend."""
    out = {"honest": {}, "standard": set(), "blue": {}, "gray": {}}
    if backend == "plotly":
        pytest.importorskip("plotly")
        fig = plot_honest_event_study(honest, backend="plotly", show=False, **kw)
        axis = fig.layout.xaxis
        out["ticks"] = dict(zip(axis.tickvals, [t.replace("<br>", " ") for t in axis.ticktext]))
        out["legend"] = [
            t.name.replace("<br>", " ") for t in fig.data if t.name and t.showlegend is not False
        ]
        for t in fig.data:
            xy = [(x, y) for x, y in zip(t.x, t.y) if x is not None]
            if t.mode == "markers":
                color = t.marker.color if t.marker.color != "white" else t.marker.line.color
                out["blue" if color == BLUE else "gray"].update(xy)
            else:
                ends = {}
                for x, y in xy:
                    ends.setdefault(x, []).append(y)
                for x, ys in ends.items():
                    if t.name == "Standard CI":
                        out["standard"].add((x, min(ys), max(ys)))
                    else:
                        out["honest"][x] = (min(ys), max(ys))
        return out
    plt = pytest.importorskip("matplotlib.pyplot")
    from matplotlib.colors import to_hex

    ax = plot_honest_event_study(honest, show=False, **kw)
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    out["ticks"] = dict(zip(ax.get_xticks().tolist(), labels))
    out["legend"] = [t.get_text() for t in ax.get_legend().get_texts()]
    for box in ax.containers:
        for bars in box.lines[2]:
            for seg in bars.get_segments():
                if len(seg) and np.isfinite(seg).all():
                    x, lo, hi = float(seg[0][0]), float(seg[0][1]), float(seg[1][1])
                    if box.get_label() == "Standard CI":
                        out["standard"].add((x, lo, hi))
                    else:
                        out["honest"][x] = (lo, hi)
    for line in ax.lines:
        if line.get_marker() == "o" and len(line.get_xdata()) == 1:
            color = "blue" if to_hex(line.get_markeredgecolor()) == BLUE else "gray"
            out[color][float(line.get_xdata()[0])] = float(line.get_ydata()[0])
    plt.close(ax.figure)
    return out


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
class TestTarget:
    @pytest.mark.parametrize("source", ["calendar", "ordered", "cs", "dcdh"])
    def test_one_interval_at_the_target(self, backend, source):
        surface = _surface(source)
        honest = _honest(surface)
        got = _drawn(honest, backend)
        *periods, target = sorted(got["ticks"])
        if source == "dcdh":
            effects = surface.event_study_effects
            labels, att = list(effects), [e["effect"] for e in effects.values()]
            ci = [e["conf_int"] for e in effects.values()]
        else:
            labels, att = list(surface.event_time), surface.att
            ci = list(zip(surface.conf_int_lower, surface.conf_int_upper))
        # The periods: calendar order, own estimates, standard intervals only.
        assert periods == list(range(len(labels)))
        assert [got["ticks"][x] for x in periods] == [str(p) for p in labels]
        assert [got["gray"][x] for x in periods] == pytest.approx(list(att))
        expected = [(x, *c) for x, c in zip(periods, ci) if np.isfinite(c).all()]
        assert len(expected) >= 3
        for have, want in zip(sorted(got["standard"]), expected):
            assert have == pytest.approx(want)
        assert len(got["standard"]) == len(expected)
        # The target: beside them, once.
        assert target >= len(labels)
        assert got["ticks"][target] == honest.target_label
        assert list(got["honest"]) == [target]
        assert got["honest"][target] == pytest.approx((honest.ci_lb, honest.ci_ub))
        assert got["blue"] == {target: pytest.approx(honest.original_estimate)}
        assert "Honest CI, Equal-weight avg over post horizons (M=1.00)" in got["legend"]

    def test_periods_argument_does_not_change_the_target(self, backend):
        honest = _honest(_surface("calendar"))
        got = _drawn(honest, backend, periods=[2002, 2003, 2005])
        *periods, target = sorted(got["ticks"])
        assert [got["ticks"][x] for x in periods] == ["2002", "2003", "2005"]
        assert got["honest"] == {target: pytest.approx((honest.ci_lb, honest.ci_ub))}

    def test_label_follows_the_weights(self, backend):
        surface = _surface("calendar")
        got = _drawn(_honest(surface, l_vec=[1, 0, 0]), backend)
        assert got["ticks"][max(got["ticks"])] == "Effect at period 2004 (on-impact)"
        assert got["blue"][max(got["ticks"])] == pytest.approx(surface.att[3])
        long = _honest(surface, l_vec=[1 / 3, 1 / 6, 1 / 2])
        got = _drawn(long, backend)
        assert got["ticks"][max(got["ticks"])] == "Custom l_vec"
        assert "Honest CI, Custom l_vec (M=1.00)" in got["legend"]
        unnamed = _drawn(dataclasses.replace(long, target_label=None), backend)
        assert unnamed["ticks"][max(unnamed["ticks"])] == "Average effect"

    @pytest.mark.parametrize(
        "interval, text",
        [
            ((-np.inf, np.inf), "[-inf, inf]"),
            ((0.25, np.inf), "[0.25, inf]"),
            ((np.nan, np.nan), "[nan, nan]"),
        ],
    )
    def test_interval_that_is_not_finite(self, backend, interval, text):
        honest = _honest(_surface("calendar"))
        honest = dataclasses.replace(honest, ci_lb=interval[0], ci_ub=interval[1])
        got = _drawn(honest, backend)
        assert got["honest"] == {}
        assert got["blue"] == {max(got["ticks"]): pytest.approx(honest.original_estimate)}
        (entry,) = [t for t in got["legend"] if t.startswith("Honest CI")]
        assert entry.endswith(f"(M=1.00): {text}, not drawn")

    @pytest.mark.parametrize("container", [True, False], ids=["container", "cs-dict"])
    def test_fitted_period_bounds_are_drawn_at_the_post_periods(self, backend, container):
        data = generate_staggered_data(n_units=120, n_periods=8, cohort_periods=[4, 6], seed=1)
        cs = CallawaySantAnna(base_period="universal").fit(
            data, outcome="outcome", unit="unit", time="period", first_treat="first_treat"
        )
        surface = cs.aggregate("event_study") if container else legacy_standin(cs)
        honest = HonestDiD().fit(surface, event_study=True)
        got = _drawn(honest, backend)
        assert honest.target_label not in got["ticks"].values()
        assert {got["ticks"][x]: ci for x, ci in got["honest"].items()} == {
            str(period): pytest.approx((row["ci_lb"], row["ci_ub"]))
            for period, row in honest.event_study_bounds.items()
        }
        assert len(got["honest"]) == len(honest.post_periods_used) > 1

    @pytest.mark.parametrize("kind", ["Period", "text", "YYYYMM"])
    def test_fitted_period_bounds_are_at_equal_distances(self, backend, kind):
        months = pd.period_range("2023-10", periods=6, freq="M")
        labels = {"Period": list(months), "text": [str(m) for m in months]}
        labels["YYYYMM"] = [int(m.strftime("%Y%m")) for m in months]
        honest = HonestDiD().fit(_twfe(labels[kind]), event_study=True)
        got = _drawn(honest, backend)
        assert got["ticks"] == dict(enumerate(map(str, labels[kind])))
        assert {got["ticks"][x] for x in got["honest"]} == {
            str(p) for p in honest.event_study_bounds
        }
        if backend == "plotly":  # what display and export need
            assert plot_honest_event_study(honest, backend="plotly", show=False).to_json()

    def test_legend_says_that_combined_period_bounds_have_no_guarantee(self, backend):
        surface = _surface("ordered")
        note = "Combined method: no coverage guarantee"
        with pytest.warns(UserWarning, match="no coverage guarantee"):
            combined = HonestDiD(method="combined", M=0.5).fit(surface, event_study=True)
        assert note in _drawn(combined, backend)["legend"]
        assert note not in _drawn(HonestDiD().fit(surface, event_study=True), backend)["legend"]

    def test_supplied_period_bounds_are_drawn_only_there(self, backend):
        honest = _honest(_surface("ordered"))
        bounds = {"Apr": {"ci_lb": 0.5, "ci_ub": 1.5}, "Jun": {"ci_lb": 1.0, "ci_ub": np.inf}}
        got = _drawn(dataclasses.replace(honest, event_study_bounds=bounds), backend)
        assert list(got["ticks"].values()) == MONTHS
        assert got["honest"] == {3: pytest.approx((0.5, 1.5))}
        assert "Honest CI (M=1.00)" in got["legend"]
        assert "Honest CI not finite at 1 period(s), not drawn" in got["legend"]
        got = _drawn(dataclasses.replace(honest, event_study_bounds={"x": bounds["Apr"]}), backend)
        assert got["honest"] == {}
        assert "No honest CI for the plotted periods" in got["legend"]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
class TestStoredStandardIntervals:
    """The periods show the intervals the estimator stored, not ``effect +/- z * se``."""

    def test_bootstrap(self, backend):
        fit = _dcdh(n_bootstrap=99, seed=1)
        drawn = sorted(_drawn(_honest(fit), backend)["standard"])
        rows = fit.event_study_effects
        rebuilt = [rows[h]["effect"] - 1.959964 * rows[h]["se"] for h in rows]
        # The stored intervals are t intervals; with 80 groups they are a little wider.
        assert all(lo < r - 1e-3 for (_, lo, _), r in zip(drawn, rebuilt))
        assert [d[1:] for d in drawn] == [pytest.approx(rows[h]["conf_int"]) for h in rows]

    def test_withheld_intervals_are_not_drawn(self, backend):
        fit = _dcdh(survey=True)
        for row in fit.event_study_effects.values():
            assert row["se"] > 0 and np.isnan(row["conf_int"]).all()
        got = _drawn(_honest(fit), backend)
        assert got["standard"] == set() and "Standard CI" not in got["legend"]
        assert len(got["gray"]) == 3

    @pytest.mark.parametrize("source", ["raw", "container"])
    def test_other_level_warns_and_keeps_the_stored_interval(self, backend, source):
        fit = _dcdh(alpha=0.1) if source == "raw" else _surface("cs")
        honest = _honest(fit, alpha=0.05 if source == "raw" else 0.1)
        owner = "fit's" if source == "raw" else "container's"
        with pytest.warns(UserWarning, match=f"{owner} stored intervals at alpha="):
            got = _drawn(honest, backend)
        if source == "raw":
            want = [row["conf_int"] for row in fit.event_study_effects.values()]
            assert [d[1:] for d in sorted(got["standard"])] == [pytest.approx(w) for w in want]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _drawn(_honest(fit, alpha=fit.alpha), backend)

    def test_raw_dict_surface_with_partial_intervals(self, backend):
        """A stored interval is drawn, a half-finite one is not, a missing one is rebuilt."""
        rows = {
            -1: {"effect": 0.0, "se": np.nan, "conf_int": (np.nan, np.nan), "is_reference": True},
            0: {"effect": 1.0, "se": 0.5, "conf_int": (0.2, 2.5)},
            1: {"effect": 1.0, "se": 0.5, "conf_int": (0.2, np.inf)},
            2: {"effect": 1.0, "se": 0.5},
        }
        honest = dataclasses.replace(
            _honest(_surface("calendar")),
            original_results=SimpleNamespace(event_study_effects=rows, alpha=0.05),
        )
        got = sorted(_drawn(honest, backend)["standard"])
        assert [x for x, _, _ in got] == [1, 3]
        assert got[0][1:] == pytest.approx((0.2, 2.5))
        assert got[1][1:] == pytest.approx((0.020018, 1.979982))


@pytest.mark.parametrize("n", [5, 20])
def test_tick_labels_do_not_overlap(n):
    plt = pytest.importorskip("matplotlib.pyplot")
    ax = plot_honest_event_study(_honest(_twfe(list(range(2001, 2001 + n)))), show=False)
    ax.figure.canvas.draw()
    *periods, target = ax.get_xticklabels()
    if n == 5:
        boxes = [t.get_window_extent() for t in (*periods, target)]
        assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    else:  # turned by 45 degrees: the text lines are apart, the boxes around them are not
        assert {t.get_rotation() for t in periods} == {45.0}
        step = periods[1].get_window_extent().x1 - periods[0].get_window_extent().x1
        assert step * np.sin(np.pi / 4) > periods[0].get_fontsize() * ax.figure.dpi / 72
        assert periods[-1].get_window_extent().x1 < target.get_window_extent().x0
    assert target.get_window_extent().x1 <= ax.figure.bbox.x1
    plt.close(ax.figure)


@pytest.mark.parametrize("m, text", [(0.0, "0.00"), (0.5, "0.50"), (0.004, "0.004")])
def test_legend_does_not_round_a_positive_restriction_to_zero(m, text):
    from diff_diff.visualization._event_study import _honest_target

    fit = SimpleNamespace(target_label="t", ci_lb=0.0, ci_ub=1.0, M=m, original_estimate=0.5)
    assert _honest_target(fit, 5)["legend"] == f"Honest CI, t (M={text})"


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_legend_of_bounds_per_period_does_not_round_m_to_zero(backend):
    pytest.importorskip(backend)
    honest = HonestDiD(method="smoothness", M=0.004).fit(_twfe(MONTHS, order=True))
    bounds = {"Apr": {"ci_lb": 0.0, "ci_ub": 1.0}, "May": {"ci_lb": 0.0, "ci_ub": 1.0}}
    honest = dataclasses.replace(honest, event_study_bounds=bounds)
    drawn = plot_honest_event_study(honest, backend=backend, show=False)
    if backend == "plotly":
        names = [trace.name for trace in drawn.data]
    else:
        names = [text.get_text() for text in drawn.get_legend().get_texts()]
        import matplotlib.pyplot as plt

        plt.close(drawn.figure)
    assert "Honest CI (M=0.004)" in names
