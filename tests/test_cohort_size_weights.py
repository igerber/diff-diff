"""Averages of ATT(g,t) weight cells by cohort size on unbalanced panels (#1501)."""

import copy
import dataclasses
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import CallawaySantAnna, DMLDiD
from diff_diff._reporting_helpers import describe_target_parameter
from diff_diff.bootstrap_chunking import effective_weight_backend
from diff_diff.bootstrap_utils import generate_bootstrap_weights_batch
from diff_diff.mmm import to_pymc_marketing_lift_test
from tests.conftest import assert_nan_inference

FIT = dict(outcome="y", unit="unit", time="time", first_treat="g")


def _balanced(n=120, seed=0):
    """Cohorts 0, 3 and 4 over five periods, with effects of 1 and 3."""
    rng = np.random.default_rng(seed)
    unit, time = np.repeat(np.arange(n), 5), np.tile(np.arange(1, 6), n)
    g = np.repeat(rng.choice([0, 3, 4], n, p=[0.5, 0.25, 0.25]), 5)
    effect = np.select([(g == 3) & (time >= 3), (g == 4) & (time >= 4)], [1.0, 3.0], 0.0)
    y = np.repeat(rng.normal(size=n), 5) + 0.2 * time + effect + rng.normal(0, 0.5, 5 * n)
    x = np.repeat(rng.normal(size=n), 5)
    return pd.DataFrame(dict(unit=unit, time=time, g=g, y=y, x=x))


def _hole_mask(df, seed=1):
    """Rows to lose: more of cohort 3 than of cohort 4, none of the never-treated."""
    share = np.select([df.g == 3, df.g == 4], [0.3, 0.05], 0.0)
    return np.random.default_rng(seed).random(len(df)) < share


@pytest.fixture(scope="module")
def balanced():
    return _balanced()


@pytest.fixture(scope="module")
def unbalanced(balanced):
    return balanced[~_hole_mask(balanced)].reset_index(drop=True)


def _fit(data, estimator=CallawaySantAnna, covariates=None, **params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(**params).fit(data, covariates=covariates, **FIT)


def _agg(results, level, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return results.aggregate(level, **kwargs)


def _post(results):
    return {
        gt: cell
        for gt, cell in results.group_time_effects.items()
        if gt[1] >= gt[0] - results.anticipation and np.isfinite(cell["effect"])
    }


def _by_hand(results, sizes, cells=None):
    """Average of the cells, each weighted by the size of its cohort."""
    cells = _post(results) if cells is None else cells
    weights = np.array([sizes[g] for g, _ in cells], dtype=float)
    return np.average([c["effect"] for c in cells.values()], weights=weights)


def _total_by_hand(cells):
    return sum(c["n_treated"] * c["effect"] for c in cells.values())


class TestAverages:
    @pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
    @pytest.mark.parametrize("control", ["never_treated", "not_yet_treated"])
    @pytest.mark.parametrize("base", ["varying", "universal"])
    def test_equal_to_the_fit_clustered_by_unit(self, unbalanced, method, control, base):
        params = dict(estimation_method=method, control_group=control, base_period=base)
        plain = _fit(unbalanced, **params)
        clustered = _fit(unbalanced, cluster="unit", **params)
        n = unbalanced.unit.nunique()
        factor = np.sqrt(n / (n - 1))
        assert plain.att == pytest.approx(clustered.att, rel=1e-12)
        assert plain.se * factor == pytest.approx(clustered.se, rel=1e-10)
        for balance_e in (None, 1):
            a = _agg(plain, "event_study", balance_e=balance_e).to_dataframe()
            b = _agg(clustered, "event_study", balance_e=balance_e).to_dataframe()
            np.testing.assert_allclose(a["att"], b["att"], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(a["se"] * factor, b["se"], rtol=1e-10)

    @pytest.mark.parametrize("missing", ["rows", "outcomes", "covariates"])
    @pytest.mark.parametrize("estimator", [CallawaySantAnna, DMLDiD])
    def test_by_hand(self, balanced, missing, estimator):
        holes = _hole_mask(balanced)
        if missing == "rows":
            data = balanced[~holes]
        else:
            column = "y" if missing == "outcomes" else "x"
            data = balanced.assign(**{column: balanced[column].mask(holes)})
        params = dict(seed=0) if estimator is DMLDiD else {}
        res = _fit(data, estimator, covariates=["x"], **params)
        sizes = balanced.groupby("g").unit.nunique()
        assert any(c["n_treated"] < sizes[g] for (g, _), c in _post(res).items())
        assert res.att == pytest.approx(_by_hand(res, sizes), rel=1e-12)
        by_count = np.average(
            [c["effect"] for c in _post(res).values()],
            weights=[c["n_treated"] for c in _post(res).values()],
        )
        assert abs(res.att - by_count) > 0.01
        es = _agg(res, "event_study").to_dataframe()
        at_zero = {gt: c for gt, c in _post(res).items() if gt[0] == gt[1]}
        column = next(c for c in ("event_time", "relative_period", "label") if c in es)
        got = es.loc[es[column] == 0, "att"].iloc[0]
        assert got == pytest.approx(_by_hand(res, sizes, at_zero), rel=1e-12)

    def test_bootstrap_uses_the_same_weights(self, unbalanced):
        plain = _fit(unbalanced)
        boot = _fit(unbalanced, n_bootstrap=199, seed=1)
        draws = boot.bootstrap_results.bootstrap_distribution
        assert boot.att == plain.att
        assert np.mean(draws) == pytest.approx(plain.att, abs=4 * plain.se / np.sqrt(199))
        es, es_plain = _agg(boot, "event_study"), _agg(plain, "event_study")
        np.testing.assert_allclose(es.to_dataframe()["att"], es_plain.to_dataframe()["att"])
        ratio = es.to_dataframe()["se"] / es_plain.to_dataframe()["se"]
        assert ratio.dropna().between(0.75, 1.3).all()

    def test_the_report_names_the_cells_of_the_average(self, unbalanced):
        res = _fit(unbalanced, anticipation=1)
        assert {(3, 2), (4, 3)} <= set(_post(res))
        target = describe_target_parameter(res)
        assert "cohort-size-weighted" in target["name"]
        assert "t >= g - anticipation" in target["definition"]


class TestJackknife:
    @pytest.fixture(scope="class")
    def small(self):
        """Forty units with holes; unit 999 has one row and enters no cell."""
        df = _balanced(40, seed=3)
        df = df[~_hole_mask(df)]
        lone = pd.DataFrame(dict(unit=[999], time=[1], g=[3], y=[0.0], x=[0.0]))
        return pd.concat([df, lone], ignore_index=True)

    def test_refits_by_hand(self, small):
        res = _fit(small, vcov_type="jackknife")
        h = small.unit.nunique()
        assert res.df_inference == h - 1
        atts, totals = [], []
        for u in small.unit.unique():
            rep = _fit(small[small.unit != u])
            atts.append(rep.att)
            cells = _post(rep)
            totals.append(_total_by_hand(cells) / sum(c["n_treated"] for c in cells.values()))
        full = _post(res)
        count = sum(c["n_treated"] for c in full.values())
        average = _total_by_hand(full) / count
        scale = (h - 1) / h
        se = np.sqrt(scale * np.sum((np.array(atts) - res.att) ** 2))
        total_se = count * np.sqrt(scale * np.sum((np.array(totals) - average) ** 2))
        assert res.se == pytest.approx(se, rel=1e-9)
        total = _agg(res, "total")
        assert total.att[0] == pytest.approx(count * average, rel=1e-12)
        assert total.se[0] == pytest.approx(total_se, rel=1e-9)
        assert total.df[0] == h - 1

    def test_a_deletion_that_makes_a_cell_estimable(self):
        """One treated unit alone has x = 1, so its cohort's cells are not estimated."""
        rng = np.random.default_rng(5)
        df = _balanced(60, seed=5)
        first, second = df[df.g == 3].unit.unique()[:2]
        df["x"] = 0.0
        df.loc[df.unit == first, "x"] = 1.0
        df["y"] += rng.normal(size=len(df)) * 0.1
        # The second unit misses a period, so the cell holds part of the cohort.
        df = df[~((df.unit == second) & (df.time == 4))]
        params = dict(estimation_method="ipw", rank_deficient_action="silent")
        res = CallawaySantAnna(vcov_type="jackknife", **params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = res.fit(df, covariates=["x"], **FIT)
        full = _post(res)
        count = sum(c["n_treated"] for c in full.values())
        values = []
        # The jackknife deletes only the units whose omission moves something.
        deleted = np.sort(df.unit.unique())[res.get_loo_effects_df()["cluster"].to_numpy(int)]
        assert first in deleted
        for u in deleted:
            cells = _post(_fit(df[df.unit != u], covariates=["x"], **params))
            values.append(_total_by_hand(cells) / sum(c["n_treated"] for c in cells.values()))
        h = len(values)
        average = _total_by_hand(full) / count
        se = count * np.sqrt((h - 1) / h * np.sum((np.array(values) - average) ** 2))
        assert _agg(res, "total").se[0] == pytest.approx(se, rel=1e-9)

    def test_results_without_the_cohort_sizes_are_refused(self, small):
        res = pickle.loads(pickle.dumps(_fit(small, vcov_type="jackknife")))
        payload = res._aggregation_kit.jackknife
        old = dataclasses.replace(payload, cohort_masses=(None,) * payload.n_replicates)
        object.__setattr__(res._aggregation_kit, "jackknife", old)
        for level in ("event_study", "group", "total"):
            with pytest.raises(NotImplementedError, match="older diff-diff.*Refit"):
                _agg(res, level)
        assert _agg(res, "simple").att[0] == res.att


class TestTotal:
    @pytest.mark.parametrize(
        "params",
        [{}, dict(anticipation=1), dict(base_period="universal")],
        ids=["plain", "anticipation", "universal"],
    )
    def test_sum_of_the_cells(self, unbalanced, params):
        plain = _fit(unbalanced, **params)
        clustered = _fit(unbalanced, cluster="unit", **params)
        n = unbalanced.unit.nunique()
        a, b = _agg(plain, "total"), _agg(clustered, "total")
        cells = _post(plain)
        count = sum(c["n_treated"] for c in cells.values())
        assert a.n[0] == b.n[0] == count
        assert a.att[0] == pytest.approx(_total_by_hand(cells), rel=1e-12)
        assert b.att[0] == pytest.approx(a.att[0], rel=1e-12)
        assert b.se[0] == pytest.approx(a.se[0] * np.sqrt(n / (n - 1)), rel=1e-10)
        assert b.df[0] == n - 1
        # Not the overall ATT times a count, which weights by cohort size.
        assert abs(a.att[0] - count * plain.att) > 0.01 * count
        assert a.se[0] != pytest.approx(count * plain.se, rel=1e-3)

    def test_influence_function_by_hand(self, unbalanced):
        """Never-treated comparisons, no covariates: each cell is a difference in means."""
        wide = unbalanced.pivot(index="unit", columns="time", values="y")
        g = unbalanced.groupby("unit").g.first().reindex(wide.index)
        parts = []
        for cohort in (3, 4):
            for t in range(cohort, 6):
                change = wide[t] - wide[cohort - 1]
                treated, control = (change[(g == k) & change.notna()] for k in (cohort, 0))
                effect = treated.mean() - control.mean()
                influence = pd.Series(0.0, index=wide.index)
                influence[treated.index] = (treated - treated.mean()) / len(treated)
                influence[control.index] = -(control - control.mean()) / len(control)
                parts.append((len(treated), effect, influence, treated.index))
        count = sum(p[0] for p in parts)
        average = sum(n * effect for n, effect, *_ in parts) / count
        psi = pd.Series(0.0, index=wide.index)
        for n, effect, influence, used in parts:
            psi += n / count * influence
            psi[used] += (effect - average) / count
        total = _agg(_fit(unbalanced), "total")
        assert total.att[0] == pytest.approx(count * average, rel=1e-12)
        assert total.se[0] == pytest.approx(count * np.sqrt(np.sum(psi**2)), rel=1e-10)

    def test_the_three_kinds_of_inference_agree(self, unbalanced):
        analytical = _agg(_fit(unbalanced), "total")
        boot = _agg(_fit(unbalanced, n_bootstrap=499, seed=2), "total")
        jackknife = _agg(_fit(unbalanced, vcov_type="jackknife"), "total")
        for other in (boot, jackknife):
            assert other.att[0] == pytest.approx(analytical.att[0], rel=1e-12)
            assert other.se[0] == pytest.approx(analytical.se[0], rel=0.15)
        assert np.isnan(boot.df[0])
        assert boot.conf_int_lower[0] < boot.att[0] < boot.conf_int_upper[0]
        # Percentile inference: a p-value counts draws, so it cannot be below 1/(B+1).
        assert boot.p_value[0] == pytest.approx(1 / 500)

    @pytest.mark.parametrize("params", [{}, dict(n_bootstrap=99, seed=4), dict(cluster="unit")])
    def test_on_a_balanced_panel_it_is_the_relay(self, balanced, params):
        res = _fit(balanced, **params)
        total = _agg(res, "total")
        count = total.n[0]
        assert (total.att[0], total.se[0]) == (count * res.att, count * res.se)
        # The other route gives the same numbers there.
        kit = res._aggregation_kit
        cells = [c for c in kit.bookkeeping["agg_gt_cells"] if c[1] >= c[0]]
        att, se, _, p_value, _ = res._total_from_cells(kit, cells, None)
        assert att == pytest.approx(res.att, rel=1e-12)
        assert se == pytest.approx(res.se, rel=1e-10)
        assert p_value == pytest.approx(res.p_value, rel=1e-6)

    @pytest.mark.parametrize("params", [{}, dict(n_bootstrap=99, seed=4)])
    @pytest.mark.parametrize("value", [99.0, np.nan])
    def test_later_edits_move_nothing(self, unbalanced, params, value):
        res = _fit(unbalanced, **params)
        before = _agg(res, "total").to_dataframe()
        edited = copy.deepcopy(res)
        for cell in edited.group_time_effects.values():
            cell["effect"] = value
            cell["n_treated"] = 1
        pd.testing.assert_frame_equal(_agg(edited, "total").to_dataframe(), before)

    @pytest.mark.parametrize("params", [{}, dict(cluster="unit"), dict(n_bootstrap=99, seed=4)])
    def test_withheld_variance_leaves_the_estimate(self, unbalanced, params):
        never = unbalanced[unbalanced.g == 0].unit.unique()
        data = unbalanced[~(unbalanced.unit.isin(never[1:]) & (unbalanced.time == 5))]
        res = _fit(data, **params)
        assert np.isfinite(res.att) and np.isnan(res.se)
        total = _agg(res, "total")
        assert total.att[0] == pytest.approx(_total_by_hand(_post(res)), rel=1e-12)
        assert_nan_inference(
            dict(
                se=total.se[0],
                t_stat=total.t_stat[0],
                p_value=total.p_value[0],
                conf_int=(total.conf_int_lower[0], total.conf_int_upper[0]),
            )
        )

    @pytest.mark.parametrize("null", [False, True])
    @pytest.mark.parametrize("estimator", [CallawaySantAnna, DMLDiD])
    def test_clustered_bootstrap_by_hand(self, unbalanced, estimator, null):
        """The fit's draws, one per cluster, applied to the cluster sums of the influence."""
        codes = np.random.default_rng(8).permutation(120) % 24  # five units each, scattered
        data = unbalanced.assign(region=[f"r{codes[u]:02d}" for u in unbalanced.unit])
        if null:  # no effect, so that the p-value is a count of draws
            effect = np.select([data.g == 3, data.g == 4], [1.0, 3.0], 0.0)
            data["y"] -= effect * ((data.g > 0) & (data.time >= data.g))
        params = dict(cluster="region", n_bootstrap=199, seed=4)
        covariates = ["x"] if estimator is DMLDiD else None
        res = _fit(data, estimator, covariates=covariates, **params)
        total = _agg(res, "total")
        kit = res._aggregation_kit
        cells, count = _post(res), total.n[0]
        average = _total_by_hand(cells) / count
        units = np.sort(data.unit.unique())
        psi = pd.Series(0.0, index=units)
        for gt, cell in cells.items():
            info, n = kit.influence[gt], cell["n_treated"]
            treated, control = units[info["treated_idx"]], units[info["control_idx"]]
            psi[treated] += (n * info["treated_inf"] + cell["effect"] - average) / count
            psi[control] += n * info["control_inf"] / count
        # The draws are in the order in which the clusters appear.
        sums = psi.groupby(codes[units], sort=False).sum().to_numpy()
        sides = data.groupby("region").g.agg([lambda g: (g > 0).any(), lambda g: (g == 0).any()])
        assert (sides.sum() >= 2).all()
        rng = np.random.default_rng()
        rng.bit_generator.state = kit.bootstrap.bitgen_state
        weights = generate_bootstrap_weights_batch(199, 24, "rademacher", rng)
        weights = (weights - weights.mean(axis=1, keepdims=True)) * np.sqrt(24 / 23)
        draws = count * (average + weights @ sums)
        tail = np.mean(draws <= 0) if average > 0 else np.mean(draws >= 0)
        assert total.att[0] == pytest.approx(count * average, rel=1e-12)
        assert total.se[0] == pytest.approx(np.std(draws, ddof=1), rel=1e-10)
        assert total.conf_int_lower[0] == pytest.approx(np.percentile(draws, 2.5), rel=1e-10)
        assert total.conf_int_upper[0] == pytest.approx(np.percentile(draws, 97.5), rel=1e-10)
        assert total.p_value[0] == pytest.approx(min(max(2 * tail, 1 / 200), 1))
        assert (total.p_value[0] > 1 / 200) == null
        assert np.isnan(total.df[0])

    def test_bootstrap_that_cannot_be_replayed_is_refused(self, unbalanced, balanced):
        other = "numpy" if effective_weight_backend() == "rust" else "rust"
        for data, refused in ((unbalanced, True), (balanced, False)):
            res = _fit(data, n_bootstrap=49, seed=4)
            spec = res._aggregation_kit.bootstrap
            for change, message in (
                (dict(backend=other), "weight backend"),
                (dict(bitgen_state=None), "replay state"),
            ):
                object.__setattr__(
                    res._aggregation_kit, "bootstrap", dataclasses.replace(spec, **change)
                )
                if refused:
                    with pytest.raises(NotImplementedError, match=message):
                        _agg(res, "total")
                else:
                    assert _agg(res, "total").se[0] == _agg(res, "total").n[0] * res.se

    def test_dml(self, unbalanced):
        plain = _fit(unbalanced, DMLDiD, covariates=["x"], seed=0)
        total = _agg(plain, "total")
        assert total.att[0] == pytest.approx(_total_by_hand(_post(plain)), rel=1e-12)
        clustered = _agg(
            _fit(unbalanced, DMLDiD, covariates=["x"], seed=0, cluster="unit"), "total"
        )
        assert np.isfinite(clustered.se[0])
        assert clustered.se[0] == pytest.approx(total.se[0], rel=0.15)

    def test_the_mmm_exporter_takes_it(self, unbalanced):
        total = _agg(_fit(unbalanced, cluster="unit"), "total")
        row = to_pymc_marketing_lift_test(
            channel="tv", x=10.0, delta_x=5.0, aggregation_result=total
        ).iloc[0]
        assert row["delta_y"] == pytest.approx(total.att[0])
        assert row["sigma"] == pytest.approx(total.se[0])
