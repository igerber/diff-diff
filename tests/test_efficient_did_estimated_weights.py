"""EfficientDiD PT-All standard errors with estimated weights (#1367).

The influence values use weights estimated without the unit (or its cluster or PSU), and
the t reference has Welch-Satterthwaite degrees of freedom. The scores are compared with
refits of the whole estimator on the data without each block, not with the closed form.
"""

import dataclasses
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import diff_diff.efficient_did_covariates as cov_mod
from diff_diff import EfficientDiD, SurveyDesign
from diff_diff.efficient_did_aggregation import EstimatedWeights, sampling_blocks
from diff_diff.efficient_did_weights import (
    LeaveOutScores,
    compute_efficient_weights,
    compute_omega_star_nocov,
    covariance_weights,
    enumerate_valid_triples,
)
from diff_diff.survey import SAMPLED, variance_status
from tests.conftest import assert_nan_inference

KW = dict(outcome="y", unit="unit", time="t", first_treat="first")


def _frame(y, cohorts, **columns):
    n, periods = y.shape
    data = dict(
        unit=np.repeat(np.arange(n), periods),
        t=np.tile(np.arange(1, periods + 1), n),
        y=y.ravel(),
        first=np.repeat(cohorts, periods),
    )
    data.update({name: np.repeat(values, periods) for name, values in columns.items()})
    return pd.DataFrame(data)


def _panel(sizes=((0, 14), (4, 7), (6, 6)), periods=6, seed=1):
    rng = np.random.default_rng(seed)
    cohorts = np.repeat([g for g, _ in sizes], [n for _, n in sizes])
    shocks = rng.normal(size=(len(cohorts), periods))
    return 0.5 * shocks.cumsum(axis=1) + rng.normal(size=shocks.shape), cohorts


def _fit(df, covariates=None, survey_design=None, store_eif=True, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EfficientDiD(**options).fit(
            df, **KW, covariates=covariates, survey_design=survey_design, store_eif=store_eif
        )


def _pairs(g, t, cohorts, periods, self_pair):
    groups = sorted(set(cohorts) - {0})
    pairs = enumerate_valid_triples(g, groups, list(range(1, periods + 1)), 1, "all")
    return [p for p in pairs if self_pair or p != (g, t)]


def _deviations(y, cohorts, g, t, pairs, weights):
    """Each unit's moments (Eq 3.9), less its group's mean, over the group's share."""
    out = np.zeros((len(cohorts), len(pairs)))
    for j, (gp, pre) in enumerate(pairs):
        for a in np.unique(cohorts):
            rows = cohorts == a
            z = np.zeros(rows.sum())
            if a == g:
                z += y[rows, t - 1] - y[rows, 0]
            if a == 0:
                z -= y[rows, t - 1] - y[rows, pre - 1]
            if a == gp or (a == 0 and np.isinf(gp)):
                z -= y[rows, pre - 1] - y[rows, 0]
            share = weights[rows].sum() / weights.sum()
            out[rows, j] = (z - np.average(z, weights=weights[rows])) / share
    return out


NESTED = np.r_[np.repeat(np.arange(7), 2), 7 + np.arange(7) // 2, 11 + np.arange(6) // 2]
MIXED = np.arange(27) % 9  # every cluster has units of several cohorts


class TestScoresAgainstRefits:
    @pytest.mark.parametrize("omega_ridge, rtol", [(1e-6, 2e-5), (0, 1e-7)])
    @pytest.mark.parametrize("blocks", [None, NESTED, MIXED], ids=["unit", "nested", "mixed"])
    def test_weights_come_from_a_fit_without_the_block(self, blocks, omega_ridge, rtol):
        # The tolerance with a ridge is its trace: held at its full-sample value. Without one,
        # clusters use a ridge of 1e-10 where only leaving them out can make Omega* singular.
        y, cohorts = _panel()
        code = np.arange(len(cohorts)) if blocks is None else blocks
        options = dict(omega_ridge=omega_ridge, cluster=None if blocks is None else "c")
        full = _fit(_frame(y, cohorts, c=code), **options)
        expected = {}
        for block in np.unique(code):
            stay = code != block
            refit = _fit(_frame(y[stay], cohorts[stay], c=code[stay]), **options)
            for (g, t), weights in refit.efficient_weights.items():
                pairs = _pairs(g, t, cohorts, y.shape[1], self_pair=omega_ridge == 0)
                scores = _deviations(y, cohorts, g, t, pairs, np.ones(len(cohorts))) @ weights
                expected.setdefault((g, t), np.full(len(cohorts), np.nan))[~stay] = scores[~stay]
        assert len(expected) == 10
        for cell, scores in expected.items():
            np.testing.assert_allclose(
                full.influence_functions[cell], scores, rtol=0, atol=rtol * np.abs(scores).max()
            )

    @pytest.mark.parametrize("blocks", [None, MIXED], ids=["unit", "mixed"])
    def test_unit_levels_do_not_matter(self, blocks):
        """Levels cancel in every moment; here they are a million times the changes."""
        y, cohorts = _panel()
        y = np.round(y * 8) / 8  # exact in binary with the levels added
        code = np.arange(27) if blocks is None else blocks
        levels = 1e6 * (np.arange(27) % 7 - 3)[:, None]
        for omega_ridge in (1e-6, 0):
            options = dict(cluster=None if blocks is None else "c", omega_ridge=omega_ridge)
            plain, shifted = (_fit(_frame(v, cohorts, c=code), **options) for v in (y, y + levels))
            assert shifted.att == pytest.approx(plain.att, rel=1e-8)
            for cell, psi in plain.influence_functions.items():
                np.testing.assert_allclose(
                    shifted.influence_functions[cell], psi, rtol=0, atol=1e-7 * np.abs(psi).max()
                )

    @pytest.mark.parametrize("weight_type", ["pweight", "fweight"])
    @pytest.mark.parametrize("blocks", [None, MIXED], ids=["unit", "mixed"])
    def test_survey_weights_and_zero_weights(self, blocks, weight_type):
        y, cohorts = _panel()
        n = len(cohorts)
        weights = np.random.default_rng(2).uniform(1, 4, n)
        weights[[2, 15]] = 0.0
        weights /= weights.mean()
        code = np.arange(n) if blocks is None else blocks
        masks = {g: cohorts == (0 if np.isinf(g) else g) for g in (4, 6, np.inf)}
        shares = {g: weights[rows].sum() / n for g, rows in masks.items()}
        scorer = LeaveOutScores(y, masks, shares, code, weights, weight_type=weight_type)
        cols = {p: p - 1 for p in range(1, 7)}

        def omega(g, t, pairs, keep):
            w = np.where(keep, weights, 0.0)
            scaled = covariance_weights(w, masks.values(), weight_type)
            return compute_omega_star_nocov(
                g,
                t,
                pairs,
                y[keep],
                {a: rows[keep] for a, rows in masks.items()},
                masks[np.inf][keep],
                cols,
                0,
                {a: w[rows].sum() / n for a, rows in masks.items()},
                unit_weights=scaled[keep],
            )

        for g, t in ((4, 5), (6, 3), (6, 6)):
            pairs = _pairs(g, t, cohorts, 6, self_pair=False)
            everyone = np.ones(n, dtype=bool)
            full = omega(g, t, pairs, everyone)
            got = scorer.eif(g, t - 1, 0, [(gp, pre - 1) for gp, pre in pairs], full, 1e-9, 0.0)
            deviations = _deviations(y, cohorts, g, t, pairs, weights)
            for block in np.unique(code):
                keep = code != block
                w = compute_efficient_weights(omega(g, t, pairs, keep), omega_ridge=1e-9)[0]
                np.testing.assert_allclose(got[~keep], deviations[~keep] @ w, rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("omega_ridge", [1e-6, 0])
    @pytest.mark.parametrize("cluster", [None, "c"])
    def test_covariate_kernel_leaves_the_block_out(self, cluster, omega_ridge, monkeypatch):
        """The ATT is the usual one; the influence values are those of a fit whose kernel
        averages never see the unit's own block (found here by its covariate value)."""
        y, cohorts = _panel(((0, 30), (4, 12), (6, 12)))
        rng = np.random.default_rng(3)
        x, code = rng.normal(size=len(cohorts)), rng.permutation(len(cohorts)) // 2
        df = _frame(y, cohorts, x=x, c=code)
        options = dict(cluster=cluster, omega_ridge=omega_ridge)
        ridges, size = [], cov_mod._ridge_size

        def record(omega, omega_ridge):
            ridges.append(size(omega, omega_ridge))
            return ridges[-1]

        monkeypatch.setattr(cov_mod, "_ridge_size", record)
        got = _fit(df, covariates=["x"], **options)
        original = cov_mod._kernel_weights_matrix
        block_of = dict(zip(x, code if cluster else np.arange(len(x))))

        def without_own_block(x_all, x_group, bandwidth, group_weights=None, left_out=None):
            own = np.array(
                [[block_of[a] == block_of[b] for b in x_group[:, 0]] for a in x_all[:, 0]]
            )
            kernel = original(x_all, x_group, bandwidth, group_weights) * ~own
            return kernel / kernel.sum(axis=1, keepdims=True)

        monkeypatch.setattr(cov_mod, "_kernel_weights_matrix", without_own_block)
        # The same calls in the same order: the ridge keeps its full-sample size
        full_sample = iter(ridges)
        monkeypatch.setattr(cov_mod, "_ridge_size", lambda omega, omega_ridge: next(full_sample))
        expected = _fit(df, covariates=["x"], **options)
        for cell, scores in expected.influence_functions.items():
            np.testing.assert_allclose(
                got.influence_functions[cell], scores, rtol=1e-6, atol=1e-6 * np.abs(scores).max()
            )
            assert abs(got.influence_functions[cell].mean()) < 1e-10
        # Not a tautology: the estimate uses the full-sample weights
        assert abs(got.att - expected.att) > 1e-4

    def test_covariate_ridge_keeps_its_full_sample_size(self, monkeypatch):
        """With few neighbours the covariances without the cluster can nearly vanish, and a
        ridge that shrinks with them would leave huge weights."""
        y, cohorts = _panel(((0, 48), (4, 48), (6, 48)), seed=2)
        x = np.random.default_rng(2).normal(size=144)
        df = _frame(y, cohorts, x=x, c=np.arange(144) // 2)
        solve, sizes, ridges = cov_mod._ridge_solve_numpy, [], []

        def spy(om, ridge):
            sizes.append(np.trace(om, axis1=1, axis2=2) / om.shape[1])
            ridges.append(ridge)
            return solve(om, ridge)

        monkeypatch.setattr(cov_mod, "HAS_RUST_BACKEND", False)
        monkeypatch.setattr(cov_mod, "_ridge_solve_numpy", spy)
        _fit(df, covariates=["x"], cluster="c", kernel_bandwidth=0.1)
        cells = len(ridges) // 2
        for k in range(cells):
            np.testing.assert_allclose(ridges[k], 1e-6 * sizes[k], rtol=1e-12)
            np.testing.assert_allclose(ridges[cells + k], ridges[k], rtol=1e-12)
        assert min((sizes[cells + k] / sizes[k]).min() for k in range(cells)) < 1e-2


class TestReferenceDistribution:
    def test_welch_df_by_hand(self):
        y, cohorts = _panel()
        res = _fit(_frame(y, cohorts))
        psi = res.influence_functions[4, 5]
        centred = psi - psi.mean()
        shares = np.array([centred @ (psi * (cohorts == a)) for a in (0, 4, 6)])
        df = shares.sum() ** 2 / np.sum(shares**2 / (np.array([14, 7, 6]) - 1))
        row = res.group_time_effects[4, 5]
        assert row["df_used"] == pytest.approx(df, rel=1e-12)
        assert row["se"] == pytest.approx(np.sqrt(np.sum(psi**2)) / len(cohorts), rel=1e-12)
        half = stats.t.ppf(0.975, df) * row["se"]
        assert row["conf_int"] == pytest.approx((row["effect"] - half, row["effect"] + half))
        assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["t_stat"]), df))

    def test_clusters_count_not_units(self):
        y, cohorts = _panel()
        res = _fit(_frame(y, cohorts, c=NESTED), cluster="c")
        psi = res.influence_functions[6, 6]
        totals, side = np.bincount(NESTED, psi), cohorts[np.unique(NESTED, return_index=True)[1]]
        totals -= totals.mean()
        shares = np.array([np.bincount(NESTED, psi * (cohorts == a)) @ totals for a in (0, 4, 6)])
        counts = np.array([np.sum(side == a) for a in (0, 4, 6)])
        expected = shares.sum() ** 2 / np.sum(shares**2 / (counts - 1))
        assert res.group_time_effects[6, 6]["df_used"] == pytest.approx(expected, rel=1e-12)

    def test_clusters_whose_units_cancel_count(self):
        """A total of zero is an observation like any other. Only blocks without an influence
        value of their own in the group do not count."""
        cohorts, blocks = np.repeat([0, 4], 20), np.arange(40) // 2
        psi = np.tile([1.0, -1.0], 20)
        psi[[1, 3, 21, 23]] = [2.0, -3.0, 2.0, -3.0]
        weights = EstimatedWeights(cells={(4, 5)}, cohorts=cohorts, blocks=blocks)
        assert weights.df(psi, [(4, 5)], None) == pytest.approx(18)

    def test_clusters_that_mix_cohorts_count_once(self):
        """60 clusters with one treated and one control unit are 60 totals, not 120."""
        y, _ = _panel(((0, 60), (4, 60)))
        cohorts = np.repeat([0, 4], 60)
        y[60:] = -y[:60]  # both halves of a cluster contribute the same
        res = _fit(_frame(y, cohorts, c=np.arange(120) % 60), cluster="c")
        totals = np.bincount(np.arange(120) % 60, res.influence_functions[4, 5])
        assert res.se > 0 and np.count_nonzero(totals) == 60
        assert all(row["df_used"] <= 59 + 1e-9 for row in res.group_time_effects.values())
        assert res.group_time_effects[4, 5]["df_used"] == pytest.approx(59)

    def test_strata_and_fpc_enter_as_in_the_variance(self):
        """A stratum sampled in full has no sampling variance and so no df; one stratum of
        six units with large values carries much of it, so the df is far below the design's 45."""
        y, cohorts = _panel(((0, 24), (4, 24)))
        strata = np.r_[np.repeat([0, 1, 2], [3, 9, 12]), np.repeat([0, 1, 2], [3, 9, 12])]
        y[strata == 0] *= 30
        y[strata == 2] *= 30
        size = np.array([1e6, 1e6, 24.0])[strata]  # stratum 2 is a census
        df = _frame(y, cohorts, w=np.ones(48), h=strata, n=size)
        res = _fit(df, survey_design=SurveyDesign(weights="w", strata="h", fpc="n"))
        psi = res.influence_functions[4, 5]
        variances, counts = [], np.array([6, 18])
        for h in (0, 1):
            centred = psi[strata == h] - psi[strata == h].mean()
            n = len(centred)
            variances.append((1 - n / 1e6) * n / (n - 1) * centred @ centred)
        variances = np.array(variances)
        row = res.group_time_effects[4, 5]
        assert row["se"] == pytest.approx(np.sqrt(variances.sum()) / 48, rel=1e-10)
        by_stratum = variances.sum() ** 2 / np.sum(variances**2 / (counts - 1))
        assert row["df_used"] == pytest.approx(by_stratum) and by_stratum < 7
        assert res.survey_metadata.df_survey == 45

    def test_adjusted_lonely_psu_enters_as_in_the_variance(self):
        """``lonely_psu="adjust"`` centres a lone PSU on the grand mean, without an fpc."""
        y, cohorts = _panel(((0, 24), (4, 24)))
        strata = np.r_[0, np.ones(47, dtype=int)]
        y[0] *= 40
        df = _frame(y, cohorts, w=np.ones(48), h=strata, n=np.where(strata == 0, 1.0, 1e6))
        design = SurveyDesign(weights="w", strata="h", fpc="n", lonely_psu="adjust")
        res = _fit(df, survey_design=design)
        psi, rest = res.influence_functions[4, 5], strata == 1
        centred = psi[rest] - psi[rest].mean()
        variances = np.array(
            [(psi[0] - psi.mean()) ** 2, (1 - 47 / 1e6) * 47 / 46 * centred @ centred]
        )
        row = res.group_time_effects[4, 5]
        assert row["se"] == pytest.approx(np.sqrt(variances.sum()) / 48, rel=1e-10)
        by_stratum = variances.sum() ** 2 / np.sum(variances**2 / np.array([1, 46]))
        assert row["df_used"] == pytest.approx(by_stratum) and by_stratum < 2

    def test_full_census_has_no_df(self):
        y, cohorts = _panel()
        df = _frame(y, cohorts, w=np.ones(27), n=np.full(27, 27))
        res = _fit(df, survey_design=SurveyDesign(weights="w", fpc="n"))
        assert res.se == 0 and np.isnan(res.p_value) and res.df_inference is None

    def test_every_level_reports_the_df_it_used(self):
        y, cohorts = _panel()
        res = _fit(_frame(y, cohorts))
        assert res.df_inference > 0
        half = stats.t.ppf(0.975, res.df_inference) * res.se
        assert res.conf_int == pytest.approx((res.att - half, res.att + half))
        assert f"t({res.df_inference:.1f})" in res.summary()
        assert res.to_dict()["df_inference"] == res.df_inference
        assert res.aggregate("simple").df[0] == res.df_inference
        assert res.aggregate("total").df[0] == res.df_inference
        group, events = res.aggregate("group"), res.aggregate("event_study")
        for table in (group, events):
            assert np.isfinite(table.df).all() and len(set(table.df)) > 1
            half = stats.t.ppf(0.975, table.df) * table.se
            np.testing.assert_allclose(table.conf_int_upper - table.att, half, rtol=1e-10)

    def test_survey_df_is_the_ceiling(self):
        y, cohorts = _panel()
        df = _frame(y, cohorts, w=np.ones(27), h=MIXED // 2, p=MIXED)
        res = _fit(df, survey_design=SurveyDesign(weights="w", strata="h", psu="p"))
        assert res.survey_metadata.df_survey == 9 - 5
        assert 0 < res.df_inference <= 4
        assert all(row["df_used"] <= 4 for row in res.group_time_effects.values())

    def test_bootstrap_has_no_df(self):
        y, cohorts = _panel()
        res = _fit(_frame(y, cohorts), n_bootstrap=99, seed=1)
        assert res.df_inference is None and "Reference distribution" not in res.summary()
        assert all(row["df_used"] is None for row in res.group_time_effects.values())
        assert np.isnan(res.aggregate("event_study").df).all()
        assert np.isnan(res.aggregate("simple").df).all()

    def test_bootstrap_uses_the_same_influence_values(self):
        y, cohorts = _panel()
        analytical = _fit(_frame(y, cohorts))
        boot = _fit(_frame(y, cohorts), n_bootstrap=4000, seed=1)
        for cell, row in boot.group_time_effects.items():
            assert row["se"] == pytest.approx(analytical.group_time_effects[cell]["se"], rel=0.06)


class TestUnchanged:
    """PT-Post and cells with one moment have no estimated weights."""

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_pt_post_is_normal_with_plain_influence_values(self, covariates):
        y, cohorts = _panel(((0, 30), (4, 12), (6, 12)))
        x = np.random.default_rng(3).normal(size=len(cohorts))
        res = _fit(_frame(y, cohorts, x=x), covariates=covariates, pt_assumption="post")
        assert res.df_inference is None and "Reference distribution" not in res.summary()
        psi, row = res.influence_functions[4, 5], res.group_time_effects[4, 5]
        assert row["df_used"] is None
        assert row["se"] == np.sqrt(np.mean(psi**2) / len(psi))
        assert row["p_value"] == pytest.approx(2 * stats.norm.sf(abs(row["t_stat"])))
        assert np.isnan(res.aggregate("group").df).all()

    def test_single_moment_cells_equal_pt_post(self):
        y, cohorts = _panel(((0, 14), (2, 7)))
        every, post = (_fit(_frame(y, cohorts), pt_assumption=a) for a in ("all", "post"))
        assert every.df_inference is None
        for t in range(2, 7):
            assert every.group_time_effects[2, t] == post.group_time_effects[2, t]
        assert (every.att, every.se, every.conf_int) == (post.att, post.se, post.conf_int)

    def test_estimates_use_the_full_sample_weights(self):
        y, cohorts = _panel()
        res = _fit(_frame(y, cohorts))
        pairs = _pairs(4, 5, cohorts, 6, self_pair=True)
        means = []
        for gp, pre in pairs:
            own, never = y[cohorts == 4], y[cohorts == 0]
            other = never if np.isinf(gp) else y[cohorts == gp]
            means.append(
                (own[:, 4] - own[:, 0]).mean()
                - (never[:, 4] - never[:, pre - 1]).mean()
                - (other[:, pre - 1] - other[:, 0]).mean()
            )
        expected = res.efficient_weights[4, 5] @ np.array(means)
        assert res.group_time_effects[4, 5]["effect"] == pytest.approx(expected, rel=1e-12)


def _jackknife(psu, n_units):
    codes = np.unique(psu)
    return (psu[:, None] != codes) * len(codes) / (len(codes) - 1.0)


class TestSamplingBlocks:
    @pytest.mark.parametrize("method", ["JK1", "BRR", "Fay"])
    def test_psus_are_recovered_from_replicate_weights(self, method):
        y, cohorts = _panel(((0, 24), (4, 12), (6, 12)))
        psu = np.arange(48) // 3
        if method == "JK1":
            replicates, extra = _jackknife(psu, 48), {}
        else:
            from scipy.linalg import hadamard

            half = hadamard(16)[:, 1:9][:, psu // 2].T > 0
            on = half == (psu[:, None] % 2 == 0)
            low = 0.0 if method == "BRR" else 0.5
            replicates = np.where(on, 2.0 - low, low)
            extra = {} if method == "BRR" else {"fay_rho": 0.5}
        names = [f"r{k}" for k in range(replicates.shape[1])]
        df = _frame(y, cohorts, w=np.ones(48), p=psu, **dict(zip(names, replicates.T)))
        design = SurveyDesign(
            weights="w", replicate_weights=names, replicate_method=method, **extra
        )
        res = _fit(df, survey_design=design)
        blocks = res._aggregation_kit.bookkeeping["estimated_weights"].blocks
        assert np.array_equal(blocks[:, None] == blocks, psu[:, None] == psu)
        clustered = _fit(df, cluster="p")
        for cell, psi in clustered.influence_functions.items():
            np.testing.assert_allclose(res.influence_functions[cell], psi, rtol=1e-8, atol=1e-10)
        if method == "JK1":  # the jackknife of a mean: the same variance as the clusters
            assert res.se == pytest.approx(clustered.se, rel=1e-6)

    def test_fay_factors_close_to_one(self):
        """The Fay variance rescales the perturbations, so rho alone changes nothing."""
        from scipy.linalg import hadamard

        y, cohorts = _panel(((0, 24), (4, 12), (6, 12)))
        psu = np.arange(48) // 3
        on = (hadamard(16)[:, 1:9][:, psu // 2].T > 0) == (psu[:, None] % 2 == 0)
        fits = []
        for rho, scale in ((0.5, 1.0), (0.9999, 1.0), (0.9999, 0.9)):
            names = [f"r{k}" for k in range(16)]
            columns = dict(zip(names, scale * np.where(on, 2.0 - rho, rho).T))
            design = SurveyDesign(
                weights="w", replicate_weights=names, replicate_method="Fay", fay_rho=rho
            )
            fits.append(_fit(_frame(y, cohorts, w=np.ones(48), **columns), survey_design=design))
        for fit in fits[1:]:
            assert fit.se == pytest.approx(fits[0].se, rel=1e-8)
            assert fit.df_inference == pytest.approx(fits[0].df_inference, rel=1e-8)

    @pytest.mark.parametrize("rho", [0.3, 0.5, 0.7, 0.9])
    @pytest.mark.parametrize("weight", [1.0, 3.0, 0.1])
    def test_fay_rounding_keeps_the_psus(self, rho, weight):
        """The low factor is rounding residue of either sign once rho is taken out."""
        from scipy.linalg import hadamard

        y, cohorts = _panel(((0, 24), (4, 12), (6, 12)))
        psu = np.arange(48) // 3
        y = y + np.where(psu == 9, 3.0, 0.0)[:, None] * np.arange(6)  # a shock shared by a PSU
        on = (hadamard(16)[:, 1:9][:, psu // 2].T > 0) == (psu[:, None] % 2 == 0)
        names = [f"r{k}" for k in range(16)]
        columns = dict(zip(names, (weight * np.where(on, 2.0 - rho, rho)).T))
        design = SurveyDesign(
            weights="w", replicate_weights=names, replicate_method="Fay", fay_rho=rho
        )
        df = _frame(y, cohorts, w=np.full(48, weight), p=psu, **columns)
        res, clustered = _fit(df, survey_design=design), _fit(df, cluster="p")
        blocks = res._aggregation_kit.bookkeeping["estimated_weights"].blocks
        assert np.array_equal(blocks[:, None] == blocks, psu[:, None] == psu)
        for cell, psi in clustered.influence_functions.items():
            np.testing.assert_allclose(res.influence_functions[cell], psi, rtol=1e-7, atol=1e-9)

    def test_jkn_scales_belong_to_the_psu_left_out(self):
        """In a stratum of two PSUs both replicates change both of them equally."""
        y, cohorts = _panel(((0, 22), (4, 22)))
        psu = np.arange(44) % 22
        stratum = (psu >= 2).astype(int)
        y = y * np.where(stratum == 0, 5.0, 1.0)[:, None]
        sizes = np.array([2, 20])
        of_column = np.repeat([0, 1], sizes)
        n_h = sizes[of_column]
        same = stratum[:, None] == of_column
        replicates = np.where(same, (psu[:, None] != np.arange(22)) * n_h / (n_h - 1.0), 1.0)
        scales = np.r_[0.05, 0.5, np.full(20, 0.95)]
        names = [f"r{k}" for k in range(22)]
        fits = []
        for order in (np.arange(22), np.r_[1, 0, 2:22]):
            design = SurveyDesign(
                weights="w",
                replicate_weights=names,
                replicate_method="JKn",
                replicate_strata=list(of_column[order]),
                replicate_rscales=list(scales[order]),
            )
            columns = dict(zip(names, replicates[:, order].T))
            fits.append(_fit(_frame(y, cohorts, w=np.ones(44), **columns), survey_design=design))
        a, b = fits
        assert a.df_inference == pytest.approx(b.df_inference, rel=1e-10)
        assert a.conf_int == pytest.approx(b.conf_int, rel=1e-10)
        # The terms of the replicate variance, one per PSU, by hand
        kit = a._aggregation_kit.bookkeeping["estimated_weights"]
        psi = a.influence_functions[4, 5]
        shift = replicates.T @ psi - psi.sum()
        terms = np.bincount(of_column, scales * shift**2)
        by_stratum = terms.sum() ** 2 / np.sum(terms**2 / (sizes - 1))
        one_cohort = dataclasses.replace(kit, cohorts=np.zeros(44))
        assert one_cohort.df(psi, [(4, 5)], np.inf) == pytest.approx(by_stratum, rel=1e-8)

    @pytest.mark.parametrize("weight", [0.0, 1.0])
    @pytest.mark.parametrize("stratum_of_unused", [0, 1])
    @pytest.mark.parametrize("position", [0, 20, 44])
    def test_jkn_replicate_without_a_term_changes_nothing(
        self, position, stratum_of_unused, weight
    ):
        """Scale zero, and no weight or weight on one PSU only, wherever its column is."""
        y, cohorts = _panel(((0, 44), (4, 44)))
        psu = np.arange(88) % 44
        stratum = (psu >= 4).astype(int)
        y = y * np.where(stratum == 0, 40.0, 1.0)[:, None]
        sizes = np.array([4, 40])
        of_column = np.repeat([0, 1], sizes)
        n_h = sizes[of_column]
        same = stratum[:, None] == of_column
        replicates = np.where(same, (psu[:, None] != np.arange(44)) * n_h / (n_h - 1.0), 1.0)
        fits = []
        for unused in (False, True):
            columns, strata, scales = replicates, of_column, (n_h - 1) / n_h
            if unused:
                columns = np.insert(columns, position, weight * (psu == 0), axis=1)
                strata, scales = np.insert(strata, position, stratum_of_unused), np.insert(
                    scales, position, 0.0
                )
            names = [f"r{k}" for k in range(columns.shape[1])]
            design = SurveyDesign(
                weights="w",
                replicate_weights=names,
                replicate_method="JKn",
                replicate_strata=list(strata),
                replicate_rscales=list(scales),
            )
            df = _frame(y, cohorts, w=np.ones(88), **dict(zip(names, columns.T)))
            fits.append(_fit(df, survey_design=design))
        without, added = fits
        assert without.df_inference < 4
        assert added.se == pytest.approx(without.se, rel=1e-8)
        assert added.df_inference == pytest.approx(without.df_inference, rel=1e-8)
        assert added.p_value == pytest.approx(without.p_value, rel=1e-8)

    @pytest.mark.parametrize("outside", [[2], [2, 30], [0, 1]])
    def test_jkn_subpopulation_without_some_psus(self, outside):
        """PSUs outside the subpopulation do not count, as in the design that names the PSUs."""
        y, cohorts = _panel(((0, 44), (4, 44)))
        psu = np.arange(88) % 44
        stratum = (psu >= 4).astype(int)
        y = y * np.where(stratum == 0, 40.0, 1.0)[:, None]
        of_column = np.repeat([0, 1], [4, 40])
        n_h = np.array([4, 40])[of_column]
        same = stratum[:, None] == of_column
        replicates = np.where(same, (psu[:, None] != np.arange(44)) * n_h / (n_h - 1.0), 1.0)
        names = [f"r{k}" for k in range(44)]
        df = _frame(
            y,
            cohorts,
            w=np.ones(88),
            h=stratum,
            p=psu,
            kept=~np.isin(psu, outside),
            **dict(zip(names, replicates.T)),
        )
        jackknife = SurveyDesign(
            weights="w",
            replicate_weights=names,
            replicate_method="JKn",
            replicate_strata=list(of_column),
            mse=True,
        )
        fits = []
        for design in (jackknife, SurveyDesign(weights="w", strata="h", psu="p")):
            within, data = design.subpopulation(df, "kept")
            res = _fit(data, survey_design=within)
            kit = res._aggregation_kit.bookkeeping["estimated_weights"]
            w = np.where(np.isin(psu, outside), 0.0, 1.0)
            fits.append((res, kit.df(w * res.influence_functions[4, 5], [(4, 5)], np.inf)))
        (a, df_a), (b, df_b) = fits
        assert a.att == pytest.approx(b.att, rel=1e-10)
        assert a.se == pytest.approx(b.se, rel=1e-8)
        assert df_b < 4 - len(set(outside) & {0, 1, 2, 3})
        assert df_a == pytest.approx(df_b, rel=1e-8)

    def test_jkn_strata_of_calibrated_replicates(self):
        """Strata of 3 and 20 PSUs. One deletion has scale zero, and one replicate of the other
        stratum is 10% smaller throughout: neither moves a PSU to the other stratum."""
        y, cohorts = _panel(((0, 23), (4, 23)))
        psu = np.arange(46) % 23
        stratum = (psu >= 3).astype(int)
        y = y * np.where(stratum == 0, 20.0, 1.0)[:, None]
        sizes = np.array([3, 20])
        of_column = np.repeat([0, 1], sizes)
        n_h = sizes[of_column]
        same = stratum[:, None] == of_column
        replicates = np.where(same, (psu[:, None] != np.arange(23)) * n_h / (n_h - 1.0), 1.0)
        replicates[:, 10] *= 0.9
        scales = (n_h - 1) / n_h * (np.arange(23) != 0)
        names = [f"r{k}" for k in range(23)]
        design = SurveyDesign(
            weights="w",
            replicate_weights=names,
            replicate_method="JKn",
            replicate_strata=list(of_column),
            replicate_rscales=list(scales),
        )
        df = _frame(y, cohorts, w=np.ones(46), **dict(zip(names, replicates.T)))
        res = _fit(df, survey_design=design)
        kit = res._aggregation_kit.bookkeeping["estimated_weights"]
        one_cohort = dataclasses.replace(kit, cohorts=np.zeros(46))
        psi = res.influence_functions[4, 5]
        used = scales > 0  # the scale of the weights averages over these
        estimates = (replicates / replicates[:, used].sum(axis=0).mean() * 46).T @ psi
        shift = estimates - estimates[used].mean()  # mse=False, the default
        terms = np.bincount(of_column, scales * shift**2)
        by_hand = terms.sum() ** 2 / np.sum(terms**2 / np.array([1, 19]))
        assert one_cohort.df(psi, [(4, 5)], np.inf) == pytest.approx(by_hand, rel=1e-8)

    def test_scores_near_the_end_of_the_range(self):
        """Weights times outcomes: the squares of their product overflow. Frequencies as large
        as 1e8 already make the divisor of the covariances the sum of the weights."""
        y, cohorts = _panel(((0, 40), (4, 4)))
        df = _frame(1e55 * y, cohorts, f=np.full(44, 1e110), p=np.arange(44))
        design = SurveyDesign(weights="f", weight_type="fweight", psu="p")
        small = SurveyDesign(weights="g", weight_type="fweight", psu="p")
        a, b = (_fit(df.assign(g=1e8), survey_design=d) for d in (design, small))
        for cell, row in b.group_time_effects.items():
            assert a.group_time_effects[cell]["df_used"] == pytest.approx(row["df_used"], rel=1e-6)
        for level in ("group", "event_study"):
            x, z = (r.aggregate(level).to_dataframe()["df"] for r in (a, b))
            np.testing.assert_allclose(x, z, rtol=1e-6)

    @pytest.mark.parametrize("rho", [0.5, 0.9, 0.9999])
    @pytest.mark.parametrize("factor", [0.75, 0.0])
    def test_fay_replicate_on_another_scale_keeps_the_psus(self, factor, rho):
        """One calibrated or empty replicate: its rescaled perturbations are far below -1."""
        from scipy.linalg import hadamard

        y, cohorts = _panel(((0, 72), (4, 72)))
        psu = np.arange(144) // 3
        on = (hadamard(32)[:, 1:25][:, psu // 2].T > 0) == (psu[:, None] % 2 == 0)
        replicates = np.where(on, 2.0 - rho, rho)
        replicates[:, 5] *= factor
        names = [f"r{k}" for k in range(32)]
        design = SurveyDesign(
            weights="w", replicate_weights=names, replicate_method="Fay", fay_rho=rho
        )
        df = _frame(y, cohorts, w=np.ones(144), p=psu, **dict(zip(names, replicates.T)))
        res, clustered = _fit(df, survey_design=design), _fit(df, cluster="p")
        blocks = res._aggregation_kit.bookkeeping["estimated_weights"].blocks
        assert np.array_equal(blocks[:, None] == blocks, psu[:, None] == psu)
        for cell, psi in clustered.influence_functions.items():
            np.testing.assert_allclose(res.influence_functions[cell], psi, rtol=1e-7, atol=1e-9)

    def test_unit_of_the_replicate_weights(self):
        """Weights near the end of the supported range: their squares overflow."""
        y, cohorts = _panel(((0, 48), (4, 48)))
        factors = _jackknife(np.arange(96), 96)
        names = [f"r{k}" for k in range(96)]
        design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")
        fits = []
        for unit in (1.0, 1e110):
            columns = dict(zip(names, unit * factors.T))
            df = _frame(1e100 * y, cohorts, w=np.full(96, unit), **columns)
            fits.append(_fit(df, survey_design=design))
        a, b = fits
        assert np.isfinite(a.se)
        for name in ("att", "se", "df_inference", "p_value"):
            assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-8)

    @pytest.mark.parametrize("method", ["JK1", "JKn"])
    def test_units_that_no_replicate_moves_do_not_count(self, method):
        """Four sampled treated units and sixteen drawn with certainty."""
        y, cohorts = _panel(((0, 40), (4, 20)))
        sampled = np.arange(44)
        replicates = np.ones((60, 44))
        replicates[:44] = 44 / 43
        replicates[sampled, sampled] = 0.0
        names = [f"r{k}" for k in range(44)]
        extra = {"replicate_strata": [0] * 44} if method == "JKn" else {}
        design = SurveyDesign(
            weights="w", replicate_weights=names, replicate_method=method, **extra
        )
        df = _frame(y, cohorts, w=np.ones(60), **dict(zip(names, replicates.T)))
        res, told = _report(EfficientDiD().fit, df, **KW, survey_design=design, store_eif=True)
        assert len(told) == 1 and "only 4 units in cohort 4" in told[0]
        weights = res._aggregation_kit.bookkeeping["estimated_weights"]
        psi = res.influence_functions[4, 5]
        changed = np.where(np.arange(60) >= 44, 5.0 * psi, psi)
        df_of = res.group_time_effects[4, 5]["df_used"]
        assert np.array_equal(weights.moved, np.arange(60) < 44)
        assert weights.df(changed, [(4, 5)], np.inf) == pytest.approx(df_of, rel=1e-10)

    @pytest.mark.parametrize("fpc, scale", [(False, 1.0), (True, 1.0), (False, 0.9)])
    def test_jkn_keeps_the_limit_of_its_strata(self, fpc, scale):
        """Strata of 4 and 40 PSUs, the small one with nearly all the variance: the same
        inference as the design that names strata and PSUs."""
        y, cohorts = _panel(((0, 44), (4, 44)))
        psu = np.arange(88) % 44
        stratum = (psu >= 4).astype(int)
        y = y * np.where(stratum == 0, 40.0, 1.0)[:, None]
        sizes = np.array([4, 40])
        population = np.array([10, 50]) if fpc else None
        of_column = np.repeat([0, 1], sizes)
        n_h = sizes[of_column]
        same = stratum[:, None] == of_column
        replicates = np.where(same, (psu[:, None] != np.arange(44)) * n_h / (n_h - 1.0), 1.0)
        replicates = scale * replicates  # weights on another scale change nothing
        names = [f"r{k}" for k in range(44)]
        columns = dict(w=np.ones(88), h=stratum, p=psu, **dict(zip(names, replicates.T)))
        if population is not None:
            columns["N"] = population[stratum]
        df = _frame(y, cohorts, **columns)
        scales = None
        if population is not None:
            scales = list((n_h - 1) / n_h * (1 - n_h / population[of_column]))
        jackknife = SurveyDesign(
            weights="w",
            replicate_weights=names,
            replicate_method="JKn",
            replicate_strata=list(of_column),
            replicate_rscales=scales,
        )
        taylor = SurveyDesign(weights="w", strata="h", psu="p", fpc="N" if fpc else None)
        a, b = (_fit(df, survey_design=design) for design in (jackknife, taylor))
        assert a.se == pytest.approx(b.se, rel=1e-8)
        assert b.df_inference < 4
        assert a.df_inference == pytest.approx(b.df_inference, rel=1e-8)
        assert a.p_value == pytest.approx(b.p_value, rel=1e-8)

    def test_psu_labels_repeat_across_strata(self):
        y, cohorts = _panel()
        df = _frame(y, cohorts, w=np.ones(27), h=np.arange(27) % 2, p=np.arange(27) % 8 // 2)
        res = _fit(df, survey_design=SurveyDesign(weights="w", strata="h", psu="p", nest=True))
        blocks = res._aggregation_kit.bookkeeping["estimated_weights"].blocks
        assert len(np.unique(blocks)) == 8

    def test_units_by_default(self):
        blocks, moved = sampling_blocks(4, None, None)
        assert np.array_equal(blocks, np.arange(4)) and moved is None

    def test_fpc_scales_the_same_scores(self):
        y, cohorts = _panel()
        df = _frame(y, cohorts, w=np.ones(27), p=MIXED, n=np.full(27, 36))
        plain = _fit(df, survey_design=SurveyDesign(weights="w", psu="p"))
        finite = _fit(df, survey_design=SurveyDesign(weights="w", psu="p", fpc="n"))
        assert finite.se == pytest.approx(plain.se * np.sqrt(1 - 9 / 36), rel=1e-12)
        assert finite.df_inference == pytest.approx(plain.df_inference, rel=1e-12)


def _report(fit, *args, **kw):
    """``fit(*args, **kw)`` and its warnings about few units."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit(*args, **kw)
    return res, sorted(str(w.message) for w in caught if "estimates the weights" in str(w.message))


class TestPsusThatTheVarianceUses:
    """One rule for the variance, the df and the warning: ``survey.variance_status``."""

    # Every unit is a PSU, stratum 0 is a census, and the last unit is alone in stratum 9
    def _design(self, lonely, frequencies=False):
        y, cohorts = _panel(((0, 30), (4, 24)))
        n = len(cohorts)
        stratum = np.arange(n) % 3
        stratum[n - 1] = 9
        f = np.random.default_rng(2).integers(1, 4, n) if frequencies else np.ones(n, dtype=int)
        f[n - 1] = 1
        size = np.bincount(stratum, weights=f)[stratum]
        population = np.where(stratum == 0, size, size * 4)
        df = _frame(y, cohorts, w=f.astype(float), h=stratum, N=population)
        design = SurveyDesign(
            weights="w",
            strata="h",
            fpc="N",
            lonely_psu=lonely,
            weight_type="fweight" if frequencies else "pweight",
        )
        return df, design, stratum

    @pytest.mark.parametrize("frequencies", [False, True])
    @pytest.mark.parametrize("lonely", ["remove", "certainty"])
    def test_degrees_of_freedom(self, lonely, frequencies):
        df, design, stratum = self._design(lonely, frequencies)
        res = _fit(df, survey_design=design)
        weights = res._aggregation_kit.bookkeeping["estimated_weights"]
        used = variance_status(weights.design) == SAMPLED
        assert np.array_equal(used, (stratum != 0) & (stratum != 9))
        psi = weights.design.weights * res.influence_functions[4, 5]
        df_of = res.group_time_effects[4, 5]["df_used"]
        for i in range(len(psi)):
            changed = psi.copy()
            changed[i] *= 3.0
            same = weights.df(changed, [(4, 5)], np.inf) == pytest.approx(df_of, rel=1e-12)
            assert same == (not used[i])

    @pytest.mark.parametrize("frequencies", [False, True])
    def test_few_units_are_those_the_variance_uses(self, frequencies):
        """24 treated units, of which all but 6 are in a census, count as 6 (or their copies)."""
        y, cohorts = _panel(((0, 30), (4, 24)))
        stratum = np.where(np.arange(54) < 48, np.arange(54) % 2, 1)
        stratum[30:48] = 0
        f = np.full(54, 2.0 if frequencies else 1.0)
        size = np.bincount(stratum, weights=f)[stratum]
        kind = "fweight" if frequencies else "pweight"
        for census in (True, False):
            population = np.where((stratum == 0) & census, size, 4 * size)
            df = _frame(y, cohorts, w=f, h=stratum, N=population)
            design = SurveyDesign(weights="w", strata="h", fpc="N", weight_type=kind)
            told = _report(EfficientDiD().fit, df, **KW, survey_design=design)[1]
            if census and not frequencies:
                assert len(told) == 1 and "only 6 units in cohort 4" in told[0]
            else:
                assert told == []  # 12 copies, or no census


class TestFrequencyWeights:
    """Without a PSU each copy is a unit: one copy is left out, not all copies of the row.
    The oracle is the same fit on the rows written out."""

    def _compare(self, sizes, copies, design=None, covariates=None, keep=None, seed=1, **options):
        y, cohorts = _panel(sizes, seed=seed)
        copies = np.asarray(copies)
        n = len(cohorts)
        columns = {
            "x": np.random.default_rng(5).normal(size=n).round(1),
            "s": np.arange(n) % 2,
            "lone": np.where(np.arange(n) == n - 1, 9, np.arange(n) % 2),
            "pop": np.full(n, 2.0 * copies.sum()),
            "kept": np.ones(n, dtype=bool) if keep is None else keep,
        }
        fits = []
        for at, f in ((np.arange(n), copies), (np.repeat(np.arange(n), copies), None)):
            f = np.ones(len(at)) if f is None else f.astype(float)
            df = _frame(y[at], cohorts[at], f=f, **{k: v[at] for k, v in columns.items()})
            survey = SurveyDesign(weights="f", weight_type="fweight", **(design or {}))
            if keep is not None:
                survey, df = survey.subpopulation(df, "kept")
            fits.append(
                _report(
                    EfficientDiD(**options).fit,
                    df,
                    **KW,
                    covariates=covariates,
                    survey_design=survey,
                    store_eif=True,
                )
            )
        (stored, told), (written, told_written) = fits
        rtol = 1e-7
        assert told == told_written
        assert stored.df_inference == pytest.approx(written.df_inference, rel=rtol)
        for name in ("att", "se", "p_value", "conf_int"):
            np.testing.assert_allclose(getattr(stored, name), getattr(written, name), rtol=rtol)
        rows = np.repeat(np.arange(n), copies)
        for gt, scores in written.influence_functions.items():
            np.testing.assert_allclose(
                stored.influence_functions[gt][rows], scores, rtol=rtol, atol=1e-7
            )
            for key in ("effect", "se", "df_used", "p_value", "conf_int"):
                np.testing.assert_allclose(
                    np.array(stored.group_time_effects[gt][key], dtype=float),
                    np.array(written.group_time_effects[gt][key], dtype=float),
                    rtol=rtol,
                    atol=1e-12,
                    err_msg=f"{gt} {key}",
                )
        for level in ("event_study", "group"):
            a, b = (r.aggregate(level).to_dataframe() for r in (stored, written))
            a, b = (d.drop(columns=[c for c in d if c.startswith("n_")]) for d in (a, b))
            pd.testing.assert_frame_equal(a, b, rtol=rtol, atol=1e-12)
        assert np.isfinite(stored.se)
        return stored, told

    SIZES = ((0, 9), (4, 6), (6, 5))
    COPIES = (3, 1, 2, 4, 0, 1, 2, 1, 5, 2, 3, 1, 0, 2, 4, 1, 2, 3, 1, 2)

    @pytest.mark.parametrize("omega_ridge", [1e-6, 1e-20, 0.0])
    @pytest.mark.parametrize(
        "design",
        [
            {},
            {"strata": "s"},
            {"strata": "s", "fpc": "pop"},
            {"strata": "lone", "lonely_psu": "adjust"},
            {"strata": "lone", "lonely_psu": "remove"},
        ],
    )
    @pytest.mark.parametrize("last", [1, 2])
    def test_equals_the_rows_written_out(self, design, omega_ridge, last):
        """``last``: copies of the unit that is alone in its stratum under ``lone``."""
        copies = (*self.COPIES[:-1], last)
        self._compare(self.SIZES, copies, design, omega_ridge=omega_ridge)

    @pytest.mark.parametrize("omega_ridge", [1e-6, 0.0])
    def test_with_covariates(self, omega_ridge):
        """The bandwidth and the sieve degree are fixed and the groups so large that the cap on
        the inverse propensities does not bind: all three depend on the stored rows (#1490)."""
        sizes = ((0, 24), (4, 18), (6, 18))
        copies = np.random.default_rng(3).integers(0, 4, 60)
        options = dict(kernel_bandwidth=0.8, sieve_k_max=1, omega_ridge=omega_ridge)
        self._compare(sizes, copies, covariates=["x"], **options)

    def test_rows_outside_the_subpopulation_count_as_units(self):
        keep = np.arange(20) % 5 != 2
        self._compare(self.SIZES, self.COPIES, {"strata": "s"}, keep=keep)

    def test_group_with_two_units(self):
        """Without one of them no covariance is left: the closed form does not apply."""
        self._compare(((0, 9), (4, 2), (6, 5)), (3, 1, 2, 4, 0, 1, 2, 1, 5, 1, 1, 2, 1, 2, 2, 3))

    def test_few_units_are_counted_by_copies(self):
        """Four rows with 12 copies do not warn, and with 8 copies they count as 8."""
        sizes, control = ((0, 9), (4, 4)), (3, 1, 2, 4, 1, 1, 2, 1, 5)
        assert self._compare(sizes, (*control, 3, 3, 3, 3))[1] == []
        told = self._compare(sizes, (*control, 1, 2, 2, 3))[1]
        assert len(told) == 1 and "only 8 units in cohort 4" in told[0]

    def test_named_psu_is_left_out_with_all_its_copies(self):
        """As before: the rows written out and clustered by the row they come from."""
        y, cohorts = _panel(self.SIZES)
        copies = np.array(self.COPIES)
        n, at = len(cohorts), np.repeat(np.arange(len(cohorts)), copies)
        named = SurveyDesign(weights="f", weight_type="fweight", psu="row")
        a, b = (
            _fit(_frame(y[i], cohorts[i], f=f, row=i), survey_design=named)
            for i, f in ((np.flatnonzero(copies), copies[copies > 0]), (at, np.ones(len(at))))
        )
        assert n > len(np.unique(at))
        assert a.se == pytest.approx(b.se, rel=1e-9)
        assert a.df_inference == pytest.approx(b.df_inference, rel=1e-9)


class TestEdgeCases:
    @pytest.mark.parametrize("omega_ridge", [1e-6, 0])
    @pytest.mark.parametrize("sizes", [((0, 20), (4, 2), (6, 10)), ((0, 2), (4, 20), (6, 10))])
    def test_two_units_in_a_group(self, sizes, omega_ridge):
        y, cohorts = _panel(sizes)
        with pytest.warns(UserWarning, match="only 2 units in"):
            res = EfficientDiD(omega_ridge=omega_ridge).fit(_frame(y, cohorts), **KW)
        assert np.isfinite([res.att, res.se, res.df_inference]).all() and res.se > 0

    def test_moments_outnumber_the_units(self):
        """Omega* without a unit is singular; the scores stay those of the definition."""
        y, cohorts = _panel(((0, 6), (9, 4)), periods=10)
        for omega_ridge in (1e-6, 0):
            res = _fit(_frame(y, cohorts), omega_ridge=omega_ridge)
            assert all(np.isfinite(psi).all() for psi in res.influence_functions.values())
            assert np.isfinite(res.se) and res.se > 0

    def test_cohort_in_one_cluster_stays_withheld(self):
        y, cohorts = _panel()
        code = np.where(cohorts == 4, 99, np.arange(27) // 2)
        with pytest.warns(UserWarning, match="single 'c' cluster"):
            res = EfficientDiD(cluster="c").fit(_frame(y, cohorts, c=code), **KW)
        assert res.df_inference is None
        assert_nan_inference(vars(res))
        assert all(row["df_used"] is None for row in res.group_time_effects.values())

    def test_two_cohorts_of_one_cluster_each_keep_a_finite_df(self):
        """Neither treated cohort is a comparison here, so the overall ATT has two clusters."""
        y, cohorts = _panel(((0, 20), (3, 6)), periods=5)
        code = np.r_[np.arange(20) // 2, np.repeat([50, 51], 3)]
        res = _fit(_frame(y, cohorts, c=code), cluster="c")
        assert np.isfinite([res.se, res.df_inference, res.p_value]).all()

    def test_undefined_replicate_df_gives_nan(self):
        y, cohorts = _panel()
        df = _frame(y, cohorts, w=np.ones(27), r0=np.ones(27), r1=np.ones(27) * 2)
        design = SurveyDesign(weights="w", replicate_weights=["r0", "r1"], replicate_method="JK1")
        res = _fit(df, survey_design=design)
        assert np.isfinite(res.att) and res.df_inference is None
        assert np.isnan(res.p_value) and np.isnan(res.conf_int).all()

    def test_duplicated_periods_use_the_pseudoinverse(self):
        y, cohorts = _panel()
        y[:, 2] = y[:, 1]
        with pytest.warns(UserWarning, match="pseudoinverse"):
            res = EfficientDiD(omega_ridge=0).fit(_frame(y, cohorts), **KW)
        ridged = _fit(_frame(y, cohorts))
        assert res.se == pytest.approx(ridged.se, rel=1e-3)

    @pytest.mark.parametrize("cluster", [None, "c"])
    def test_ridge_too_small_to_help(self, cluster):
        y, cohorts = _panel(((0, 30), (4, 12), (6, 12)))
        y[:, 2] = y[:, 1]
        df = _frame(y, cohorts, c=np.arange(54) // 2)
        # 1e-14 leaves Omega* ill-conditioned (not "regular" in LeaveOutScores.eif). Below the
        # rounding of Omega* the estimate itself depends on the platform: not tested.
        tiny, ridged = (_fit(df, cluster=cluster, omega_ridge=r) for r in (1e-14, 1e-6))
        assert tiny.se == pytest.approx(ridged.se, rel=1e-3)

    def test_moments_equal_but_for_one_unit(self):
        """Without that unit Omega* has a zero direction, and the unit's moments must be
        weighted by it: -19 by hand, 0 or -6.2 with a pseudoinverse that drops it."""
        second = np.tile([-1.0, 1.0], 10)
        second[0] = -4.0
        y = np.zeros((40, 3))
        y[:, 1] = np.tile(second, 2)
        for factor in (1.0, 2.0):  # the zero direction lies in one moment, or spans both
            y[:, 2] = factor * y[:, 1]
            y[0, 2] += 10.0
            y[20:, 2] -= 0.25
            for omega_ridge in (0, 1e-20, 1e-6):
                res = _fit(_frame(y, np.repeat([0, 3], 20)), omega_ridge=omega_ridge)
                assert res.influence_functions[3, 3][0] == pytest.approx(-19.0, abs=1e-3)
                if factor == 2.0:
                    assert res.se == pytest.approx(0.5305, abs=1e-4)
                    assert res.p_value == pytest.approx(0.1704, abs=1e-4)

    def test_small_cohort_with_placebos_only_is_named(self):
        y, cohorts = _panel(((0, 40), (8, 8)))
        with pytest.warns(UserWarning, match="only 8 units in cohort 8"):
            EfficientDiD().fit(_frame(y, cohorts), **KW)

    @pytest.mark.parametrize("treated, warned", [(20, True), (60, False)])
    def test_hausman_warns_with_few_units_per_event_time(self, treated, warned):
        """30 periods, 10 of them after adoption: 20 treated units are 2 per event time."""
        y = np.random.default_rng(0).normal(size=(200 + treated, 30))
        df = _frame(y, np.repeat([0, 21], [200, treated]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = EfficientDiD.hausman_pretest(df, **KW)
        told = [str(w.message) for w in caught if "are few for a test" in str(w.message)]
        assert result.df == 10 and np.isfinite(result.p_value)
        assert len(told) == int(warned)
        if warned:
            assert "20 treated units in cohort 21" in told[0] and "10 event times" in told[0]

    @pytest.mark.parametrize("omega_ridge", [0.0, 1e-20])
    @pytest.mark.parametrize("share", [0.0, 0.5])
    def test_covariance_singular_only_without_one_unit(self, share, omega_ridge):
        """With covariates as without: the direction that one unit alone gives is kept."""
        rng = np.random.default_rng(4)
        y, cohorts = rng.normal(size=(40, 3)), np.repeat([0, 3], 20)
        # One moment of ATT(3, 3) is a multiple of the other one, but for one unit
        y[:, 1] = (1 - share) * y[:, 0] + share * y[:, 2]
        y[7, 1] += 4.0
        df = _frame(y, cohorts, x=rng.normal(size=40))
        options = dict(covariates=["x"], sieve_k_max=1, kernel_bandwidth=1.0)
        small, reference = (_fit(df, omega_ridge=r, **options) for r in (omega_ridge, 1e-10))
        assert small.att == pytest.approx(reference.att, rel=1e-6)
        assert small.se == pytest.approx(reference.se, rel=1e-4)
        assert small.p_value == pytest.approx(reference.p_value, rel=1e-3)

    def test_zero_omega_keeps_uniform_weights(self):
        y, cohorts = np.zeros((20, 6)), np.repeat([0, 4], 10)
        y[cohorts == 4, 3:] = 1.0
        with pytest.warns(UserWarning, match="all zeros"):
            res = EfficientDiD().fit(_frame(y, cohorts), **KW)
        assert res.att == pytest.approx(1.0) and res.se == 0 and np.isnan(res.p_value)

    def test_pickle_round_trip(self):
        y, cohorts = _panel()
        res = _fit(_frame(y, cohorts))
        again = pickle.loads(pickle.dumps(res))
        for level in ("simple", "group", "event_study"):
            pd.testing.assert_frame_equal(
                again.aggregate(level).to_dataframe(), res.aggregate(level).to_dataframe()
            )

    def test_result_saved_before_keeps_its_normal_reference(self):
        y, cohorts = _panel()
        old = pickle.loads(pickle.dumps(_fit(_frame(y, cohorts))))
        for key in ("df_overall", "estimated_weights"):
            del old._aggregation_kit.bookkeeping[key]
        del old.__dict__["df_inference"]
        assert np.isnan(old.aggregate("simple").df[0])
        group = old.aggregate("group")
        assert np.isnan(group.df).all()
        np.testing.assert_allclose(
            group.conf_int_upper - group.att, stats.norm.ppf(0.975) * group.se
        )
        assert "Reference distribution" not in old.summary()


@pytest.mark.slow
class TestCoverage:
    """Each design fails on the release before: 54 to 78% coverage, SE 0.4 to 0.7 of the spread."""

    @staticmethod
    def _run(one, n=300):
        rows = np.array([one(np.random.default_rng([1367, k])) for k in range(n)])
        estimate, se, half = rows.T
        return np.mean(np.abs(estimate) <= half), se.mean() / estimate.std(ddof=1)

    @staticmethod
    def _row(res):
        return res.att, res.se, res.conf_int[1] - res.att

    def test_twenty_treated_units_thirty_periods(self):
        def one(rng):
            e = rng.normal(size=(220, 30))
            for t in range(1, 30):
                e[:, t] = 0.5 * e[:, t - 1] + np.sqrt(0.75) * e[:, t]
            return self._row(_fit(_frame(e, np.repeat([21, 0], [20, 200])), store_eif=False))

        coverage, ratio = self._run(one)
        assert 0.90 <= coverage <= 0.985 and 0.85 <= ratio <= 1.15

    @pytest.mark.parametrize("design", ["cluster", "replicate", "strata"])
    def test_twenty_treated_psus(self, design):
        psu = np.repeat(np.arange(140), 3)
        cohorts = np.where(psu < 20, 21, 0)
        columns, options = dict(w=np.ones(420), p=psu, h=psu % 10), {}
        if design == "cluster":
            options["cluster"] = "p"
        elif design == "strata":
            options["survey_design"] = SurveyDesign(weights="w", strata="h", psu="p")
        else:
            replicates = _jackknife(psu, 420)
            names = [f"r{k}" for k in range(140)]
            columns.update(zip(names, replicates.T))
            options["survey_design"] = SurveyDesign(
                weights="w", replicate_weights=names, replicate_method="JK1"
            )

        def one(rng):
            y = rng.normal(size=(140, 30))[psu] + rng.normal(size=(420, 30))
            return self._row(_fit(_frame(y, cohorts, **columns), store_eif=False, **options))

        coverage, ratio = self._run(one)
        assert 0.90 <= coverage <= 0.985 and 0.85 <= ratio <= 1.15

    def test_covariate_path(self):
        def one(rng):
            x = rng.normal(size=220)
            y = rng.normal(size=(220, 10)) + 0.1 * np.arange(10) * x[:, None]
            df = _frame(y, np.repeat([6, 0], [20, 200]), x=x)
            return self._row(_fit(df, covariates=["x"], store_eif=False))

        coverage, ratio = self._run(one)
        assert 0.90 <= coverage <= 0.985 and 0.85 <= ratio <= 1.15
