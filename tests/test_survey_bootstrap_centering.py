"""The survey multiplier bootstrap targets each estimator's design-based variance.

``generate_survey_multiplier_weights_batch`` centers its PSU multipliers within
strata and rescales them by ``sqrt(n_h / (n_h - 1))`` (one implicit stratum when
the design has none); ``lonely_psu="adjust"`` singletons are centered at the
grand mean of all PSU totals. For PSU totals ``z`` the bootstrap variance of
``w @ z`` is then the Taylor-linearization variance

    sum_h (1 - f_h) n_h / (n_h - 1) sum_j (z_hj - zbar_h)^2  +  sum_s (z_s - G)^2

(the second sum over ``adjust`` singletons). Before, the multipliers were iid and
uncentered, so the bootstrap targeted ``sum_h (1 - f_h) sum_j z_hj^2``.

Covered here: the transform by exact enumeration, the public generator by a large
draw, its structure (bit-level relation to the pre-change generator, RNG use),
the HAD algebra that let its own second centering go, and per-estimator Monte
Carlo against each estimator's analytical survey SE. The pre-change generator is
frozen in ``tests/helpers/legacy_survey_multipliers.py``.
"""

from __future__ import annotations

import itertools
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from legacy_survey_multipliers import legacy_survey_multiplier_weights_batch

from diff_diff.bootstrap_utils import (
    apply_stratum_centering,
    generate_survey_multiplier_weights_batch,
)
from diff_diff.survey import ResolvedSurveyDesign, SurveyDesign, compute_survey_if_variance


# --------------------------------------------------------------------------- #
# designs: one observation per PSU, so PSU totals are the scores themselves
# --------------------------------------------------------------------------- #
def _resolved(sizes=None, *, n=None, fpc=None, lonely="remove", implicit_psu=False):
    """A resolved design with one observation per PSU.

    ``sizes`` lists the PSU count of each stratum (None: unstratified, ``n``
    PSUs). ``fpc`` is a per-stratum list (stratified) or a scalar.
    """
    if sizes is None:
        strata = None
        n_obs = n
        fpc_arr = None if fpc is None else np.full(n_obs, float(fpc))
        n_strata = 1
    else:
        strata = np.repeat(np.arange(len(sizes)), sizes)
        n_obs = int(np.sum(sizes))
        fpc_arr = None if fpc is None else np.repeat(np.asarray(fpc, dtype=float), sizes)
        n_strata = len(sizes)
    return ResolvedSurveyDesign(
        weights=np.ones(n_obs),
        weight_type="pweight",
        strata=strata,
        psu=None if implicit_psu else np.arange(n_obs),
        fpc=fpc_arr,
        n_strata=n_strata,
        n_psu=n_obs,
        lonely_psu=lonely,
    )


def _taylor_oracle(z, resolved, *, center_unstratified=True):
    """Independent numpy Taylor variance of the PSU totals ``z``."""
    z = np.asarray(z, dtype=float)
    if resolved.strata is None:
        n = len(z)
        if n < 2:
            return 0.0
        f = 0.0 if resolved.fpc is None else n / resolved.fpc[0]
        if not center_unstratified and resolved.fpc is None:
            return float(np.sum(z**2))
        return (1.0 - f) * n / (n - 1) * float(np.sum((z - z.mean()) ** 2))
    G = z.mean()
    v = 0.0
    for h in np.unique(resolved.strata):
        zh = z[resolved.strata == h]
        n_h = len(zh)
        if n_h == 1:
            if resolved.lonely_psu == "adjust":
                v += float((zh[0] - G) ** 2)
            continue
        f_h = 0.0 if resolved.fpc is None else n_h / resolved.fpc[resolved.strata == h][0]
        v += max(1.0 - f_h, 0.0) * n_h / (n_h - 1) * float(np.sum((zh - zh.mean()) ** 2))
    return v


def _scores(n, seed):
    """Random PSU totals with a clearly nonzero total (the grand mean matters)."""
    return np.random.default_rng(seed).normal(size=n) + 0.7


#: name -> (resolved design, PSU totals)
ENUM_DESIGNS = {
    "stratified_unequal": (_resolved([2, 3, 4]), _scores(9, 1)),
    "unstratified": (_resolved(n=7), _scores(7, 2)),
    "implicit_psu": (_resolved(n=6, implicit_psu=True), _scores(6, 3)),
    "implicit_psu_stratified": (_resolved([3, 4], implicit_psu=True), _scores(7, 4)),
    "fpc_with_census_stratum": (_resolved([3, 4, 2], fpc=[10, 6, 2]), _scores(9, 5)),
    "unstratified_fpc": (_resolved(n=6, fpc=15), _scores(6, 6)),
    "census_plus_adjust_singleton": (
        _resolved([3, 1, 2], fpc=[3, 1, 1e9], lonely="adjust"),
        np.array([2.0, -1.0, 3.5, 0.4, -0.8, 1.9]),
    ),
    "remove_singleton": (_resolved([1, 3, 2], lonely="remove"), _scores(6, 7)),
    "certainty_singleton": (_resolved([1, 3, 2], lonely="certainty"), _scores(6, 8)),
    "adjust_1_singleton": (_resolved([1, 3, 2], lonely="adjust"), _scores(6, 9)),
    "adjust_2_singletons": (_resolved([1, 3, 1, 2], lonely="adjust"), _scores(7, 10)),
    "adjust_3_singletons": (_resolved([1, 1, 3, 1, 2], lonely="adjust"), _scores(8, 11)),
    "adjust_1_1_vs_4": (_resolved([2, 1], lonely="adjust"), np.array([1.0, 1.0, 4.0])),
    "ci_review_five_psu": (
        _resolved([3, 2]),
        np.array([0.5, 0.5, 0.0, -0.5, -0.5]),
    ),
}

#: designs with a closed-form target
KNOWN_TARGETS = {"adjust_1_1_vs_4": 4.0, "ci_review_five_psu": 0.25}


def _signs(n):
    """Every Rademacher sign vector of length ``n``: mean 0, covariance I exactly."""
    return np.array(list(itertools.product((-1.0, 1.0), repeat=n)))


def _psu_ids(resolved):
    return np.arange(resolved.n_psu)


def _enumerated_variance(resolved, z, **kw):
    from diff_diff.bootstrap_utils import _center_survey_multipliers

    W = _center_survey_multipliers(_signs(len(z)), resolved, _psu_ids(resolved), **kw)
    v = W @ z
    return float(np.mean(v**2) - np.mean(v) ** 2)


class TestTransformExactEnumeration:
    """Over all 2^n sign vectors the transform's variance is the Taylor variance."""

    @pytest.mark.parametrize("name", sorted(ENUM_DESIGNS))
    def test_matches_taylor_oracle_and_if_variance(self, name):
        resolved, z = ENUM_DESIGNS[name]
        got = _enumerated_variance(resolved, z)
        want = _taylor_oracle(z, resolved)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            got, compute_survey_if_variance(z, resolved), rtol=1e-12, atol=1e-14
        )
        if name in KNOWN_TARGETS:
            np.testing.assert_allclose(got, KNOWN_TARGETS[name], rtol=1e-12)

    def test_unstratified_opt_out_keeps_the_uncentered_target(self):
        """``center_unstratified=False`` on a PSU-only design: sum z^2 (did2s S'S)."""
        resolved, z = ENUM_DESIGNS["unstratified"]
        got = _enumerated_variance(resolved, z, center_unstratified=False)
        np.testing.assert_allclose(got, float(np.sum(z**2)), rtol=1e-12)
        assert not np.isclose(got, _taylor_oracle(z, resolved), rtol=1e-3)

    def test_unstratified_opt_out_still_centers_with_fpc(self):
        """An FPC moves TwoStageDiD to its centered meat, so the opt-out is off."""
        resolved, z = ENUM_DESIGNS["unstratified_fpc"]
        got = _enumerated_variance(resolved, z, center_unstratified=False)
        np.testing.assert_allclose(got, _taylor_oracle(z, resolved), rtol=1e-12)

    def test_all_singletons_removed_gives_zero_multipliers(self):
        """No identified stratum: zero multipliers (the constant-draw guard NaNs them)."""
        from diff_diff.bootstrap_utils import _center_survey_multipliers

        resolved = _resolved([1, 1, 1], lonely="remove")
        W = _center_survey_multipliers(_signs(3), resolved, _psu_ids(resolved))
        assert np.all(W == 0.0)
        assert np.isnan(compute_survey_if_variance(np.array([1.0, 2.0, 4.0]), resolved))


# --------------------------------------------------------------------------- #
# the public generator, by a large draw
# --------------------------------------------------------------------------- #
def _stratum_shifted_scores(resolved, means, seed):
    """Scores whose stratum means differ a lot: legacy and Taylor disagree."""
    rng = np.random.default_rng(seed)
    if resolved.strata is None:
        return means[0] + 0.3 * rng.normal(size=resolved.n_psu)
    return np.asarray(means, dtype=float)[resolved.strata] + 0.3 * rng.normal(size=resolved.n_psu)


GENERATOR_DESIGNS = {
    "stratified": (_resolved([3, 4, 5]), [3.0, -2.0, 1.0]),
    "unstratified_psu": (_resolved(n=8), [2.0]),
    "adjust": (_resolved([1, 1, 3, 4], lonely="adjust"), [1.0, -1.0, 5.0, -4.0]),
}


class TestPublicGeneratorVariance:
    B = 200_000

    @pytest.mark.parametrize("name", sorted(GENERATOR_DESIGNS))
    def test_empirical_variance_matches_taylor(self, name):
        resolved, means = GENERATOR_DESIGNS[name]
        z = _stratum_shifted_scores(resolved, means, seed=3)
        target = _taylor_oracle(z, resolved)
        W, _ = generate_survey_multiplier_weights_batch(
            self.B, resolved, "rademacher", np.random.default_rng(0)
        )
        W_old, _ = legacy_survey_multiplier_weights_batch(
            self.B, resolved, "rademacher", np.random.default_rng(0)
        )
        legacy_ratio = float(np.var(W_old @ z)) / target
        # The scores discriminate: the pre-change generator is far off.
        assert not 0.5 <= legacy_ratio <= 2.0, legacy_ratio
        np.testing.assert_allclose(float(np.var(W @ z)), target, rtol=0.02)


# --------------------------------------------------------------------------- #
# generator structure
# --------------------------------------------------------------------------- #
def _without_fpc(resolved):
    import dataclasses

    return dataclasses.replace(resolved, fpc=None)


STRUCTURE_DESIGNS = {
    "stratified": _resolved([3, 4, 5]),
    "unstratified": _resolved(n=8),
    "unstratified_fpc": _resolved(n=8, fpc=20),
    "stratified_fpc_census": _resolved([3, 4, 2], fpc=[10, 6, 2]),
    "remove_singleton": _resolved([1, 3, 2], lonely="remove"),
    "certainty_singleton": _resolved([1, 3, 2], lonely="certainty"),
    "adjust_2_singletons": _resolved([1, 3, 1, 2], lonely="adjust"),
}
#: designs HAD accepts (no adjust singletons)
HAD_DESIGNS = [k for k in STRUCTURE_DESIGNS if not k.startswith("adjust")]


class TestGeneratorStructure:
    B = 64

    @pytest.mark.parametrize("name", sorted(STRUCTURE_DESIGNS))
    def test_generator_is_the_transform_of_the_raw_draws(self, name):
        """Same RNG calls in the same order, then the transform, bit for bit."""
        from diff_diff.bootstrap_utils import _center_survey_multipliers

        resolved = STRUCTURE_DESIGNS[name]
        rng_new, rng_old = np.random.default_rng(7), np.random.default_rng(7)
        W, psu_ids = generate_survey_multiplier_weights_batch(
            self.B, resolved, "rademacher", rng_new
        )
        raw, _ = legacy_survey_multiplier_weights_batch(
            self.B, _without_fpc(resolved), "rademacher", rng_old
        )
        np.testing.assert_array_equal(W, _center_survey_multipliers(raw, resolved, psu_ids))
        assert rng_new.bit_generator.state == rng_old.bit_generator.state

    def test_lone_adjust_singleton_draws_one_extra_column(self):
        """The only change in RNG use: a lone adjust singleton now draws."""
        resolved = _resolved([1, 3, 2], lonely="adjust")
        rng_new, rng_old = np.random.default_rng(7), np.random.default_rng(7)
        W, _ = generate_survey_multiplier_weights_batch(self.B, resolved, "rademacher", rng_new)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            legacy_survey_multiplier_weights_batch(self.B, resolved, "rademacher", rng_old)
        assert rng_new.bit_generator.state != rng_old.bit_generator.state
        assert np.all(W[:, 0] != 0.0)

    @pytest.mark.parametrize("name", HAD_DESIGNS)
    def test_had_designs_equal_centered_legacy(self, name):
        """HAD's Stute pretests used to center the legacy draws themselves:
        the generator now returns exactly those multipliers, so their
        p-values do not move."""
        resolved = STRUCTURE_DESIGNS[name]
        W, psu_ids = generate_survey_multiplier_weights_batch(
            self.B, resolved, "rademacher", np.random.default_rng(11)
        )
        old, _ = legacy_survey_multiplier_weights_batch(
            self.B, resolved, "rademacher", np.random.default_rng(11)
        )
        np.testing.assert_array_equal(
            W, apply_stratum_centering(old, resolved, psu_ids, psu_axis=1)
        )

    def test_fpc_error_leaves_the_rng_untouched(self):
        resolved = _resolved([3, 4], fpc=[10, 2])  # stratum 1: N_h < n_h
        rng = np.random.default_rng(3)
        before = rng.bit_generator.state
        with pytest.raises(ValueError, match="FPC must be >= n_PSU"):
            generate_survey_multiplier_weights_batch(8, resolved, "rademacher", rng)
        assert rng.bit_generator.state == before


# --------------------------------------------------------------------------- #
# HAD: centering the multipliers equals centering the PSU tensor
# --------------------------------------------------------------------------- #
#: HeterogeneousAdoptionDiD sup-t critical value on ``_had_panel()`` (below),
#: captured at 56fc2fce, where HAD centered its PSU influence tensor itself.
HAD_SUP_T_CRIT_AT_56FC2FCE = 2.077241983321607


def _had_panel(G=160, T=4, seed=11):
    rng = np.random.default_rng(seed)
    d_post = rng.uniform(0.0, 1.0, G)
    w = rng.uniform(0.5, 2.0, G)
    rows = []
    for t in range(T):
        for g in range(G):
            dose = d_post[g] if t == T - 1 else 0.0
            y = (
                0.2 * t
                + 0.4 * (g % 4)
                + (2.0 * dose if t == T - 1 else 0.0)
                + 0.5 * rng.standard_normal()
            )
            rows.append((g, t, dose, y, w[g], g % 4, g // 4))
    return pd.DataFrame(rows, columns=["unit", "period", "dose", "outcome", "w", "stratum", "psu"])


class TestHadSupTIdentity:
    def test_centering_commutes_with_the_psu_product(self):
        resolved = _resolved([3, 4, 5], fpc=[10, 9, 40])
        W, psu_ids = legacy_survey_multiplier_weights_batch(
            200, resolved, "rademacher", np.random.default_rng(0)
        )
        Psi = np.random.default_rng(1).normal(size=(resolved.n_psu, 3)) + 0.5
        left = apply_stratum_centering(W.copy(), resolved, psu_ids, psu_axis=1) @ Psi
        right = W @ apply_stratum_centering(Psi.copy(), resolved, psu_ids, psu_axis=0)
        np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-12)

    def test_sup_t_critical_value_pinned(self):
        from diff_diff import HeterogeneousAdoptionDiD

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = HeterogeneousAdoptionDiD(design="continuous_at_zero", seed=7, n_bootstrap=999).fit(
                _had_panel(),
                "outcome",
                "dose",
                "period",
                "unit",
                survey_design=SurveyDesign(weights="w", strata="stratum", psu="psu", nest=True),
                cband=True,
            )
        assert r.cband_method == "multiplier_bootstrap"
        np.testing.assert_allclose(r.cband_crit_value, HAD_SUP_T_CRIT_AT_56FC2FCE, rtol=1e-10)


# --------------------------------------------------------------------------- #
# per-estimator Monte Carlo
# --------------------------------------------------------------------------- #
def _cell_panel(*, ddd=False, dose=False, n_cell=10, T=4, delta=3.0, sigma=0.5, seed=0):
    """Every stratum is one cell: treated units with effect +delta, treated
    units with -delta, or controls (DDD adds ineligible cells). Each unit is
    its own PSU. Stratum means of the scores then differ a lot while their
    within-stratum variation is noise only, so the pre-change bootstrap is far
    from the design variance."""
    rng = np.random.default_rng(seed)
    cells = [(1, 1, 1.0), (1, 1, -1.0), (0, 1, 0.0), (0, 1, 0.0)]
    if ddd:
        cells += [(1, 0, 0.0), (1, 0, 0.0), (0, 0, 0.0), (0, 0, 0.0)]
    rows = []
    unit = 0
    for stratum, (treated, q, sign) in enumerate(cells):
        for _ in range(n_cell):
            g = 3 if treated else 0
            w = rng.uniform(0.7, 1.3)
            d = rng.uniform(0.5, 1.5) if (dose and treated) else 0.0
            fe = rng.normal()
            x = rng.normal()
            for t in range(1, T + 1):
                eff = sign * delta if (treated and q == 1 and t >= g) else 0.0
                y = fe + 0.3 * t + eff + sigma * rng.normal()
                rows.append(
                    dict(
                        unit=unit,
                        time=t,
                        y=y,
                        g=g,
                        w=w,
                        stratum=stratum,
                        psu=unit,
                        q=q,
                        dose=d,
                        x=x,
                    )
                )
            unit += 1
    return pd.DataFrame(rows)


_KW = dict(outcome="y", unit="unit", time="time", first_treat="g")
_SHARED = "diff_diff.bootstrap_utils.generate_survey_multiplier_weights_batch"
_STRATIFIED = SurveyDesign(weights="w", strata="stratum", psu="psu")


def _overall_se(r):
    return r.se


#: name -> (estimator class name, panel kwargs, extra fit kwargs, SE reader,
#:          legacy patch target)
MC_CASES = {
    "CallawaySantAnna": ("CallawaySantAnna", {}, {}, _overall_se, _SHARED),
    "DMLDiD": ("DMLDiD", {}, {"covariates": ["x"]}, _overall_se, _SHARED),
    "TripleDifference": (
        "TripleDifference",
        {"ddd": True},
        {"partition": "q"},
        _overall_se,
        _SHARED,
    ),
    "EfficientDiD": ("EfficientDiD", {}, {}, _overall_se, _SHARED),
    "ContinuousDiD": ("ContinuousDiD", {"dose": True}, {"dose": "dose"}, _overall_se, _SHARED),
    "ImputationDiD": (
        "ImputationDiD",
        {},
        {},
        _overall_se,
        "diff_diff.imputation_bootstrap._generate_survey_multiplier_weights_batch",
    ),
    "TwoStageDiD": (
        "TwoStageDiD",
        {},
        {},
        _overall_se,
        "diff_diff.two_stage_bootstrap._generate_survey_multiplier_weights_batch",
    ),
}


def _fit(cls_name, data, fit_kw, survey_design, n_bootstrap):
    import diff_diff

    est = getattr(diff_diff, cls_name)(n_bootstrap=n_bootstrap, seed=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = est.fit(data, **_KW, **fit_kw, survey_design=survey_design)
    if cls_name == "TwoStageDiD" and n_bootstrap > 0:
        # TwoStageDiD's bootstrap is fail-soft: a failure keeps the analytical
        # SE, which would make every comparison below pass trivially.
        assert res.bootstrap_results is not None
        assert not any("Skipping bootstrap inference" in str(w.message) for w in caught)
    return res


class TestPerEstimatorMonteCarlo:
    @pytest.mark.parametrize("case", sorted(MC_CASES))
    def test_bootstrap_se_tracks_the_design_se(self, case, ci_params):
        cls_name, panel_kw, fit_kw, se_of, patch_target = MC_CASES[case]
        data = _cell_panel(**panel_kw)
        n_boot = ci_params.bootstrap(1999, min_n=199)
        threshold = 0.40 if n_boot < 100 else 0.15

        target = se_of(_fit(cls_name, data, fit_kw, _STRATIFIED, 0))
        assert np.isfinite(target) and target > 0
        with mock.patch(patch_target, legacy_survey_multiplier_weights_batch):
            legacy = se_of(_fit(cls_name, data, fit_kw, _STRATIFIED, n_boot))
        # The fixture discriminates: the pre-change bootstrap is far off.
        assert abs(legacy / target - 1.0) > 0.6, (case, legacy, target)
        boot = se_of(_fit(cls_name, data, fit_kw, _STRATIFIED, n_boot))
        assert abs(boot / target - 1.0) < threshold, (case, boot, target)

    def test_two_stage_unstratified_psu_keeps_raw_draws(self, ci_params):
        """Without strata or FPC TwoStageDiD's analytical meat is did2s S'S, so
        its bootstrap opts out of centering: unchanged draws, and the SE still
        tracks the analytical one."""
        data = _cell_panel()
        n_boot = ci_params.bootstrap(1999, min_n=199)
        threshold = 0.40 if n_boot < 100 else 0.15
        sd = SurveyDesign(weights="w", psu="psu")
        target = _fit("TwoStageDiD", data, {}, sd, 0).se
        boot = _fit("TwoStageDiD", data, {}, sd, n_boot).se
        with mock.patch(
            "diff_diff.two_stage_bootstrap._generate_survey_multiplier_weights_batch",
            legacy_survey_multiplier_weights_batch,
        ):
            legacy = _fit("TwoStageDiD", data, {}, sd, n_boot).se
        assert boot == legacy
        assert abs(boot / target - 1.0) < threshold, (boot, target)


# --------------------------------------------------------------------------- #
# EfficientDiD: bare cluster= and weights-only designs (issue #1445)
# --------------------------------------------------------------------------- #
def _efficient_panel(n_units, seed=5):
    """Two cohorts and a never-treated group; clusters of 4 units that share a shock."""
    rng = np.random.default_rng(seed)
    unit = np.arange(n_units)
    g = np.array([3, 4, 0])[unit % 3]
    cl = unit // 4
    shock = rng.normal(size=(cl.max() + 1, 5))
    w = rng.choice([0.5, 1.0, 2.5], size=n_units)
    rows = [
        (u, t, g[u], cl[u], w[u], (g[u] > 0 and t >= g[u]) * g[u] + shock[cl[u], t] + rng.normal())
        for u in unit
        for t in range(1, 5)
    ]
    return pd.DataFrame(rows, columns=["unit", "time", "g", "cl", "w", "y"])


def _every_sign_vector(rows, n_gen, weight_type, rng):
    """Stands in for the raw draws: all 2^n Rademacher vectors, mean 0 and covariance I."""
    assert rows == 2**n_gen
    return _signs(n_gen)


class TestEfficientDiDBootstrapTargetsTheAnalyticalVariance:
    """Over every sign vector the bootstrap SE is the analytical SE, up to the
    ``ddof=1`` of the draws. Uncentered multipliers miss it by the ``n/(n-1)``
    factor and by the mean of the cluster sums."""

    @pytest.mark.parametrize(
        "n_units, n_gen, est_kw, survey_design",
        [
            (32, 8, {"cluster": "cl"}, None),
            (12, 12, {}, SurveyDesign(weights="w")),
        ],
        ids=["bare_cluster", "weights_only"],
    )
    def test_exact_over_all_sign_vectors(self, n_units, n_gen, est_kw, survey_design):
        from diff_diff import EfficientDiD, bootstrap_chunking

        data, draws = _efficient_panel(n_units), 2**n_gen
        with (
            warnings.catch_warnings(),
            mock.patch.object(bootstrap_chunking, "HAS_RUST_BACKEND", False),
            mock.patch.object(
                bootstrap_chunking, "generate_bootstrap_weights_batch_numpy", _every_sign_vector
            ),
        ):
            warnings.simplefilter("ignore")
            want, got = (
                EfficientDiD(n_bootstrap=b, seed=1, **est_kw).fit(
                    data, **_KW, survey_design=survey_design
                )
                for b in (0, draws)
            )
            pairs = [(got.se, want.se)]
            pairs += [
                (got.group_time_effects[gt]["se"], row["se"])
                for gt, row in want.group_time_effects.items()
            ]
            for level in ("event_study", "group"):
                a, b = (r.aggregate(level).to_dataframe()["se"] for r in (got, want))
                pairs += list(zip(a, b))
        got_se, want_se = np.array(pairs, dtype=float).T
        assert np.all(want_se > 0)
        np.testing.assert_allclose(got_se * np.sqrt((draws - 1) / draws), want_se, rtol=1e-10)

    def test_unit_level_bootstrap_is_unchanged(self):
        """No cluster and no survey design: the analytical SE is uncentered, so
        the raw draws stay."""
        from diff_diff import EfficientDiD, bootstrap_chunking

        with (
            warnings.catch_warnings(),
            mock.patch.object(bootstrap_chunking, "HAS_RUST_BACKEND", False),
            mock.patch.object(
                bootstrap_chunking, "generate_bootstrap_weights_batch_numpy", _every_sign_vector
            ),
        ):
            warnings.simplefilter("ignore")
            want, got = (
                EfficientDiD(n_bootstrap=b, seed=1).fit(_efficient_panel(12), **_KW)
                for b in (0, 2**12)
            )
        assert got._aggregation_kit.bootstrap.multiplier_scheme == "plain"
        np.testing.assert_allclose(got.se * np.sqrt(1 - 2.0**-12), want.se, rtol=1e-10)


def test_continuous_did_weights_only_targets_the_analytical_variance():
    """ContinuousDiD had the same gap with weights only. The overall ATT and the event
    study have no plug-in term, so over every sign vector the two SEs are equal."""
    from diff_diff import ContinuousDiD, bootstrap_utils

    data, draws = _efficient_panel(12), 2**12
    data["dose"] = np.where(data["g"] > 0, 1.0 + data["unit"] % 2, 0.0)
    with (
        warnings.catch_warnings(),
        mock.patch.object(bootstrap_utils, "generate_bootstrap_weights_batch", _every_sign_vector),
    ):
        warnings.simplefilter("ignore")
        want, got = (
            ContinuousDiD(treatment_type="discrete", n_bootstrap=b, seed=1).fit(
                data, **_KW, dose="dose", survey_design=SurveyDesign(weights="w")
            )
            for b in (0, draws)
        )
        es = [r.aggregate("event_study").to_dataframe()["se"].to_numpy() for r in (got, want)]
    got_se, want_se = np.r_[got.se, es[0]], np.r_[want.se, es[1]]
    assert np.all(want_se > 0)
    np.testing.assert_allclose(got_se * np.sqrt((draws - 1) / draws), want_se, rtol=1e-10)


# --------------------------------------------------------------------------- #
# post-fit replay of fits saved before the change fails closed
# --------------------------------------------------------------------------- #
def _replay_fit(cls_name, data, fit_kw, survey_design=None, **est_kw):
    import diff_diff

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(diff_diff, cls_name)(n_bootstrap=49, seed=3, **est_kw).fit(
            data, **_KW, **fit_kw, survey_design=survey_design
        )


def _as_saved_before_the_change(res):
    """A pickle from before the stamp existed: the field falls back to None."""
    spec = res._aggregation_kit.bootstrap
    del spec.__dict__["multiplier_scheme"]
    assert spec.multiplier_scheme is None
    return res


_REPLAY_CASES = {
    "CallawaySantAnna": ("CallawaySantAnna", {}, {}),
    "EfficientDiD": ("EfficientDiD", {}, {}),
    "TripleDifference": ("TripleDifference", {"ddd": True}, {"partition": "q"}),
}


class TestReplayMultiplierScheme:
    @pytest.mark.parametrize("case", sorted(_REPLAY_CASES))
    def test_stratified_fit_is_stamped_and_replays(self, case):
        cls_name, panel_kw, fit_kw = _REPLAY_CASES[case]
        res = _replay_fit(cls_name, _cell_panel(**panel_kw), fit_kw, _STRATIFIED)
        assert res._aggregation_kit.bootstrap.multiplier_scheme == "survey-centered-v1"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = res.aggregate("event_study")
        assert np.any(np.isfinite(np.asarray(es.se, dtype=float)))

    @pytest.mark.parametrize("case", sorted(_REPLAY_CASES))
    def test_stratified_fit_saved_before_the_change_refuses(self, case):
        cls_name, panel_kw, fit_kw = _REPLAY_CASES[case]
        res = _replay_fit(cls_name, _cell_panel(**panel_kw), fit_kw, _STRATIFIED)
        _as_saved_before_the_change(res)
        with pytest.raises(NotImplementedError, match="cannot replay this bootstrapped survey"):
            res.aggregate("event_study")
        # The stored headline inference still relays.
        assert float(res.aggregate("simple").se[0]) == pytest.approx(res.se)

    def test_ddd_event_time_overall_saved_before_the_change_refuses(self):
        """The Eq. 4.14 overall (``simple`` with ``weights='event_time'``)
        replays the draws too, so it refuses as well."""
        res = _replay_fit(
            "TripleDifference", _cell_panel(ddd=True), {"partition": "q"}, _STRATIFIED
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = res.aggregate("simple", weights="event_time")
        assert np.isfinite(float(ok.se[0]))
        _as_saved_before_the_change(res)
        with pytest.raises(NotImplementedError, match="cannot replay this bootstrapped survey"):
            res.aggregate("simple", weights="event_time")

    def test_bare_cluster_fit_saved_before_the_change_refuses(self):
        """A bare ``cluster=`` becomes the PSU of a constructed design: survey path."""
        res = _replay_fit("CallawaySantAnna", _cell_panel(), {}, cluster="stratum")
        assert res._aggregation_kit.bootstrap.multiplier_scheme == "survey-centered-v1"
        _as_saved_before_the_change(res)
        with pytest.raises(NotImplementedError, match="cannot replay this bootstrapped survey"):
            res.aggregate("event_study")

    @pytest.mark.parametrize(
        "cls_name, survey_design",
        [
            ("CallawaySantAnna", None),
            ("CallawaySantAnna", SurveyDesign(weights="w")),
            ("EfficientDiD", None),
        ],
        ids=["CallawaySantAnna-no_survey", "CallawaySantAnna-weights_only", "EfficientDiD"],
    )
    def test_unchanged_streams_still_replay(self, cls_name, survey_design):
        """These fits draw unit multipliers, which did not change: their old
        saved fits replay as before."""
        res = _replay_fit(cls_name, _cell_panel(), {}, survey_design)
        assert res._aggregation_kit.bootstrap.multiplier_scheme == "plain"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = res.aggregate("event_study")
            _as_saved_before_the_change(res)
            got = res.aggregate("event_study")
        np.testing.assert_array_equal(np.asarray(got.se), np.asarray(want.se))

    @pytest.mark.parametrize(
        "survey_design, est_kw",
        [(None, {"cluster": "stratum"}), (SurveyDesign(weights="w"), {})],
        ids=["bare_cluster", "weights_only"],
    )
    @pytest.mark.parametrize("saved_scheme", ["plain", None])
    def test_efficient_did_saved_with_uncentered_draws_refuses(
        self, survey_design, est_kw, saved_scheme
    ):
        """Earlier releases drew these multipliers uncentered and stamped the fit
        ``"plain"`` (or not at all), so a replay would not match the stored SEs."""
        res = _replay_fit("EfficientDiD", _cell_panel(), {}, survey_design, **est_kw)
        spec = res._aggregation_kit.bootstrap
        assert spec.multiplier_scheme == "survey-centered-v1"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = res.aggregate("event_study")
        assert np.any(np.isfinite(np.asarray(es.se, dtype=float)))
        spec.multiplier_scheme = saved_scheme
        for level in ("event_study", "group"):
            with pytest.raises(NotImplementedError, match="did not center.*Refit"):
                res.aggregate(level)
        assert float(res.aggregate("simple").se[0]) == pytest.approx(res.se)
