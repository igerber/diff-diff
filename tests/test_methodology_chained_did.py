"""Independent algebraic checks of chained DiD estimating equations."""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root
from scipy.special import expit

from diff_diff import CallawaySantAnna, ChainedDiD
from diff_diff.bootstrap_chunking import iter_weight_blocks
from tests.conftest import assert_nan_inference


def binary_covariate_panel():
    rows, changes, treated, xs = [], [], [], []
    for g, x, count in ((1, 0, 12), (1, 1, 24), (0, 0, 30), (0, 1, 18)):
        for noise in np.linspace(-1, 1, count):
            uid = len(changes)
            change = (5 + 2 * x if g else 1 + 3 * x) + noise
            rows.extend([(uid, 0, g, uid / 10, x), (uid, 1, g, uid / 10 + change, x)])
            changes.append(change)
            treated.append(bool(g))
            xs.append(x)
    return (
        pd.DataFrame(rows, columns=["id", "t", "g", "y", "x"]),
        np.array(changes),
        np.array(treated),
        np.array(xs),
    )


def test_binary_saturated_ipw_matches_stratum_formula_and_complete_influence():
    data, delta, treated, x = binary_covariate_panel()
    result = ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    nt = treated.sum()
    control_means = np.array([delta[(~treated) & (x == k)].mean() for k in (0, 1)])
    expected = delta[treated].mean() - control_means[x[treated]].mean()
    q = np.empty(len(delta))
    q[treated] = (delta[treated] - control_means[x[treated]] - expected) / nt
    for k in (0, 1):
        controls = (~treated) & (x == k)
        q[controls] = (
            -(treated & (x == k)).sum()
            / (nt * controls.sum())
            * (delta[controls] - control_means[k])
        )
    assert result.att == pytest.approx(expected, abs=1e-10)
    np.testing.assert_allclose(result.influence_functions[:, 1], q, atol=1e-10)
    assert result.se**2 == pytest.approx(q @ q, abs=1e-11)


def test_continuous_covariates_match_independent_numerical_score_jacobian():
    rng = np.random.default_rng(86)
    x = rng.normal(size=(180, 2))
    z = np.column_stack([np.ones(len(x)), x])
    treated = rng.random(len(x)) < expit(z @ np.array([0.2, 0.4, -0.3]))
    delta = 1 + x[:, 0] + x[:, 1] ** 2 + treated + rng.normal(size=len(x))
    data = pd.DataFrame(
        {
            "id": np.repeat(np.arange(len(x)), 2),
            "t": np.tile([0, 1], len(x)),
            "g": np.repeat(treated.astype(int), 2),
            "y": np.column_stack([np.zeros(len(x)), delta]).ravel(),
            "x1": np.repeat(x[:, 0], 2),
            "x2": np.repeat(x[:, 1], 2),
        }
    )
    fitted = root(lambda beta: z.T @ (treated - expit(z @ beta)), np.zeros(3))
    assert fitted.success
    p = expit(z @ fitted.x)
    w = (~treated) * p / (1 - p)
    mt, mc = delta[treated].mean(), w @ delta / w.sum()
    parameters = np.r_[fitted.x, mt, mc]

    def scores(a):
        ps = expit(z @ a[:3])
        return np.column_stack(
            [
                z * (treated - ps)[:, None],
                treated * (delta - a[3]),
                (~treated) * ps / (1 - ps) * (delta - a[4]),
            ]
        )

    step = 1e-5
    perturbations = np.eye(5) * step
    jacobian = np.column_stack(
        [
            (scores(parameters + d).sum(axis=0) - scores(parameters - d).sum(axis=0)) / (2 * step)
            for d in perturbations
        ]
    )
    independent = -np.linalg.solve(jacobian, scores(parameters).T).T
    q = independent[:, 3] - independent[:, 4]
    result = ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x1", "x2"])
    assert result.att == pytest.approx(mt - mc, abs=1e-8)
    np.testing.assert_allclose(result.influence_functions[:, 1], q, atol=1e-8)


def test_indirectly_supported_earlier_nuisance_is_not_a_direct_pre_diagnostic():
    from tests.test_chained_did import rotating_panel

    data = rotating_panel()
    data["g"] = data.g.map({0: 0, 2: 3})
    result = ChainedDiD().fit(data, "y", "id", "t", "g")
    assert result.group_time_effects[3, 3]["effect"] == pytest.approx(4)
    assert result.group_time_effects[3, 0]["skip_reason"] == "unsupported_direct_pre_comparison"
    assert np.isnan(result.group_time_effects[3, 0]["effect"])


def test_covariate_affine_scaling_does_not_change_fitted_comparison_or_inference():
    data, *_ = binary_covariate_panel()
    a = ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    data["x"] = 1e8 + 1e4 * data.x
    b = ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    assert a.att == pytest.approx(b.att, abs=1e-9)
    np.testing.assert_allclose(a.vcov, b.vcov, atol=1e-10)


@pytest.mark.parametrize("fault", ["separation", "constant", "missing", "changing"])
def test_failed_or_invalid_covariate_models_are_not_replaced_with_unconditional(fault):
    data, *_ = binary_covariate_panel()
    if fault == "separation":
        data["x"] = data.g
    elif fault == "constant":
        data["x"] = 1
    elif fault == "missing":
        data.loc[0, "x"] = np.nan
    else:
        data.loc[0, "x"] = 4
    if fault in ("missing", "changing"):
        with pytest.raises(ValueError):
            ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    else:
        with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
            result = ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
        assert np.isnan(result.att)
        assert result.diagnostics["excluded_links"][0]["reason"] == "propensity_fit_failed"


def test_covariance_retains_shared_controls_across_cohorts():
    rows = []
    for g in (0, 1, 2):
        for j, noise in enumerate((-1.5, -0.5, 0.5, 1.5) * 5):
            for t in (0, 1, 2):
                rows.append((f"{g}-{j}", t, g, noise * t + (2 * g if g and t >= g else 0)))
    result = ChainedDiD().fit(
        pd.DataFrame(rows, columns=["id", "t", "g", "y"]), "y", "id", "t", "g"
    )
    j, k = result.vcov_index.index((1, 1)), result.vcov_index.index((2, 2))
    assert result.vcov[j, k] == pytest.approx(5 / 80)


def test_registry_only_units_change_aggregation_masses_and_share_influence():
    rows = []
    for g in (0, 1, 2):
        for j, noise in enumerate((-1.5, -0.5, 0.5, 1.5) * 5):
            for t in (0, 1, 2):
                effect = (2 * t if g == 1 else 10) if g and t >= g else 0
                rows.append((f"{g}-{j}", t, g, noise * t + effect))
    for j in range(20):
        rows.append((f"registry-{j}", 0, 2, np.nan if j < 2 else 0))
    data = pd.DataFrame(rows, columns=["id", "t", "g", "y"])
    result = ChainedDiD().fit(data, "y", "id", "t", "g")
    assert result.n_units == 80
    assert result.att == pytest.approx(6.5)
    event = result.aggregate("event_study")
    assert event.att[event.event_time == 0][0] == pytest.approx(22 / 3)
    assert np.all(result.influence_functions[-20:] == 0)
    _, contribution, _ = result._combine(result._post_keys())
    assert np.all(np.abs(contribution[-20:]) > 0)


def test_joint_cluster_multiplier_reproduces_the_declared_covariance():
    data, *_ = binary_covariate_panel()
    data["cluster"] = data.id // 4
    result = ChainedDiD(cluster="cluster").fit(data, "y", "id", "t", "g", covariates=["x"])
    q = result.influence_functions
    labels = data.drop_duplicates("id").cluster.to_numpy()
    clusters = np.unique(labels)
    sums = np.array([q[labels == c].sum(axis=0) for c in clusters])
    expected = len(clusters) / (len(clusters) - 1) * sums.T @ sums
    np.testing.assert_allclose(result.vcov, expected)
    draws = np.concatenate(
        [
            block
            for _, block in iter_weight_blocks(
                30000, len(clusters), "rademacher", np.random.default_rng(4)
            )
        ]
    )
    perturbations = np.sqrt(len(clusters) / (len(clusters) - 1)) * draws @ sums
    np.testing.assert_allclose(np.cov(perturbations, rowvar=False), expected, rtol=0.03, atol=1e-12)


def test_two_date_unconditional_matches_hand_calculation_and_existing_estimator():
    from diff_diff import CallawaySantAnna

    data, delta, treated, _ = binary_covariate_panel()
    result = ChainedDiD().fit(data, "y", "id", "t", "g")
    expected = delta[treated].mean() - delta[~treated].mean()
    variance = delta[treated].var() / treated.sum() + delta[~treated].var() / (~treated).sum()
    existing = CallawaySantAnna(n_bootstrap=0, estimation_method="ipw").fit(
        data, "y", "id", "t", "g"
    )
    assert result.att == pytest.approx(expected)
    assert result.se**2 == pytest.approx(variance)
    assert result.att == pytest.approx(existing.att)
    assert result.se == pytest.approx(existing.se)


def test_overidentified_catalogue_matches_independent_graph_laplacian_solution():
    rows = []
    pair_means = {(0, 1): 2.0, (0, 2): 6.0, (0, 3): 8.0, (1, 2): 3.0, (1, 3): 7.0, (2, 3): 5.0}
    for (s, t), mean in pair_means.items():
        for g in (0, 2):
            for j, noise in enumerate((-1.0, 0.0, 1.0) * 7):
                uid = f"{s}-{t}-{g}-{j}"
                rows.extend([(uid, s, g, 0.0), (uid, t, g, noise + (mean if g else 0))])
    data = pd.DataFrame(rows, columns=["id", "t", "g", "y"])
    # Solve the full-rank reference-anchored graph Laplacian independently of SVD.
    incidence = np.array([[-1, 0, 0], [-1, 1, 0], [-1, 0, 1], [0, 1, 0], [0, 0, 1], [0, -1, 1]])
    loading = np.linalg.solve(incidence.T @ incidence, incidence.T)
    expected = loading @ np.array(list(pair_means.values()))
    result = ChainedDiD().fit(data, "y", "id", "t", "g")
    assert result.group_time_effects[2, 2]["effect"] == pytest.approx(expected[1])
    assert result.group_time_effects[2, 3]["effect"] == pytest.approx(expected[2])
    assert len(result.diagnostics["catalogue"]) == 6
    q = np.zeros((data.id.nunique(), 6))
    units = data.id.drop_duplicates().tolist()
    for k, (s, t) in enumerate(pair_means):
        for g in (0, 2):
            for j, noise in enumerate((-1.0, 0.0, 1.0) * 7):
                q[units.index(f"{s}-{t}-{g}-{j}"), k] = (1 if g else -1) * noise / 21
    expected_q = q @ loading.T
    columns = [result.vcov_index.index((2, t)) for t in (2, 3)]
    np.testing.assert_allclose(
        result.vcov[np.ix_(columns, columns)], (expected_q.T @ expected_q)[1:, 1:], atol=1e-12
    )


# ---------------------------------------------------------------------------
# Independent oracles (kept from the removed benchmark diagnostics, inlined)
# ---------------------------------------------------------------------------


def staggered_panel(seed=1, n=1500):
    """Balanced staggered panel, dates 1..6, cohorts {0,3,4,5}, static x1."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, 7)
    g = rng.choice([0, 3, 4, 5], n)
    x1 = rng.normal(size=n)
    a = rng.normal(size=n)
    treated = (t[None, :] >= g[:, None]) & (g[:, None] > 0)
    y = a[:, None] + 0.5 * t + 0.3 * x1[:, None] * t + treated + rng.normal(size=(n, 6))
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 6),
            "t": np.tile(t, n),
            "g": np.repeat(g, 6),
            "x1": np.repeat(x1, 6),
            "cl": np.repeat(np.arange(n) % 50, 6),
            "y": y.ravel(),
        }
    )


@pytest.mark.parametrize("covariates", [None, ["x1"]])
@pytest.mark.parametrize("cluster", [None, "cl"])
def test_balanced_panel_equals_callaway_santanna_ipw_with_universal_base(covariates, cluster):
    data = staggered_panel()
    chained = ChainedDiD(cluster=cluster).fit(data, "y", "id", "t", "g", covariates=covariates)
    cs = CallawaySantAnna(
        estimation_method="ipw",
        base_period="universal",
        control_group="never_treated",
        cluster=cluster,
    ).fit(data, "y", "id", "t", "g", covariates=covariates)
    references = {(g, g - 1) for g in (3, 4, 5)}
    for key, cell in chained.group_time_effects.items():
        other = cs.group_time_effects[key]
        if key in references:
            assert cell["effect"] == 0 and other["effect"] == 0
            assert np.isnan(cell["se"]) and np.isnan(other["se"])
            continue
        np.testing.assert_allclose(cell["effect"], other["effect"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cell["se"], other["se"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([chained.att, chained.se], [cs.att, cs.se], rtol=1e-12, atol=1e-12)
    ours = chained.aggregate("event_study").to_dataframe().set_index("event_time")
    theirs = cs.aggregate("event_study").to_dataframe().set_index("event_time")
    estimated = ours.index[~ours.is_reference.astype(bool)]
    np.testing.assert_allclose(
        ours.loc[estimated, ["att", "se"]].to_numpy(),
        theirs.loc[estimated, ["att", "se"]].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def sparse_panel(n, sparse_treated, seed, sparse_controls=19):
    """Cohorts 0/3 at dates 2 and 3; the first units per arm also have date 1."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = 3 if i % 2 else 0
        intercept = rng.normal()
        sparse = i // 2 < (sparse_treated if g else sparse_controls)
        for t in (1, 2, 3, 4):
            if (t == 1 and not sparse) or (t == 4 and sparse and sparse_treated > 0):
                continue
            rows.append((i, t, g, intercept + t + rng.normal() + float(g > 0 and t >= g)))
    return pd.DataFrame(rows, columns=["id", "t", "g", "y"])


def identity_recovery_oracle(data):
    """Independent identity-GMM recovery of ATT(3,3) and its HC0 variance.

    Builds the unweighted difference-in-mean-change pairs that pass the 20-unit
    rule, the anchored design matrix, and the minimum-norm linear map, without
    any ChainedDiD code.
    """
    units = data.id.drop_duplicates().to_numpy()
    times = sorted(data.t.unique())
    y = data.pivot(index="id", columns="t", values="y").reindex(index=units, columns=times)
    y = y.to_numpy()
    treated = data.drop_duplicates("id").set_index("id").loc[units, "g"].to_numpy() == 3
    columns = [t for t in times if t != 2]
    rows, estimates, contributions = [], [], []
    for s, t in combinations(range(len(times)), 2):
        observed = np.isfinite(y[:, s]) & np.isfinite(y[:, t])
        target, control = observed & treated, observed & ~treated
        if min(target.sum(), control.sum()) < 20:
            continue
        delta = y[:, t] - y[:, s]
        mt, mc = delta[target].mean(), delta[control].mean()
        q = np.zeros(len(units))
        q[target] = (delta[target] - mt) / target.sum()
        q[control] = -(delta[control] - mc) / control.sum()
        rows.append([float(u == times[t]) - float(u == times[s]) for u in columns])
        estimates.append(mt - mc)
        contributions.append(q)
    loading = np.array([float(t == 3) for t in columns]) @ np.linalg.pinv(np.array(rows))
    q = np.column_stack(contributions) @ loading
    return float(loading @ np.array(estimates)), float(q @ q)


@pytest.mark.parametrize("n,k,c", [(400, 0, 19), (400, 1, 19), (400, 2, 19), (4000, 50, 190)])
def test_independent_linear_map_matches_native_point_and_hc0_under_sparse_support(n, k, c):
    data = sparse_panel(n, k, 123, c)
    point, variance = identity_recovery_oracle(data)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="ChainedDiD:", category=UserWarning)
        cell = ChainedDiD().fit(data, "y", "id", "t", "g").group_time_effects[3, 3]
    assert abs(cell["effect"] - point) < 1e-11
    assert abs(cell["se"] ** 2 - variance) < 1e-11


def test_target_outside_the_pair_row_space_is_reported_unavailable():
    data = pd.DataFrame(
        [
            (i, t, 3 if i < 20 else 0, (i + 1) * t + (i < 20 and t >= 3))
            for i in range(40)
            for t in (1, 2, 3)
        ],
        columns=["id", "t", "g", "y"],
    )
    data.loc[data.t == 3, "y"] = np.nan
    cell = ChainedDiD().fit(data, "y", "id", "t", "g").group_time_effects[3, 3]
    assert cell["skip_reason"] == "unsupported_target"
    assert np.isnan(cell["effect"]) and np.isnan(cell["se"])
    assert_nan_inference(cell)


def two_cohort_cluster_panel(seed=42, n=600, clusters=30):
    """Two treated cohorts with different effects; cohorts drawn independently of clusters."""
    rng = np.random.default_rng(seed)
    g = rng.choice([0, 2, 3], n)
    cl = rng.integers(0, clusters, n)
    t = np.arange(1, 5)
    effect = np.where(g == 2, 1.0, 3.0)[:, None] * ((t[None, :] >= g[:, None]) & (g[:, None] > 0))
    y = rng.normal(size=(n, 1)) + 0.5 * t + effect + rng.normal(size=(n, 4))
    y[rng.random((n, 4)) < 0.25] = np.nan
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 4),
            "t": np.tile(t, n),
            "g": np.repeat(g, 4),
            "cl": np.repeat(cl, 4),
            "y": y.ravel(),
        }
    )


def test_cluster_aggregation_matches_independent_cohort_share_influence():
    data = two_cohort_cluster_panel()
    native = ChainedDiD(cluster="cl").fit(data, "y", "id", "t", "g")
    registry = data.drop_duplicates("id")
    membership, labels = registry.g.to_numpy(), registry.cl.to_numpy()
    keys = [k for k in native.group_time_effects if k[1] >= k[0]]
    effects = np.array([native.group_time_effects[k]["effect"] for k in keys])
    indicators = np.column_stack([membership == g for g, _ in keys]).astype(float)
    mass = indicators.sum(axis=0)
    weights = mass / mass.sum()
    estimate = weights @ effects
    q = dict(zip(native.vcov_index, native.influence_functions.T))
    share = indicators @ (effects - estimate) / mass.sum()
    contribution = np.column_stack([q[k] for k in keys]) @ weights + share
    codes, unique = pd.factorize(labels)
    sums, share_sums = np.zeros(len(unique)), np.zeros(len(unique))
    np.add.at(sums, codes, contribution)
    np.add.at(share_sums, codes, share)
    # The fixture must make the cohort-share term matter within clusters.
    assert np.abs(share_sums).max() > 1e-3
    se = np.sqrt(len(unique) / (len(unique) - 1) * sums @ sums)
    assert native.att == pytest.approx(estimate, rel=1e-12)
    assert native.se == pytest.approx(se, rel=1e-10)


def test_single_cluster_leaves_every_cell_without_inference():
    data = staggered_panel(n=400).assign(one=0)
    result = ChainedDiD(cluster="one").fit(data, "y", "id", "t", "g")
    for cell in result.group_time_effects.values():
        assert np.isnan(cell["se"])


def test_clustered_intervals_differ_from_callaway_santanna_with_equal_estimates_and_ses():
    # Documented in REGISTRY: normal intervals here, t(G-1) in CallawaySantAnna.
    rows, unit = [], 0
    for cluster in range(3):
        for g in (2, 0):
            for _ in range(10):
                change = float(cluster + 1) if g else 0.0
                rows += [(unit, 1, g, cluster, 0.0), (unit, 2, g, cluster, change)]
                unit += 1
    data = pd.DataFrame(rows, columns=["id", "t", "g", "cl", "y"])
    chained = ChainedDiD(cluster="cl").fit(data, "y", "id", "t", "g")
    cs = CallawaySantAnna(
        estimation_method="ipw",
        base_period="universal",
        control_group="never_treated",
        cluster="cl",
    ).fit(data, "y", "id", "t", "g")
    np.testing.assert_allclose([chained.att, chained.se], [2, 1 / np.sqrt(3)], rtol=1e-12)
    np.testing.assert_allclose([cs.att, cs.se], [2, 1 / np.sqrt(3)], rtol=1e-12)
    np.testing.assert_allclose(chained.conf_int, [0.8684, 3.1316], atol=1e-4)
    np.testing.assert_allclose(cs.conf_int, [-0.4841, 4.4841], atol=1e-4)
