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


def one_cluster_panel(treated, seed=0):
    """#995: cohort 3 and 50 never-treated units; one side sits in one cluster."""
    rng = np.random.default_rng(seed)
    g = np.repeat([3, 0], 50)
    cl = np.where(g == 3, 0 if treated else np.arange(100) % 5, 6 + np.arange(100) % 5)
    cl[(g == 0) & (not treated)] = 5
    t = np.arange(1, 5)
    y = rng.normal(size=(100, 1)) + 0.5 * t + rng.normal(size=(100, 4))
    y += 2.0 * ((g[:, None] == 3) & (t >= 3))
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(100), 4),
            "t": np.tile(t, 100),
            "g": np.repeat(g, 4),
            "cl": np.repeat(cl, 4),
            "y": y.ravel(),
        }
    )


def fit_both(data, covariates=None):
    """ChainedDiD and the CallawaySantAnna fit it equals on a balanced panel."""
    cs = CallawaySantAnna(estimation_method="ipw", base_period="universal", cluster="cl")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chained = ChainedDiD(cluster="cl").fit(data, "y", "id", "t", "g", covariates=covariates)
    told = [str(w.message) for w in caught if "do not show how that side varies" in str(w.message)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = cs.fit(data, "y", "id", "t", "g", covariates=covariates)
        events = [r.aggregate("event_study").to_dataframe() for r in (chained, other)]
    for key, cell in chained.group_time_effects.items():
        np.testing.assert_allclose(
            [cell["effect"], cell["se"]],
            [other.group_time_effects[key][k] for k in ("effect", "se")],
            atol=1e-12,
        )
    np.testing.assert_allclose([chained.att, chained.se], [other.att, other.se], atol=1e-12)
    np.testing.assert_allclose(events[0].se, events[1].se, atol=1e-12)
    return chained, told


@pytest.mark.parametrize("treated", [True, False])
def test_one_cluster_on_a_side_withholds_inference(treated):
    data = one_cluster_panel(treated)
    result, told = fit_both(data)
    side = "treated" if treated else "comparison"
    assert len(told) == 1 and f"the {side} side of the overall ATT" in told[0]
    assert "a single 'cl' cluster" in told[0] and ("SyntheticControl" in told[0]) == treated
    assert result._inference_withheld_reason == f"the {side} side rests on a single 'cl' cluster"
    plain = ChainedDiD().fit(data, "y", "id", "t", "g")
    assert result.att == plain.att and np.isfinite(plain.se)
    assert np.isnan([result.se, result.t_stat, result.p_value, *result.conf_int]).all()
    for (_, t), cell in result.group_time_effects.items():
        assert_nan_inference(cell)
        assert np.isnan(result.vcov[result.vcov_index.index((3, t)), 0]) or t == 2


#: Overall ATT and SE of ChainedDiD on ``cohorts_panel`` before the rule (6a9c77b88).
BEFORE_THE_RULE = {
    10: (-0.7148022122317854, 0.5109640838140524),
    3: (0.17118286821941273, 0.4215512189463926),
    1: (0.5894661534552285, 0.3396804612020913),
}


def cohorts_panel(m, seed=2):
    """Cohort 3 in one cluster, cohort 4 in ``m``, 12 never-treated clusters, 25 units each."""
    rng = np.random.default_rng(seed)
    cohort = np.array([3] + [4] * m + [0] * 12)
    cl = np.repeat(np.arange(len(cohort)), 25)
    t = np.arange(1, 7)
    y = rng.normal(size=(len(cohort), 6))[cl] + rng.normal(size=(len(cl), 6))
    n = len(cl)
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 6),
            "t": np.tile(t, n),
            "g": np.repeat(cohort[cl], 6),
            "cl": np.repeat(cl, 6),
            "y": y.ravel(),
        }
    )


@pytest.mark.parametrize("m", [10, 3, 1])
def test_average_needs_a_cohort_with_two_clusters(m):
    result, told = fit_both(cohorts_panel(m))
    kept = m > 1
    assert result.att == pytest.approx(BEFORE_THE_RULE[m][0], rel=1e-12)
    assert np.isfinite([result.se, result.p_value, *result.conf_int]).all() == kept
    if kept:
        assert result.se == pytest.approx(BEFORE_THE_RULE[m][1], rel=1e-12)
        assert result._inference_withheld_reason is None
    else:
        assert np.isnan(result.se) and "in each cohort" in result._inference_withheld_reason
    for (g, t), cell in result.group_time_effects.items():
        row = result.vcov[result.vcov_index.index((g, t))]
        if t == g - 1:
            continue  # reference
        if g == 3:
            assert_nan_inference(cell)
            assert np.isfinite(cell["effect"]) and np.isnan(row).all()
        else:
            assert np.isfinite(cell["se"]) == kept
    assert np.isfinite(result.influence_functions).all()
    events = result.aggregate("event_study")
    finite = events.event_time[np.isfinite(events.se)].tolist()
    # Cohort 4 has event times -3 to 2, cohort 3 has -2 to 3; -1 is the reference.
    assert finite == ([-3, -2, 0, 1, 2] if kept else [])
    at = events.event_time.tolist().index(3)
    assert np.isnan(events.vcov[at]).all() and np.isfinite(events.att).all()
    assert len(told) == 1 and ("misses the variance of these" in told[0]) == kept
    assert "ATT(g=3, t=1)" in told[0] and not (kept and "ATT(g=4" in told[0])


def rotating_panel(kind, seed=0):
    """Ten clusters per side, 100 units each, every unit seen at two consecutive dates."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(20):
        for i in range(100):
            first = i % 4
            if kind == "link" and 0 < c < 10 and first == 2:
                first = (0, 1, 3)[i // 4 % 3]  # only cluster 0 is seen at dates 3 and 4
            rows.append((c, first, first + 1))
        always = 25 if c == 0 else 5 if c >= 10 else 0
        rows += [(c, 0, 4)] * (always if kind == "long" else 0)
    cl, first, last = np.array(rows).T
    y = rng.normal(size=(20, 5))[cl] + rng.normal(size=(len(cl), 5))
    i, t = np.nonzero((np.arange(5) >= first[:, None]) & (np.arange(5) <= last[:, None]))
    return pd.DataFrame({"id": i, "t": t + 1, "g": 3 * (cl[i] < 10), "cl": cl[i], "y": y[i, t]})


@pytest.mark.parametrize("kind", ["plain", "link", "long"])
def test_lone_link_of_a_cohort_with_several_clusters(kind):
    # link: the treated units that join dates 3 and 4 are all in cluster 0. long: only
    # cluster 0 has treated units seen at two dates that are not consecutive.
    data = rotating_panel(kind)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ChainedDiD(cluster="cl").fit(data, "y", "id", "t", "g")
    told = [str(w.message) for w in caught if "rests on" in str(w.message)]
    assert np.isfinite(result.att) and np.isfinite(result.se) == (kind == "plain")
    assert np.isnan(result.group_time_effects[3, 5]["se"]) == (kind != "plain")
    assert np.isfinite(result.group_time_effects[3, 1]["se"])  # dates 1 and 2 only
    if kind == "plain":
        assert not told
        return
    assert "a single 'cl' cluster in a pair of dates that it uses" in told[0]
    assert "Every average over ATT(g=3, t=" in told[0]
    assert "misses the variance of these" not in told[0]
    assert np.isfinite(result.group_time_effects[3, 3]["se"]) == (kind == "link")
    assert result._headline_se_withheld


def test_one_cluster_cohort_with_a_lone_comparison_side():
    # Both sides of cohort 3 fail; the comparison side withholds the averages too.
    data = cohorts_panel(10)
    data.loc[data.g == 0, "cl"] = 99
    result, told = fit_both(data)
    assert np.isfinite(result.att) and np.isnan(result.se)
    assert np.isnan(result.aggregate("event_study").se).all()
    assert "comparison side of the overall ATT" in told[0]


@pytest.mark.parametrize("clusters, withheld", [(2, True), (4, False)])
def test_covariate_that_fits_a_comparison_cluster(clusters, withheld):
    data = staggered_panel(n=600)
    never = data.g == 0
    data.loc[never, "cl"] = 100 + data.id[never] % clusters
    data["d"] = (data.id % 2).astype(float)
    result, told = fit_both(data, ["d"])
    assert np.isfinite(result.att) and np.isnan(result.se) == withheld
    assert len(told) == withheld
    if withheld:
        assert "leverage 1" in told[0]


@pytest.mark.parametrize("cluster", ["cl", None])
def test_offset_of_a_covariate_does_not_hide_leverage_one(cluster):
    # The propensity fit centres the covariate, so the leverage check has to as well.
    data = staggered_panel(n=600)
    never = data.g == 0
    data.loc[never, "cl"] = 100 + data.id[never] % 2
    first = data.id == data.id[never].min()
    data["d"] = ((data.id % 2 == 1) if cluster else first | (data.id % 50 == 1) & ~never) * 1.0
    data["shifted"] = data.d + 1e7
    fits = []
    for column in ("d", "shifted"):
        with pytest.warns(UserWarning, match=r"leverage 1"):
            fits.append(
                ChainedDiD(cluster=cluster).fit(data, "y", "id", "t", "g", covariates=[column])
            )
        assert np.isnan([fits[-1].se, fits[-1].p_value, *fits[-1].conf_int]).all()
        assert np.isnan(fits[-1].aggregate("event_study").se).all()
        for cell in fits[-1].group_time_effects.values():
            assert_nan_inference(cell)
    assert fits[0].att == pytest.approx(fits[1].att, rel=1e-6)


def test_covariate_constant_among_the_comparison_units_has_no_leverage():
    # It fits no comparison cluster, and rounding noise in it must not count as a direction.
    # CallawaySantAnna refuses this design (no overlap); ChainedDiD does not check overlap.
    for seed in range(60, 145):
        rng = np.random.default_rng(seed)
        never, treated = int(rng.integers(2, 9)), int(rng.integers(2, 12))
        size, value = int(rng.choice([12, 20, 40])), (1.0, 0.25, 40.0)[seed % 3]
        unit = pd.DataFrame({"id": np.arange((never + treated) * size)})
        unit["cl"] = unit.id // size
        unit["g"] = np.where(unit.cl < never, 0, 2)
        unit["x"] = np.where(unit.g == 0, value, value * rng.integers(0, 3, len(unit)))
        data = pd.concat([unit.assign(t=t, y=rng.normal(size=len(unit))) for t in (1, 2)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = ChainedDiD(cluster="cl").fit(data, "y", "id", "t", "g", covariates=["x"])
        assert np.isfinite(fit.se), seed
        assert not any("leverage 1" in str(w.message) for w in caught)


def test_leverage_is_checked_once_for_pairs_of_the_same_units(monkeypatch):
    import diff_diff.chained_did as module

    calls = []
    real = module._lone_pair
    monkeypatch.setattr(module, "_lone_pair", lambda *a: calls.append(1) or real(*a))
    data = staggered_panel(n=600)
    data["d"] = (data.id % 2).astype(float)
    ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["d"])
    assert len(calls) == data.g[data.g > 0].nunique()  # balanced: one set of units per cohort


def test_no_leverage_check_without_clusters_and_covariates(monkeypatch):
    monkeypatch.setattr("diff_diff.chained_did._lone_pair", lambda *a: pytest.fail("not needed"))
    assert np.isfinite(ChainedDiD().fit(staggered_panel(n=600), "y", "id", "t", "g").se)


def test_only_cells_of_the_lone_pair_are_withheld():
    # The never-treated units seen at date 4 are all in one cluster. The effect at date 1 is
    # the direct comparison of dates 1 and 2 and does not use them.
    data = one_cluster_panel(True)
    data["cl"] = data.id % 10
    data.loc[(data.g == 0) & (data.id >= 75), "cl"] = 1
    seen_last = (data.g == 3) | (data.cl == 1) | (data.t < 4)
    with pytest.warns(UserWarning, match="comparison side"):
        result = ChainedDiD(cluster="cl").fit(data[seen_last], "y", "id", "t", "g")
    assert np.isnan(result.group_time_effects[3, 4]["se"])
    assert np.isfinite(result.group_time_effects[3, 1]["se"])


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


@pytest.mark.parametrize(
    "estimator, settings",
    [
        (ChainedDiD, {}),
        (CallawaySantAnna, {"base_period": "universal"}),
        (CallawaySantAnna, {"base_period": "universal", "n_bootstrap": 99, "seed": 1}),
    ],
)
@pytest.mark.parametrize("effects", [{3: [3.9] * 3, 4: [4.9] * 2}, {3: [1, 2, 3], 4: [2, 2]}])
def test_caveat_when_only_cohort_shares_give_a_standard_error(estimator, settings, effects):
    # Without noise no ATT(g,t) has a standard error, but averages over cohorts with different
    # effects do: the overall ATT in the first case, event time 0 in both.
    rng, rows, unit = np.random.default_rng(0), [], 0
    for g, clusters in ((3, 1), (4, 3), (0, 12)):
        for c in range(clusters):
            for _ in range(25):
                level = rng.normal()
                for t in range(1, 6):
                    effect = effects[g][t - g] if 0 < g <= t else 0.0
                    rows.append((unit, t, g, f"{g}_{c}", level + 0.7 * t + effect))
                unit += 1
    data = pd.DataFrame(rows, columns=["id", "t", "g", "cl", "y"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = estimator(cluster="cl", **settings).fit(data, "y", "id", "t", "g")
    told = [str(w.message) for w in caught if "rests on a single" in str(w.message)]
    assert not any(np.isfinite(cell["se"]) for cell in result.group_time_effects.values())
    assert np.isfinite(result.se) == (effects[3][0] == 3.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        events = result.aggregate("event_study")
    assert np.isfinite(events.se[events.event_time.tolist().index(0)])
    assert len(told) == 1 and "has a standard error, it misses the variance of these" in told[0]


@pytest.mark.parametrize("n_first, noise", [(1, 0.0), (1, 0.5), (8, 0.0)])
@pytest.mark.parametrize("estimator", [ChainedDiD, CallawaySantAnna])
def test_one_cluster_and_rounding_are_separate_reasons(estimator, n_first, noise):
    # Without noise every standard error that is left is rounding. A cell or average in one
    # treated cluster is named by that warning only, any other by the rounding warning only.
    rng, rows, unit = np.random.default_rng(0), [], 0
    for g, clusters in ((3, n_first), (4, 8), (0, 10)):
        for c in range(clusters):
            shock = noise * rng.normal(size=5)
            for _ in range(25):
                level = 3 * rng.normal()
                for t in range(1, 6):
                    y = level + 0.7 * t + 2 * (0 < g <= t) + shock[t - 1] + noise * rng.normal()
                    rows.append((unit, t, g, f"{g}_{c}", y))
                unit += 1
    data = pd.DataFrame(rows, columns=["id", "t", "g", "cl", "y"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings = {} if estimator is ChainedDiD else {"base_period": "universal"}
        result = estimator(cluster="cl", **settings).fit(data, "y", "id", "t", "g")
    told = [str(w.message) for w in caught]
    lone = [m for m in told if "rests on a single" in m]
    rounding = [m for m in told if "at the rounding level" in m]
    assert (len(lone), len(rounding)) == (int(n_first == 1), int(noise == 0))
    assert np.isfinite(result.se) == (noise > 0)
    if lone:
        assert "g=3" in lone[0] and "g=4" not in lone[0] and "the overall ATT" not in lone[0]
        # Nothing is said to keep a standard error, which rounding can withhold as well.
        assert "keeps its standard error" not in lone[0]
    if rounding:
        # Cohort 4 has four cells and the overall ATT; cohort 3 adds four in eight clusters.
        assert f"standard error of {5 if n_first == 1 else 9} estimate(s)" in rounding[0]
        assert ("(3, " in rounding[0]) == (n_first == 8)
