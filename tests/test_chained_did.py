"""Behavioural tests for the native incomplete-panel estimator."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff


def rotating_panel(windows=((0, 1), (1, 2), (2, 3)), repeats=5):
    """Known effects 3 and 7, with a non-zero earlier trend differential."""
    rows = []
    for cohort in (0, 2):
        for window in windows:
            for j, slope in enumerate((-1.5, -0.5, 0.5, 1.5) * repeats):
                uid = f"{cohort}-{window}-{j}"
                for t in window:
                    effect = {2: 3, 3: 7}.get(t, 0) if cohort else 0
                    y = 10 * bool(cohort) + j + 3 * t + slope * t
                    y += (2 * (t >= 1) + effect) if cohort else 0
                    rows.append((uid, t, cohort, y))
    data = pd.DataFrame(rows, columns=["id", "t", "g", "y"])
    for t in sorted(set(range(4)) - set(data.t)):
        data = pd.concat([data, data.iloc[[0]].assign(t=t, y=np.nan)], ignore_index=True)
    return data


def fit(data, **kwargs):
    assert hasattr(diff_diff, "ChainedDiD"), "ChainedDiD must be publicly exported"
    return diff_diff.ChainedDiD(**kwargs).fit(
        data, outcome="y", unit="id", time="t", first_treat="g"
    )


def test_rotating_windows_recover_long_effect_without_long_panel():
    data = rotating_panel()
    assert data.groupby("id").size().eq(2).all()
    result = fit(data)
    assert result.group_time_effects[2, 2]["effect"] == pytest.approx(3)
    assert result.group_time_effects[2, 3]["effect"] == pytest.approx(7)
    assert result.att == pytest.approx(5)
    assert result.group_time_effects[2, 2]["se"] ** 2 == pytest.approx(0.625 / 5)
    assert result.group_time_effects[2, 3]["se"] ** 2 == pytest.approx(1.25 / 5)
    assert result.n_units == data.id.nunique()


def test_earlier_differential_is_reported_directly_and_not_restricted():
    result = fit(rotating_panel(windows=((0, 1), (0, 3))))
    assert result.group_time_effects[2, 0]["effect"] == pytest.approx(-2)
    assert result.group_time_effects[2, 3]["effect"] == pytest.approx(7)
    assert result.group_time_effects[2, 2]["skip_reason"] == "unsupported_target"
    assert np.isnan(result.att), "overall must not silently drop the missing horizon"


def test_nonadjacent_pair_retained_and_missing_calendar_endpoint_preserved():
    data = rotating_panel(windows=((1, 3),))
    result = fit(data)
    assert result.group_time_effects[2, 3]["effect"] == pytest.approx(7)
    assert np.isnan(result.group_time_effects[2, 2]["effect"])
    assert result.diagnostics["catalogue"] == [(2, 1, 3)]


def test_disconnected_effects_are_unavailable_without_fabricated_coordinates():
    result = fit(rotating_panel(windows=((0, 1), (2, 3))))
    assert np.isnan(result.group_time_effects[2, 2]["effect"])
    assert np.isnan(result.group_time_effects[2, 3]["effect"])
    assert np.isnan(result.att)
    assert result.group_time_effects[2, 0]["effect"] == pytest.approx(-2)


def test_row_order_and_arbitrary_unit_labels_do_not_change_estimates_or_covariance():
    data = rotating_panel()
    before = data.copy(deep=True)
    a = fit(data)
    b = fit(data.sample(frac=1, random_state=4))
    pd.testing.assert_frame_equal(data, before)
    np.testing.assert_allclose(a.vcov, b.vcov, atol=1e-12, equal_nan=True)
    assert a.att == pytest.approx(b.att)


@pytest.mark.parametrize("fault", ["duplicate", "infinite", "missing_id", "changing_cohort"])
def test_invalid_panel_rejected(fault):
    data = rotating_panel()
    if fault == "duplicate":
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    elif fault == "infinite":
        data.loc[0, "y"] = np.inf
    elif fault == "missing_id":
        data.loc[0, "id"] = None
    else:
        data.loc[0, "g"] = 2
    with pytest.raises(ValueError):
        fit(data)


def test_parameter_contract_and_canonical_results():
    assert hasattr(diff_diff, "ChainedDiD"), "ChainedDiD must be publicly exported"
    estimator = diff_diff.ChainedDiD(alpha=0.1)
    assert estimator.get_params() == {"alpha": 0.1, "cluster": None, "epv_threshold": 10}
    with pytest.raises(ValueError):
        estimator.set_params(alpha=2)
    assert estimator.alpha == 0.1
    result = estimator.fit(rotating_panel(), "y", "id", "t", "g")
    assert result.se > 0
    assert 0 <= result.p_value <= 1
    assert result.conf_int[0] < result.att < result.conf_int[1]
    assert "Chained" in result.summary()
    assert result.to_dict()["att"] == result.att
    restored = pickle.loads(pickle.dumps(result))
    assert restored.aggregate("simple").att[0] == pytest.approx(result.att)


def test_event_study_uses_canonical_container_with_joint_covariance():
    result = fit(rotating_panel())
    event = result.aggregate("event_study")
    assert isinstance(event, diff_diff.EventStudyResults)
    assert event.att[event.event_time == 0][0] == pytest.approx(3)
    assert event.att[event.event_time == 1][0] == pytest.approx(7)
    assert event.is_reference[event.event_time == -1][0]
    assert event.vcov is not None
    with pytest.raises(ValueError):
        result.aggregate("event_study", balance_e=1)
    with pytest.raises(ValueError):
        result.aggregate("simple", weights="equal")


def test_single_cluster_withholds_all_inference_but_preserves_estimate():
    data = rotating_panel().assign(cluster="only")
    result = fit(data, cluster="cluster")
    assert result.att == pytest.approx(5)
    for value in (result.se, result.t_stat, result.p_value, *result.conf_int):
        assert np.isnan(value)


@pytest.mark.parametrize("alpha", [True, None, "0.05", np.nan, np.inf, 0, 1, -0.1])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        diff_diff.ChainedDiD(alpha=alpha)


def test_failed_refit_clears_estimator_state_and_existing_results_are_detached():
    estimator = diff_diff.ChainedDiD()
    result = estimator.fit(rotating_panel(), "y", "id", "t", "g")
    estimator.set_params(alpha=0.1)
    assert result.alpha == 0.05
    assert result.aggregate("simple").att[0] == pytest.approx(5)
    with pytest.raises(ValueError):
        estimator.fit(rotating_panel(), "absent", "id", "t", "g")
    assert not estimator.is_fitted_
    assert estimator.results_ is None


def test_plotting_accepts_retained_canonical_event_study():
    plt = pytest.importorskip("matplotlib.pyplot")

    result = fit(rotating_panel())
    ax = diff_diff.plot_event_study(result.aggregate("event_study"), show=False)
    assert ax is not None
    plt.close("all")


def test_irregular_numeric_calendar_preserves_actual_horizons():
    data = rotating_panel()
    labels = {0: 2000, 1: 2002, 2: 2005, 3: 2009}
    data["t"] = data.t.map(labels)
    data["g"] = data.g.map({0: 0, 2: 2005})
    result = fit(data)
    event = result.aggregate("event_study")
    assert event.event_time.tolist() == [-5, -3, 0, 4]
    assert event.reference_period == -3
    assert result.group_time_effects[2005, 2009]["effect"] == pytest.approx(7)


def test_inconsistent_or_missing_cluster_metadata_rejected():
    data = rotating_panel().assign(cluster="a")
    data.loc[0, "cluster"] = "b"
    with pytest.raises(ValueError, match="constant"):
        fit(data, cluster="cluster")
    data.loc[0, "cluster"] = None
    with pytest.raises(ValueError, match="complete"):
        fit(data, cluster="cluster")


@pytest.mark.parametrize("column", ["g", "id", "x"])
def test_cluster_can_share_a_static_metadata_column(column):
    from tests.test_methodology_chained_did import binary_covariate_panel

    data, *_ = binary_covariate_panel()
    data["independent_cluster_name"] = data[column]
    a = diff_diff.ChainedDiD(cluster=column).fit(data, "y", "id", "t", "g", covariates=["x"])
    b = diff_diff.ChainedDiD(cluster="independent_cluster_name").fit(
        data, "y", "id", "t", "g", covariates=["x"]
    )
    np.testing.assert_allclose(a.vcov, b.vcov)


def test_empty_string_cluster_name_is_used_and_false_remains_explicitly_unclustered():
    data = rotating_panel()
    data[""] = np.arange(len(data)) // 8
    data["named"] = data[""]
    a, b = fit(data, cluster=""), fit(data, cluster="named")
    np.testing.assert_allclose(a.vcov, b.vcov)
    off = diff_diff.ChainedDiD(cluster=False)
    assert off.get_params()["cluster"] is False
    np.testing.assert_allclose(off.fit(data, "y", "id", "t", "g").vcov, fit(data).vcov)


@pytest.mark.parametrize("parameter,value", [("alpha", 2), ("alpha", True), ("cluster", True)])
def test_fit_revalidates_directly_mutated_parameters_and_clears_state(parameter, value):
    estimator = diff_diff.ChainedDiD()
    estimator.fit(rotating_panel(), "y", "id", "t", "g")
    setattr(estimator, parameter, value)
    with pytest.raises(ValueError, match=parameter):
        estimator.fit(rotating_panel(), "y", "id", "t", "g")
    assert not estimator.is_fitted_
    assert estimator.results_ is None


def test_simple_aggregate_reports_its_defined_weight_and_summary_refuses_relabelling():
    result = fit(rotating_panel())
    simple = result.aggregate("simple")
    np.testing.assert_array_equal(simple.weight, [1.0])
    with pytest.raises(ValueError, match="refit|re-fit") as exc:
        result.summary(alpha=0.1)
    assert "bootstrap" not in str(exc.value)


@pytest.mark.parametrize("arm", [0, 2])
def test_singleton_pair_is_recorded_and_cannot_distort_connected_post_effects(arm):
    data = rotating_panel()
    ids = data.loc[(data.g == arm) & (data.t == 0), "id"].unique()
    data = data.loc[~data.id.isin(ids[1:])].copy()
    with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
        result = fit(data)
    assert (2, 0, 1) not in result.diagnostics["catalogue"]
    excluded = next(
        row for row in result.diagnostics["excluded_links"] if row["s"] == 0 and row["t"] == 1
    )
    assert excluded["reason"] == "insufficient_pair_count"
    assert excluded["n_treated" if arm else "n_control"] == 1
    assert result.diagnostics["pair_support"]["minimum_per_arm"] == 20
    assert result.group_time_effects[2, 0]["skip_reason"] == "unsupported_direct_pre_comparison"
    assert result.att == pytest.approx(5)
    changed = data.copy()
    changed.loc[changed.t == 0, "y"] += 1000
    with pytest.warns(UserWarning):
        other = fit(changed)
    assert other.att == pytest.approx(result.att)
    np.testing.assert_allclose(other.vcov, result.vcov, equal_nan=True)


def test_excluding_only_singleton_bridge_withholds_target_and_aggregate():
    data = rotating_panel(windows=((1, 3),))
    ids = data.loc[data.g == 2, "id"].unique()
    data = data.loc[~data.id.isin(ids[1:])]
    with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
        result = fit(data)
    assert result.diagnostics["catalogue"] == []
    cell = result.group_time_effects[2, 3]
    assert cell["skip_reason"] == "unsupported_target"
    assert np.isnan(cell["effect"]) and np.isnan(cell["se"])
    assert np.isnan(result.att) and np.isnan(result.se)
    assert result.n_units == 21


@pytest.mark.parametrize("count", [19, 20, 21])
@pytest.mark.parametrize("arm", [0, 2])
def test_pair_count_threshold_is_inclusive_and_applies_to_each_arm(count, arm):
    data = rotating_panel(windows=((1, 3),), repeats=6)
    ids = data.loc[data.g == arm, "id"].unique()
    data = data.loc[~data.id.isin(ids[count:])]
    if count < 20:
        with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
            result = fit(data)
        assert result.diagnostics["catalogue"] == []
        assert np.isnan(result.att)
    else:
        result = fit(data)
        assert result.diagnostics["catalogue"] == [(2, 1, 3)]
        assert result.group_time_effects[2, 3]["effect"] == pytest.approx(
            data.loc[(data.g == 2) & (data.t == 3), "y"].mean()
            - data.loc[(data.g == 2) & (data.t == 1), "y"].mean()
            - data.loc[(data.g == 0) & (data.t == 3), "y"].mean()
            + data.loc[(data.g == 0) & (data.t == 1), "y"].mean()
        )
    assert result.diagnostics["pair_support"] == {"minimum_per_arm": 20, "minimum_control_ess": 20}


@pytest.mark.parametrize("n_treated", [20, 40, 200])
def test_equal_weight_control_ess_at_twenty_is_retained(n_treated):
    x = np.r_[np.tile([0.0, 1.0], n_treated // 2), np.tile([0.0, 1.0], 10)]
    g = np.r_[np.full(n_treated, 2), np.zeros(20)]
    data = pd.DataFrame(
        {
            "id": np.repeat(np.arange(len(g)), 2),
            "t": np.tile([1, 2], len(g)),
            "g": np.repeat(g, 2),
            "x": np.repeat(x, 2),
        }
    )
    data["y"] = data.t * data.x + 2 * ((data.t == 2) & (data.g == 2))
    result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    assert result.diagnostics["excluded_links"] == []
    assert result.diagnostics["links"][0]["control_ess"] == pytest.approx(20)
    assert result.att == pytest.approx(2)


def test_control_effective_sample_size_excludes_despite_large_raw_arms():
    x = np.r_[np.ones(95), np.zeros(5), np.ones(2), np.zeros(98)]
    g = np.r_[np.full(100, 2), np.zeros(100)]
    data = pd.DataFrame(
        {
            "id": np.repeat(np.arange(200), 2),
            "t": np.tile([1, 2], 200),
            "g": np.repeat(g, 2),
            "x": np.repeat(x, 2),
        }
    )
    data["y"] = data.t * (data.x + (data.g == 2))
    with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
        result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    link = result.diagnostics["excluded_links"][0]
    assert link["n_treated"] == link["n_control"] == 100
    assert link["control_ess"] < 20
    assert link["reason"] == "insufficient_control_ess"
    assert np.isnan(result.att)


def test_mixed_reference_event_row_uses_only_estimated_diagnostics_and_their_weights():
    rows = []
    for g, n in [(0, 30), (3, 20), (5, 20)]:
        for i in range(n):
            for t in (1, 3, 4, 5):
                y = t + i * t / n + (4 * (t >= 3) if g == 5 else 0)
                rows.append((f"{g}-{i}", t, g, y))
    result = fit(pd.DataFrame(rows, columns=["id", "t", "g", "y"]))
    event = result.aggregate("event_study")
    k = np.flatnonzero(event.event_time == -2)[0]
    diagnostic = result.group_time_effects[5, 3]
    assert event.att[k] == pytest.approx(diagnostic["effect"])
    assert event.se[k] == pytest.approx(diagnostic["se"])
    assert event.n[k] == 20
    assert not event.is_reference[k]
    assert event.reference_event_times == (-2, -1)
    assert event.reference_periods == [-1]
    weights = result.get_aggregation_weights_df("event_study").query("label == -2")
    assert weights[["group", "time"]].to_numpy().tolist() == [[5, 3]]
    np.testing.assert_allclose(weights.weight, [1])
    assert result.aggregate("event_study").att[k] == event.att[k]


def test_constituent_weights_explain_simple_and_event_aggregates_without_renormalising():
    result = fit(rotating_panel())
    weights = result.get_aggregation_weights_df()
    assert weights.label.tolist() == ["overall", "overall"]
    np.testing.assert_allclose(weights.weight, [0.5, 0.5])
    assert weights.skip_reason.isna().all()
    assert sum(
        row.weight * result.group_time_effects[row.group, row.time]["effect"]
        for row in weights.itertuples()
    ) == pytest.approx(result.att)
    weights.loc[:, "weight"] = 0
    np.testing.assert_allclose(result.get_aggregation_weights_df().weight, [0.5, 0.5])
    unavailable = fit(rotating_panel(windows=((1, 3),))).get_aggregation_weights_df()
    np.testing.assert_allclose(unavailable.weight, [0.5, 0.5])
    assert unavailable.skip_reason.iloc[0] == "unsupported_target"
    assert pd.isna(unavailable.skip_reason.iloc[1])
    with pytest.raises(ValueError, match="simple.*event_study"):
        result.get_aggregation_weights_df("group")


def test_plain_cell_schema_tables_and_standard_metadata():
    data = rotating_panel().assign(cluster=lambda d: d.id.str.rsplit("-", n=1).str[0])
    data.loc[0, "y"] = np.nan
    with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
        result = fit(data, cluster="cluster")
    expected = {
        "effect",
        "se",
        "t_stat",
        "p_value",
        "conf_int",
        "n_treated",
        "n_control",
        "skip_reason",
    }
    assert all(
        type(cell) is dict and set(cell) == expected for cell in result.group_time_effects.values()
    )
    table = result.to_dataframe()
    assert "effect" in table and "skip_reason" in table
    assert not {"att", "available", "status"} & set(table)
    assert result.groups == [2] and result.time_periods == [0, 1, 2, 3]
    assert result.n_obs == data.y.notna().sum() == len(data) - 1
    assert result.cluster_name == "cluster" and result.n_clusters == data.cluster.nunique()
    assert result.epv_diagnostics is None
    assert not hasattr(result, "aggregation_weights")
    assert "skip_reason" in result.get_aggregation_weights_df()
    assert "available" not in result.get_aggregation_weights_df()
    assert result.to_dict()["n_obs"] == result.n_obs
    unclustered = fit(rotating_panel())
    assert unclustered.cluster_name is None and unclustered.n_clusters is None


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf, True, None, "10"])
def test_invalid_epv_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="epv_threshold"):
        diff_diff.ChainedDiD(epv_threshold=threshold)


def test_low_epv_warns_without_discarding_successful_pairs():
    rng = np.random.default_rng(591)
    covariates = rng.normal(size=(40, 10))
    rows = []
    for g in (0, 2):
        for i in range(40):
            for t in (1, 2, 3):
                rows.append([f"{g}-{i}", t, g, i + t + (2 * (t >= g) if g else 0), *covariates[i]])
    names = [f"x{i}" for i in range(10)]
    data = pd.DataFrame(rows, columns=["id", "t", "g", "y", *names])
    with pytest.warns(UserWarning) as record:
        result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=names)
    # One summary warning per fit, attributed to the caller, naming the weakest pair.
    assert len(record) == 1 and record[0].filename == __file__
    message = str(record[0].message)
    assert message.startswith("Low Events Per Variable (EPV) detected")
    assert "3 of 3 retained pair(s)" in message and "Minimum EPV = 4.0" in message
    assert "cohort g=2, pair (1, 2)" in message and "epv_threshold=10" in message
    assert result.att == pytest.approx(2)
    assert result.diagnostics["excluded_links"] == []
    assert (2, 1) not in result.epv_diagnostics
    for diag in result.epv_diagnostics.values():
        assert diag["epv"] == 4 and diag["n_events"] == 40 and diag["k"] == 10
        assert diag["is_low"] and len(diag["pairs"]) == 3
    estimator = diff_diff.ChainedDiD().set_params(epv_threshold=3)
    other = estimator.fit(data, "y", "id", "t", "g", covariates=names)
    assert not any(d["is_low"] for d in other.epv_diagnostics.values())
    np.testing.assert_allclose(result.vcov, other.vcov)
    assert other.epv_threshold == estimator.get_params()["epv_threshold"] == 3


def test_failed_pair_propensity_preserves_other_links_and_support_reasons():
    data = rotating_panel(repeats=10)
    data["x"] = data.id.str.rsplit("-", n=1).str[-1].astype(int) % 2
    failed_ids = data.loc[data.t == 0, "id"].unique()
    data.loc[data.id.isin(failed_ids), "x"] = 0
    with pytest.warns(
        UserWarning,
        match=r"1 pair\(s\) excluded \(propensity_fit_failed: 1\).*"
        r"Most frequent propensity failure \(1 pair\(s\)\): IPW covariates are rank deficient",
    ):
        result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    failed = next(
        row for row in result.diagnostics["excluded_links"] if (row["s"], row["t"]) == (0, 1)
    )
    assert failed["reason"] == "propensity_fit_failed"
    assert "constant column" in failed["detail"]
    assert result.att == pytest.approx(5)
    assert result.group_time_effects[2, 0]["skip_reason"] == "unsupported_direct_pre_comparison"
    assert (2, 0) not in result.epv_diagnostics
    assert {(p["s"], p["t"]) for p in result.epv_diagnostics[2, 3]["pairs"]} == {(1, 2), (2, 3)}


@pytest.mark.parametrize("infer_string", [False, True])
def test_tables_mark_estimable_cells_missing_on_either_string_inference(infer_string):
    try:
        pd.get_option("future.infer_string")
    except (AttributeError, KeyError):  # OptionError subclasses both (pandas >= 1.3)
        pytest.skip("this pandas has no string-inference option")
    with pd.option_context("future.infer_string", infer_string):
        for windows in (((0, 1), (1, 2), (2, 3)), ((1, 3),)):
            result = fit(rotating_panel(windows=windows))
            cells = [cell["skip_reason"] for cell in result.group_time_effects.values()]
            weights = result.get_aggregation_weights_df("event_study")
            expected = [
                result.group_time_effects[g, t]["skip_reason"]
                for g, t in zip(weights.group, weights.time)
            ]
            for column, reasons in (
                (result.to_dataframe().skip_reason, cells),
                (weights.skip_reason, expected),
            ):
                assert column.isna().tolist() == [reason is None for reason in reasons]
                assert [v for v in column if not pd.isna(v)] == [
                    r for r in reasons if r is not None
                ]
            # Records keep None, which serialises as JSON null.
            records = result.to_dict()["group_time_effects"]
            assert [row["skip_reason"] for row in records] == cells
            assert list(records[0]) == list(result.to_dataframe().columns)
    assert None in cells and "unsupported_target" in cells


def test_summary_reports_fit_counts_overall_row_cells_and_rejected_pairs():
    data = rotating_panel()
    ids = data.loc[(data.g == 2) & (data.t == 0), "id"].unique()
    data = data.loc[~data.id.isin(ids[1:])].copy()
    with pytest.warns(UserWarning, match=r"pair\(s\) excluded"):
        result = fit(data)
    text = result.summary()
    assert "Chained Difference-in-Differences Results (experimental)" in text
    assert f"{'Units:':<30} {result.n_units:>10}" in text
    assert f"{'Observed outcomes:':<30} {result.n_obs:>10}" in text
    rejected = [
        row
        for row in result.diagnostics["excluded_links"]
        if row["reason"] not in ("no_treated_observations", "no_control_observations")
    ]
    assert rejected
    assert f"{'Excluded pairs:':<30} {len(rejected):>10}" in text
    assert f"{'ATT':<15} {result.att:>12.4f} {result.se:>12.4f}" in text
    assert "unsupported_direct_pre_comparison" in text


def test_summary_renders_unavailable_overall_effect():
    result = fit(rotating_panel(windows=((0, 1), (0, 3))))
    assert np.isnan(result.att)
    text = result.summary()
    assert f"{'ATT':<15} {'nan':>12} {'nan':>12}" in text
    assert "unsupported_target" in text


def test_infinite_first_treat_marks_never_treated_units_like_zero():
    data = rotating_panel()
    marked = data.assign(g=np.where(data.g == 0, np.inf, data.g.astype(float)))
    before = marked.copy()
    zero, inf = fit(data.assign(g=data.g.astype(float))), fit(marked)
    pd.testing.assert_frame_equal(marked, before)
    assert list(zero.group_time_effects) == list(inf.group_time_effects)
    for key, cell in zero.group_time_effects.items():
        np.testing.assert_allclose(
            [cell["effect"], cell["se"]],
            [inf.group_time_effects[key]["effect"], inf.group_time_effects[key]["se"]],
            rtol=1e-14,
        )
    np.testing.assert_allclose([zero.att, zero.se], [inf.att, inf.se], rtol=1e-14)
    np.testing.assert_allclose(zero.vcov, inf.vcov, rtol=1e-14, atol=0)


def test_infinite_first_treat_as_cluster_keeps_its_raw_labels():
    data = rotating_panel()
    data = data.assign(g=np.where(data.g == 0, np.inf, data.g.astype(float)))
    result = diff_diff.ChainedDiD(cluster="g").fit(data, "y", "id", "t", "g")
    assert result.n_clusters == 2


def test_negative_infinite_or_missing_first_treat_is_refused():
    data = rotating_panel().assign(g=lambda d: d.g.astype(float))
    for bad in (-np.inf, np.nan):
        broken = data.copy()
        broken.loc[broken.g == 0, "g"] = bad
        with pytest.raises(ValueError):
            fit(broken)


def test_zero_never_treated_marker_is_refused_with_negative_time_labels():
    # Times -3..0: a 0 in first_treat could be an adoption date, so it is refused.
    shifted = rotating_panel().assign(t=lambda d: d.t - 3, g=lambda d: d.g.astype(float) - 3)
    shifted.loc[shifted.g == -3, "g"] = 0.0
    with pytest.raises(ValueError, match="never treated or treated at period 0.*IC-15"):
        fit(shifted)


def test_infinite_marker_fits_negative_labels_like_shifted_positive_ones():
    data = rotating_panel()
    shifted = data.assign(t=data.t - 3, g=np.where(data.g == 0, np.inf, data.g - 3.0))
    base, moved = fit(data), fit(shifted)
    assert moved.groups == [-1.0]
    for (g, t), cell in base.group_time_effects.items():
        other = moved.group_time_effects[g - 3.0, t - 3]
        np.testing.assert_allclose(
            [cell["effect"], cell["se"]], [other["effect"], other["se"]], rtol=1e-12
        )
    np.testing.assert_allclose([base.att, base.se], [moved.att, moved.se], rtol=1e-12)


def test_n_obs_counts_observed_outcomes_in_either_missing_data_layout():
    absent = rotating_panel()
    units = absent[["id", "g"]].drop_duplicates()
    grid = units.merge(pd.DataFrame({"t": range(4)}), how="cross")
    padded = grid.merge(absent, how="left", on=["id", "g", "t"])
    assert len(padded) > len(absent) and padded.y.isna().any()
    a, b = fit(absent), fit(padded)
    assert a.n_obs == b.n_obs == int(absent.y.notna().sum())
    assert a.att == b.att and a.se == b.se


def overflowing_two_date_panel():
    """Finite outcomes and changes whose arm means overflow."""
    arm = np.repeat([2, 0], 40)
    x = np.tile([0.0, 1.0], 40)
    change = 1e307 * (1 + np.tile([0.0, 0.5, 0.25, 0.75], 20))
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(80), 2),
            "t": np.tile([1, 2], 80),
            "g": np.repeat(arm, 2),
            "x": np.repeat(x, 2),
            "y": np.column_stack([np.zeros(80), change]).ravel(),
        }
    )


@pytest.mark.parametrize("covariates", [None, ["x"]])
def test_outcome_overflow_is_a_data_error_with_or_without_covariates(covariates):
    data = overflowing_two_date_panel()
    assert np.isfinite(data.y).all()
    with pytest.raises(ValueError, match="Non-finite outcome moments"):
        diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=covariates)


def test_pair_helper_separates_propensity_failures_from_other_faults():
    from diff_diff.chained_did import _pair_ipw, _PropensityFitError

    treated = np.repeat([True, False], 40)
    x = np.tile([0.0, 1.0], 40)[:, None]
    changes = np.linspace(-1, 2, 80)
    with pytest.raises(_PropensityFitError, match="constant column"):
        _pair_ipw(changes, treated, np.ones((80, 1)))
    with pytest.raises(ValueError, match="Non-finite outcome moments") as caught:
        _pair_ipw(1e307 * (2 + changes), treated, x)
    assert not isinstance(caught.value, _PropensityFitError)
    effect, contributions, info = _pair_ipw(changes, treated, x)
    assert np.isfinite(effect) and info["control_ess"] == pytest.approx(40)
    assert contributions.sum() == pytest.approx(0, abs=1e-12)


def balanced_covariate_panel(repeats=10):
    data = rotating_panel(repeats=repeats)
    data["x"] = data.id.str.rsplit("-", n=1).str[-1].astype(int) % 2
    return data


@pytest.mark.parametrize("action", ["ignore", "always"])
def test_unrelated_warning_category_from_logit_helper_never_excludes_pairs(monkeypatch, action):
    import diff_diff.chained_did as module

    data = balanced_covariate_panel()
    expected = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    real = module.solve_logit

    def noisy(*args, **kwargs):
        warnings.warn("a dependency API is deprecated", DeprecationWarning, stacklevel=2)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "solve_logit", noisy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action, DeprecationWarning)
        result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    assert result.diagnostics["catalogue"] == expected.diagnostics["catalogue"]
    assert not [
        row
        for row in result.diagnostics["excluded_links"]
        if row["reason"] != "no_treated_observations"
    ]
    assert result.att == expected.att and result.se == expected.se
    # The unrelated warning is passed on to the caller's filter, never swallowed.
    passed_on = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert bool(passed_on) == (action == "always")


def test_solver_failure_with_low_epv_stays_local_and_summaries_cover_retained_pairs():
    rng = np.random.default_rng(20261201)
    # Forty units per arm and five predictors: EPV 8 is low, yet control ESS stays above 20.
    data = rotating_panel(repeats=10)
    units = data.drop_duplicates("id").set_index("id")
    covariates = pd.DataFrame(rng.normal(size=(len(units), 5)), index=units.index)
    # Perfect separation on the first covariate, only among units observed at dates 0 and 1.
    first_window = data.loc[data.t == 0, "id"].unique()
    covariates.loc[first_window, 0] = np.where(units.loc[first_window, "g"] > 0, 1.0, -1.0)
    names = [f"x{k}" for k in range(5)]
    for k, name in enumerate(names):
        data[name] = data.id.map(covariates[k])
    with pytest.warns(UserWarning) as record:
        result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=names)
    messages = sorted(str(w.message) for w in record)
    assert len(messages) == 2 and all(w.filename == __file__ for w in record)
    assert messages[0].startswith("ChainedDiD: 1 pair(s) excluded (propensity_fit_failed: 1)")
    assert "did not converge" in messages[0]
    assert "2 of 2 retained pair(s)" in messages[1]
    failed = next(
        row for row in result.diagnostics["excluded_links"] if (row["s"], row["t"]) == (0, 1)
    )
    assert failed["reason"] == "propensity_fit_failed"
    assert "did not converge" in failed["detail"]
    assert failed["epv"]["is_low"] and failed["epv"]["epv"] == pytest.approx(8)
    assert result.diagnostics["catalogue"] == [(2, 1, 2), (2, 2, 3)]
    assert result.group_time_effects[2, 0]["skip_reason"] == "unsupported_direct_pre_comparison"
    for t in (2, 3):
        cell = result.group_time_effects[2, t]
        assert cell["skip_reason"] is None and np.isfinite([cell["effect"], cell["se"]]).all()
        assert all(pair["is_low"] for pair in result.epv_diagnostics[2, t]["pairs"])
    assert {(p["s"], p["t"]) for p in result.epv_diagnostics[2, 3]["pairs"]} == {(1, 2), (2, 3)}
    assert np.isfinite(result.att) and np.isfinite(result.se)


def test_to_dict_is_detached_from_the_fitted_results():
    data = balanced_covariate_panel()
    result = diff_diff.ChainedDiD().fit(data, "y", "id", "t", "g", covariates=["x"])
    assert result.epv_diagnostics, "a covariate fit must report per-cell EPV"
    first = next(iter(result.epv_diagnostics))
    epv = result.epv_diagnostics[first]["pairs"][0]["epv"]
    links = len(result.diagnostics["links"])
    snapshot = result.to_dict()
    snapshot["diagnostics"]["gmm_weighting"] = "changed"
    snapshot["diagnostics"]["links"].clear()
    snapshot["diagnostics"]["links"].append({"changed": True})
    snapshot["epv_diagnostics"][0]["pairs"][0]["epv"] = -1.0
    snapshot["group_time_effects"][0]["effect"] = -1.0
    snapshot["groups"].append("changed")
    assert result.diagnostics["gmm_weighting"] == "identity"
    assert len(result.diagnostics["links"]) == links
    assert result.epv_diagnostics[first]["pairs"][0]["epv"] == epv
    assert result.groups == [2] and result.to_dict()["diagnostics"]["gmm_weighting"] == "identity"


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_nullable_missing_outcomes_fit_like_float_nan(dtype):
    data = rotating_panel()
    data["y"] = data.y.round()
    expected = fit(data)
    nullable = fit(data.assign(y=data.y.astype(dtype)))
    assert nullable.att == expected.att and nullable.se == expected.se
    np.testing.assert_array_equal(nullable.vcov, expected.vcov)


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_outcomes_are_refused_in_either_float_dtype(dtype, bad):
    data = rotating_panel()
    data.loc[0, "y"] = bad
    with pytest.raises(ValueError, match="nfinite"):
        fit(data.assign(y=data.y.astype(dtype)))


def test_non_numeric_outcome_is_a_type_error():
    data = rotating_panel()
    with pytest.raises(TypeError, match="ChainedDiD: outcome column 'y'"):
        fit(data.assign(y=data.y.astype(str)))


@pytest.mark.parametrize("column", ["t", "g"])
def test_fractional_dates_are_refused(column):
    data = rotating_panel().assign(t=lambda d: d.t / 10, g=lambda d: d.g / 10)
    with pytest.raises(ValueError, match=f"'{column}' holds .* must be whole numbers"):
        fit(data if column == "t" else data.assign(t=rotating_panel().t))
