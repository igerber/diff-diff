"""Standard errors of ``ChaisemartinDHaultfoeuille`` for effects that include a
group (survey: a PSU) alone in its cohort (issue #1155): the score of a group is
the estimate minus the estimate without it.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import hadamard

from diff_diff import SurveyDesign, compute_honest_did
from tests.conftest import assert_nan_inference
from tests.test_dcdh_few_groups import _coverage, _fit, _panel, _withheld

# Every horizon up to 2 and both placebo lags include the lone 0001111 group.
LATE = {"0011111": 5, "0001111": 1, "0000111": 3, "0000000": 6}


def _effects(r):
    """{name: (estimate, standard error)} over all tables of a fit."""
    out = {"headline": (r.att, r.se)}
    if r.event_study_effects is None or len(r.event_study_effects) < 2:
        for side in ("joiners", "leavers"):
            out[side] = (getattr(r, f"{side}_att"), getattr(r, f"{side}_se"))
    tables = {
        "horizon": r.event_study_effects,
        "lag": r.placebo_event_study,
        "normalized": r.normalized_effects,
        "cumulated": r.linear_trends_effects,
    }
    for path, rows in (r.path_effects or {}).items():
        tables["path", path] = rows["horizons"]
    for name in ("path_placebo_event_study", "path_cumulated_event_study"):
        for path, rows in (getattr(r, name) or {}).items():
            tables[name, path] = rows
    for name, rows in tables.items():
        out.update({(name, h): (x["effect"], x["se"]) for h, x in (rows or {}).items()})
    return {k: v for k, v in out.items() if np.isfinite(v[0])}


def _scores(data, unit, effects, *args, **kwargs):
    """{name: estimate minus the estimate of a new fit without each unit}."""
    without = [
        _effects(_fit(data[data[unit] != u], *args, **kwargs)[0]) for u in np.unique(data[unit])
    ]
    missing = (np.nan, np.nan)
    return {
        name: np.array([effect - refit.get(name, missing)[0] for refit in without])
        for name, (effect, _) in effects.items()
    }


# --- by hand -----------------------------------------------------------------


@pytest.mark.parametrize("psu", [None, "own", "pairs"])
def test_one_group_that_switches_off(psu):
    """Four groups switch on, one switches off: ``DID_1`` is the mean over the
    five of the change against the comparison groups with the same baseline."""
    data = _panel({"00111": 4, "11000": 1, "00000": 5, "11111": 4})
    y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
    change = y[:, 2] - y[:, 1]
    unit = np.arange(14)
    if psu == "pairs":  # the lone group has its PSU for itself
        unit = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 6, 6, 7, 7])

    def estimate(change, kept):
        on, off, never, always = (
            np.array([g for g in part if kept[g]], dtype=int)
            for part in (range(4), [4], range(5, 10), range(10, 14))
        )
        gains = [change[g] - change[never].mean() for g in on]
        gains += [change[always].mean() - change[g] for g in off]
        return np.mean(gains)

    def scores(change):
        everyone = estimate(change, np.ones(14, dtype=bool))
        return np.array([everyone - estimate(change, unit != u) for u in np.unique(unit)])

    # The design's variance of the scores' unit totals.
    n = unit.max() + 1
    form = np.eye(n) if psu is None else n / (n - 1) * (np.eye(n) - 1 / n)
    se = np.sqrt(scores(change) @ form @ scores(change))
    # Equal and independent shocks to the groups, with "pairs" to the PSUs too.
    shocks = np.eye(14)
    if psu == "pairs":
        shocks = np.hstack([shocks, (unit[:, None] == np.arange(n)).astype(float)])
    by_shock = np.array([scores(shock) for shock in shocks.T]).T
    q = form @ by_shock @ by_shock.T
    df = np.trace(q) ** 2 / np.trace(q @ q)
    if psu:
        df = min(df, n - 1)
    data["psu"] = unit[data["group"]]
    kwargs = {"survey_design": SurveyDesign(weights="pw", psu="psu")} if psu else {}
    r, messages = _fit(data, 1, {"drop_larger_lower": False}, **kwargs)
    assert not _withheld(messages)
    row = r.event_study_effects[1]
    assert row["effect"] == pytest.approx(estimate(change, np.ones(14, dtype=bool)))
    assert row["se"] == pytest.approx(se, rel=1e-9)
    assert r.event_study_df[1] == pytest.approx(df, rel=1e-9)
    half = stats.t.ppf(0.975, df) * se
    np.testing.assert_allclose(row["conf_int"], [row["effect"] - half, row["effect"] + half])
    assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["effect"] / se), df))
    assert "inference_note" not in row


# --- against new fits without each group --------------------------------------

EARLIER = {"0" + path: n for path, n in LATE.items()}  # trends use one more period
CASES = {
    "plain": (LATE, {}, {}),
    "covariates": (LATE, {}, {"covariates": ["x", "z"]}),
    "trends_linear": (EARLIER, {}, {"trends_linear": True}),
    "state sets": (LATE, {}, {"trends_nonparam": "state"}),
    "path": (LATE, {"by_path": 1}, {}),
    "path and trends": (EARLIER, {"by_path": 1}, {"trends_linear": True}),
    "path and covariates": (LATE, {"by_path": 1}, {"covariates": ["x", "z"]}),
    "attrition": (LATE, {}, {}),
    "off and on": (
        {**LATE, "1111100": 1, "1110000": 2, "1111111": 3},
        {"drop_larger_lower": False},
        {},
    ),
}


@pytest.mark.parametrize("L_max", [None, 2])
@pytest.mark.parametrize("case", CASES)
def test_standard_errors_equal_those_from_new_fits(case, L_max):
    """All tables, with one deletion of each group through the public API."""
    paths, est, kwargs = CASES[case]
    if L_max is None and case not in ("plain", "attrition", "off and on"):
        pytest.skip("needs L_max")
    data = _panel(paths, seed=4)
    data["state"] = data["group"] % 2
    rng = np.random.default_rng(5)
    data["x"] = rng.normal(size=len(data))
    # One comparison group identifies the slope of z: no fit without it has z.
    data["z"] = np.where(data["group"] == 10, rng.normal(size=len(data)), 0.0)
    if case == "attrition":  # a switcher and two comparison groups leave
        data = data[~data["group"].isin([1, 9, 12]) | (data["period"] < 4)]
    est = {"placebo": L_max is not None, **est}
    r, messages = _fit(data, L_max, est, **kwargs)
    effects = _effects(r)
    scores = _scores(data, "group", effects, L_max, est, **kwargs)
    for name, (_, se) in effects.items():
        assert se == pytest.approx(np.sqrt(np.sum(scores[name] ** 2)), rel=1e-8), name
    assert not _withheld(messages)
    assert len(effects) >= (2 if L_max is None else 6)


def _survey_design(name, psu, stratum):
    """Columns, ``SurveyDesign`` arguments, and the variance of PSU scores. The
    eight PSUs lie in four strata with two each."""
    p = np.arange(8)
    columns = {}
    if name in ("psu", "fpc", "strata", "strata and fpc"):
        size = np.array([5.0, 3.0, 9.0, 4.0])
        design = {"psu": "psu"}
        blocks = [p]
        if "strata" in name:
            design["strata"], blocks = "stratum", [p[stratum == h] for h in range(4)]
        if "fpc" in name:
            design["fpc"] = "fpc"
            columns["fpc"] = size[stratum[psu]] if "strata" in name else np.full(len(psu), 20.0)

        def variance(score):
            total = 0.0
            for h, block in enumerate(blocks):
                n = len(block)
                population = size[h] if len(blocks) > 1 else 20.0
                rate = 1 - n / population if "fpc" in name else 1.0
                total += rate * n * score[block].var(ddof=1)
            return total

        return columns, design, variance
    h8, design = hadamard(8), {"replicate_method": name, "combined_weights": True}
    if name == "JK1":
        factors, scale = 8 / 7 * (1 - np.eye(8)), 7 / 8
    elif name == "JKn":
        factors = np.where(stratum[:, None] == stratum, 2.0, 1.0) * (1 - np.eye(8))
        scale, design["replicate_strata"] = 0.5, stratum.tolist()
    elif name == "SDR":
        # With the mirror image of each replicate, so that they have the total weight
        # of the sample on average.
        step = 2**-1.5 * (h8[p] - h8[(p + 1) % 8])
        factors, scale = 1 + np.hstack([step, -step]), 0.25
    else:
        rho = 0.5 if name == "Fay" else 0.0
        factors = 1 + (1 - rho) * np.where(p % 2, -1, 1)[:, None] * h8[stratum + 1]
        scale = 1 / 8 / (1 - rho) ** 2
        if name == "Fay":
            design["fay_rho"] = rho
    for k in range(factors.shape[1]):
        columns[f"rep{k}"] = factors[psu, k]
    design["replicate_weights"] = list(columns)
    centered = factors - factors.mean(axis=1, keepdims=True)
    return columns, design, lambda score: scale * ((centered.T @ score) ** 2).sum()


@pytest.mark.parametrize("covariates", [None, ["x"]])
@pytest.mark.parametrize(
    "name", ["psu", "fpc", "strata", "strata and fpc", "JK1", "JKn", "BRR", "Fay", "SDR"]
)
def test_survey_standard_errors_equal_those_from_new_fits(name, covariates):
    """PSUs of two groups each, of different cohorts, and up to three weighted
    rows per group and period. The scores are those of new fits without each
    PSU, and their variance is the design's."""
    rng = np.random.default_rng(8)
    data = _panel({"0011111": 5, "0001111": 1, "0000111": 3, "0000000": 7}, seed=8)
    data = data.loc[data.index.repeat(rng.integers(1, 4, len(data)))].reset_index(drop=True)
    data["outcome"] += rng.normal(size=len(data))
    data["x"], data["pw"] = rng.normal(size=len(data)), rng.uniform(0.5, 3, len(data))
    data["psu"] = (np.arange(16) % 8)[data["group"]]
    stratum = np.arange(8) // 2
    data["stratum"] = stratum[data["psu"]]
    columns, design, variance = _survey_design(name, data["psu"].to_numpy(), stratum)
    if "replicate_weights" in design:
        columns = {k: v * data["pw"] for k, v in columns.items()}
    data = pd.concat([data, pd.DataFrame(columns, index=data.index)], axis=1)
    r, messages = _fit(
        data, 2, survey_design=SurveyDesign(weights="pw", **design), covariates=covariates
    )
    assert not _withheld(messages)
    effects = _effects(r)
    plain = SurveyDesign(weights="pw", psu="psu")
    scores = _scores(data, "psu", effects, 2, survey_design=plain, covariates=covariates)
    assert len(effects) >= 6
    for effect, (_, se) in effects.items():
        assert se == pytest.approx(np.sqrt(variance(scores[effect])), rel=1e-8), effect


@pytest.mark.parametrize("ratio", [1e-5, 1e-11])
@pytest.mark.parametrize("second", [False, True])
def test_slope_that_almost_only_one_group_identifies(ratio, second):
    """Without that comparison group the slope is still estimated, from much
    smaller differences, and the estimate moves by thousands or more."""
    data = _panel(LATE, seed=4)
    x, z = np.random.default_rng(7).normal(size=(2, len(data)))
    data["x"] = np.where(data["group"] == 10, x, ratio * x) + 0.005 * data["treatment"]
    data["z"] = z + data["x"]
    covariates = ["x", "z"][: 1 + second]
    r, _ = _fit(data, covariates=covariates)
    effects = _effects(r)
    scores = _scores(data, "group", effects, covariates=covariates)
    assert effects["headline"][1] > 1e-4 / ratio
    for name, (_, se) in effects.items():
        assert se == pytest.approx(np.sqrt(np.sum(scores[name] ** 2)), rel=1e-4), name
    assert r.event_study_df[1] == pytest.approx(1.0, abs=1e-3)  # one group decides


def test_slope_that_only_one_group_identifies():
    """Without that group the covariate is constant before the switches, so the
    effects, which depend on its slope, cannot be estimated."""
    data = _panel(LATE, seed=4)
    x = np.random.default_rng(7).normal(size=len(data))
    data["x"] = np.where(data["group"] == 10, x, 0.0) + data["treatment"]
    r, messages = _fit(data, covariates=["x"])
    assert np.isfinite(r.att) and np.isnan(r.se)
    assert _withheld(messages) and "too little is left" in r.inference_notes["horizon 1"]


@pytest.mark.parametrize("small", [1e-10, 1e-17])
@pytest.mark.parametrize("same_cohort", [False, True])
def test_doses_of_very_different_size(small, same_cohort):
    """Without the group with the large dose, only tiny doses are left."""
    lone, pair = ("000011", "001111") if same_cohort else ("0001111", "0011111")
    data = _panel({pair: 1 + same_cohort, lone: 1, "0" * len(lone): 5})
    data["treatment"] = data["treatment"].astype(float)
    tiny = data["group"].isin([1, 2] if same_cohort else [1])
    data.loc[tiny, "treatment"] *= small
    est = {"placebo": False}
    r, messages = _fit(data, est=est)
    assert not _withheld(messages)
    effects = _effects(r)
    scores = _scores(data, "group", effects, est=est)
    for name, (_, se) in effects.items():
        assert se == pytest.approx(np.sqrt(np.sum(scores[name] ** 2)), rel=1e-8), name


@pytest.mark.parametrize("unit", [1e-80, 1e100])
def test_unit_of_the_dose(unit):
    data = _panel(LATE)
    a, _ = _fit(data)
    b, messages = _fit(data.assign(treatment=data["treatment"] * unit))
    assert not _withheld(messages)
    assert b.se * unit == pytest.approx(a.se) and b.p_value == pytest.approx(a.p_value)
    for h, row in a.normalized_effects.items():
        other = b.normalized_effects[h]
        assert other["se"] * unit == pytest.approx(row["se"])
        assert other["p_value"] == pytest.approx(row["p_value"])


@pytest.mark.parametrize("census", [False, True])
def test_psu_observed_with_certainty(census):
    """Nothing is left without the only comparison PSU. It is alone in a stratum
    that is fully observed, so it adds no variance and need not be left out."""
    data = _panel({"0011": 6, "0000": 1})
    never = data["group"] == 6
    data = data.assign(stratum=never.astype(int), fpc=np.where(never, 1.0, 6.0 if census else 12.0))
    design = SurveyDesign(weights="pw", psu="group", strata="stratum", fpc="fpc")
    r, messages = _fit(data, 1, survey_design=design)
    row = r.event_study_effects[1]
    y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
    change = (y[:, 2] - y[:, 1])[:6]
    if census:
        assert row["se"] == 0.0 and np.isnan([row["p_value"], *row["conf_int"]]).all()
        return
    assert not _withheld(messages)
    # Leaving out adopter i moves the mean by (change[i] - mean) / 5.
    assert row["se"] == pytest.approx(np.sqrt(0.5 * 6 / 5 * change.var(ddof=1) * 5 / 25))
    assert np.isfinite(row["conf_int"]).all()


@pytest.mark.parametrize("L_max", [None, 2])
def test_census_of_one_psu_per_arm(L_max):
    """The design has no variance, although no PSU can be left out."""
    data = _panel({"0011": 4, "0000": 4})
    data = data.assign(psu=(data["group"] > 3).astype(int), fpc=2.0)
    design = SurveyDesign(weights="pw", psu="psu", fpc="fpc")
    r, messages = _fit(data, L_max, survey_design=design)
    assert r.se == 0.0 and np.isnan([r.p_value, *r.conf_int]).all()
    assert not _withheld(messages)


@pytest.mark.parametrize("L_max", [None, 2])
def test_census_of_one_group_per_arm(L_max):
    data = _panel({"00111": 1, "00000": 1}).assign(fpc=2.0)
    r, messages = _fit(
        data, L_max, survey_design=SurveyDesign(weights="pw", psu="group", fpc="fpc")
    )
    rows = [r.event_study_effects[1]]
    if L_max:
        rows += [
            r.event_study_effects[2],
            r.placebo_event_study[-1],
            *r.normalized_effects.values(),
        ]
    assert r.se == 0.0 and np.isnan([r.p_value, *r.conf_int]).all()
    for row in rows:
        assert row["se"] == 0.0 and np.isnan([row["p_value"], *row["conf_int"]]).all()
    assert not _withheld(messages)


def test_no_bootstrap_warning_about_a_replaced_standard_error():
    """The other warnings of the bootstrap stay."""
    est = {"n_bootstrap": 49, "seed": 1}
    r, messages = _fit(_panel({"00111": 1, "00011": 1, "00000": 2}), 2, est, trends_linear=True)
    r2, messages2 = _fit(_panel({"0011": 1, "0001": 1, "0000": 2}), 1, {**est, "by_path": 1})
    assert r.event_study_effects[1]["se"] > 0 and r2.event_study_effects[1]["se"] > 0
    assert not [m for m in messages + messages2 if m.startswith("Bootstrap SE is")]
    equal = _panel({"0011": 4, "0000": 4})
    equal["outcome"] = equal["treatment"].astype(float)
    r, messages = _fit(equal, 1, est)
    assert_nan_inference(r.event_study_effects[1])
    assert any("in dCDH l=1 bootstrap" in m for m in messages)


@pytest.mark.parametrize("n_bootstrap", [0, 999])
def test_psu_change_of_a_group_with_a_unique_first_treatment(n_bootstrap):
    """Only DID_M uses the group that starts treated. It is in two PSUs, so none
    can be left out, whatever the order of the rows."""
    data = _panel({"0011": 6, "0000": 4, "1110": 1})
    data["psu"] = data["group"].where((data["group"] < 10) | (data["period"] < 2), 0)
    est = {"n_bootstrap": n_bootstrap, "seed": 1}
    design = SurveyDesign(weights="pw", psu="psu")
    a, b = (
        _fit(data.sample(frac=1, random_state=k), None, est, survey_design=design)[0]
        for k in (0, 1)
    )
    assert a.se == pytest.approx(b.se, rel=1e-10 if not n_bootstrap else 0.15) and a.se > 0
    assert "PSUs change within groups" in a.inference_notes["DID_-"]


def test_equal_scores_in_every_sampled_stratum():
    """Three adopters with the same change are one stratum, all others a census.
    Nothing varies, so the rounding error must not become a standard error."""
    data = _panel({"00111": 3, "00011": 1, "00000": 4})
    change = np.array([3, 3, 3, 1, 0, 0, 0, 0])[data["group"]]
    late = data["group"] > 2
    data = data.assign(outcome=change * data["treatment"], stratum=late.astype(int))
    data["fpc"] = np.where(late, 5.0, 30.0)
    design = SurveyDesign(weights="pw", psu="group", strata="stratum", fpc="fpc")
    r, messages = _fit(data, 1, survey_design=design)
    assert r.event_study_effects[1]["effect"] == pytest.approx(2.5)
    assert_nan_inference(r.event_study_effects[1])
    assert "rounding error" in _withheld(messages)[0]
    assert "rounding error" in r.inference_notes["horizon 1"]


@pytest.mark.parametrize("seed", [10, 21, 1961, 2690, 2767, 0, 1, 2, 3, 4])
def test_binary_outcomes_in_strata(seed):
    """0/1 outcomes tie often. In the first five panels the scores are equal
    within each stratum, which once gave standard errors of 1e-9 to 1e-17."""
    rng = np.random.default_rng(seed)
    data = _panel({"00111": 3, "00011": 1, "00000": 6})
    data["outcome"] = (rng.random(len(data)) < rng.choice([0.1, 0.3, 0.9])).astype(float)
    stratum = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
    data["stratum"] = stratum[data["group"]]
    design = SurveyDesign(weights="pw", psu="group", strata="stratum")
    r, messages = _fit(data, 1, survey_design=design)
    row = r.event_study_effects[1]
    score = _scores(data, "group", {("horizon", 1): (row["effect"], 0)}, 1)["horizon", 1]
    parts = [score[stratum == h] for h in range(4)]
    variance = sum(len(x) * np.var(x, ddof=1) for x in parts)
    if seed < 5:
        assert row["se"] == pytest.approx(np.sqrt(variance)) and row["se"] > 0.01
        return
    assert variance < 1e-25
    assert_nan_inference(row)
    assert "rounding error" in _withheld(messages)[0]


@pytest.mark.parametrize("scale", [1.0, 1e6, 1e32])
def test_equal_scores_with_replicate_weights_of_any_scale(scale):
    """The replicates only move weight between four groups with equal scores."""
    data = _panel({"00111": 4, "00011": 1, "00000": 4})
    y = np.random.default_rng(1).normal(size=len(data)).round(1)
    data["outcome"] = np.where(data["group"] < 4, y[data["period"]], y)
    for j in range(4):
        data[f"r{j}"] = np.where(data["group"] == j, 0.0, np.where(data["group"] < 4, 4 / 3, 1.0))
    design = SurveyDesign(
        weights="pw",
        replicate_weights=[f"r{j}" for j in range(4)],
        replicate_method="JK1",
        replicate_scale=scale,
        combined_weights=True,
    )
    r, messages = _fit(data, 1, survey_design=design)
    assert_nan_inference(r.event_study_effects[1])
    assert "rounding error" in _withheld(messages)[0]


@pytest.mark.parametrize("n_bootstrap", [0, 49])
def test_normalized_effect_is_withheld_with_its_horizon(n_bootstrap):
    """Without noise the horizon does not vary; its division by the dose would."""
    data = _panel({"00111": 4, "00022": 1, "00000": 5})
    data["outcome"] = (data["treatment"] > 0).astype(float)
    r, messages = _fit(data, 1, {"n_bootstrap": n_bootstrap, "seed": 1})
    assert r.normalized_effects[1]["effect"] == pytest.approx(5 / 6)
    for row in (r.event_study_effects[1], r.normalized_effects[1]):
        assert_nan_inference(row)
        assert "rounding error" in row["inference_note"]
    assert len(_withheld(messages)) == 1


def test_bootstrap_distribution_is_none_without_a_headline_of_its_own():
    """As documented: with ``L_max=1``, and when no ``DID_M`` is reported."""
    est = {"n_bootstrap": 19, "seed": 1}
    data = _panel({"00111": 1, "00011": 2, "00000": 4})
    r, _ = _fit(data, 1, est)
    assert r.event_study_effects[1]["se"] > 0
    assert r.bootstrap_results.bootstrap_distribution is None
    r, _ = _fit(_panel({"000222": 1, "000022": 2, "000000": 4}), 2, est, trends_linear=True)
    assert r.event_study_effects[1]["se"] > 0
    assert r.bootstrap_results.bootstrap_distribution is None


@pytest.mark.parametrize("covariates", [None, ["x"]])
def test_degrees_of_freedom_with_many_baselines(covariates):
    """The variance of ``DID_1`` over several baselines, from its definition."""
    paths = [[b] * 4 for b in range(2) for _ in range(3)]
    paths += [[b] * s + [b + 1] * (4 - s) for b in range(2) for s in (2, 3)]
    treatment = np.array(paths, dtype=float)
    group, period = np.indices(treatment.shape)
    data = pd.DataFrame({"group": group.ravel(), "period": period.ravel()})
    data["treatment"] = treatment.ravel()
    data["outcome"], data["x"] = np.random.default_rng(3).normal(size=(2, len(data)))
    r, _ = _fit(data, 1, covariates=covariates)
    # The score is linear in the outcomes: one column per outcome cell.
    groups = np.unique(data["group"])

    def score(cell):
        shock = data.assign(outcome=1.0 * (np.arange(len(data)) == cell))
        fits = [shock] + [shock[shock["group"] != g] for g in groups]
        effects = [
            _fit(x, 1, {"placebo": False}, covariates=covariates)[0].event_study_effects[1]
            for x in fits
        ]
        return [effects[0]["effect"] - x["effect"] for x in effects[1:]]

    a = np.array([score(cell) for cell in range(len(data))]).T
    q = a @ a.T
    assert r.event_study_df[1] == pytest.approx(np.trace(q) ** 2 / np.trace(q @ q), rel=1e-8)


def test_covariate_warning_when_psus_change_within_groups():
    """There no PSU is left out, so the slopes count as known for every effect."""
    data = _panel({"00111": 20, "00011": 1, "00000": 20})
    data["x"] = np.random.default_rng(1).normal(size=len(data))
    data["psu"] = 2 * data["group"] + (data["period"] > 2)
    design = SurveyDesign(weights="pw", psu="psu")
    r, messages = _fit(data, 1, covariates=["x"], survey_design=design)
    assert r.event_study_effects[1]["se"] > 0 and not _withheld(messages)
    (message,) = [m for m in messages if "omit their estimation uncertainty" in m]
    assert "only group of a cohort (unless survey PSUs change within groups)" in message


def test_cumulated_effect_whose_first_horizon_has_other_controls():
    """Group 2 leaves before the second horizon, where only group 3 is left to
    compare group 0 with. Without group 3 the cumulated effect loses group 0 and falls
    from 2 to 0, while horizon 1 does not move: a zero variance of its own, which
    must not withhold that of the cumulated effect."""
    data = _panel({"0011": 1, "1100": 1, "0000": 2, "1111": 2})
    data["outcome"] = np.where(data["group"] == 0, 2.0 * np.maximum(data["period"] - 1, 0), 0.0)
    data = data[(data["group"] != 2) | (data["period"] < 3)]
    # The switchers are a census, the four comparison groups half of theirs.
    data["stratum"] = (data["group"] > 1).astype(int)
    data["fpc"] = np.where(data["group"] > 1, 8.0, 2.0)
    design = SurveyDesign(weights="pw", psu="group", strata="stratum", fpc="fpc")
    r, messages = _fit(data, 2, survey_design=design, trends_linear=True)
    row = r.linear_trends_effects[2]
    assert np.isnan(r.event_study_effects[1]["se"])
    assert row["effect"] == pytest.approx(2.0)
    # 0.5 * 4/3 * the squares of (0, 2, 0, 0) around their mean
    assert row["se"] == pytest.approx(np.sqrt(2.0))
    assert np.isfinite([row["p_value"], *row["conf_int"]]).all()
    assert "inference_note" not in row
    assert not any("the cumulated effect at horizon 2" in m for m in _withheld(messages))


# --- bootstrap, no estimate without a group, other effects ----------------------


def test_bootstrap_draws_use_the_same_scores():
    data = _panel(LATE)
    analytical, _ = _fit(data)
    r, messages = _fit(data, est={"n_bootstrap": 1999, "seed": 1})
    assert not _withheld(messages)
    expected = _effects(analytical)
    for name, (_, se) in _effects(r).items():
        assert se == pytest.approx(expected[name][1], rel=0.08), name
        assert se != expected[name][1], name
    boot = r.bootstrap_results
    assert boot.overall_se == r.se and boot.overall_ci == r.conf_int
    assert np.std(boot.bootstrap_distribution, ddof=1) == pytest.approx(r.se)
    assert np.mean(boot.bootstrap_distribution) == pytest.approx(r.att, abs=0.1 * r.se)
    assert r.event_study_df == pytest.approx(analytical.event_study_df)
    assert "cband_conf_int" in r.event_study_effects[1]
    again, _ = _fit(data, est={"n_bootstrap": 1999, "seed": 1})
    assert _effects(again) == _effects(r)


def test_only_effects_with_a_lone_group_change():
    """The lone switcher leaves before horizon 2, which keeps the difference of
    two means with the usual variance."""
    data = _panel({"001111": 6, "110000": 1, "000000": 5, "111111": 4})
    data = data[(data["group"] != 6) | (data["period"] < 3)]
    r, messages = _fit(data, est={"drop_larger_lower": False})
    assert not _withheld(messages)
    y = data.pivot(index="group", columns="period", values="outcome").to_numpy()
    change = y[:, 3] - y[:, 1]
    sides = change[:6], change[7:12]
    row = r.event_study_effects[2]
    assert row["effect"] == pytest.approx(sides[0].mean() - sides[1].mean())
    assert row["se"] == pytest.approx(np.sqrt(sum(x.var(ddof=1) / len(x) for x in sides)))
    assert r.event_study_effects[1]["se"] > 0


def test_no_estimate_without_the_only_leaver():
    """``DID_-`` and the horizon differ: the groups that switch on remain."""
    data = _panel({"00111": 6, "11000": 1, "00000": 5, "11111": 4})
    r, messages = _fit(data, None, {"drop_larger_lower": False})
    assert r.se > 0 and r.joiners_se > 0
    assert np.isfinite(r.leavers_att)
    assert_nan_inference(
        {
            "se": r.leavers_se,
            "t_stat": r.leavers_t_stat,
            "p_value": r.leavers_p_value,
            "conf_int": r.leavers_conf_int,
        }
    )
    (message,) = _withheld(messages)
    assert message.startswith("No standard error for DID_-. A group is the only one")


def test_honest_did_runs_with_a_lone_group():
    honest = compute_honest_did(_fit(_panel(LATE))[0])
    assert np.isfinite([honest.ci_lb, honest.ci_ub]).all() and honest.ci_lb < honest.ci_ub


# --- coverage ------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    "paths, est",
    [
        ({"0111": 1, "0011": 1, "0000": 8}, {}),
        ({"0111": 1, "0011": 6, "0000": 1, "1111": 2, "1100": 4}, {}),
        ({"0" * f + "1" * (13 - f): 1 for f in range(2, 13)} | {"0" * 13: 9}, {}),
        (
            {"0" * f + "1" * (13 - f): 1 for f in range(2, 13)} | {"0" * 13: 9},
            {"n_bootstrap": 99, "seed": 1},
        ),
    ],
    ids=["two lone switchers", "lone switcher and control", "11 dates", "with a bootstrap"],
)
def test_intervals_cover_with_lone_groups(paths, est):
    """400 draws: the simulation error of 0.95 is 0.011."""
    L_max = 2 if est else 1
    pointwise, band = _coverage(paths, 400, L_max, {"drop_larger_lower": False, **est})
    assert pointwise > 0.92 and (not est or band > 0.92)


@pytest.mark.parametrize("trends_linear", [False, True])
def test_equal_bootstrap_draws_give_no_inference(trends_linear):
    """Three draws can be the same number, whose spread is rounding error."""
    data = _panel({"0011": 1, "1100": 1, "0000": 2, "1111": 2})
    data["outcome"] = np.where(data["group"] == 0, 2.0 * np.maximum(data["period"] - 1, 0), 0.0)
    data = data[(data["group"] != 2) | (data["period"] < 3)]
    data["stratum"] = (data["group"] > 1).astype(int)
    data["fpc"] = np.where(data["group"] > 1, 8.0, 2.0)
    design = SurveyDesign(weights="pw", psu="group", strata="stratum", fpc="fpc")
    options = dict(survey_design=design, trends_linear=trends_linear)
    est = {"n_bootstrap": 3, "seed": 14}
    r, messages = _fit(data, 2, est=est, **options)
    usual, _ = _fit(data, 2, est={"n_bootstrap": 999, "seed": 14}, **options)
    for table in (
        "event_study_effects",
        "linear_trends_effects" if trends_linear else "normalized_effects",
    ):
        row = getattr(r, table)[2]
        assert np.isfinite(row["effect"])
        assert np.isnan([row["se"], row["t_stat"], row["p_value"], *row["conf_int"]]).all()
        assert getattr(usual, table)[2]["se"] > 0.1
    equal = [m for m in messages if "All bootstrap draws of" in m]
    assert any("horizon 2" in m for m in equal)
    assert not trends_linear or any("cumulated effect at horizon 2" in m for m in equal)
