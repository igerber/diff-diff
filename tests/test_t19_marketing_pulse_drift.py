"""Drift detection for Tutorial 19 (`docs/tutorials/19_dcdh_marketing_pulse.ipynb`).

The tutorial narrative quotes seed-specific numbers (overall_att, joiners,
leavers, event-study horizons, placebos). If library numerics drift
(estimator changes, RNG path changes, BLAS path changes), the prose can
go stale silently while `pytest --nbmake` still passes - it only checks
that the cells execute without error.

These asserts re-derive the same numbers using the locked DGP and seed
the notebook uses, then check them against the tolerance bands quoted in
the tutorial markdown. If a future change moves any number outside its
band, this test fails and a maintainer is forced to either update the
prose or investigate the methodology shift before merge.

Tests that read the notebook itself (its calls and quoted text) skip when it
is not available, so they are kept separate from the numerical checks.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from diff_diff import DCDH, generate_reversible_did_data
from tests._tutorial_drift import _read_notebook, assert_quotes_in_rendered, notebook_calls

# Locked DGP parameters (must stay in sync with the notebook)
MAIN_SEED = 46
N_GROUPS = 60
N_PERIODS = 8
TREATMENT_EFFECT = 12.0
EFFECT_SD = 1.5
N_BOOTSTRAP = 999
NB = "docs/tutorials/19_dcdh_marketing_pulse.ipynb"


@pytest.fixture(scope="module")
def panel():
    raw = generate_reversible_did_data(
        n_groups=N_GROUPS,
        n_periods=N_PERIODS,
        pattern="single_switch",
        initial_treat_frac=0.4,
        treatment_effect=TREATMENT_EFFECT,
        heterogeneous_effects=True,
        effect_sd=EFFECT_SD,
        group_fe_sd=8.0,
        time_trend=0.5,
        noise_sd=2.0,
        seed=MAIN_SEED,
    )
    df = raw.rename(
        columns={
            "group": "market_id",
            "period": "week",
            "treatment": "promo_on",
            "outcome": "sessions",
        }
    )
    df["sessions"] = df["sessions"] + 100.0
    return df


@pytest.fixture(scope="module")
def phase1_results(panel):
    """Phase 1 fit: gets joiners/leavers split. placebo=False to skip the
    documented NaN-SE warning on the single-lag placebo path."""
    model = DCDH(twfe_diagnostic=False, placebo=False, seed=42)
    return model.fit(
        panel,
        outcome="sessions",
        unit="market_id",
        time="week",
        treatment="promo_on",
    )


@pytest.fixture(scope="module")
def event_study_results(panel):
    """Event-study fit: L_max=2 + multiplier bootstrap. The A7
    UserWarning is intentionally muted here so the fixture is quiet
    for the value-checking tests below; the notebook's actual
    warning-policy contract (A7 visible, only matmul filtered) is
    validated separately by `test_event_study_warning_policy_matches_notebook`."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*encountered in matmul",
            category=RuntimeWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"Assumption 7 .* is violated: leavers present",
            category=UserWarning,
        )
        model = DCDH(twfe_diagnostic=False, placebo=True, n_bootstrap=N_BOOTSTRAP, seed=42)
        return model.fit(
            panel,
            outcome="sessions",
            unit="market_id",
            time="week",
            treatment="promo_on",
            L_max=2,
        )


def test_panel_composition(panel):
    """The narrative quotes 38 joiners and 22 leavers in the stakeholder
    template. If the DGP drifts, those counts shift and the template
    text goes stale."""
    counts = panel.groupby("switcher_type").size().to_dict()
    assert counts.get("joiner") == 38, counts
    assert counts.get("leaver") == 22, counts


def test_overall_att_close_to_truth(phase1_results):
    """Section 3 quotes 'about 12 sessions' headline (true effect = 12)."""
    assert 11.7 <= phase1_results.att <= 12.4, phase1_results.att


def test_overall_ci_covers_truth(phase1_results):
    """Section 3 narrative claims the CI covers the true effect of 12."""
    ci_low, ci_high = phase1_results.conf_int
    assert ci_low <= TREATMENT_EFFECT <= ci_high, (ci_low, ci_high)


def test_overall_ci_endpoints_match_quoted(phase1_results):
    """Section 3 narrative quotes '95% CI: 11.3 to 12.8'. Pin the
    one-decimal display exactly so any drift past the displayed
    rounding fails this test."""
    ci_low, ci_high = phase1_results.conf_int
    assert round(ci_low, 1) == 11.3, ci_low
    assert round(ci_high, 1) == 12.8, ci_high


def test_joiners_leavers_consistent(phase1_results):
    """Section 3 narrative quotes joiners ~12.1 and leavers ~11.9, both
    positive and within sampling uncertainty of each other."""
    assert 11.5 <= phase1_results.joiners_att <= 12.7, phase1_results.joiners_att
    assert 11.4 <= phase1_results.leavers_att <= 12.5, phase1_results.leavers_att
    # Both positive and similar in magnitude (no big disagreement)
    assert abs(phase1_results.joiners_att - phase1_results.leavers_att) < 1.5


def test_event_study_horizons_cover_truth(event_study_results):
    """Section 4 narrative quotes l=1 ~12.4, l=2 ~12.6, both with CIs
    covering the true effect of 12."""
    es = event_study_results.event_study_effects
    for l in (1, 2):
        eff = es[l]["effect"]
        ci = es[l]["conf_int"]
        assert 11.5 <= eff <= 13.3, (l, eff)
        assert ci[0] <= TREATMENT_EFFECT <= ci[1], (l, ci)


def test_event_study_ci_endpoints_match_quoted(event_study_results):
    """The narrative quotes l=1 CI [11.5, 13.3] and l=2 CI [11.6, 13.7].
    The bootstrap RNG differs between the Rust and pure-Python backends,
    so the bands are centred on the committed (Rust) output and wide
    enough for the Python one."""
    es = event_study_results.event_study_effects
    np.testing.assert_allclose(es[1]["conf_int"], (11.453, 13.328), atol=0.15)
    np.testing.assert_allclose(es[2]["conf_int"], (11.592, 13.655), atol=0.15)


def test_event_study_p_values_at_bootstrap_floor(event_study_results):
    """The narrative says p = 0.001 at both post-switch horizons is the
    smallest value 999 draws can give, 1/(999 + 1)."""
    es = event_study_results.event_study_effects
    for l in (1, 2):
        assert es[l]["p_value"] == pytest.approx(1 / (N_BOOTSTRAP + 1))


def test_placebo_horizons(event_study_results):
    """The narrative quotes placebos of about 0.3 to 0.4 whose intervals
    include zero and reach to about 1.4."""
    pl = event_study_results.placebo_event_study
    assert pl is not None
    assert pl[-1]["effect"] == pytest.approx(0.356, abs=6e-4)
    assert pl[-2]["effect"] == pytest.approx(0.329, abs=6e-4)
    for l in (-1, -2):
        low, high = pl[l]["conf_int"]
        assert low <= 0.0 <= high, (l, low, high)
        assert high == pytest.approx(1.4, abs=0.15)


def test_simultaneous_band_is_wider(event_study_results):
    """The narrative says the band for the post-switch horizons is wider
    than the pointwise intervals; the placebos have none."""
    es = event_study_results.aggregate("event_study").to_dataframe().set_index("event_time")
    post, pre = es.loc[[1, 2]], es.loc[[-2, -1]]
    assert np.isfinite(post[["cband_lower", "cband_upper"]].to_numpy()).all()
    assert (post["cband_lower"] < post["conf_int_lower"]).all()
    assert (post["cband_upper"] > post["conf_int_upper"]).all()
    assert pre[["cband_lower", "cband_upper"]].isna().to_numpy().all()
    assert post["n"].tolist() == [51, 46]


def test_thin_comparison_support(panel):
    """The narrative says the four markets that switch off in week 6 are compared with
    only two that still have the promo on."""
    wide = panel.pivot(index="market_id", columns="week", values="promo_on")
    start = wide[0]
    switch = wide.ne(start, axis=0).idxmax(axis=1)
    assert ((start == 1) & (switch == 6)).sum() == 4
    assert ((start == 1) & (switch > 6)).sum() == 2


@pytest.mark.slow
def test_interval_coverage_on_this_schedule(panel):
    """The narrative says nominal 95% intervals cover about 89% to 90% of the time on
    400 panels with this switch schedule. If the variance estimator improves and this
    fails, the tutorial's caution about the intervals has to be rewritten."""
    data = panel.copy()
    market = data["market_id"].astype("category").cat.codes.to_numpy()
    fit = dict(outcome="sessions", unit="market_id", time="week", treatment="promo_on")
    covered = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(400):
            rng = np.random.default_rng(1000 + s)
            effect = rng.normal(TREATMENT_EFFECT, EFFECT_SD, len(data))
            data["sessions"] = (
                110.0
                + rng.normal(0, 8.0, N_GROUPS)[market]
                + 0.5 * data["week"]
                + data["promo_on"] * effect
                + rng.normal(0, 2.0, len(data))
            )
            headline = DCDH(twfe_diagnostic=False, placebo=False).fit(data, **fit)
            es = DCDH(twfe_diagnostic=False, placebo=True, n_bootstrap=499, seed=s).fit(
                data, **fit, L_max=2
            )
            intervals = [(headline.conf_int, TREATMENT_EFFECT)]
            intervals += [(es.event_study_effects[k]["conf_int"], TREATMENT_EFFECT) for k in (1, 2)]
            intervals += [(es.placebo_event_study[k]["conf_int"], 0.0) for k in (-1, -2)]
            covered.append([low <= truth <= high for (low, high), truth in intervals])
    coverage = np.mean(covered, axis=0)
    assert (coverage > 0.87).all() and (coverage < 0.92).all(), coverage


def test_assumption7_warning_fires_as_expected(panel):
    """The notebook surfaces and explains the A7 warning. If the library
    stops firing it, the markdown explanation goes stale and we should
    notice."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model = DCDH(twfe_diagnostic=False, placebo=True, n_bootstrap=49, seed=42)
            model.fit(
                panel,
                outcome="sessions",
                unit="market_id",
                time="week",
                treatment="promo_on",
                L_max=2,
            )
    a7_warnings = [
        w
        for w in ws
        if w.category is UserWarning
        and "Assumption 7" in str(w.message)
        and "leavers present" in str(w.message)
    ]
    assert len(a7_warnings) >= 1, [str(w.message)[:80] for w in ws]


def test_event_study_warning_policy_matches_notebook(panel):
    """Mirror the notebook's exact warning policy on the visible
    event-study fit and assert the resulting warning set matches the
    documented contract: exactly one UserWarning (the A7 leavers-present
    warning that the notebook's markdown explains), and zero
    RuntimeWarnings (matmul-pattern ones filtered; everything else
    surfaces). If the library starts emitting an unexpected warning on
    this code path, this test fails and the notebook prose may need to
    be updated."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        # MIRROR the notebook's narrow filter exactly (no np.errstate, no
        # blanket A7 suppression).
        warnings.filterwarnings(
            "ignore",
            message=r".*encountered in matmul",
            category=RuntimeWarning,
        )
        model = DCDH(twfe_diagnostic=False, placebo=True, n_bootstrap=N_BOOTSTRAP, seed=42)
        model.fit(
            panel,
            outcome="sessions",
            unit="market_id",
            time="week",
            treatment="promo_on",
            L_max=2,
        )
    user_warnings = [w for w in ws if w.category is UserWarning]
    runtime_warnings = [w for w in ws if w.category is RuntimeWarning]
    # Exactly one UserWarning, and it's the documented A7 warning.
    assert len(user_warnings) == 1, [str(w.message)[:120] for w in user_warnings]
    msg = str(user_warnings[0].message)
    assert "Assumption 7" in msg, msg
    assert "leavers present" in msg, msg
    # All RuntimeWarnings should be the matmul pattern (filtered) - so
    # zero remaining. If a new RuntimeWarning fires from somewhere else,
    # this fails.
    assert len(runtime_warnings) == 0, [str(w.message)[:120] for w in runtime_warnings]


def test_a11_warning_does_not_fire():
    """The notebook claims this seed/DGP is in the A11-clean regime
    (no warning fires). If a library change starts triggering A11 on
    this panel, the prose claim is wrong."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            raw = generate_reversible_did_data(
                n_groups=N_GROUPS,
                n_periods=N_PERIODS,
                pattern="single_switch",
                initial_treat_frac=0.4,
                treatment_effect=TREATMENT_EFFECT,
                heterogeneous_effects=True,
                effect_sd=EFFECT_SD,
                group_fe_sd=8.0,
                time_trend=0.5,
                noise_sd=2.0,
                seed=MAIN_SEED,
            )
            df = raw.rename(
                columns={
                    "group": "market_id",
                    "period": "week",
                    "treatment": "promo_on",
                    "outcome": "sessions",
                }
            )
            df["sessions"] = df["sessions"] + 100.0
            DCDH(twfe_diagnostic=False, placebo=False, seed=42).fit(
                df,
                outcome="sessions",
                unit="market_id",
                time="week",
                treatment="promo_on",
            )
    a11_warnings = [
        w for w in ws if w.category is UserWarning and "Assumption 11" in str(w.message)
    ]
    assert len(a11_warnings) == 0, [str(w.message)[:80] for w in a11_warnings]


def test_notebook_calls():
    """The notebook builds its data and fits the way these tests do."""
    assert notebook_calls(NB, "generate_reversible_did_data") == [
        dict(
            n_groups=N_GROUPS,
            n_periods=N_PERIODS,
            pattern="single_switch",
            initial_treat_frac=0.4,
            treatment_effect=TREATMENT_EFFECT,
            heterogeneous_effects=True,
            effect_sd=EFFECT_SD,
            group_fe_sd=8.0,
            time_trend=0.5,
            noise_sd=2.0,
            seed=MAIN_SEED,
        )
    ]
    assert notebook_calls(NB, "ChaisemartinDHaultfoeuille") == [
        dict(twfe_diagnostic=False, placebo=False, seed=42),
        dict(twfe_diagnostic=False, placebo=True, n_bootstrap=N_BOOTSTRAP, seed=42),
    ]
    headline, event_study = notebook_calls(NB, "fit")
    assert "L_max" not in headline
    assert event_study["L_max"] == 2
    (plot,) = notebook_calls(NB, "plot_event_study")
    assert plot["use_cband"] is False
    source = "\n".join("".join(c["source"]) for c in _read_notebook(NB)["cells"])
    assert "plot_event_study(\n    es,\n" in source


def test_quotes_in_notebook():
    assert_quotes_in_rendered(
        NB,
        [
            "(95% CI: 11.3 to 12.8)",
            "`DID_+` ≈ 12.1 (38 markets)",
            "`DID_-` ≈ 11.9 (22 markets)",
            "**+12.4 sessions** (51 markets), 95% bootstrap interval [11.5, 13.3]",
            "**+12.6 sessions** (46 markets), interval [11.6, 13.7]",
            "reaching to about 1.4",
            "1/(999 + 1)",
            "51 and 46 of the 60 switches",
            "about 89% to 90% of the time",
            "compared with only two that still had it on",
            "**No spillovers between markets.**",
            "The 95% intervals are nominal and somewhat too narrow",
            "12.05 with a 95% interval of [11.33, 12.78]",
        ],
        surface="markdown",
    )
    assert_quotes_in_rendered(
        NB,
        [
            "joiner (off -> on)    38",
            "leaver (on -> off)    22",
            "True effect: 12.0   DID_M: 12.05   95% CI: [11.33, 12.78]",
            "Assumption 7 (D_{g,t} >= D_{g,1}) is violated: leavers present",
        ],
        surface="output",
    )
