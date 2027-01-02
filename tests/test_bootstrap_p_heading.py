"""``summary()`` names a percentile bootstrap p-value as one, not as ``P>|t|`` (#1476)."""

import warnings

import pytest

from diff_diff import (
    CallawaySantAnna,
    ContinuousDiD,
    EfficientDiD,
    ImputationDiD,
    SunAbraham,
    TripleDifference,
    TwoStageDiD,
    generate_continuous_did_data,
    generate_staggered_data,
    generate_staggered_ddd_data,
)

COLUMNS = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")

CASES = [
    *(
        pytest.param(estimator, generate_staggered_data, {}, id=estimator.__name__)
        for estimator in (CallawaySantAnna, EfficientDiD, ImputationDiD, SunAbraham, TwoStageDiD)
    ),
    pytest.param(ContinuousDiD, generate_continuous_did_data, {"dose": "dose"}, id="ContinuousDiD"),
    pytest.param(
        TripleDifference,
        generate_staggered_ddd_data,
        {"partition": "eligibility"},
        id="TripleDifference",
    ),
]


def _summary(estimator, generate, columns, n_bootstrap):
    data = generate(n_units=120, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = estimator(n_bootstrap=n_bootstrap, seed=1).fit(data, **COLUMNS, **columns)
    return results.summary()


@pytest.mark.parametrize("estimator, generate, columns", CASES)
def test_heading_follows_the_source_of_the_p_value(estimator, generate, columns):
    for n_bootstrap, heading in ((0, "P>|t|"), (50, "Boot. p")):
        summary = _summary(estimator, generate, columns, n_bootstrap)
        tables = [line for line in summary.splitlines() if "t-stat" in line]

        assert tables, "no table with a t-statistic"
        # Same width as the numbers below it, whichever heading it is.
        assert all(f"{'t-stat':>10} {heading:>10} {'Sig.':>6}" in line for line in tables)


@pytest.mark.parametrize("anticipation, df_convention", [(0, None), (1, None), (0, "normal")])
def test_pre_trend_leads_of_imputation_did_are_not_bootstrapped(anticipation, df_convention):
    """The bootstrap leaves out the leads, so one table holds both kinds of p-value."""
    data = generate_staggered_data(n_units=120, seed=1)
    fits = {}
    for n_bootstrap in (0, 50):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[n_bootstrap] = ImputationDiD(
                pretrends=True,
                anticipation=anticipation,
                n_bootstrap=n_bootstrap,
                seed=1,
                **({"df_convention": df_convention} if df_convention else {}),
            ).fit(data, **COLUMNS)
    boot = fits[50].event_study_effects
    surface = fits[0].aggregate("event_study")
    analytical = dict(zip(surface.event_time, surface.p_value))
    leads = [h for h in boot if h < -anticipation and not boot[h].get("is_reference", False)]
    assert leads
    for h in leads:
        assert boot[h]["p_value"] == pytest.approx(analytical[h], rel=1e-10)

    overall, event_study = (
        part.splitlines() for part in fits[50].summary().split("Event Study (Dynamic) Effects")
    )
    assert any(f"{'t-stat':>10} {'Boot. p':>10}" in line for line in overall)
    assert any(f"{'t-stat':>10} {'p-value':>10}" in line for line in event_study)
    note = f"p-value: lead regression before period {-anticipation}, bootstrap from there on"
    assert note in event_study
    assert note not in fits[0].summary() and "p-value" not in fits[0].summary()
