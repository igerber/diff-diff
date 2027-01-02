"""Declared treated units with several adoption periods (a rollout in waves).

``treated_units={period: [units], ...}`` fixes who adopts when. Placebo runs
move the whole schedule through the history; the random-units check assigns
random units to waves of the declared sizes.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import (
    CallawaySantAnna,
    DesignLock,
    DifferenceInDifferences,
    EfficientDiD,
    HonestDiD,
    ImputationDiD,
    PreTrendsPower,
    StackedDiD,
    SunAbraham,
    TwoStageDiD,
    TwoWayFixedEffects,
    WooldridgeDiD,
    diagnose_design,
)
from diff_diff._reporting_helpers import design_difference_text
from diff_diff.design import (
    _MDE_CHECK_MARGIN,
    _PRETEST_RECORD,
    _encode_cell,
    _lock_digest,
    _make_units_generator,
    _recent_gap,
    _uneven_periods_problem,
    _wave_offsets,
    _waves_in_estimate,
)

N_UNITS, N_PERIODS = 24, 40
N_PRE, N_POST = 4, 4  # periods 37..40 from the first wave on
WAVES = {37: [3, 0, 7, 9, 12], 39: [1, 5, 20]}
UNITS = [3, 0, 7, 9, 12, 1, 5, 20]
FIRST_DATES = list(range(37, N_PRE, -1))  # placebo dates of the first wave
CS = "CallawaySantAnna"
PANEL_SEED = 21  # a panel on which the three estimators below pass both checks

# A lock of four declared units, as the library wrote it before schema 1.2.
LOCK_1_1 = (
    '{"schema_version":"1.1","diff_diff_version":"4.3.0","label":"CallawaySantAnna","estimato'
    'r_name":"CallawaySantAnna","params":{"control_group":"never_treated","anticipation":0,"e'
    'stimation_method":"dr","alpha":0.05,"cluster":null,"n_bootstrap":0,"bootstrap_weights":"'
    'rademacher","seed":null,"rank_deficient_action":"warn","base_period":"varying","cband":t'
    'rue,"pscore_trim":0.01,"panel":true,"allow_unbalanced_panel":false,"epv_threshold":10,"p'
    'score_fallback":"error","vcov_type":"hc1"},"estimator_kwargs":{},"outcome":"y","unit":"u'
    'nit","time":"period","first_treat":null,"alpha":0.05,"target_power":null,"effect_sizes":'
    '[0.0],"n_treated":4,"treatment_fraction":null,"cohort_periods":[8],"resample_units":fals'
    'e,"seed":1,"n_units":12,"n_periods":8,"n_obs":96,"time_periods":[1,2,3,4,5,6,7,8],"data_'
    'sha256":"7f0e84f3e98a33cb4f4f87d495011ec36fdb5f3a0236d3e51909a2924d6fa458","data_columns'
    '":["period","unit","y"],"comparison_results":[{"label":"CallawaySantAnna","power":0.3333'
    '333333333333,"power_se":null,"power_ci_lower":null,"power_ci_upper":null,"rejection_rate'
    '":0.3333333333333333,"mean_estimate":-0.0034374999999999913,"std_estimate":1.00682808161'
    '94493,"bias":-0.0034374999999999913,"rmse":1.0068339497373686,"mean_se":0.60286419047611'
    '92,"coverage":0.6666666666666666,"n_simulations":6,"n_simulation_failures":0,"true_effec'
    't":0.0,"alpha":0.05,"estimator_name":"CallawaySantAnna","effective_n_units":null,"mean_d'
    'eff":null,"mean_icc_realized":null,"size_controlled":false,"n_nan_inference":0,"mde":nul'
    'l}],"rerun_results":[],"size_controlled":false,"mde":null,"treated_units":[["i","0"],["i'
    '","1"],["i","2"],["i","3"]],"n_pre":2,"period_sha256":["dfc84140d3342f724728bee253c19062'
    '20b87b42b1ec485ecbf21a3616acf47e","a69ab988f82cad301270e67774731dcc4f1e795a5a3cf8dd80c46'
    'e9299a09451","5e0266fe5f028bc4eaa8592c395f0502bd8cb661a526a92f960f2f2d454695a4","0c57bd3'
    'ac4e12b633847cb28cebc42701c95150f8fd09f7d61a7ef2346760de2","456e7bcda78c8de09104fdff2dc6'
    '45592f29bc156e0182f50811edb0ce98b792","53454088ab532ecfcf1c3b73b8b199ec14474fa768fa55ac2'
    'b3bb81c3384aab3","7fbe760a9d15779a2054edc8acde68ced8404d2f92b4a969b68ae0f522ca3540","3ed'
    'b2b1af8bd5d2cfa58a15e9f847a00ac8fd5fdfbae0751fd745b5ded131f4a"],"size_checks":{"placebo_'
    'dates":{"rejection_rate":0.3333333333333333,"n_scored":6,"n_lost":0,"n_effective":2.0,"b'
    'ound":0.35205628614547985,"passed":true},"random_units":{"rejection_rate":0.111111111111'
    '1111,"n_scored":90,"n_lost":0,"bound":0.0950278925901614,"passed":false}},"sha256":"c8c9'
    'c6d1131aa892e482eb73c5a0abea9942cc25379a2228d33b72dd77d19aa7"}'
)

# A lock of random placebo units, as version 4.1.0 wrote it.
LOCK_1_0 = (
    '{"schema_version":"1.0","diff_diff_version":"4.1.0","label":"CallawaySantAnna","estimato'
    'r_name":"CallawaySantAnna","params":{"control_group":"never_treated","anticipation":0,"e'
    'stimation_method":"dr","alpha":0.05,"cluster":null,"n_bootstrap":0,"bootstrap_weights":"'
    'rademacher","seed":null,"rank_deficient_action":"warn","base_period":"varying","cband":t'
    'rue,"pscore_trim":0.01,"panel":true,"allow_unbalanced_panel":false,"epv_threshold":10,"p'
    'score_fallback":"error","vcov_type":"hc1"},"estimator_kwargs":{},"outcome":"y","unit":"u'
    'nit","time":"period","first_treat":null,"alpha":0.05,"target_power":null,"effect_sizes":'
    '[0.0],"n_treated":4,"treatment_fraction":null,"cohort_periods":[3],"resample_units":true'
    ',"seed":1,"n_units":12,"n_periods":4,"n_obs":48,"time_periods":[1,2,3,4],"data_sha256":"'
    '564c9ebca0f4b18b9bf6eff9eab5510a998453049ed20fe0beec02b7de1d1d23","data_columns":["perio'
    'd","unit","y"],"comparison_results":[{"label":"CallawaySantAnna","power":0.05,"power_se"'
    ':0.04873397172404482,"power_ci_lower":0.0,"power_ci_upper":0.1455168294027212,"rejection'
    '_rate":0.05,"mean_estimate":0.01812500000000001,"std_estimate":0.9946825936805432,"bias"'
    ':0.01812500000000001,"rmse":0.9948477158822111,"mean_se":0.8251753061515066,"coverage":0'
    '.95,"n_simulations":20,"n_simulation_failures":0,"true_effect":0.0,"alpha":0.05,"estimat'
    'or_name":"CallawaySantAnna","effective_n_units":null,"mean_deff":null,"mean_icc_realized'
    '":null,"size_controlled":true,"n_nan_inference":0,"mde":null}],"rerun_results":[],"size_'
    'controlled":true,"mde":null,"sha256":"e7ea2e370f75c41993c38008f32bd28513e4750b742e112c24'
    '4fda256cf0dac5"}'
)

# A lock of a rollout, as the library wrote it before schema 1.3.
LOCK_1_2 = (
    '{"schema_version":"1.2","diff_diff_version":"4.3.0","label":"CallawaySantAnna","estimato'
    'r_name":"CallawaySantAnna","params":{"control_group":"never_treated","anticipation":0,"e'
    'stimation_method":"dr","alpha":0.05,"cluster":null,"n_bootstrap":0,"bootstrap_weights":"'
    'rademacher","seed":null,"rank_deficient_action":"warn","base_period":"varying","cband":t'
    'rue,"pscore_trim":0.01,"panel":true,"allow_unbalanced_panel":false,"epv_threshold":10,"p'
    'score_fallback":"error","vcov_type":"hc1"},"estimator_kwargs":{},"outcome":"y","unit":"u'
    'nit","time":"period","first_treat":null,"alpha":0.05,"target_power":null,"effect_sizes":'
    '[0.0],"n_treated":4,"treatment_fraction":null,"cohort_periods":[12,13],"resample_units":'
    'false,"seed":1,"n_units":12,"n_periods":14,"n_obs":168,"time_periods":[1,2,3,4,5,6,7,8,9'
    ',10,11,12,13,14],"data_sha256":"8c85bdc497a9fbcb9087b7f82a16a21bad94322b6f8568beda4aa1c3'
    'c0d8b013","data_columns":["period","unit","y"],"comparison_results":[{"label":"CallawayS'
    'antAnna","power":0.1,"power_se":null,"power_ci_lower":null,"power_ci_upper":null,"reject'
    'ion_rate":0.1,"mean_estimate":0.09137500000000003,"std_estimate":0.6489991894576346,"bia'
    's":0.09137500000000003,"rmse":0.6554001362081538,"mean_se":0.6645611109296312,"coverage"'
    ':0.9,"n_simulations":10,"n_simulation_failures":0,"true_effect":0.0,"alpha":0.05,"estima'
    'tor_name":"CallawaySantAnna","effective_n_units":null,"mean_deff":null,"mean_icc_realize'
    'd":null,"size_controlled":false,"n_nan_inference":0,"mde":null}],"rerun_results":[],"siz'
    'e_controlled":false,"mde":null,"treated_units":[["i","0"],["i","1"],["i","2"],["i","3"]]'
    ',"n_pre":2,"period_sha256":["818c309566552ce0a0987a3da9f20aa70c0f62b32fa3c592ec47d6959e9'
    'dcbcd","cd11ce9c8b0e4ed3e52330680be633608047d16f39d4d3165c14e192cca380f4","91375368d3675'
    '679cb52a3bcf30358ead680481b8bf56eca12c10a5948a02829","48eed614453c65ef28363b0f3d6dacb608'
    '8e12734c91b32a102419698e5f75d8","65057081f28014746be5fc930b12540f903b7f5e34bdde488a38c73'
    'c95ae8877","e8c12851bb8ddf3b9b66e2d542545105ebecb546b6383518ffbeab069a698737","898354450'
    'c979991c1310ee9d50c8d64112ca939fcb535d93d8db73f4db546f7","bd05c1cd697d6bfc8b51542e9820e3'
    '190bb978209b1f9035d1fca055ef2be45f","de205fa06336449fe36791130318a800ff76561d2e72c9996bd'
    '4b9b027fe1d81","bf5d647ceae65519bece90e06c446487381c2078db9d082b424e6d03a10c6e13","4ebd7'
    '1a72289e0ab750d884508d9a75068c697f280215d4c96fa7c6c2d8268e7","02e13c0846b5c6c1751ec7d1f3'
    'eb1012f9e47e272e56e6923620d367e0c5b401","d8e747a7f970afc0602fff3220018a1cf472ef58bad7474'
    '6b427da32ba0c1697","d82857bf7c121371ae24af7721253abcc6065e815077f377191bcd71431d0f9b"],"'
    'size_checks":{"placebo_dates":{"rejection_rate":0.1,"n_scored":10,"n_lost":0,"n_effectiv'
    'e":2.0,"bound":0.35205628614547985,"passed":true},"random_units":{"rejection_rate":0.188'
    '88888888888888,"n_scored":90,"n_lost":0,"bound":0.0950278925901614,"passed":false}},"tre'
    'ated_periods":[12,12,13,13],"sha256":"071c87e9664d93c7193c679cbdb00a5670dee6b7f1ee8ea059'
    'dba14a1cc30cfb"}'
)

# A lock of declared units, as the library wrote it before schema 1.4.
LOCK_1_3 = (
    '{"schema_version":"1.3","diff_diff_version":"4.3.0","label":"CallawaySantAnna","estimato'
    'r_name":"CallawaySantAnna","params":{"control_group":"never_treated","anticipation":0,"e'
    'stimation_method":"dr","alpha":0.05,"cluster":null,"n_bootstrap":0,"bootstrap_weights":"'
    'rademacher","seed":null,"rank_deficient_action":"warn","base_period":"varying","cband":t'
    'rue,"pscore_trim":0.01,"panel":true,"allow_unbalanced_panel":false,"epv_threshold":10,"p'
    'score_fallback":"error","vcov_type":"hc1"},"estimator_kwargs":{},"outcome":"y","unit":"u'
    'nit","time":"period","first_treat":null,"alpha":0.05,"target_power":null,"effect_sizes":'
    '[0.0],"n_treated":4,"treatment_fraction":null,"cohort_periods":[13],"resample_units":fal'
    'se,"seed":1,"n_units":12,"n_periods":14,"n_obs":168,"time_periods":[1,2,3,4,5,6,7,8,9,10'
    ',11,12,13,14],"data_sha256":"d7e33dcec0e29e856564b258d2564d8f8fc7a5a60d6d67e9651dec5a555'
    '90865","data_columns":["period","unit","y"],"comparison_results":[{"label":"CallawaySant'
    'Anna","power":0.2727272727272727,"power_se":null,"power_ci_lower":null,"power_ci_upper":'
    'null,"rejection_rate":0.2727272727272727,"mean_estimate":0.03397727272727275,"std_estima'
    'te":0.8382045670997135,"bias":0.03397727272727275,"rmse":0.8388929320055102,"mean_se":0.'
    '48721368365491846,"coverage":0.7272727272727273,"n_simulations":11,"n_simulation_failure'
    's":0,"true_effect":0.0,"alpha":0.05,"estimator_name":"CallawaySantAnna","effective_n_uni'
    'ts":null,"mean_deff":null,"mean_icc_realized":null,"size_controlled":false,"n_nan_infere'
    'nce":0,"mde":null}],"rerun_results":[],"size_controlled":false,"mde":null,"treated_units'
    '":[["i","1"],["i","2"],["i","3"],["i","4"]],"n_pre":2,"period_sha256":["81b5bc3cd87d90cf'
    '057ed44ee487210f6c512c82b1d41b0c8a3199c2184dc498","c29ebc63c49856d8ece8596073483c191ab69'
    'b3003f5d0f7a0dd50665095508d","057a3e62aea21bc0fc2ba59a20a70f8a24644068e79d35b4e9b19bc834'
    'da456d","8455d1450274a7201c189c02cd23ae35abdb2b57bc1669e7b5ec70be4f302752","3f3fa02c11a2'
    '8e825bece4194636ee5710bbef312db574336a257bfb5003c35a","2d2947b0549e0278fb7d1b04b4e2d9371'
    'b14dec7d14064bb20e177bbaff15b75","24449473a441d6646a66faae43bc277c57f895d0b779f26cca89bc'
    '1552f3a39e","1c1f5e24e88b54e5c8f73f5de97279148258e6086dd563d966f88ba425dee1af","2f0b1804'
    '5288c051b2ad893c39441aae16821411678c292e6d7b3968b7b0fdc2","db35b87fa7ba09a53eef3c9ba725b'
    '10397a650717888138a414066bc9b229312","1f7f07462f305fd8ee7e37309747f544bafa01e4be6e964fe2'
    '4ddbc4b2dd0b9c","a66b39cfc57313d20ace213e255fc02206d7cfd833c0a4d1086fba6d274596c8","9798'
    '0705d42119c3f9dcdcd652fd1450db3439fae1c6f467cd51af8043292006","eb7e9fe3cdd3b772cf8225378'
    '4a746e22e1935444259a63338eb5b96da39d580"],"size_checks":{"placebo_dates":{"rejection_rat'
    'e":0.2727272727272727,"n_scored":11,"n_lost":0,"n_effective":2.75,"bound":0.307594466343'
    '72617,"passed":true},"random_units":{"rejection_rate":0.13580246913580246,"n_scored":81,'
    '"n_lost":0,"bound":0.09746356627410956,"passed":false}},"recent_gap":{"recent":0.1243749'
    '9999999992,"earlier":0.19916666666666666},"sha256":"b7e499e353a160a1a5929c75b7a609a8d1e5'
    '47400928fbea50938a4d61f0f1dd"}'
)


def make_panel(n_periods=N_PERIODS, periods=None, seed=PANEL_SEED, slope=0.0):
    """An untreated panel; a shorter one is the start of a longer one."""
    rng = np.random.default_rng(seed)
    periods = np.arange(1, n_periods + 1) if periods is None else np.asarray(periods)
    n_periods = len(periods)
    noise = rng.normal(size=(60, N_UNITS))
    for t in range(1, 60):
        noise[t] = 0.3 * noise[t - 1] + np.sqrt(0.91) * noise[t]
    y = noise + rng.normal(size=N_UNITS) + rng.normal(size=(60, 1))
    y[:, UNITS] += slope * np.arange(60)[:, None]
    return pd.DataFrame(
        {
            "unit": np.repeat(np.arange(N_UNITS), n_periods),
            "period": np.tile(periods, N_UNITS),
            "y": y[:n_periods].T.ravel(),
        }
    )


def run(panel, estimators=None, **kwargs):
    defaults = dict(
        cohort_periods=[37, 39],
        treated_units=WAVES,
        n_pre=N_PRE,
        n_simulations=90,
        seed=7,
        progress=False,
    )
    defaults.update(kwargs)
    estimators = [CallawaySantAnna()] if estimators is None else estimators
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return diagnose_design(panel, "y", "unit", "period", estimators, **defaults)


def hand_frame(panel, first, waves=WAVES, effect=0.0, n_pre=N_PRE, n_post=N_POST):
    """The window of one placebo date, built without the library's helpers."""
    gap = max(waves) - min(waves)
    adoption = {}
    for period, units in waves.items():
        for unit in units:
            adoption[unit] = first + (gap if period == max(waves) else 0)
    frame = panel[panel["period"].between(first - n_pre, first + n_post - 1)].copy()
    frame["g"] = frame["unit"].map(adoption).fillna(0).astype(int)
    frame.loc[(frame["g"] > 0) & (frame["period"] >= frame["g"]), "y"] += effect
    return frame


def fit(estimator, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, outcome="y", unit="unit", time="period", first_treat="g")


def real_frame(waves=None, n_periods=44, seed=PANEL_SEED, periods=None):
    """An analysis frame: a longer panel with the rollout launched after the history."""
    waves = {41: WAVES[37], 43: WAVES[39]} if waves is None else waves
    frame = make_panel(n_periods=n_periods, seed=seed, periods=periods)
    adoption = {unit: period for period, units in waves.items() for unit in units}
    frame["g"] = frame["unit"].map(adoption).fillna(0)
    return frame


def rows(reconciliation):
    return {check["item"]: check for check in reconciliation.checks}


def deviating(reconciliation):
    return {c["item"] for c in reconciliation.checks if c["status"] == "deviates"}


@pytest.fixture(scope="module")
def rollout():
    panel = make_panel()
    return panel, run(
        panel,
        {
            "cs": CallawaySantAnna(base_period="universal"),
            "imp": ImputationDiD(),
            "st": StackedDiD(kappa_pre=2, kappa_post=1),
        },
        power=0.8,
        effect_sizes=[0.7],
        event_study=True,
    )


@pytest.fixture(scope="module")
def lock():
    # The locked window is 4 + 4 periods.
    return run(make_panel(), [CallawaySantAnna()]).lock(progress=False)


class TestDeclaration:
    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"treated_units": UNITS}, ValueError, "2 adoption periods.*pass a dict"),
            ({"treated_units": {37: [1]}}, ValueError, r"no units for adoption period\(s\) 39"),
            (
                {"treated_units": {**WAVES, 38: [2]}},
                ValueError,
                r"period\(s\) 38 that cohort_periods does not declare",
            ),
            ({"treated_units": {37: [1], 39: []}}, ValueError, r"treated_units\[39\] is empty"),
            ({"treated_units": {37: [1, 2], 39: [2]}}, ValueError, "unit 2 under two adoption"),
            ({"treated_units": {37: [1, 1], 39: [2]}}, ValueError, "duplicates"),
            ({"treated_units": {37: [1], 39: [99]}}, ValueError, "not units.*99"),
            ({"treated_units": {37: "ab", 39: [2]}}, TypeError, r"treated_units\[37\] must be"),
            ({"treated_units": {37: [1], 39: 2}}, TypeError, r"treated_units\[39\] must be"),
            ({"treated_units": {37: [1], 39: [[2]]}}, ValueError, "not units"),
            (
                {"treated_units": {37: range(12), 39: range(12, 24)}},
                TypeError,
                "list, tuple or array",
            ),
            (
                {"treated_units": {37: list(range(12)), 39: list(range(12, 24))}},
                ValueError,
                "must stay untreated",
            ),
            ({"estimators": [DifferenceInDifferences()]}, ValueError, "DifferenceInDifferences"),
            ({"estimators": [TwoWayFixedEffects()]}, ValueError, "TwoWayFixedEffects"),
        ],
    )
    def test_refusals(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            run(make_panel(), **kwargs)

    def test_history_one_period_too_short(self):
        # The window is 8 periods, so 3 * 8 - 1 = 23 are needed.
        waves = {20: WAVES[37], 22: WAVES[39]}
        assert run(make_panel(23), cohort_periods=[20, 22], treated_units=waves) is not None
        waves = {19: WAVES[37], 21: WAVES[39]}
        with pytest.raises(ValueError, match="from the first adoption period onward.*23 periods"):
            run(make_panel(22), cohort_periods=[19, 21], treated_units=waves)

    def test_one_key_mapping_is_the_list_form(self):
        panel = make_panel()
        estimators = {"did": DifferenceInDifferences(), "cs": CallawaySantAnna()}
        listed, mapped = (
            run(panel, estimators, cohort_periods=[39], treated_units=units, power=0.8)
            for units in (UNITS, {39: UNITS})
        )
        assert json.dumps(listed.to_dict(), default=str) == json.dumps(
            mapped.to_dict(), default=str
        )
        assert listed.summary() == mapped.summary()
        assert mapped.treated_units == UNITS and mapped.treated_periods is None
        left, right = (r.lock("cs", data=panel, progress=False) for r in (listed, mapped))
        assert left == right
        assert "treated_periods" not in left.to_dict()

    def test_order_of_keys_and_periods_does_not_matter(self):
        panel = make_panel()
        first = run(panel)
        second = run(
            panel, cohort_periods=np.array([39, 37]), treated_units={39: WAVES[39], 37: WAVES[37]}
        )
        assert first.treated_units == second.treated_units == UNITS
        assert first.treated_periods == second.treated_periods == [37] * 5 + [39] * 3
        assert first.power_results[CS][0].simulation_results == (
            second.power_results[CS][0].simulation_results
        )
        assert first._units_cells[CS].simulation_results == (
            second._units_cells[CS].simulation_results
        )
        # NumPy periods do not reach the dictionary form.
        record = json.loads(json.dumps(second.to_dict(), default=repr))
        assert record["cohort_periods"] == [39, 37]
        assert record["treated_periods"] == [37] * 5 + [39] * 3

    def test_numpy_keys_and_string_units(self):
        panel = make_panel()
        panel["unit"] = panel["unit"].map(lambda u: f"m{u:02d}")
        named = {np.int64(p): np.array([f"m{u:02d}" for u in us]) for p, us in WAVES.items()}
        result = run(panel, treated_units=named)
        assert result.treated_units == [f"m{u:02d}" for u in UNITS]
        assert result.power_results[CS][0].rejection_rate == (
            run(make_panel()).power_results[CS][0].rejection_rate
        )


class TestPlaceboRuns:
    @pytest.mark.parametrize("label", ["cs", "imp", "st"])
    def test_dates_match_a_hand_loop(self, rollout, label):
        """Every estimate, both rates and the MDE, from fits built by hand."""
        panel, result = rollout
        estimator = result.estimators[label]
        null, injected = result.power_results[label]
        fits = [fit(estimator, hand_frame(panel, first)) for first in FIRST_DATES]
        assert null.n_simulations == len(FIRST_DATES) == 33
        assert null.mean_estimate == pytest.approx(np.mean([f.att for f in fits]), abs=1e-10)
        assert null.rejection_rate == np.mean([f.p_value < 0.05 for f in fits])
        shifted = [fit(estimator, hand_frame(panel, first, effect=0.7)) for first in FIRST_DATES]
        assert injected.mean_estimate == pytest.approx(np.mean([f.att for f in shifted]), abs=1e-10)
        assert injected.rejection_rate == np.mean([f.p_value < 0.05 for f in shifted])
        assert injected.bias == pytest.approx(null.mean_estimate, abs=1e-9)
        assert result.size_controlled[label] is True
        k = int(np.ceil(0.8 * len(fits) - 1e-9)) - 1
        up = np.sort([-f.conf_int[0] for f in fits])[k]
        down = np.sort([f.conf_int[1] for f in fits])[k]
        assert result.mde[label] == pytest.approx(max(up, down) * (1 + _MDE_CHECK_MARGIN), rel=1e-9)

    def test_random_units_match_a_hand_loop(self, rollout):
        """The date, then the units; the j-th drawn unit takes the j-th declared wave."""
        panel, result = rollout
        cell = result._units_cells["cs"]
        assert cell.n_simulations == 90
        captured = []
        offsets = _wave_offsets(np.arange(1, 41), result.treated_periods)
        assert offsets.tolist() == [0] * 5 + [2] * 3
        generator = _make_units_generator(
            lambda position, effect, adoption: captured.append((position, adoption)),
            np.arange(36, 3, -1),
            N_UNITS,
            offsets,
        )
        generator(seed=11)
        rng = np.random.default_rng(11)
        position = int(np.arange(36, 3, -1)[rng.integers(33)])
        chosen = rng.choice(N_UNITS, size=8, replace=False)
        assert captured[0][0] == position
        adoption = captured[0][1]
        assert np.flatnonzero(adoption == 0).tolist() == sorted(chosen[:5])
        assert np.flatnonzero(adoption == 2).tolist() == sorted(chosen[5:])
        assert np.sum(adoption == -1) == N_UNITS - 8

    def test_random_units_rate_matches_fits_built_by_hand(self, rollout):
        """Every draw rebuilt from the seed, fitted without the library's helpers."""
        panel, result = rollout
        cell = result._units_cells["cs"]
        seeds = np.random.default_rng(result.seed)
        fits = []
        for _ in range(90):
            rng = np.random.default_rng(seeds.integers(0, 2**31))
            first = FIRST_DATES[rng.integers(33)]
            chosen = rng.choice(N_UNITS, size=8, replace=False).tolist()
            waves = {37: chosen[:5], 39: chosen[5:]}
            fits.append(fit(result.estimators["cs"], hand_frame(panel, first, waves=waves)))
        assert cell.n_simulations == 90 and cell.n_simulation_failures == 0
        assert cell.rejection_rate == np.mean([f.p_value < 0.05 for f in fits])
        assert cell.mean_estimate == pytest.approx(np.mean([f.att for f in fits]), abs=1e-10)

    @pytest.mark.parametrize("periods", [None, np.arange(-20, 60, 2)])
    def test_frame_contents(self, periods):
        """Labels, injected rows and untouched rows, on calendars of step 1 and 2 and below 0."""
        panel = make_panel(periods=periods)
        labels = np.unique(panel["period"])
        cohorts = [int(labels[36]), int(labels[38])]
        seen = []
        original = CallawaySantAnna.fit

        class Spy(CallawaySantAnna):
            def fit(self, data, *args, **kwargs):
                seen.append(data.copy())
                return original(self, data, *args, **kwargs)

        Spy.__name__ = Spy.__qualname__ = "CallawaySantAnna"
        run(
            panel,
            {"cs": Spy()},
            cohort_periods=cohorts[::-1],
            treated_units={cohorts[0]: WAVES[37], cohorts[1]: WAVES[39]},
            effect_sizes=[5.0],
        )
        shift = max(0, -labels[0])
        step = labels[1] - labels[0]
        # One pre-flight fit, then the no-effect and the injected fit of every date.
        null, injected = seen[1:34], seen[34:67]
        for position, plain, moved in zip(range(36, 3, -1), null, injected):
            launch = labels[position] + shift
            code = plain.groupby("unit")["_placebo_first_treat"].first()
            assert (code[WAVES[37]] == launch).all()
            assert (code[WAVES[39]] == launch + 2 * step).all()
            assert (code.drop(UNITS) == 0).all()
            assert "_placebo_post" not in plain
            expected = labels[position - 4 : position + 4] + shift
            assert np.unique(plain["period"]).tolist() == expected.tolist()
            effect = moved["y"].to_numpy() - plain["y"].to_numpy()
            treated = (plain["_placebo_first_treat"] > 0) & (
                plain["period"] >= plain["_placebo_first_treat"]
            )
            assert treated.sum() == 5 * 4 + 3 * 2
            np.testing.assert_allclose(effect[treated], 5.0)
            assert np.all(effect[~treated] == 0.0)

    @pytest.mark.parametrize(
        "estimator",
        [
            CallawaySantAnna(),
            SunAbraham(),
            ImputationDiD(),
            TwoStageDiD(),
            StackedDiD(kappa_pre=2, kappa_post=1),
            EfficientDiD(),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_every_estimator_uses_both_waves_at_every_date(self, estimator):
        panel = make_panel()
        for first in FIRST_DATES:
            assert list(fit(estimator, hand_frame(panel, first)).groups) == [first, first + 2]
        assert run(panel, [estimator]).power_results[type(estimator).__name__][0].n_simulations

    def test_same_waves_behind_each_event_time(self):
        """On even periods every date has the event-time structure of the declared one."""
        panel = make_panel()
        structures = set()
        for first in FIRST_DATES:
            cells = fit(CallawaySantAnna(), hand_frame(panel, first)).group_time_effects
            structures.add(frozenset((g - first, t - g) for g, t in cells))
        assert len(structures) == 1

    def test_a_trend_fails_the_dates_check_and_few_units_the_random_check(self):
        trending = run(make_panel(slope=0.6))
        assert trending._size_checks[CS]["dates"] is False
        few = run(make_panel(seed=5), treated_units={37: [0], 39: [1, 2]}, n_simulations=200)
        assert few._size_checks[CS]["units"] is False
        assert few.size_controlled[CS] is False and np.isnan(few.mde[CS])
        text = " ".join(few.summary().split())
        assert "3 units (in waves of 1 + 2) are treated at random" in text
        # Waves of one unit each: no estimate has a standard error to check.
        with pytest.raises(ValueError, match="inference withheld.*single unit in each cohort"):
            run(make_panel(seed=5), treated_units={37: [0], 39: [1]}, n_simulations=200)

    def test_non_finite_fits_are_lost(self, monkeypatch):
        """Lost dates leave every rate; more than 10% withhold the MDE and the planning."""
        original = CallawaySantAnna.fit

        def failing(launches):
            def patched(self, data, *args, **kwargs):
                result = original(self, data, *args, **kwargs)
                codes = data["_placebo_first_treat"]
                if set(codes[codes > 0]) in [{p, p + 2} for p in launches] and set(
                    data.loc[codes > 0, "unit"]
                ) == set(UNITS):
                    result.se = float("nan")
                    result.p_value = float("nan")
                    result.conf_int = (float("nan"), float("nan"))
                return result

            return patched

        panel = make_panel()
        estimator = {"cs": CallawaySantAnna(base_period="universal")}
        monkeypatch.setattr(CallawaySantAnna, "fit", failing([10, 11]))
        few = run(panel, estimator, power=0.8)
        null = few.power_results["cs"][0]
        assert (null.n_simulations, null.n_simulation_failures) == (31, 2)
        assert few._n_effective["cs"] == pytest.approx(31 / 8)
        assert few._size_checks["cs"]["dates"] is True
        monkeypatch.setattr(CallawaySantAnna, "fit", failing([10, 11, 12, 13]))
        many = run(panel, estimator, power=0.8, event_study=True)
        assert many._size_checks["cs"]["dates"] is False
        assert np.isnan(many.mde["cs"]) and many.event_study_results == {}


class TestUnevenPeriods:
    GAPPED = np.r_[1:20, 21:42]

    @pytest.mark.parametrize(
        "periods, even",
        [
            ([5], True),
            ([5, 9], True),
            ([1, 3, 5], True),
            ([-4, -2, 0], True),
            ([1, 2, 4], False),
            ([202311, 202312, 202401], False),
        ],
    )
    def test_rule(self, periods, even):
        assert (_uneven_periods_problem(np.asarray(periods)) is None) is even

    def test_refused_for_a_rollout_only(self):
        panel = make_panel(periods=self.GAPPED)
        with pytest.raises(ValueError, match=r"evenly spaced.*19 to 21.*Number the periods"):
            run(panel, cohort_periods=[38, 40], treated_units={38: [1, 2], 40: [3]})
        assert run(panel, cohort_periods=[40], treated_units=UNITS).n_treated == 8


class TestLostWaves:
    @pytest.mark.parametrize("periods", [None, np.arange(-10, 30)])
    @pytest.mark.parametrize(
        "estimator, advice",
        [
            (StackedDiD(kappa_pre=2, kappa_post=2), "kappa_post can be at most 1"),
            (StackedDiD(kappa_pre=5, kappa_post=1), "kappa_pre can be at most 4"),
            (EfficientDiD(control_group="last_cohort"), "use another control_group"),
        ],
        ids=["stacked", "stacked-pre", "efficient"],
    )
    def test_refused_with_the_declared_period(self, estimator, advice, periods, monkeypatch):
        fits = []
        original = type(estimator).fit

        def counted(self, *args, **kwargs):
            fits.append(1)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(type(estimator), "fit", counted)
        panel = make_panel(periods=periods)
        first, second = (int(p) for p in np.unique(panel["period"])[[36, 38]])
        lost = first if "kappa_pre can" in advice else second
        with pytest.raises(ValueError, match=rf"units adopting at {lost}, .*{advice}"):
            run(
                panel,
                [estimator],
                cohort_periods=[first, second],
                treated_units={first: WAVES[37], second: WAVES[39]},
            )
        assert len(fits) == 1  # the settings decide it, so no other date is tried

    def test_a_wave_with_no_weight_is_refused(self):
        """StackedDiD lists the wave among its groups, but its population is zero."""
        panel = make_panel()
        panel["pop"] = np.where(panel["unit"].isin(WAVES[39]), 0.0, 1.0)
        estimator = StackedDiD(kappa_pre=2, kappa_post=1, weighting="population")
        with pytest.raises(ValueError, match="units adopting at 39, .*populations of those"):
            run(panel, [estimator], estimator_kwargs={"population": "pop"})

    def test_fits_that_lose_a_wave_are_not_scored(self):
        """A wave without weight in some random-units draws: those are lost, and counted."""
        panel = make_panel()
        estimator = {"st": StackedDiD(kappa_pre=2, kappa_post=1, weighting="population")}
        panel["pop"] = panel["unit"].isin(UNITS).astype(float)
        result = run(panel, estimator, estimator_kwargs={"population": "pop"}, power=0.8)
        assert result.power_results["st"][0].n_simulation_failures == 0
        assert result._units_cells["st"].n_simulation_failures > 9
        assert result._size_checks["st"]["units"] is False and np.isnan(result.mde["st"])

    def test_a_population_that_changes_over_time_is_refused(self):
        """It would weight the waves differently at different placebo dates."""
        panel = make_panel()
        first = panel["unit"].isin(WAVES[37])
        panel["pop"] = np.where(first & (panel["period"] > 20), 9.0, 1.0)
        kwargs = {"estimator_kwargs": {"population": "pop"}}
        weighted = StackedDiD(kappa_pre=2, kappa_post=1, weighting="population")
        with pytest.raises(ValueError, match=r"'pop' changes over time for 5 unit\(s\)"):
            run(panel, [weighted], **kwargs)
        # One wave has one weight whatever its population, so that design still runs.
        one = run(
            panel, [weighted], cohort_periods=[37], treated_units=WAVES[37], n_pre=4, **kwargs
        )
        assert one.power_results["StackedDiD"][0].n_simulations > 0
        panel["pop"] = np.where(first, 9.0, 1.0)
        fixed = run(panel, [weighted], **kwargs)
        assert fixed.power_results["StackedDiD"][0].n_simulations == 33

    def test_column_names_do_not_decide(self):
        """The user's own column names, a name the estimators use included."""
        names = {"unit": "weight", "period": "year"}
        panel = make_panel()
        panel["unit"] = panel["unit"].map("m{:02d}".format)
        waves = {period: [f"m{u:02d}" for u in units] for period, units in WAVES.items()}
        real = real_frame()
        real["unit"] = real["unit"].map("m{:02d}".format)
        found = []
        for rename in ({}, names):
            unit, time = rename.get("unit", "unit"), rename.get("period", "period")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = diagnose_design(
                    panel.rename(columns=rename),
                    "y",
                    unit,
                    time,
                    [ImputationDiD(), TwoStageDiD()],
                    cohort_periods=[37, 39],
                    treated_units=waves,
                    n_pre=N_PRE,
                    n_simulations=90,
                    seed=7,
                    progress=False,
                )
                lock = result.lock("ImputationDiD", data=panel.rename(columns=rename))
                status = lock.fit(real.rename(columns=rename), first_treat="g").status
            cells = [result.power_results[name][0] for name in ("ImputationDiD", "TwoStageDiD")]
            found.append((status, [(c.rejection_rate, c.n_simulations) for c in cells]))
        assert found[0] == found[1] and found[0][0] == "match"
        assert [n for _, n in found[0][1]] == [33, 33]

    def test_a_column_named_like_the_stack_weights(self):
        panel = make_panel().assign(_Q_weight=1.0)
        panel["pop"] = np.where(panel["unit"].isin(WAVES[39]), 0.0, 1.0)
        estimator = StackedDiD(kappa_pre=2, kappa_post=1, weighting="population")
        with pytest.raises(ValueError, match="units adopting at 39"):
            run(panel, [estimator], estimator_kwargs={"population": "pop"})
        made = run(panel.assign(pop=1.0), [estimator], estimator_kwargs={"population": "pop"})
        frame = real_frame().assign(_Q_weight=1.0)
        frame["pop"] = np.where(frame["unit"].isin(WAVES[39]), 0.0, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lock = made.lock(progress=False)
            fitted = lock.fit(frame, first_treat="g")
        assert rows(fitted)["n_cohorts"]["status"] == "deviates"

    @pytest.mark.parametrize(
        "estimator",
        [
            CallawaySantAnna(),
            CallawaySantAnna(anticipation=1),
            SunAbraham(),
            ImputationDiD(),
            TwoStageDiD(),
            EfficientDiD(),
            StackedDiD(kappa_pre=2, kappa_post=1),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_waves_read_from_a_fit(self, estimator):
        """Agrees with the estimate itself: an effect on one wave alone raises it."""
        frame = hand_frame(make_panel(), 37)
        result = fit(estimator, frame)
        assert _waves_in_estimate(result) == {37, 39}
        for wave in (37, 39):
            moved = frame.copy()
            moved.loc[(moved["g"] == wave) & (moved["period"] >= wave), "y"] += 1.0
            assert fit(estimator, moved).att > result.att + 0.05

    def test_random_assignment_locks_still_match_their_own_fit(self):
        """The wave rules apply to declared units only."""
        panel = make_panel(20)
        result = run(
            panel,
            [CallawaySantAnna()],
            cohort_periods=[13, 17],
            treated_units=None,
            n_treated=12,
            n_pre=None,
            n_simulations=5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            made = result.lock(progress=False)
            frame = real_frame({13: list(range(6)), 17: list(range(6, 12))}, n_periods=20)
            assert made.fit(frame, first_treat="g").status == "match"


class TestReporting:
    def test_result_and_dictionary(self, rollout):
        _, result = rollout
        assert result.treated_units == UNITS
        assert result.treated_periods == [37] * 5 + [39] * 3
        assert result.n_treated == 8
        record = result.to_dict()
        assert record["treated_units"] == UNITS
        assert record["treated_periods"] == [37] * 5 + [39] * 3

    def test_summary(self, rollout):
        text = rollout[1].summary()
        assert "Declared adoption periods:       37 (5 units), 39 (3 units)" in text
        assert "Periods per fit (pre + post):    4 + 4" in text
        assert "in waves of 5 + 3" in " ".join(text.split())
        assert max(len(line) for line in text.splitlines()) <= 100

    def test_results_pickled_before_the_field(self, rollout):
        old = pickle.loads(pickle.dumps(rollout[1]))
        state = dict(old.__dict__)
        del state["treated_periods"]
        restored = type(old).__new__(type(old))
        restored.__setstate__(state)
        assert restored.treated_periods is None

    def test_one_unit_wave(self):
        panel = make_panel()
        with pytest.warns(UserWarning) as caught:
            result = diagnose_design(
                panel,
                "y",
                "unit",
                "period",
                [CallawaySantAnna()],
                cohort_periods=[37, 39],
                treated_units={37: UNITS[:7], 39: [20]},
                n_pre=4,
                n_simulations=90,
                seed=7,
                progress=False,
            )
        assert any(str(w.message).startswith(f"[{CS}]") for w in caught)
        assert "39 (1 unit)" in result.summary()
        checks = result._size_checks[CS]
        assert result.size_controlled[CS] == (checks["dates"] and checks["units"])


class TestEventStudyAndPlanning:
    def test_layout_is_that_of_the_declared_schedule(self, rollout):
        panel, result = rollout
        surface = result.event_study_results["cs"]
        direct = fit(result.estimators["cs"], hand_frame(panel, 37)).aggregate("event_study")
        assert list(surface.event_time) == list(direct.event_time) == list(range(-6, 4))
        # StackedDiD keeps complete windows around both waves.
        assert list(result.event_study_results["st"].event_time) == [-2, -1, 0, 1]

    def test_coefficients_are_the_mean_over_the_dates(self, rollout):
        panel, result = rollout
        surface = result.event_study_results["cs"]
        att = [
            fit(result.estimators["cs"], hand_frame(panel, first)).aggregate("event_study").att
            for first in FIRST_DATES
        ]
        np.testing.assert_allclose(surface.att, np.mean(att, axis=0), atol=1e-10)

    @pytest.mark.parametrize("n_periods, recorded", [(26, True), (25, False)])
    def test_fewest_dates(self, n_periods, recorded):
        """9 coefficients need 19 dates; the diagnosis alone needs 16."""
        first = n_periods - 3
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = diagnose_design(
                make_panel(n_periods),
                "y",
                "unit",
                "period",
                {"cs": CallawaySantAnna(base_period="universal")},
                cohort_periods=[first, first + 2],
                treated_units={first: WAVES[37], first + 2: WAVES[39]},
                n_pre=4,
                n_simulations=90,
                seed=7,
                progress=False,
                event_study=True,
            )
        assert result.power_results["cs"][0].n_simulations == n_periods - 7
        assert ("cs" in result.event_study_results) is recorded
        text = " ".join(str(w.message) for w in caught)
        assert ("a shorter gap between waves" in text) is not recorded

    def test_planned_power_is_a_count_over_the_dates(self, rollout):
        _, result = rollout
        surface = result.event_study_results["cs"]
        record = getattr(surface, _PRETEST_RECORD)
        assert list(record["labels"]) == [-6, -5, -4, -3, -2]
        planned = PreTrendsPower().fit(surface)
        lower, upper = record["ci_lower"], record["ci_upper"]
        rejects = np.any((lower > 0) | (upper < 0), axis=1)
        assert planned.power_at(0.0) == pytest.approx(np.mean(rejects))
        near = PreTrendsPower().fit(surface, pre_periods=[-3, -2])
        rejects = np.any((lower[:, 3:] > 0) | (upper[:, 3:] < 0), axis=1)
        assert near.power_at(0.0) == pytest.approx(np.mean(rejects))
        table = PreTrendsPower().power_by_pre_periods(surface)
        assert len(table) == 5

    def test_sensitivity_power_is_a_count_over_the_dates(self, rollout):
        panel, result = rollout
        honest = HonestDiD(method="relative_magnitude")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = honest.power_by_M(
                result.event_study_results["cs"], M_grid=[0.5], progress=False
            )
            rejects = []
            for first in FIRST_DATES:
                fitted = fit(result.estimators["cs"], hand_frame(panel, first))
                robust = honest.fit(fitted.aggregate("event_study"), M=0.5)
                rejects.append(robust.ci_lb > 0 or robust.ci_ub < 0)
        assert table.iloc[0]["n_simulations"] == 33
        assert table.iloc[0]["placebo_rejection_rate"] == pytest.approx(np.mean(rejects))


class TestLock:
    def test_round_trip(self, lock):
        assert lock.schema_version == "1.4"
        assert lock.treated_units == [_encode_cell(unit) for unit in UNITS]
        assert lock.treated_periods == [37] * 5 + [39] * 3
        assert lock.n_pre == 4 and lock._n_post() == 4
        assert DesignLock.from_json(lock.to_json()) == lock
        assert "37 (5 units), 39 (3 units)" in lock.summary()

    def _resealed(self, lock, **changes):
        """An edited payload with a digest that fits it, so only the rules can refuse it."""
        payload = lock.to_dict()
        del payload["sha256"]
        for key, value in changes.items():
            if value is None:
                del payload[key]
            else:
                payload[key] = value
        return {**payload, "sha256": _lock_digest(payload)}

    @pytest.mark.parametrize(
        "changes, match",
        [
            ({"treated_periods": None}, "needs treated_periods"),
            ({"treated_periods": [37] * 5 + [39] * 2}, "one adoption period for each"),
            ({"treated_periods": "37"}, "one adoption period for each"),
            ({"treated_periods": [37] * 8}, "do not name the same periods"),
            ({"treated_periods": [37] * 5 + [38] * 3}, "do not name the same periods"),
            ({"cohort_periods": [37]}, "applies only to"),
        ],
    )
    def test_malformed_files(self, lock, changes, match):
        with pytest.raises(ValueError, match=match):
            DesignLock.from_dict(self._resealed(lock, **changes))

    def test_edited_file(self, lock):
        payload = lock.to_dict()
        payload["treated_periods"] = [37] * 4 + [39] * 4
        with pytest.raises(ValueError, match="sha256"):
            DesignLock.from_dict(payload)

    @pytest.mark.parametrize("version", ["1.0", "1.1"])
    def test_older_locks_load(self, version):
        """One adoption period: the payload of an older file has no new key."""
        made = run(make_panel(), cohort_periods=[39], treated_units=UNITS).lock(progress=False)
        old = self._resealed(made, schema_version=version, recent_gap=None)
        assert not {"treated_periods", "recent_gap"} & set(old)
        loaded = DesignLock.from_dict(old)
        assert loaded.sha256 == old["sha256"] and loaded.treated_periods is None

    def test_a_file_written_by_schema_1_1_loads(self):
        loaded = DesignLock.from_json(LOCK_1_1)
        assert loaded.schema_version == "1.1" and loaded.treated_periods is None
        assert json.loads(loaded.to_json()) == json.loads(LOCK_1_1)
        assert loaded.n_pre == 2 and loaded._n_post() == 1

    @pytest.mark.parametrize("text, version", [(LOCK_1_0, "1.0"), (LOCK_1_2, "1.2")])
    def test_files_written_by_earlier_versions_load(self, text, version):
        loaded = DesignLock.from_json(text)
        assert loaded.schema_version == version and loaded.recent_gap is None
        assert json.loads(loaded.to_json()) == json.loads(text)
        declared = version == "1.2"
        assert loaded.treated_periods == ([12, 12, 13, 13] if declared else None)
        assert ("not recorded" in loaded.summary()) is declared

    def test_a_file_written_by_schema_1_3_loads(self):
        loaded = DesignLock.from_json(LOCK_1_3)
        assert loaded.schema_version == "1.3" and loaded.estimand is None
        assert set(loaded.recent_gap) == {"recent", "earlier"}
        assert json.loads(loaded.to_json()) == json.loads(LOCK_1_3)

    def test_recent_gap_pools_the_waves(self, rollout, lock):
        panel, result = rollout
        values = panel["y"].to_numpy().reshape(N_UNITS, -1).T
        assert result.recent_gap == _recent_gap(values, UNITS, N_PRE)
        assert lock.recent_gap == result.recent_gap

    def test_rerun_repeats_the_dates(self, rollout):
        panel, result = rollout
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            made = result.lock("imp", data=panel, progress=False)
        compared = [r for r in made.comparison_results if r["label"] == "imp"]
        for before, after in zip(compared, made.rerun_results):
            assert before["rejection_rate"] == after["rejection_rate"]
            assert before["mean_estimate"] == after["mean_estimate"]
        assert made.treated_periods == [37] * 5 + [39] * 3


class TestFitAndReconcile:
    def fitted(self, lock, frame, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return lock.fit(frame, first_treat="g", **kwargs)

    def test_match(self, lock):
        frame = real_frame()
        reconciliation = self.fitted(lock, frame)
        assert reconciliation.status == "match"
        assert rows(reconciliation)["treated_units"]["locked"] == [
            sorted(_encode_cell(u) for u in units) for units in WAVES.values()
        ]
        # The window is 4 periods before the first wave and 4 from it.
        direct = fit(CallawaySantAnna(), frame[frame["period"].between(37, 44)])
        assert reconciliation.results.att == direct.att

    def test_swapped_units_deviate(self, lock):
        waves = {41: [1, 0, 7, 9, 12], 43: [3, 5, 20]}
        assert deviating(self.fitted(lock, real_frame(waves))) == {"treated_units"}

    def test_another_gap_deviates(self, lock):
        waves = {41: WAVES[37], 42: WAVES[39]}
        assert deviating(self.fitted(lock, real_frame(waves))) == {"n_post_by_cohort"}

    @pytest.mark.parametrize(
        "waves, n_periods, match",
        [
            ({41: UNITS}, 44, "for 2 adoption periods; data has 1"),
            ({41: [3, 0], 42: [7, 9], 43: [1]}, 44, "for 2 adoption periods; data has 3"),
            ({41: WAVES[37], 45: WAVES[39]}, 48, "adopting at 45 start after it ends"),
            ({41: WAVES[37], 46: WAVES[39]}, 44, "46 that are not periods of data"),
        ],
    )
    def test_fit_refuses(self, lock, waves, n_periods, match):
        with pytest.raises(ValueError, match=match):
            self.fitted(lock, real_frame(waves, n_periods=n_periods))

    def test_fit_refuses_uneven_and_unobserved_periods(self, lock):
        calendar = np.r_[1:43, 44:46]
        frame = real_frame({41: WAVES[37], 44: WAVES[39]}, periods=calendar)
        with pytest.raises(ValueError, match="evenly spaced"):
            self.fitted(lock, frame)
        frame = real_frame({81: WAVES[37], 84: WAVES[39]}, periods=np.arange(1, 89, 2))
        with pytest.raises(ValueError, match="84 that are not periods of data"):
            self.fitted(lock, frame)

    def test_a_gap_before_the_window_does_not_matter(self, lock):
        frame = real_frame({42: WAVES[37], 44: WAVES[39]}, periods=np.r_[1:20, 21:46])
        assert deviating(self.fitted(lock, frame)) == {"data_sha256"}

    @pytest.mark.parametrize("step, expected", [(1, set()), (2, {"n_post_by_cohort", "n_pre"})])
    def test_another_distance_between_periods_deviates(self, lock, step, expected):
        """The same counts on a calendar of another step; a moved origin alone matches."""
        frame = make_panel(periods=100 + step * np.arange(1, 9))
        first, second = 100 + 5 * step, 100 + 7 * step
        frame["g"] = 0
        frame.loc[frame["unit"].isin(WAVES[37]), "g"] = first
        frame.loc[frame["unit"].isin(WAVES[39]), "g"] = second
        reconciliation = self.fitted(lock, frame)
        assert deviating(reconciliation) == expected
        if expected:
            realized = rows(reconciliation)["n_post_by_cohort"]["realized"]
            assert realized == "consecutive periods are 2 apart, and 1 apart in the diagnosis"
            assert reconciliation.choices_status == "match"
            assert design_difference_text(reconciliation._design_differences()) == (
                "Not matching the lock for a reason that `DesignLock.reconcile` gives: "
                "post-periods by cohort, pre-periods."
            )

    @pytest.mark.parametrize("missing", [(43, 44), (42,)], ids=["post", "baseline"])
    def test_a_wave_without_usable_outcomes_deviates(self, lock, missing):
        """Missing outcomes leave the rows, so only the fit shows that the wave is out."""
        frame = real_frame()
        late = frame["unit"].isin(WAVES[39])
        frame.loc[late & frame["period"].isin(missing), "y"] = np.nan
        reconciliation = self.fitted(lock, frame)
        assert deviating(reconciliation) == {"n_cohorts"}
        assert "left out" in rows(reconciliation)["n_cohorts"]["realized"]
        # The data hold both waves, so no report may call this a difference of the data.
        assert reconciliation._design_differences() == [{"item": "n_cohorts", "explained": True}]
        frame = real_frame()
        frame.loc[late & (frame["period"] == 43), "y"] = np.nan  # one of two post periods
        assert deviating(self.fitted(lock, frame)) == set()

    def test_an_extra_wave_is_not_called_left_out(self, lock):
        """A hand fit of three waves against a two-wave lock, passed as ``results=``."""
        frame = real_frame({41: WAVES[37], 42: [2], 43: WAVES[39]})
        estimator = lock.to_estimator()
        reconciliation = lock.reconcile(
            estimator,
            results=fit(estimator, frame),
            data=frame,
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
        )
        row = rows(reconciliation)["n_cohorts"]
        assert row["status"] == "deviates" and "left out" not in str(row["realized"])
        assert "3" in str(row["realized"])

    def test_a_wave_the_estimator_trims_deviates(self):
        """The real gap is longer than planned, so StackedDiD's window no longer fits."""
        made = run(make_panel(), [StackedDiD(kappa_pre=2, kappa_post=1)]).lock(progress=False)
        frame = real_frame({41: WAVES[37], 44: WAVES[39]})
        reconciliation = self.fitted(made, frame)
        assert list(reconciliation.results.groups) == [41]
        assert {"n_cohorts", "n_post_by_cohort"} <= deviating(reconciliation)
        assert "left out" in rows(reconciliation)["n_cohorts"]["realized"]

    def reconcile(self, lock, frame, **columns):
        return lock.reconcile(
            lock.to_estimator(), outcome="y", unit="unit", time="period", data=frame, **columns
        )

    @pytest.mark.parametrize(
        "waves, periods, expected, reason",
        [
            (
                {41: UNITS},
                None,
                {"n_cohorts", "n_post_by_cohort", "treated_units", "n_pre"},
                "1 adoption period(s) instead of 2",
            ),
            (
                {41: [3, 0, 7, 9], 42: [12], 43: WAVES[39]},
                None,
                {"n_cohorts", "n_post_by_cohort", "treated_units", "n_pre"},
                "3 adoption period(s) instead of 2",
            ),
            (
                {},
                None,
                {"n_treated", "n_cohorts", "n_post_by_cohort", "treated_units", "n_pre"},
                "no treated unit",
            ),
            (
                {41: WAVES[37], 44: WAVES[39]},
                [37, 38, 39, 40, 41, 42, 44, 45],
                {"n_post_by_cohort", "n_pre"},
                "not evenly spaced",
            ),
            (
                {45: WAVES[37], 50: WAVES[39]},
                np.arange(37, 53, 2),
                {"n_post_by_cohort", "n_pre"},
                "50 are not periods of the data",
            ),
        ],
    )
    def test_reconcile_deviates(self, lock, waves, periods, expected, reason):
        periods = np.arange(37, 45) if periods is None else periods
        reconciliation = self.reconcile(lock, real_frame(waves, periods=periods), first_treat="g")
        timing = {"n_treated", "n_cohorts", "n_post_by_cohort", "treated_units", "n_pre"}
        assert deviating(reconciliation) & timing == expected
        assert reason in str(rows(reconciliation)["n_pre"]["realized"])

    @pytest.mark.parametrize(
        "periods, reason",
        [
            ([101, 102, 103, 104, 105, 106, 108, 109], "not evenly spaced"),
            (range(101, 117, 2), "2 apart, and 1 apart in the diagnosis"),
            ([101.1, 102.8, 103.1, 104.8, 105.1, 106.8, 107.1, 108.8], "not whole numbers"),
            (range(101, 109), None),
        ],
    )
    def test_the_calendar_is_checked_without_first_treat(self, lock, periods, reason):
        frame = real_frame({103: WAVES[37]}, periods=list(periods))
        reconciliation = self.reconcile(lock, frame)
        timing = {"n_post_by_cohort", "n_pre"}
        assert deviating(reconciliation) & timing == (timing if reason else set())
        if reason:
            assert reason in rows(reconciliation)["n_pre"]["realized"]

    def test_another_estimator_deviates_by_name(self, lock):
        """Its results may store their effects differently; the waves are not read."""
        frame = real_frame()
        estimator = WooldridgeDiD()
        results = estimator.fit(frame, outcome="y", unit="unit", time="period", first_treat="g")
        reconciliation = lock.reconcile(
            estimator,
            results=results,
            data=frame,
            outcome="y",
            unit="unit",
            time="period",
            first_treat="g",
        )
        assert "estimator_name" in deviating(reconciliation)
        assert "n_cohorts" not in deviating(reconciliation)

    def test_treatment_and_post_cannot_show_waves(self, lock):
        frame = real_frame()
        frame = frame[frame["period"] >= 37].copy()
        frame["d"] = (frame["g"] > 0).astype(int)
        frame["post"] = (frame["period"] >= 41).astype(int)
        checks = rows(self.reconcile(lock, frame, treatment="d", post="post"))
        for item in ("treated_units", "n_cohorts", "n_post_by_cohort", "n_pre"):
            assert checks[item]["status"] == "deviates", item
            assert "pass first_treat=" in checks[item]["realized"], item
        assert checks["n_treated"]["status"] == "match"

    def test_an_uneven_calendar_is_named_beside_the_missing_first_treat(self, lock):
        frame = real_frame({103: WAVES[37]}, periods=[101, 102, 103, 104, 105, 106, 108, 109])
        frame["d"] = (frame["g"] > 0).astype(int)
        frame["post"] = (frame["period"] >= 103).astype(int)
        checks = rows(self.reconcile(lock, frame, treatment="d", post="post"))
        for item in ("n_post_by_cohort", "n_pre"):
            assert "pass first_treat=" in checks[item]["realized"], item
            assert "not evenly spaced" in checks[item]["realized"], item

    def test_one_period_lock_against_two_waves_is_unchanged(self):
        """Only the count, the windows and n_pre deviate; the set of units matches."""
        made = run(make_panel(), cohort_periods=[39], treated_units=UNITS).lock(progress=False)
        frame = real_frame()
        checks = rows(self.reconcile(made, frame[frame["period"] >= 37], first_treat="g"))
        assert checks["treated_units"]["status"] == "match"
        assert checks["n_pre"]["realized"] == "several adoption periods"
        with pytest.raises(ValueError, match="diagnosed for one adoption period; data has 2"):
            self.fitted(made, frame)
