"""Tests for ``event_study()``, the shared entry point of the staggered estimators."""

import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff as dd
from diff_diff._event_study import _ROSTER
from diff_diff.pretrends import _MVN_CDF_SUPPORTS_RNG
from diff_diff.results_base import EVENT_STUDY_SCHEMA, build_event_study_surface

COLUMNS = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")
BY_NAME = {
    "CallawaySantAnna": dict(base_period="universal"),
    "SunAbraham": {},
    "ImputationDiD": dict(pretrends=True),
    "TwoStageDiD": dict(pretrends=True),
    "EfficientDiD": {},
    "WooldridgeDiD": {},
    "StackedDiD": {},
    "LPDiD": {},
}
# One non-default configuration per class.
CONFIGURED = {
    "CallawaySantAnna": dict(control_group="not_yet_treated", anticipation=1),
    "SunAbraham": dict(alpha=0.1),
    "ImputationDiD": dict(horizon_max=3),
    "TwoStageDiD": dict(anticipation=1),
    "EfficientDiD": dict(pt_assumption="post"),
    "WooldridgeDiD": dict(control_group="never_treated"),
    "StackedDiD": dict(kappa_pre=2, kappa_post=2),
    "LPDiD": dict(pre_window=3, post_window=3, reweight=True),
}
ALIASES = {
    "CS": "CallawaySantAnna",
    "SA": "SunAbraham",
    "BJS": "ImputationDiD",
    "EDiD": "EfficientDiD",
    "ETWFE": "WooldridgeDiD",
}
NUMERIC = ["att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper", "n", "df"]
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def make_panel(n_units=200, seed=1):
    df = dd.generate_staggered_data(n_units=n_units, n_periods=10, seed=seed)
    rng = np.random.default_rng(0)
    units = df["unit"].unique()
    by_unit = {u: i for i, u in enumerate(units)}
    position = df["unit"].map(by_unit).to_numpy()
    df["x"] = rng.normal(size=len(units))[position]
    df["xt"] = rng.normal(size=len(df))
    df["weight"] = rng.uniform(0.5, 2.0, size=len(units))[position]
    df["stratum"] = df["unit"] % 4
    df["psu"] = df["unit"] % 40
    df["region"] = df["unit"] % 25
    return df


@pytest.fixture(scope="module")
def panel():
    return make_panel()


def strata_design():
    return dd.SurveyDesign(weights="weight", strata="stratum", psu="psu")


def direct(name, data, params, **fit):
    """The same event study from the class itself."""
    estimator = getattr(dd, name)(**params)
    columns = dict(COLUMNS)
    if name == "LPDiD":
        del columns["first_treat"]
        data = data.assign(
            d=((data["first_treat"] > 0) & (data["period"] >= data["first_treat"])).astype(int)
        )
        columns["treatment"] = "d"
    results = estimator.fit(data, **columns, **fit)
    if name not in ("SunAbraham", "LPDiD"):
        results = results.aggregate("event_study")
    return build_event_study_surface(results)


def table(surface):
    return surface.to_dataframe().set_index("event_time")


def assert_same(actual, expected):
    """Bit-exact tables and covariance, with the same provenance."""
    assert isinstance(actual, dd.EventStudyResults)
    pd.testing.assert_frame_equal(actual.to_dataframe(), expected.to_dataframe(), check_exact=True)
    assert tuple(actual.to_dataframe().columns[: len(EVENT_STUDY_SCHEMA)]) == EVENT_STUDY_SCHEMA
    for name in ("source", "alpha", "anticipation", "base_period", "n_kind", "reference_period"):
        assert getattr(actual, name) == getattr(expected, name), name
    assert (actual.vcov is None) == (expected.vcov is None)
    if expected.vcov is not None:
        np.testing.assert_array_equal(actual.vcov, expected.vcov)


def test_roster_is_the_documented_one():
    assert [entry.cls.__name__ for entry in _ROSTER] == list(BY_NAME)
    assert {e.cls.__name__: e.aligned for e in _ROSTER} == BY_NAME
    for alias, name in ALIASES.items():
        assert getattr(dd, alias) is getattr(dd, name)


class TestMatchesTheClass:
    @pytest.mark.parametrize("name", BY_NAME)
    def test_by_name(self, panel, name):
        surface = dd.event_study(panel, **COLUMNS, estimator=name)
        assert_same(surface, direct(name, panel, BY_NAME[name]))

    @pytest.mark.parametrize("alias", ALIASES)
    def test_by_alias(self, panel, alias):
        assert_same(
            dd.event_study(panel, **COLUMNS, estimator=alias),
            dd.event_study(panel, **COLUMNS, estimator=ALIASES[alias]),
        )

    @pytest.mark.parametrize("name", CONFIGURED)
    def test_by_instance(self, panel, name):
        estimator = getattr(dd, name)(**CONFIGURED[name])
        before = estimator.get_params()
        surface = dd.event_study(panel, **COLUMNS, estimator=estimator)
        assert_same(surface, direct(name, panel, CONFIGURED[name]))
        assert estimator.get_params() == before
        if name != "LPDiD":  # its headline is a pooled estimate, not computed here
            assert np.isfinite(estimator.results_.att)

    @pytest.mark.parametrize("name", [n for n in BY_NAME if n != "WooldridgeDiD"])
    def test_covariates(self, panel, name):
        params = dict(balance="entropy") if name == "StackedDiD" else BY_NAME[name]
        estimator = getattr(dd, name)(**params)
        # Unit fixed effects absorb a covariate that does not vary over time.
        absorbs = name in ("SunAbraham", "ImputationDiD", "TwoStageDiD")
        covariates = ["xt"] if absorbs else ["x"]
        surface = dd.event_study(panel, **COLUMNS, estimator=estimator, covariates=covariates)
        assert_same(surface, direct(name, panel, params, covariates=covariates))
        without = direct(name, panel, params if name != "StackedDiD" else {})
        assert table(surface)["se"][0] != pytest.approx(table(without)["se"][0], rel=1e-6)

    @pytest.mark.parametrize("name", BY_NAME)
    def test_survey_design(self, panel, name):
        surface = dd.event_study(panel, **COLUMNS, estimator=name, survey_design=strata_design())
        expected = direct(name, panel, BY_NAME[name], survey_design=strata_design())
        assert_same(surface, expected)
        unweighted = direct(name, panel, BY_NAME[name])
        assert table(surface)["att"][0] != table(unweighted)["att"][0]

    @pytest.mark.parametrize("name", [n for n in BY_NAME if n not in ("StackedDiD", "LPDiD")])
    def test_bootstrap_instance(self, panel, name):
        data = panel[panel["unit"] < 80]
        params = dict(n_bootstrap=29, seed=3)
        surface = dd.event_study(data, **COLUMNS, estimator=getattr(dd, name)(**params))
        assert_same(surface, direct(name, data, params))
        analytical = table(direct(name, data, {}))
        # WooldridgeDiD bootstraps only its overall estimate, as the docs say.
        changed = table(surface)["se"][0] != pytest.approx(analytical["se"][0], rel=1e-9)
        assert changed == (name != "WooldridgeDiD")

    def test_an_instance_is_not_aligned(self, panel):
        surface = dd.event_study(panel, **COLUMNS, estimator=dd.CallawaySantAnna())
        assert surface.base_period == "varying"
        assert surface.reference_periods == []
        for cls in (dd.ImputationDiD, dd.TwoStageDiD):
            surface = dd.event_study(panel, **COLUMNS, estimator=cls())
            assert table(surface).index.min() == -1

    def test_subclass_instance(self, panel):
        class Mine(dd.SunAbraham):
            pass

        surface = dd.event_study(panel, **COLUMNS, estimator=Mine())
        assert_same(surface, direct("SunAbraham", panel, {}))


class TestAlignment:
    """By name, only pre-period rows differ from the class default."""

    PANELS = {
        "balanced": lambda df: df,
        "unbalanced": lambda df: df[np.random.default_rng(0).random(len(df)) > 0.08],
        "missing_period": lambda df: df[df["period"] != 4],
        "early_cohort": lambda df: df.assign(
            first_treat=df["first_treat"].where(df["unit"] % 17 != 0, 1)
        ),
        "no_never_treated": lambda df: df[df["first_treat"] > 0],
    }

    @pytest.mark.parametrize("which", PANELS)
    @pytest.mark.parametrize("fit", ["plain", "x", "xt", "survey"])
    @pytest.mark.parametrize("name", ["CallawaySantAnna", "ImputationDiD", "TwoStageDiD"])
    def test_post_periods_are_unchanged(self, panel, which, fit, name):
        data = self.PANELS[which](panel)
        keywords = {
            "plain": {},
            "x": dict(covariates=["x"]),
            "xt": dict(covariates=["xt"]),
            "survey": dict(survey_design=strata_design()),
        }[fit]
        if name == "CallawaySantAnna" and which == "no_never_treated":
            with pytest.raises(ValueError, match="No never-treated units"):
                dd.event_study(data, **COLUMNS, estimator=name, **keywords)
            return
        aligned = table(dd.event_study(data, **COLUMNS, estimator=name, **keywords))
        default = table(direct(name, data, {}, **keywords))
        assert (aligned.index < -1).any()
        pd.testing.assert_frame_equal(
            aligned.loc[aligned.index >= 0, NUMERIC],
            default.loc[default.index >= 0, NUMERIC],
            rtol=1e-9,
            atol=1e-12,
        )

    def test_unidentified_horizons_stay_undefined(self, panel):
        data = panel[panel["first_treat"] > 0]
        rows = table(dd.event_study(data, **COLUMNS, estimator="TwoStageDiD"))
        undefined = rows[~rows["is_reference"] & rows["att"].isna()]
        assert len(undefined) > 0
        assert (undefined["n"] > 0).all()
        columns = ["att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper", "df"]
        assert undefined[columns].isna().all().all()


@pytest.fixture(scope="module")
def sparse_brr():
    """A panel whose last cohort has 3 units, with 12 half-sample replicates.

    Some replicates leave out that cohort, so its far leads cannot be
    estimated there.
    """
    df = dd.generate_staggered_data(n_units=120, n_periods=10, seed=0)
    late = df.loc[df["first_treat"] == 7, "unit"].unique()
    df = df[~df["unit"].isin(late[3:])].copy()
    units = df["unit"].unique()
    position = df["unit"].map({u: i for i, u in enumerate(units)}).to_numpy()
    half = np.random.default_rng(0).integers(0, 2, (len(units), 12))
    df["weight"] = 1.0
    columns = [f"rep{i}" for i in range(12)]
    for i, column in enumerate(columns):
        df[column] = 2.0 * half[position, i]
    design = dd.SurveyDesign(weights="weight", replicate_weights=columns, replicate_method="BRR")
    return df, design


class TestReplicateWeights:
    def test_imputation_did_leaves_pre_periods_out_and_warns(self, sparse_brr):
        data, design = sparse_brr
        with pytest.raises(NotImplementedError, match="pretrends=False"):
            direct("ImputationDiD", data, dict(pretrends=True), survey_design=design)
        with pytest.warns(UserWarning, match="ImputationDiD is fitted without pre-period") as seen:
            surface = dd.event_study(
                data, **COLUMNS, estimator="ImputationDiD", survey_design=design
            )
        ours = [w for w in seen if "without pre-period rows" in str(w.message)]
        assert len(ours) == 1 and ours[0].filename == __file__
        assert_same(surface, direct("ImputationDiD", data, {}, survey_design=design))

    def test_two_stage_did_reports_pre_periods(self, sparse_brr):
        """A far lead that some replicates cannot estimate changes no other row."""
        data, design = sparse_brr
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            surface = dd.event_study(data, **COLUMNS, estimator="TwoStageDiD", survey_design=design)
        assert not any("without pre-period rows" in str(w.message) for w in seen)
        assert_same(
            surface, direct("TwoStageDiD", data, dict(pretrends=True), survey_design=design)
        )
        aligned = table(surface)
        leads = aligned[aligned.index < -1]
        assert leads["se"].isna().any() and (leads["se"] > 0).any()
        default = table(direct("TwoStageDiD", data, {}, survey_design=design))
        pd.testing.assert_frame_equal(
            aligned.loc[aligned.index >= 0, NUMERIC],
            default.loc[default.index >= 0, NUMERIC],
            rtol=1e-9,
            atol=1e-12,
        )

    def test_two_stage_did_pre_periods_can_lower_the_shared_df(self, sparse_brr):
        """Only through replicates with scale 0, which no standard error uses."""
        data, _ = sparse_brr
        names = [f"rep{i}" for i in range(12)]
        late = data.loc[data["first_treat"] == 7]
        lost = [not (late[name] > 0).any() for name in names]
        assert 0 < sum(lost) < 11
        design = dd.SurveyDesign(
            weights="weight",
            replicate_weights=names,
            replicate_method="JKn",
            replicate_strata=[i % 2 for i in range(12)],
            replicate_rscales=[0.0 if gone else 0.5 for gone in lost],
        )
        aligned = table(
            dd.event_study(data, **COLUMNS, estimator="TwoStageDiD", survey_design=design)
        )
        default = table(direct("TwoStageDiD", data, {}, survey_design=design))
        for column in ("att", "se"):
            np.testing.assert_allclose(aligned[column][0], default[column][0], rtol=1e-9)
        assert (aligned["df"][0], default["df"][0]) == (11 - sum(lost), 11)
        assert aligned["conf_int_upper"][0] > default["conf_int_upper"][0]

    def test_an_instance_runs_as_configured(self, sparse_brr):
        data, design = sparse_brr
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            surface = dd.event_study(
                data,
                **COLUMNS,
                estimator=dd.ImputationDiD(pretrends=False),
                survey_design=design,
            )
        assert not any("without pre-period rows" in str(w.message) for w in seen)
        assert_same(surface, direct("ImputationDiD", data, {}, survey_design=design))

    @pytest.mark.parametrize("name", ["SunAbraham", "EfficientDiD", "StackedDiD"])
    def test_estimators_without_alignment(self, sparse_brr, name):
        data, design = sparse_brr
        surface = dd.event_study(data, **COLUMNS, estimator=name, survey_design=design)
        assert_same(surface, direct(name, data, {}, survey_design=design))
        assert table(surface)["se"][0] > 0

    def test_callaway_santanna_stays_aligned(self, sparse_brr):
        data, design = sparse_brr
        surface = dd.event_study(data, **COLUMNS, estimator="CS", survey_design=design)
        assert surface.base_period == "universal"
        aligned = table(surface)
        default = table(direct("CallawaySantAnna", data, {}, survey_design=design))
        pd.testing.assert_frame_equal(
            aligned.loc[aligned.index >= 0, NUMERIC],
            default.loc[default.index >= 0, NUMERIC],
            rtol=1e-9,
            atol=1e-12,
        )


class TestNeverTreatedCodes:
    @staticmethod
    def recode(panel, which):
        cohorts = panel["first_treat"].astype(float)
        never = cohorts == 0
        if which == "mixed":
            never &= panel["unit"] % 2 == 0
        return panel.assign(first_treat=cohorts.mask(never, np.inf))

    @pytest.mark.parametrize("which", ["inf", "mixed"])
    @pytest.mark.parametrize(
        "estimator",
        list(BY_NAME) + [dict(control_group="never_treated")],
        ids=lambda e: e if isinstance(e, str) else "WooldridgeDiD-never_treated",
    )
    def test_inf_means_the_same_as_zero(self, panel, which, estimator):
        def choose():
            return estimator if isinstance(estimator, str) else dd.WooldridgeDiD(**estimator)

        data = self.recode(panel, which)
        assert np.isinf(data["first_treat"]).any()
        before = data.copy()
        surface = dd.event_study(data, **COLUMNS, estimator=choose())
        assert_same(surface, dd.event_study(panel, **COLUMNS, estimator=choose()))
        pd.testing.assert_frame_equal(data, before)

    @pytest.mark.parametrize("name", BY_NAME)
    def test_results_never_show_an_added_column(self, panel, name):
        estimator = getattr(dd, name)()
        dd.event_study(self.recode(panel, "mixed"), **COLUMNS, estimator=estimator)
        for attribute, value in vars(estimator.results_).items():
            if isinstance(value, pd.DataFrame):
                assert not [c for c in value if "_event_study_" in str(c)], attribute
        if name == "StackedDiD":
            assert "first_treat" in estimator.results_.stacked_data

    def test_the_callers_column_keeps_its_other_role(self, panel):
        data = self.recode(panel, "mixed")
        params = dict(cluster="first_treat")
        surface = dd.event_study(data, **COLUMNS, estimator=dd.CallawaySantAnna(**params))
        expected = table(direct("CallawaySantAnna", data, params))
        # Only the event-time dtype differs: whole numbers here, floats there.
        np.testing.assert_array_equal(table(surface)[NUMERIC], expected[NUMERIC])
        np.testing.assert_array_equal(table(surface).index, expected.index)
        one_code = direct("CallawaySantAnna", panel, params)
        assert table(surface)["se"][0] != table(one_code)["se"][0]


class TestAddedColumns:
    """A column added for the fit must not stand in for one the caller lacks."""

    def test_added_names_are_new_on_every_call(self, panel, monkeypatch):
        """So no name the caller passes, in whatever form, can be one of them."""
        data = TestNeverTreatedCodes.recode(panel, "inf")
        added = []
        original = dd.LPDiD.fit

        def spy(self, frame, **kwargs):
            added.append(set(frame.columns) - set(data.columns))
            return original(self, frame, **kwargs)

        monkeypatch.setattr(dd.LPDiD, "fit", spy)
        for _ in range(2):
            dd.event_study(data, **COLUMNS, estimator="LPDiD")
        assert [len(names) for names in added] == [2, 2]
        assert not added[0] & added[1]

    @pytest.mark.parametrize("container", [list, pd.Index, np.array], ids=lambda c: c.__name__)
    def test_missing_replicate_column_is_reported(self, sparse_brr, container):
        data, design = sparse_brr
        data = TestNeverTreatedCodes.recode(data, "inf")
        names = container(list(design.replicate_weights[:2]) + ["_event_study_first_treat"])
        design = dd.SurveyDesign(weights="weight", replicate_weights=names, replicate_method="BRR")
        for name in ("CallawaySantAnna", "EfficientDiD"):
            with pytest.raises(ValueError, match="_event_study_first_treat"):
                dd.event_study(data, **COLUMNS, estimator=name, survey_design=design)

    @pytest.mark.parametrize("name", ["_event_study_treatment", "_event_study_first_treat"])
    def test_other_missing_columns_are_reported(self, panel, name):
        data = TestNeverTreatedCodes.recode(panel, "inf")
        calls = [
            dict(COLUMNS, outcome=name, estimator="LPDiD"),
            dict(COLUMNS, estimator=dd.LPDiD(cluster=name)),
            dict(COLUMNS, estimator="LPDiD", covariates=[name]),
            dict(COLUMNS, estimator="SunAbraham", covariates=iter([name])),
            dict(COLUMNS, estimator="LPDiD", survey_design=dd.SurveyDesign(weights=name)),
        ]
        for call in calls:
            with pytest.raises((ValueError, KeyError), match=name):
                dd.event_study(data, **call)


class TestLPDiD:
    def test_matches_the_true_treatment_column(self, panel):
        results = dd.LPDiD().fit(
            panel, outcome="outcome", unit="unit", time="period", treatment="treated"
        )
        surface = dd.event_study(panel, **COLUMNS, estimator="LPDiD")
        assert_same(surface, build_event_study_surface(results))

    def test_added_column_never_replaces_the_callers(self, panel):
        data = panel.assign(_event_study_treatment=1, __event_study_treatment=2)
        surface = dd.event_study(data, **COLUMNS, estimator="LPDiD")
        assert_same(surface, dd.event_study(panel, **COLUMNS, estimator="LPDiD"))
        assert (data["_event_study_treatment"] == 1).all()

    @pytest.mark.parametrize(
        "params",
        [
            dict(non_absorbing="first_entry"),
            dict(non_absorbing="effect_stabilization", stabilization_window=2),
        ],
        ids=lambda p: p["non_absorbing"],
    )
    def test_refuses_treatment_that_can_end(self, panel, params):
        with pytest.raises(ValueError, match="needs the treatment status in every period"):
            dd.event_study(panel, **COLUMNS, estimator=dd.LPDiD(**params))

    def test_windows_too_short_to_pool(self, panel):
        """The pooled estimates need more periods than the event study does."""
        surface = dd.event_study(panel, **COLUMNS, estimator=dd.LPDiD(pre_window=1))
        assert np.isfinite(table(surface).loc[0, ["att", "se"]].astype(float)).all()
        two = dd.generate_staggered_data(n_units=60, n_periods=2, cohort_periods=[1], seed=1)
        rows = table(dd.event_study(two, **COLUMNS, estimator="LPDiD"))
        assert np.isfinite(rows.loc[0, ["att", "se"]].astype(float)).all()
        lead = rows.loc[-2, ["att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]]
        assert lead.isna().all()

    @pytest.mark.parametrize("which", ["empty", "never_treated", "no_adoption_rows"])
    def test_refuses_a_table_without_estimates(self, panel, which):
        data = {
            "empty": panel.iloc[:0],
            "never_treated": panel[panel["first_treat"] == 0],
            "no_adoption_rows": panel[panel["period"] != panel["first_treat"]],
        }[which]
        estimator = dd.LPDiD()
        dd.event_study(panel, **COLUMNS, estimator=estimator)
        with pytest.raises(ValueError, match="could not estimate any event time"):
            dd.event_study(data, **COLUMNS, estimator=estimator)
        # The state a direct fit that raises leaves.
        assert estimator.results_ is None and not estimator.is_fitted_

    @pytest.fixture
    def without_adoption_row(self, panel):
        gone = (panel["unit"] % 5 == 0) & (panel["period"] == panel["first_treat"])
        assert gone.any()
        return panel[~gone]

    def test_refuses_a_late_entry_date(self, without_adoption_row):
        with pytest.raises(ValueError, match="have no row in their first treatment period"):
            dd.event_study(without_adoption_row, **COLUMNS, estimator=dd.LPDiD(pmd="max"))

    @pytest.mark.parametrize("pmd", [None, 1, 2])
    def test_other_baselines_drop_those_entries(self, without_adoption_row, pmd):
        """The entry rows of these units leave the sample; nothing is misdated."""
        data = without_adoption_row
        estimator = dd.LPDiD(pmd=pmd)
        surface = dd.event_study(data, **COLUMNS, estimator=estimator)
        assert_same(surface, direct("LPDiD", data, dict(pmd=pmd)))
        assert np.isfinite(table(surface)["att"][0])

    def test_late_entry_check_needs_rows_on_both_sides(self, panel):
        data = panel[~((panel["first_treat"] == 7) & (panel["period"] >= 7))]
        surface = dd.event_study(data, **COLUMNS, estimator=dd.LPDiD(pmd="max"))
        assert np.isfinite(table(surface)["att"][0])

    def test_refuses_future_adopters_as_never_treated(self, panel):
        data = panel.assign(first_treat=panel["first_treat"].replace(7, 12))
        with pytest.raises(ValueError, match="first treated after their last observed period"):
            dd.event_study(data, **COLUMNS, estimator=dd.LPDiD(control_group="never_treated"))
        surface = dd.event_study(data, **COLUMNS, estimator=dd.LPDiD())
        assert np.isfinite(table(surface)["att"][0])
        coded_zero = panel.assign(first_treat=panel["first_treat"].replace(7, 0))
        surface = dd.event_study(
            coded_zero, **COLUMNS, estimator=dd.LPDiD(control_group="never_treated")
        )
        assert np.isfinite(table(surface)["att"][0])


class TestRefusals:
    """Each problem is refused for every estimator, before any fit."""

    @staticmethod
    def refuse(data, error, match, **columns):
        before = data.copy() if isinstance(data, pd.DataFrame) else None
        for name in BY_NAME:
            with pytest.raises(error, match=match):
                dd.event_study(data, **{**COLUMNS, **columns}, estimator=name)
        if before is not None:
            pd.testing.assert_frame_equal(data, before)

    def test_estimator_argument(self, panel):
        with pytest.raises(ValueError, match="Unknown estimator 'callaway'.*'LPDiD'"):
            dd.event_study(panel, **COLUMNS, estimator="callaway")
        with pytest.raises(TypeError, match=r"got the class SunAbraham. Pass 'SunAbraham'"):
            dd.event_study(panel, **COLUMNS, estimator=dd.SunAbraham)
        for other in (dd.TripleDifference(), dd.ChainedDiD(), None, 3):
            with pytest.raises(TypeError, match="instance of a supported estimator"):
                dd.event_study(panel, **COLUMNS, estimator=other)
        with pytest.raises(TypeError, match="estimator"):
            dd.event_study(panel, **COLUMNS)

    def test_not_a_frame(self):
        self.refuse({"unit": [1]}, TypeError, "must be a pandas DataFrame, got dict")

    @pytest.mark.parametrize("role", ["unit", "time", "first_treat"])
    def test_absent_or_repeated_column(self, panel, role):
        self.refuse(panel, ValueError, "Column 'nope' not in data", **{role: "nope"})
        twice = pd.concat([panel, panel[[COLUMNS[role]]]], axis=1)
        self.refuse(twice, ValueError, f"Column label '{COLUMNS[role]}' appears 2 times")

    @pytest.mark.parametrize("column", ["unit", "period", "first_treat"])
    def test_missing_labels(self, panel, column):
        for dtype, marker in ((float, np.nan), ("Int64", pd.NA), (object, None)):
            data = panel.copy()
            data[column] = data[column].astype(dtype)
            data.loc[data["unit"] == 0, column] = marker
            self.refuse(data, ValueError, f"Column '{column}' has 10 missing")

    @pytest.mark.parametrize("column", ["period", "first_treat"])
    @pytest.mark.parametrize(
        "convert",
        [
            lambda s: s.astype(str),
            lambda s: s.astype(object).where(s != 3, "3"),
            lambda s: s.astype("category"),
            lambda s: s > 3,
            lambda s: s + 2j,
            lambda s: pd.to_datetime((2000 + s).astype(str), format="%Y"),
        ],
        ids=["str", "object-with-a-string", "category", "bool", "complex", "date"],
    )
    def test_non_numeric_labels(self, panel, column, convert):
        data = panel.assign(**{column: convert(panel[column])})
        self.refuse(data, TypeError, f"Column '{column}' must hold numeric period labels")

    @pytest.mark.parametrize("column", ["period", "first_treat"])
    @pytest.mark.parametrize("dtype", [object, np.longdouble, np.float32])
    def test_numbers_in_other_storage_are_read_as_numbers(self, panel, column, dtype):
        """As the estimators read them (input contract IC-13 and IC-19)."""
        data = panel.assign(**{column: panel[column].astype(dtype)})
        before = data.copy()
        for name in BY_NAME:
            actual = table(dd.event_study(data, **COLUMNS, estimator=name))
            expected = table(dd.event_study(panel, **COLUMNS, estimator=name))
            pd.testing.assert_frame_equal(
                actual[NUMERIC], expected[NUMERIC], check_dtype=False, check_index_type=False
            )
        pd.testing.assert_frame_equal(data, before)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= 52, reason="long double is float64 on this platform"
    )
    def test_inexact_long_double_labels(self, panel):
        """A value float64 would round to a whole number is refused, not rounded."""
        data = panel.assign(period=panel["period"].astype(np.longdouble))
        value = np.longdouble(2**52) + np.longdouble(0.5)
        assert np.float64(value) == 2**52  # the cast this test guards against
        data.loc[data.index[0], "period"] = value
        with pytest.raises(ValueError, match="cannot represent exactly"):
            dd.event_study(data, **COLUMNS, estimator="CS")

    @pytest.mark.parametrize("column", ["period", "first_treat"])
    @pytest.mark.parametrize("encoding", ["dictionary", "run_end"])
    def test_encoded_arrow_labels_are_read_as_numbers(self, panel, column, encoding):
        pa = pytest.importorskip("pyarrow")
        plain = pa.array(panel[column].to_numpy(dtype=np.int64))
        encoded = (
            plain.dictionary_encode()
            if encoding == "dictionary"
            else pa.compute.run_end_encode(plain)
        )
        data = panel.assign(
            **{column: pd.Series(pd.arrays.ArrowExtensionArray(encoded), index=panel.index)}
        )
        for name in ("CallawaySantAnna", "LPDiD"):
            actual = table(dd.event_study(data, **COLUMNS, estimator=name))
            expected = table(dd.event_study(panel, **COLUMNS, estimator=name))
            pd.testing.assert_frame_equal(actual[NUMERIC], expected[NUMERIC])

    @pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
    def test_labels_beyond_float_precision(self, panel, dtype):
        """As floats the first two cohorts below would be the same period."""
        shift = 2**53 - 1 - int(panel["period"].max())
        top = panel.assign(
            period=(panel["period"] + shift).astype(dtype),
            first_treat=panel["first_treat"].where(
                panel["first_treat"] == 0, panel["first_treat"] + shift
            ),
        )
        for name in ("SunAbraham", "LPDiD"):  # the largest labels allowed
            actual = table(dd.event_study(top, **COLUMNS, estimator=name))
            expected = table(dd.event_study(panel, **COLUMNS, estimator=name))
            np.testing.assert_allclose(actual["att"], expected["att"], rtol=1e-8, atol=1e-10)
        above = top.assign(period=top["period"] + 1, first_treat=top["first_treat"])
        self.refuse(above, ValueError, r"labels from \d+ to 9007199254740992\.")
        late = top["first_treat"].astype(dtype).mask(top["unit"] == 0, 2**53 + 1)
        self.refuse(top.assign(first_treat=late), ValueError, r"at or above 2\*\*53")

    @pytest.mark.parametrize("name", BY_NAME)
    def test_a_cohort_at_the_largest_label(self, panel, name):
        """With ``inf`` codes, whose recode must not move that cohort."""
        last = int(panel["first_treat"].max())
        small = panel[panel["period"] <= last]
        small = small.assign(first_treat=small["first_treat"].astype(float).replace(0, np.inf))
        shift = 2**53 - 1 - last
        top = small.assign(period=small["period"] + shift, first_treat=small["first_treat"] + shift)
        assert top.loc[np.isfinite(top["first_treat"]), "first_treat"].max() == 2**53 - 1
        actual = dd.event_study(top, **COLUMNS, estimator=name)
        expected = dd.event_study(small, **COLUMNS, estimator=name)
        pd.testing.assert_frame_equal(
            table(actual)[NUMERIC], table(expected)[NUMERIC], rtol=1e-7, atol=1e-9
        )
        if expected.vcov is not None:
            np.testing.assert_allclose(actual.vcov, expected.vcov, rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize("dtype", ["float64", "int64"])
    def test_no_lpdid_horizon_beyond_the_data(self, panel, dtype):
        """A horizon after the last period has no data, so its row is NaN."""
        last = int(panel["first_treat"].max())
        data = panel[(panel["period"] <= last) & panel["first_treat"].isin([0, last])]
        shift = 2**53 - 1 - last
        cohorts = data["first_treat"]
        data = data.assign(
            period=(data["period"] + shift).astype(dtype),
            first_treat=cohorts.where(cohorts == 0, cohorts + shift).astype(dtype),
        )
        before = data.copy()
        rows = table(dd.event_study(data, **COLUMNS, estimator=dd.LPDiD(post_window=1)))
        assert rows["att"][0] == pytest.approx(2, abs=0.5)
        inference = ["att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
        assert rows.loc[1, inference].isna().all()
        pd.testing.assert_frame_equal(data, before)

    def test_labels_too_far_apart(self, panel):
        data = panel.assign(
            period=panel["period"].where(panel["period"] > 0, -(2**53)),
            first_treat=panel["first_treat"].astype(float).replace(0, np.inf),
        )
        self.refuse(data, ValueError, "cannot be compared exactly")

    def test_infinite_period(self, panel):
        data = panel.assign(period=panel["period"].astype(float))
        data.loc[data.index[5], "period"] = np.inf
        self.refuse(data, ValueError, "Column 'period' has infinite values")

    @pytest.mark.parametrize("code", [-1.0, -np.inf])
    def test_negative_cohort(self, panel, code):
        cohorts = panel["first_treat"].astype(float).replace(0.0, code)
        self.refuse(panel.assign(first_treat=cohorts), ValueError, "first_treat")

    @pytest.mark.parametrize("column", ["period", "first_treat"])
    def test_fractional_labels(self, panel, column):
        data = panel.assign(**{column: panel[column].replace(5, 5.5)})
        self.refuse(data, ValueError, f"Column '{column}' must hold whole period numbers.*5.5")

    def test_zero_code_on_a_calendar_below_zero(self, panel):
        data = panel.assign(period=panel["period"] - 2)
        self.refuse(data, ValueError, "0 could mean never treated or treated at period 0")
        coded = data.assign(first_treat=data["first_treat"].astype(float).replace(0.0, np.inf))
        shifted = coded.assign(first_treat=coded["first_treat"] - 2)
        for name in BY_NAME:
            rows = table(dd.event_study(shifted, **COLUMNS, estimator=name))
            assert rows.loc[~rows["is_reference"], "att"].notna().any()
            # The same estimates as the panel before its labels were shifted.
            unshifted = table(dd.event_study(panel, **COLUMNS, estimator=name))
            np.testing.assert_allclose(rows["att"], unshifted["att"], rtol=1e-9, atol=1e-12)

    def test_uneven_period_labels_warn(self, panel):
        """Quarters coded YYYYQ: event times are label differences (IC-14)."""
        quarter = {p: 202300 + p if p <= 4 else 202400 + p - 4 for p in range(1, 9)}
        data = panel[panel["period"].between(1, 8)]
        data = data.assign(
            period=data["period"].map(quarter),
            first_treat=data["first_treat"].map(lambda g: quarter.get(g, 0)),
        )
        for name in ("CallawaySantAnna", "SunAbraham"):
            with pytest.warns(UserWarning, match="not evenly spaced"):
                dd.event_study(data, **COLUMNS, estimator=name)

    def test_cohort_varies_within_unit(self, panel):
        data = panel.copy()
        data.loc[(data["unit"] == 3) & (data["period"] > 5), "first_treat"] = 8
        self.refuse(data, ValueError, r"varies in 1 unit\(s\), such as \[3\]")
        indicator = panel.assign(first_treat=panel["treated"])
        self.refuse(indicator, ValueError, "not a 0/1 treatment indicator")

    def test_covariates(self, panel):
        with pytest.raises(ValueError, match="exovar=, xtvar= or xgvar="):
            dd.event_study(panel, **COLUMNS, estimator="ETWFE", covariates=["x"])
        with pytest.raises(ValueError, match=r"StackedDiD\(balance='entropy'\)"):
            dd.event_study(panel, **COLUMNS, estimator="StackedDiD", covariates=["x"])
        with pytest.raises(ValueError, match="time-invariant covariates"):
            dd.event_study(panel, **COLUMNS, estimator="EfficientDiD", covariates=["xt"])

    def test_replicate_weights_stay_refused_where_the_class_refuses(self, sparse_brr):
        data, design = sparse_brr
        for name in ("LPDiD", "WooldridgeDiD"):
            with pytest.raises(NotImplementedError):
                dd.event_study(data, **COLUMNS, estimator=name, survey_design=design)


@pytest.mark.parametrize("dtype", ["int32", "uint8", "Int64", "float32"])
def test_numeric_label_dtypes(panel, dtype):
    data = panel.astype({"period": dtype, "first_treat": dtype})
    for name in BY_NAME:
        actual = table(dd.event_study(data, **COLUMNS, estimator=name))
        expected = table(dd.event_study(panel, **COLUMNS, estimator=name))
        np.testing.assert_allclose(actual[NUMERIC], expected[NUMERIC], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.int64, np.float64, np.float16])
@pytest.mark.parametrize("column", ["unit", "period", "first_treat"])
@pytest.mark.parametrize("name", BY_NAME)
def test_labels_in_the_other_byte_order(panel, name, column, dtype):
    native = panel.assign(
        **{column: panel[column].astype(np.float64 if dtype is np.float16 else dtype)}
    )
    swapped = np.dtype(dtype).newbyteorder("S")
    data = panel.assign(**{column: panel[column].to_numpy().astype(swapped)})
    surface = dd.event_study(data, **COLUMNS, estimator=name)
    assert_same(surface, dd.event_study(native, **COLUMNS, estimator=name))
    assert data[column].dtype == swapped


@pytest.mark.parametrize("dtype", ["Sparse[int64]", "Sparse[float64]", "float16"])
@pytest.mark.parametrize("column", ["unit", "period", "first_treat"])
@pytest.mark.parametrize("name", BY_NAME)
def test_labels_in_sparse_or_half_precision_columns(panel, name, column, dtype):
    # Unit 0, the fill value of a Sparse integer column, is never treated.
    never = panel.loc[panel["first_treat"] == 0, "unit"].iloc[0]
    panel = panel.assign(unit=panel["unit"] - never)
    plain = "int64" if dtype == "Sparse[int64]" else "float64"
    data = panel.assign(**{column: panel[column].astype(dtype)})
    surface = dd.event_study(data, **COLUMNS, estimator=name)
    native = panel.assign(**{column: panel[column].astype(plain)})
    assert_same(surface, dd.event_study(native, **COLUMNS, estimator=name))
    assert data[column].dtype == dtype


@pytest.mark.parametrize("name", BY_NAME)
def test_sparse_unit_ids_beyond_float_precision(panel, name):
    """Neighbouring IDs stay distinct units."""
    never = panel.loc[panel["first_treat"] == 0, "unit"].iloc[0]
    ids = panel["unit"].to_numpy().astype(np.uint64) + np.uint64(10**18)
    ids[panel["unit"] == never] = 0
    native = panel.assign(unit=ids)
    sparse = pd.arrays.SparseArray(ids, fill_value=0)
    # With a filled position, np.asarray can go through float64 and merge units.
    assert sparse.npoints < len(sparse)
    data = panel.assign(unit=sparse)
    surface = dd.event_study(data, **COLUMNS, estimator=name)
    assert_same(surface, dd.event_study(native, **COLUMNS, estimator=name))


@pytest.mark.parametrize("column", ["unit", "period", "first_treat"])
@pytest.mark.parametrize("name", BY_NAME)
def test_missing_sparse_labels_are_refused(panel, name, column):
    kept = np.flatnonzero(np.arange(len(panel)) % 50 != 0).astype(np.int32)
    labels = pd.arrays.SparseArray(
        panel[column].to_numpy()[kept],
        sparse_index=pd._libs.sparse.IntIndex(len(panel), kept),
        fill_value=np.nan,
        dtype=pd.SparseDtype("int64", np.nan),
    )
    with pytest.raises(ValueError, match=rf"Column '{column}' has \d+ missing value"):
        dd.event_study(panel.assign(**{column: labels}), **COLUMNS, estimator=name)


def test_universal_base_needs_each_cohorts_base_period(panel):
    """The case the docs name in which the default fits and the name does not."""
    cohort = panel.loc[panel["first_treat"] > 0, "first_treat"].min()
    missing = (panel["first_treat"] == cohort) & (panel["period"] == cohort - 1)
    with pytest.raises(ValueError, match="universal base period"):
        dd.event_study(panel[~missing], **COLUMNS, estimator="CallawaySantAnna")
    surface = dd.event_study(panel[~missing], **COLUMNS, estimator=dd.CallawaySantAnna())
    assert np.isfinite(table(surface)["att"][0])


class TestDiagnostics:
    """What the docs say about passing the table on."""

    def test_callaway_santanna_by_name_is_accepted(self, panel):
        surface = dd.event_study(panel, **COLUMNS, estimator="CallawaySantAnna")
        expected = direct("CallawaySantAnna", panel, BY_NAME["CallawaySantAnna"])
        ours, theirs = dd.compute_honest_did(surface), dd.compute_honest_did(expected)
        assert (ours.ci_lb, ours.ci_ub) == (theirs.ci_lb, theirs.ci_ub)
        assert np.isfinite([ours.ci_lb, ours.ci_ub]).all()
        # SciPy < 1.16 cannot seed the multivariate normal integration that the
        # MDV uses, so two calls on the same table differ by its error there.
        mdv, reference = dd.compute_mdv(surface), dd.compute_mdv(expected)
        assert reference > 0
        if _MVN_CDF_SUPPORTS_RNG:
            assert mdv == reference
        else:
            assert mdv == pytest.approx(reference, rel=1e-3)

    @pytest.mark.parametrize("name", [n for n in BY_NAME if n != "CallawaySantAnna"])
    def test_the_others_by_name_are_refused(self, panel, name):
        surface = dd.event_study(panel, **COLUMNS, estimator=name)
        for diagnostic in (dd.compute_honest_did, dd.compute_pretrends_power):
            with pytest.raises((TypeError, ValueError)):
                diagnostic(surface)

    def test_a_gapped_calendar_is_refused(self):
        df = dd.generate_staggered_data(n_units=120, n_periods=10, seed=2)
        df = df[df["period"] != 4]
        surface = dd.event_study(df, **COLUMNS, estimator="CS")
        assert len(surface.reference_event_times) > 1
        for diagnostic in (dd.compute_honest_did, dd.compute_pretrends_power):
            with pytest.raises(ValueError):
                diagnostic(surface)

    def test_a_varying_base_is_accepted_with_a_warning(self, panel):
        surface = dd.event_study(panel, **COLUMNS, estimator=dd.CallawaySantAnna())
        for diagnostic in (dd.compute_honest_did, dd.compute_pretrends_power, dd.compute_mdv):
            with pytest.warns(UserWarning, match="universal"):
                diagnostic(surface)

    def test_honest_did_needs_consecutive_event_times(self):
        df = dd.generate_staggered_data(n_units=120, n_periods=9, cohort_periods=[5], seed=1)
        surface = dd.event_study(df[df["period"] != 6], **COLUMNS, estimator="CS")
        assert surface.reference_event_times == (-1,)
        with pytest.raises(ValueError, match="consecutive event-time grid"):
            dd.compute_honest_did(surface)
        assert dd.compute_mdv(surface) > 0

    @pytest.mark.parametrize("why", ["calendar_gap", "treated_after_the_data"])
    def test_different_base_event_times_are_refused(self, panel, why):
        if why == "calendar_gap":
            data = panel[panel["period"] != panel["first_treat"].max() - 2]
            data = data[data["period"] != data["first_treat"].max() - 1]
        else:
            last = panel["first_treat"].max()
            data = panel.assign(first_treat=panel["first_treat"].replace(last, 12))
        surface = dd.event_study(data, **COLUMNS, estimator="CS")
        assert len(surface.reference_event_times) == 2
        for diagnostic in (dd.compute_honest_did, dd.compute_pretrends_power, dd.compute_mdv):
            with pytest.raises(ValueError, match="one common reference period"):
                diagnostic(surface)

    def test_one_pre_period_is_refused(self):
        df = dd.generate_staggered_data(n_units=120, n_periods=4, cohort_periods=[1], seed=1)
        surface = dd.event_study(df, **COLUMNS, estimator="CS")
        for diagnostic in (dd.compute_honest_did, dd.compute_pretrends_power, dd.compute_mdv):
            with pytest.raises(ValueError, match="No pre-"):
                diagnostic(surface)


def _sparse_ids(panel, filled_unit, stored, fill, dtype):
    """Unit IDs as a Sparse column: ``filled_unit``'s rows are fill positions and
    every other unit is stored, the first never-treated one as ``stored``."""
    filled = (panel["unit"] == filled_unit).to_numpy()
    values = panel["unit"].to_numpy().astype(object)
    values[(panel["unit"] == stored[0]).to_numpy()] = stored[1]
    kept = np.flatnonzero(~filled).astype(np.int32)
    return pd.arrays.SparseArray(
        np.array(list(values[kept]), dtype=dtype),
        sparse_index=pd._libs.sparse.IntIndex(len(panel), kept),
        dtype=pd.SparseDtype(dtype, fill),
    )


@pytest.mark.parametrize(
    "dtype, stored_id, fill",
    [
        (np.float16, 1.0, 1.0001),  # the fill is written as 1.0 in float16
        (np.float64, float(2**53), np.int64(2**53 + 1)),  # written as 2**53 in float64
    ],
    ids=["float16", "float64-int-fill"],
)
def test_a_sparse_unit_fill_that_merges_units_is_refused(panel, dtype, stored_id, fill):
    """Converting the column would give two units one ID (IC-07)."""
    never = panel.loc[panel["first_treat"] == 0, "unit"].unique()[:2]
    panel = panel.assign(unit=panel["unit"] + 10)  # keep 1.0 and 2**53 free
    never = never + 10
    sparse = _sparse_ids(panel, never[0], (never[1], stored_id), fill, dtype)
    rows = panel["unit"].to_numpy()

    def plain(i):  # a Python scalar: Python compares integers and floats exactly
        value = sparse[int(np.flatnonzero(rows == i)[0])]
        return value.item() if isinstance(value, np.generic) else value

    assert plain(never[0]) != plain(never[1])  # distinct before the conversion
    with pytest.raises(TypeError, match=r"would merge the two units"):
        dd.event_study(panel.assign(unit=sparse), **COLUMNS, estimator="CallawaySantAnna")


@pytest.mark.parametrize("name", BY_NAME)
def test_sparse_string_unit_ids_give_the_dense_fit(panel, name):
    ids = np.array([f"site-{u:03d}" for u in panel["unit"]], dtype=object)
    sparse = pd.arrays.SparseArray(ids, dtype=pd.SparseDtype(object, ids[0]))
    assert sparse.sp_index.npoints < len(sparse)
    surface = dd.event_study(panel.assign(unit=sparse), **COLUMNS, estimator=name)
    assert_same(surface, dd.event_study(panel.assign(unit=ids), **COLUMNS, estimator=name))
