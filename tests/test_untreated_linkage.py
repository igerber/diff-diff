"""ImputationDiD / TwoStageDiD: which treated cells the untreated rows can impute.

``Y_it(0) = alpha_i + beta_t`` is identified only when the untreated rows link
unit ``i`` to period ``t``. Cells they do not link are NaN, and every aggregate
averages the others.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff import ImputationDiD, SurveyDesign, TwoStageDiD
from diff_diff.bootstrap_utils import generate_bootstrap_weights_batch
from diff_diff.utils import _identified_fe_levels, _linked_through_untreated
from tests.conftest import assert_nan_inference

ESTIMATORS = [ImputationDiD, TwoStageDiD]
FIT = dict(outcome="y", unit="unit", time="time", first_treat="first_treat")
COLUMNS = ["unit", "time", "first_treat", "y"]
INFERENCE = ["att", "se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
UNLINKED = "do not link to their unit"
LOST_CELLS = "replicates could not impute some treated observations"
REFITS_FAILED = "replicate refits failed"

both = pytest.mark.parametrize("cls", ESTIMATORS)


def panel(gap, seed=0, linked=False):
    """90 units, true effect 2; cohort 3 (level ``gap``) shares no untreated
    period with the others unless ``linked``."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(90):
        g = 3 if i < 30 else (4 if i < 60 else 0)
        periods = [1, 2, 3, 4, 5] if linked else ([1, 3, 4, 5] if g == 3 else [2, 3, 4, 5])
        a = rng.normal() + (gap if g == 3 else 0)
        for t in periods:
            rows.append((i, t, g, a + 0.3 * t + 2.0 * (g > 0 and t >= g) + rng.normal()))
    return pd.DataFrame(rows, columns=COLUMNS)


def jk1(df):
    """Add unit weights and 30 delete-one-PSU replicate weights (3 units per PSU)."""
    psu = df["unit"] // 3
    reps = {f"r{r}": np.where(psu == r, 0.0, 30 / 29) for r in range(30)}
    design = SurveyDesign(weights="w", replicate_weights=list(reps), replicate_method="JK1")
    return df.assign(w=1.0, **reps), design


def replicate_panel(gap):
    """As ``panel``, but units 0-2 (PSU 0) also have period 2: the only link."""
    rng = np.random.default_rng(4)
    rows = []
    for i in range(90):
        g = 3 if i < 30 else (4 if i < 60 else 0)
        periods = [1, 2, 3, 4, 5] if i < 3 else ([1, 3, 4, 5] if g == 3 else [2, 3, 4, 5])
        a = rng.normal() + (gap if g == 3 else 0)
        for t in periods:
            rows.append((i, t, g, a + 0.3 * t + 2.0 * (g > 0 and t >= g) + rng.normal()))
    return jk1(pd.DataFrame(rows, columns=COLUMNS))


def pooled_slope_panel():
    """Cohort 3 in periods 1-5, the others in 3-6; one covariate, slope 0.5."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(90):
        g = 3 if i < 30 else (5 if i < 60 else 0)
        a = rng.normal() + (5 if g == 3 else 0)
        for t in range(1, 6) if g == 3 else range(3, 7):
            x = rng.normal()
            y = a + 0.3 * t + 0.5 * x + 2.0 * (g > 0 and t >= g) + 0.5 * rng.normal()
            rows.append((i, t, g, y, x))
    return pd.DataFrame(rows, columns=[*COLUMNS, "x"])


def fit(cls, df, covariates=None, survey_design=None, **params):
    """Fit and return ``(results, messages)``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = cls(**params).fit(df, covariates=covariates, survey_design=survey_design, **FIT)
    return res, [str(w.message) for w in caught]


def table(res, kind):
    """The aggregation as a frame indexed by event time or cohort."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = res.aggregate(kind).to_dataframe()
    return out.set_index("event_time" if kind == "event_study" else "label")


def assert_shared_rows_equal(res, ref, rtol=1e-10):
    """ATT and every row the reference estimates; other rows must be NaN."""
    np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=rtol)
    np.testing.assert_allclose(res.conf_int, ref.conf_int, rtol=rtol)
    for kind in ("event_study", "group"):
        got, want = table(res, kind), table(ref, kind)
        want = want[want["se"].notna()]
        assert len(want) > 0
        pd.testing.assert_frame_equal(
            got.loc[want.index, INFERENCE], want[INFERENCE], rtol=rtol, atol=1e-12
        )
        extra = got.index.difference(want.index)
        assert got.loc[extra, "se"].isna().all()


def assert_nan_row(row):
    assert np.isnan(row["att"])
    assert_nan_inference(
        {
            "se": row["se"],
            "t_stat": row["t_stat"],
            "p_value": row["p_value"],
            "conf_int": (row["conf_int_lower"], row["conf_int_upper"]),
        }
    )


@both
class TestUnlinkedCells:
    @pytest.mark.parametrize("gap", [0, 5, 1e4])
    def test_estimates_are_those_of_the_linked_part(self, cls, gap):
        df = panel(gap)
        res, _ = fit(cls, df)
        ref, _ = fit(cls, df[df["first_treat"] != 3])
        assert_shared_rows_equal(res, ref)
        np.testing.assert_allclose([res.att, res.se], [2.0326, 0.2527], atol=1e-3)

        assert_nan_row(table(res, "group").loc[3])
        # Only cohort 3 is observed two periods after treatment.
        assert_nan_row(table(res, "event_study").loc[2])

    def test_pre_period_rows(self, cls):
        tables = [
            table(fit(cls, panel(gap), pretrends=True)[0], "event_study")[INFERENCE]
            for gap in (0, 5, 1e4)
        ]
        for other in tables[1:]:
            pd.testing.assert_frame_equal(tables[0], other, rtol=1e-8)
        df = panel(5)
        ref, _ = fit(cls, df[df["first_treat"] != 3], pretrends=True)
        got, want = tables[1], table(ref, "event_study")
        np.testing.assert_allclose(got.loc[[0, 1], "se"], want.loc[[0, 1], "se"], rtol=1e-10)
        # Cohort 3 has one untreated row per unit, so its residuals are zero.
        # TwoStageDiD averages them in (60 rows, not 30); the lead regression
        # of ImputationDiD is unaffected but counts them in its SE's n and G.
        if cls is TwoStageDiD:
            np.testing.assert_allclose(
                got.loc[[-2], ["att", "se"]] * 2, want.loc[[-2], ["att", "se"]], rtol=1e-8
            )
        else:
            np.testing.assert_allclose(got.loc[-2, "att"], want.loc[-2, "att"], rtol=1e-8)
            np.testing.assert_allclose(got.loc[-2, "se"], want.loc[-2, "se"], rtol=0.01)

    def test_pooled_slope_uses_the_unlinked_cohort(self, cls):
        df = pooled_slope_panel()
        res, _ = fit(cls, df, ["x"])

        treated = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        linked = _linked_through_untreated(df["unit"], df["time"], ~treated)
        assert (treated & linked).sum() == 60 and treated.sum() == 150
        dummies = pd.get_dummies(df[["unit", "time"]].astype(str), dtype=float)
        design = np.column_stack([dummies.to_numpy(), df["x"]])
        theta = np.linalg.pinv(design[~treated], rcond=1e-12) @ df["y"][~treated]
        effect = (df["y"] - design @ theta)[treated & linked]
        np.testing.assert_allclose(res.att, effect.mean(), rtol=1e-8)

        without, _ = fit(cls, df[df["first_treat"] != 3], ["x"])
        assert abs(res.att - without.att) > 1e-3

    def test_only_the_unlinked_periods_of_a_unit_are_dropped(self, cls):
        # Units 0-29: untreated in period 1, treated in 2 and 4. Units 30-59:
        # untreated in 1-2 (they link period 2, not 4). Units 60-89: 3-4.
        rng = np.random.default_rng(0)
        rows = []
        for i in range(90):
            periods = [1, 2, 4] if i < 30 else ([1, 2] if i < 60 else [3, 4])
            for t in periods:
                d = i < 30 and t >= 2
                rows.append((i, t, 2 if i < 30 else 0, 7.0 * (i >= 60) + 2 * d + rng.normal()))
        df = pd.DataFrame(rows, columns=COLUMNS)
        res, messages = fit(cls, df)
        ref, _ = fit(cls, df[(df["unit"] < 60) & (df["time"] <= 2)])
        np.testing.assert_allclose([res.att, res.se], [ref.att, ref.se], rtol=1e-10)
        assert any("30 treated observation(s) of 30 unit(s)" in m for m in messages)
        assert_nan_row(table(res, "event_study").loc[2])

    def test_row_counts(self, cls):
        """ImputationDiD's event-study ``n`` counts treated rows, imputed or not."""
        row = table(fit(cls, panel(5))[0], "event_study").loc[0]
        assert row["n"] == (60 if cls is ImputationDiD else 30)

    def test_linked_panels_are_unchanged(self, cls):
        """Values from before the linkage check."""
        unbalanced = panel(0, seed=3, linked=True)
        unbalanced = unbalanced[np.random.default_rng(9).random(len(unbalanced)) > 0.15]
        for name, df in (("balanced", panel(0, seed=2, linked=True)), ("unbalanced", unbalanced)):
            res, messages = fit(cls, df)
            assert not any(UNLINKED in m for m in messages)
            np.testing.assert_allclose([res.att, res.se], MAIN[cls.__name__, name], rtol=1e-8)


@both
class TestStageOneDesign:
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("mean", [0, 10])
    def test_standard_errors_match_a_dense_solve(self, cls, mean, weighted, monkeypatch):
        """Seeds 17, 30 and 31 broke TwoStageDiD before redundant columns were left out."""
        panels = []
        for seed in (0, 17, 30, 31):
            df = panel(5, seed)
            df["x"] = mean + np.random.default_rng(1000 + seed).normal(size=len(df))
            df["y"] += 0.5 * df["x"]
            df["w"] = 1.0 + (df["unit"] % 4) / 2
            panels.append(df)
        design = SurveyDesign(weights="w") if weighted else None

        def standard_errors():
            out = []
            for df in panels:
                res, _ = fit(cls, df, ["x"], design)
                out += [res.se, *table(res, "event_study")["se"], *table(res, "group")["se"]]
            return np.array(out)

        got = standard_errors()

        def dense(matrix):
            inverse = np.linalg.pinv(matrix.toarray(), rcond=1e-12)
            return lambda rhs: inverse @ rhs

        module = "imputation_aggregation" if cls is ImputationDiD else "two_stage_aggregation"
        monkeypatch.setattr(f"diff_diff.{module}.sparse_factorized", dense)
        want = standard_errors()
        assert np.isfinite(want).sum() >= 4 * 4
        np.testing.assert_allclose(got, want, rtol=1e-6)

    @pytest.mark.parametrize("drop", ["nothing", "first unit", "first period"])
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_design_has_full_column_rank(self, cls, covariates, drop, monkeypatch):
        """Independent of which pivots a sparse factorization happens to pick."""
        df = panel(5)
        df["x"] = np.random.default_rng(1).normal(size=len(df))
        df["w"] = 1.0
        if drop == "first unit":
            df.loc[df["unit"] == 0, "w"] = 0.0
        elif drop == "first period":
            df = pd.concat([df, df[df["unit"] == 0].head(1).assign(time=0, first_treat=3, unit=0)])
            df = df.assign(first_treat=df["first_treat"].where(df["unit"] != 0, 0))
            df.loc[df["unit"] == 0, "w"] = 0.0
        seen = []
        name = "_build_untreated_projection" if cls is ImputationDiD else "_build_fe_design"
        original = getattr(cls, name)

        def spy(self, *args, **kwargs):
            out = original(self, *args, **kwargs)
            seen.append(out.A_0 if cls is ImputationDiD else out[1])
            return out

        monkeypatch.setattr(cls, name, spy)
        res, _ = fit(cls, df, covariates, SurveyDesign(weights="w"))
        assert np.isfinite(res.se) and seen

        treated = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        rows = ~treated if cls is TwoStageDiD else np.ones((~treated).sum(), dtype=bool)
        used = (df["w"] > 0)[rows if cls is TwoStageDiD else ~treated].to_numpy()
        design = seen[0].toarray()[np.asarray(rows)][used]
        assert np.linalg.matrix_rank(design) == design.shape[1]
        base = df[~treated & (df["w"] > 0)]
        dummies = pd.get_dummies(base[["unit", "time"]].astype(str), dtype=float).to_numpy()
        full = np.column_stack([dummies, base[covariates]]) if covariates else dummies
        assert np.linalg.matrix_rank(full) == design.shape[1]


class TestBootstrapScores:
    def test_match_a_dense_solve(self, monkeypatch):
        df = panel(5, 31)
        df["x"] = np.random.default_rng(1031).normal(size=len(df))
        df["y"] += 0.5 * df["x"]
        got, _ = fit(TwoStageDiD, df, ["x"], n_bootstrap=50, seed=1)

        def dense(matrix):
            inverse = np.linalg.pinv(matrix.toarray(), rcond=1e-12)
            return lambda rhs: inverse @ rhs

        monkeypatch.setattr("diff_diff.two_stage_bootstrap.sparse_factorized", dense)
        want, _ = fit(TwoStageDiD, df, ["x"], n_bootstrap=50, seed=1)
        np.testing.assert_allclose(got.se, want.se, rtol=1e-6)


class TestHelpers:
    def test_components_and_zero_weights(self):
        unit = np.array([0, 0, 1, 1, 2, 2, 3])
        time = np.array([1, 2, 2, 5, 3, 5, 1])
        untreated = np.array([1, 1, 1, 0, 1, 0, 0], dtype=bool)
        got = _linked_through_untreated(unit, time, untreated)
        # Period 5 has no untreated row and unit 3 has none either.
        assert got.tolist() == [True, True, True, False, True, False, False]
        weights = np.array([1, 0, 1, 1, 1, 1, 1.0])
        got = _linked_through_untreated(unit, time, untreated, weights)
        assert got.tolist() == [True, False, True, False, True, False, False]

    def test_against_dense_rank_on_random_graphs(self):
        rng = np.random.default_rng(0)
        n_linked = n_not = 0
        for _ in range(60):
            n_units, n_times = 6, 5
            unit, time = [a.ravel() for a in np.indices((n_units, n_times))]
            untreated = rng.random(len(unit)) < 0.3
            design = np.column_stack([np.eye(n_units)[unit], np.eye(n_times)[time]])
            base = design[untreated]
            rank = np.linalg.matrix_rank(base) if untreated.any() else 0
            want = [np.linalg.matrix_rank(np.vstack([base, row])) == rank for row in design]
            got = _linked_through_untreated(unit, time, untreated)
            assert got.tolist() == want
            n_linked += got.sum()
            n_not += (~got).sum()

            if untreated.any():
                keep = np.concatenate(
                    _identified_fe_levels(unit[untreated], time[untreated], n_units, n_times)
                )
                assert keep.sum() == rank == np.linalg.matrix_rank(base[:, keep])
        assert min(n_linked, n_not) > 100


@both
class TestRankDeficientAction:
    def test_warn_names_the_cells(self, cls):
        _, messages = fit(cls, panel(5))
        found = [m for m in messages if UNLINKED in m]
        assert len(found) == 1
        assert "90 treated observation(s) of 30 unit(s)" in found[0]
        assert "(units: [0, 1, 2, 3, 4]...)" in found[0]
        assert "average only the remaining treated observations" in found[0]

    def test_error_raises(self, cls):
        with pytest.raises(ValueError, match=UNLINKED):
            fit(cls, panel(5), rank_deficient_action="error")

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_silent(self, cls, n_bootstrap):
        res, messages = fit(
            cls, panel(5), rank_deficient_action="silent", n_bootstrap=n_bootstrap, seed=1
        )
        assert messages == []
        assert np.isfinite(res.se)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res.aggregate("event_study")
            res.aggregate("group")

    def test_nothing_linked(self, cls):
        df = panel(5)
        df = df[df["first_treat"] != 4]
        res, messages = fit(cls, df)
        assert any(UNLINKED in m for m in messages)
        assert np.isnan(res.att)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )


@both
class TestSurveyWeights:
    def test_zero_weight_rows_do_not_link(self, cls):
        df = panel(5)
        bridge = pd.DataFrame(
            [(90, t, 0, 1.0 * t) for t in (1, 2, 3)] + [(91, t, 0, -t) for t in (1, 2)],
            columns=COLUMNS,
        )
        df = pd.concat([df.assign(w=1.0), bridge.assign(w=0.0)], ignore_index=True)
        res, messages = fit(cls, df, survey_design=SurveyDesign(weights="w"))
        assert any("90 treated observation(s) of 30 unit(s)" in m for m in messages)
        np.testing.assert_allclose(res.att, 2.0326, atol=1e-3)

    @pytest.mark.parametrize(
        ("rows", "refusal"),
        [
            ([(200, t, 3, 1.0 * t) for t in (3, 4, 5)], "have no untreated periods"),
            ([(200, t, 3, 1.0 * t) for t in range(1, 7)], "have no untreated units"),
        ],
        ids=["unit", "period"],
    )
    def test_rank_check_ignores_treated_rows_without_weight(self, cls, rows, refusal):
        """A unit with no untreated period, or a period with no untreated unit, is
        refused only if the estimate uses its treated rows."""
        df = panel(0, seed=1, linked=True).assign(w=1.0)
        extra = pd.DataFrame(rows, columns=COLUMNS)
        outside = pd.concat([df, extra.assign(w=0.0)], ignore_index=True)
        inside = pd.concat([df, extra.assign(w=1.0)], ignore_index=True)
        design = SurveyDesign(weights="w")
        res, _ = fit(cls, outside, None, design, rank_deficient_action="error")
        ref, _ = fit(cls, df, None, design)
        np.testing.assert_allclose(res.att, ref.att, rtol=1e-10)
        with pytest.raises(ValueError, match=refusal):
            fit(cls, inside, None, design, rank_deficient_action="error")

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_zero_weight_units_in_shared_psus(self, cls, covariates, n_bootstrap):
        """They change nothing: TwoStageDiD used to lose the first-stage
        correction of every weighted unit in their PSU."""
        df = panel(0, seed=1, linked=True)
        df["x"] = np.random.default_rng(5).normal(size=len(df))
        df["y"] += 0.5 * df["x"]
        df["psu"] = df["unit"] % 15
        # From unit 15 on, so that dropping them keeps the order of the PSUs
        # (the bootstrap draws follow it).
        df["w"] = np.where((df["unit"] >= 15) & (df["unit"] % 6 == 5), 0.0, 1.0)
        assert df.groupby("psu")["w"].min().eq(0).sum() == 5
        design = SurveyDesign(weights="w", psu="psu")
        params = dict(n_bootstrap=n_bootstrap, seed=1)
        kept = df[df["w"] > 0]
        # Every PSU keeps weighted units, so the two designs have the same PSUs.
        assert kept["psu"].nunique() == df["psu"].nunique()
        res, _ = fit(cls, df, covariates, design, **params)
        ref, _ = fit(cls, kept, covariates, design, **params)
        assert_shared_rows_equal(res, ref, rtol=1e-8)

    @pytest.mark.parametrize("weight", [0.0, 1.0])
    def test_bootstrap_with_an_always_treated_unit(self, cls, weight):
        """TwoStageDiD drops the unit, but used to pass its weight to the
        bootstrap, which failed and left analytical inference."""
        df = panel(0, seed=1, linked=True)
        df["psu"] = df["unit"] % 15
        always = pd.DataFrame([(200, t, 1, 3.0 + t) for t in range(1, 6)], columns=COLUMNS)
        full = pd.concat([df.assign(w=1.0), always.assign(psu=3, w=weight)], ignore_index=True)
        design = SurveyDesign(weights="w", psu="psu")
        res, messages = fit(cls, full, None, design, n_bootstrap=50, seed=1)
        ref, _ = fit(cls, df.assign(w=1.0), None, design, n_bootstrap=50, seed=1)
        assert res.bootstrap_results is not None
        assert not any("Bootstrap failed" in m for m in messages)
        assert_shared_rows_equal(res, ref, rtol=1e-8)

    @pytest.mark.parametrize("n_bootstrap", [0, 50])
    def test_excluded_outcomes_do_not_reach_the_se(self, cls, n_bootstrap):
        """Unit 0 is not linked to its treated periods. The weights are far apart, so
        the squared weights of its cohort are small next to the total."""
        df = panel(0, seed=1, linked=True)
        df = df[(df["unit"] != 0) | (df["time"] >= 3)]
        df = pd.concat([pd.DataFrame([(0, 0, 3, 1.0)], columns=COLUMNS), df], ignore_index=True)
        df["w"] = np.where(df["first_treat"] == 3, 1.0, 1e7)
        moved = df.copy()
        moved.loc[(moved["unit"] == 0) & (moved["time"] == 3), "y"] += 1e9
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, None, design, n_bootstrap=n_bootstrap, seed=1)
        other, _ = fit(cls, moved, None, design, n_bootstrap=n_bootstrap, seed=1)
        assert any(UNLINKED in m for m in messages)
        assert_shared_rows_equal(res, other, rtol=1e-10)

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_no_weighted_untreated_row(self, cls, covariates):
        """Cohort 3 has treated rows only, and the weights leave out everyone else."""
        df = panel(0, linked=True)
        df = df[(df["first_treat"] != 3) | (df["time"] >= 3)]
        df = df.assign(w=1.0 * (df["first_treat"] == 3), x=np.arange(len(df)) % 7)
        design = SurveyDesign(weights="w")
        res, messages = fit(cls, df, covariates, design)
        assert any("Rank condition violated" in m for m in messages)
        assert np.isnan(res.att)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        with pytest.raises(ValueError, match="Rank condition violated"):
            fit(cls, df, covariates, design, rank_deficient_action="error")

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("action", ["warn", "silent"])
    def test_tables_when_no_untreated_row_has_weight(self, cls, covariates, action):
        """All the weight is on always-treated units, which TwoStageDiD drops."""
        df = panel(0, linked=True)
        df.loc[df["first_treat"] == 3, "first_treat"] = 1
        df = df.assign(w=1.0 * (df["first_treat"] == 1), x=np.arange(len(df)) % 7)
        res, _ = fit(
            cls,
            df,
            covariates,
            SurveyDesign(weights="w"),
            rank_deficient_action=action,
            pretrends=True,
        )
        for kind in ("event_study", "group"):
            out = table(res, kind)
            if kind == "event_study":
                out = out[~out["is_reference"].astype(bool)]
            assert len(out) > 0 and out[["att", "se", "p_value"]].isna().all().all()
        if cls is ImputationDiD:
            assert np.isnan(res.pretrend_test()["p_value"])

    @pytest.mark.parametrize("own_stratum", [False, True])
    def test_stratified_bootstrap_with_an_always_treated_unit(self, cls, own_stratum):
        """The bootstrap SE matches the stratified variance, also when the dropped
        unit is the only PSU of its stratum. Cohort effects differ by stratum, so
        draws that are not centered within strata give a larger SE."""
        df = panel(0, seed=1, linked=True)
        df["psu"] = df["unit"] % 15
        df["stratum"] = df["psu"] % 3
        treated = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        df["y"] += 4.0 * df["stratum"] * treated
        always = pd.DataFrame([(200, t, 1, 3.0 + t) for t in range(1, 6)], columns=COLUMNS)
        always = (
            always.assign(psu=99, stratum=9) if own_stratum else always.assign(psu=3, stratum=0)
        )
        full = pd.concat([df, always], ignore_index=True).assign(w=1.0)
        design = SurveyDesign(weights="w", psu="psu", strata="stratum")
        res, messages = fit(cls, full, None, design, n_bootstrap=4999, seed=1)
        ref, _ = fit(cls, full, None, design)
        assert res.bootstrap_results is not None
        assert not any("Bootstrap failed" in m for m in messages)
        np.testing.assert_allclose(res.se, ref.se, rtol=0.05)


@both
class TestReplicateWeights:
    def test_overall_se_averages_the_linked_cells(self, cls):
        base = None
        for gap in (0, 5, 50):
            df, design = replicate_panel(gap)
            res, messages = fit(cls, df, None, design)
            assert sum(f"1 of 30 {LOST_CELLS}" in m for m in messages) == 1
            assert not any(REFITS_FAILED in m for m in messages)
            assert res.survey_metadata.df_survey == 29
            base = res.se if base is None else base
            np.testing.assert_allclose(res.se, base, rtol=1e-6)

        # JK1 by hand. Without PSU 0, cohort 3 is not linked.
        loo = [fit(cls, df[df["unit"] // 3 != p])[0].att for p in range(1, 30)]
        first, _ = fit(cls, df[(df["unit"] // 3 != 0) & (df["first_treat"] != 3)])
        loo = np.array([first.att, *loo])
        by_hand = np.sqrt(29 / 30 * np.sum((loo - loo.mean()) ** 2))
        np.testing.assert_allclose(res.se, by_hand, rtol=1e-6)

    def test_event_study(self, cls):
        tables = []
        for gap in (0, 50):
            df, design = replicate_panel(gap)
            # Only cohort 3 reaches horizon 2: without it the replicate empties no row.
            res, _ = fit(cls, df, None, design, horizon_max=1)
            with pytest.warns(UserWarning, match=f"1 of 30 {LOST_CELLS}"):
                out = res.aggregate("event_study").to_dataframe()
            tables.append(out.set_index("event_time").loc[[0, 1], ["se", "df"]])
        assert (tables[0]["df"] == 29).all()
        np.testing.assert_allclose(tables[0]["se"], tables[1]["se"], rtol=1e-6)

    @pytest.mark.parametrize(
        "kind,emptied,name", [("event_study", 2, "event time 2"), ("group", 3, "cohort 3")]
    )
    def test_a_row_that_a_replicate_empties_has_no_se(self, cls, kind, emptied, name):
        """Without PSU 0 no cohort-3 cell is linked. The other rows keep that replicate."""
        df, design = replicate_panel(5)
        res, _ = fit(cls, df, None, design)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res.aggregate(kind)
        out = table(res, kind)
        messages = [str(w.message) for w in caught]
        assert not any(REFITS_FAILED in m for m in messages)
        assert sum(f"from which to estimate: {name} (1 of 30)." in m for m in messages) == 1
        assert np.isfinite(out.loc[emptied, "att"])
        assert out.loc[emptied, ["se", "t_stat", "p_value"]].isna().all()

        others = [0, 1] if kind == "event_study" else [4]
        assert (out.loc[others, "df"] == 29).all()
        loo = [fit(cls, df[df["unit"] // 3 != p])[0] for p in range(1, 30)]
        loo.append(fit(cls, df[(df["unit"] // 3 != 0) & (df["first_treat"] != 3)])[0])
        atts = np.array([table(r, kind).loc[others, "att"] for r in loo], dtype=float)
        by_hand = np.sqrt(29 / 30 * np.sum((atts - atts.mean(axis=0)) ** 2, axis=0))
        np.testing.assert_allclose(out.loc[others, "se"].astype(float), by_hand, rtol=1e-6)

    @pytest.mark.parametrize("method", ["JK1", "JKn"])
    def test_a_replicate_with_scale_zero_costs_no_row_its_se(self, cls, method):
        df, _ = replicate_panel(5)
        reps = [f"r{r}" for r in range(30)]
        if method == "JK1":
            scales = np.r_[0.0, np.full(29, 29 / 30)]
            design = dict(replicate_rscales=scales.tolist())
        else:  # r0 is alone in its stratum: implicit scale 0
            scales = np.r_[0.0, np.full(29, 28 / 29)]
            design = dict(replicate_strata=[0] + [1] * 29)
        design = SurveyDesign(
            weights="w", replicate_weights=reps, replicate_method=method, **design
        )
        res, messages = fit(cls, df, None, design)
        assert not any(LOST_CELLS in m or REFITS_FAILED in m for m in messages)
        loo = [fit(cls, df[df["unit"] // 3 != p])[0] for p in range(1, 30)]
        for kind in ("event_study", "group"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                res.aggregate(kind)
            out = table(res, kind)
            out = out[out["se"].notna()]
            assert {"event_study": 2, "group": 3}[kind] in out.index
            assert (out["df"] == 28).all()  # one row has 29 replicate estimates
            atts = np.array([table(r, kind).loc[out.index, "att"] for r in loo], dtype=float)
            by_hand = np.sqrt(scales[1] * np.sum((atts - atts.mean(axis=0)) ** 2, axis=0))
            np.testing.assert_allclose(out["se"].astype(float), by_hand, rtol=1e-6)

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_a_replicate_without_untreated_rows(self, cls, covariates):
        """With a covariate, the first stage used to raise and the replicate was
        discarded: a finite SE from the three others."""
        df = panel(0, seed=3, linked=True)
        half = df["unit"] % 2
        # Half 0 is only seen after treatment.
        df = df[(half == 1) | ((df["first_treat"] > 0) & (df["time"] >= df["first_treat"]))]
        half, quarter = df["unit"] % 2, df["unit"] // 2 % 2
        df = df.assign(
            x=np.random.default_rng(5).normal(size=len(df)),
            w=1.0,
            r0=2.0 * (half == 0),
            r1=2.0 * (half == 1),
            r2=2.0 * (quarter == 0),
            r3=2.0 * (quarter == 1),
        )
        design = SurveyDesign(
            weights="w", replicate_weights=["r0", "r1", "r2", "r3"], replicate_method="BRR"
        )
        res, messages = fit(cls, df, covariates, design)
        assert np.isfinite(res.att)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        assert any("from which to estimate: overall ATT (1 of 4)." in m for m in messages)
        assert not any(REFITS_FAILED in m for m in messages)
        out = table(res, "group")
        assert out["att"].notna().any() and out["se"].isna().all()

    @pytest.mark.parametrize("scale", [1.0, 0.0])
    def test_a_replicate_that_raises_still_costs_the_rows_it_empties(self, cls, scale):
        """PSU 0 is the only link and the only source of variation in x, so under
        "error" the refit without it raises."""
        df, _ = replicate_panel(5)
        x = np.random.default_rng(6).normal(size=len(df))
        df["x"] = np.where(df["unit"] < 3, x, 0.0)
        design = SurveyDesign(
            weights="w",
            replicate_weights=[f"r{r}" for r in range(30)],
            replicate_method="JK1",
            replicate_rscales=[scale] + [29 / 30] * 29,
        )
        res, _ = fit(cls, df, ["x"], design, rank_deficient_action="error")
        loo = [fit(cls, df[df["unit"] // 3 != p], ["x"])[0] for p in range(1, 30)]
        for kind, emptied, name in (("event_study", 2, "event time 2"), ("group", 3, "cohort 3")):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res.aggregate(kind)
            messages = [str(w.message) for w in caught]
            assert any(f"1 of 30 {REFITS_FAILED}" in m for m in messages)
            out = table(res, kind)
            assert np.isfinite(out.loc[emptied, "att"])
            assert np.isnan(out.loc[emptied, "se"]) == (scale > 0)
            assert any(f"to estimate: {name} (1 of 30)." in m for m in messages) == (scale > 0)
            out = out[out["se"].notna()]
            atts = np.array([table(r, kind).loc[out.index, "att"] for r in loo], dtype=float)
            by_hand = np.sqrt(29 / 30 * np.sum((atts - atts.mean(axis=0)) ** 2, axis=0))
            np.testing.assert_allclose(out["se"].astype(float), by_hand, rtol=1e-6)

    def test_a_replicate_that_raises_and_empties_every_row(self, cls):
        """r0 keeps untreated rows only at period 1, and x does not vary there."""
        df = panel(0, seed=3, linked=True)
        half, quarter = df["unit"] % 2, df["unit"] // 2 % 2
        treated = (df["first_treat"] > 0) & (df["time"] >= df["first_treat"])
        df["x"] = np.where(half == 1, np.random.default_rng(5).normal(size=len(df)), 0.0)
        keep = (half == 1) | treated | (df["time"] == 1)
        df = df.assign(
            w=1.0,
            r0=2.0 * (half == 0),
            r1=2.0 * (half == 1),
            r2=2.0 * (quarter == 0),
            r3=2.0 * (quarter == 1),
        )[keep]
        design = SurveyDesign(
            weights="w", replicate_weights=["r0", "r1", "r2", "r3"], replicate_method="BRR"
        )
        res, messages = fit(cls, df, ["x"], design, rank_deficient_action="error")
        assert np.isfinite(res.att)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        assert any("from which to estimate: overall ATT (1 of 4)." in m for m in messages)
        out = table(res, "group")
        assert out["att"].notna().all() and out["se"].isna().all()

    @pytest.mark.parametrize("mse", [True, False])
    def test_one_usable_replicate(self, cls, mse):
        """r1 has scale 0 and no treated unit, so only r0 gives an estimate."""
        df = panel(0, seed=1, linked=True).assign(w=1.0)
        df["r0"] = np.where(df["unit"] % 30 == 0, 0.0, 30 / 29)
        df["r1"] = 1.5 * (df["first_treat"] == 0)
        design = SurveyDesign(
            weights="w",
            replicate_weights=["r0", "r1"],
            replicate_method="JK1",
            replicate_rscales=[1.0, 0.0],
            mse=mse,
        )
        res, messages = fit(cls, df, None, design)
        assert np.isfinite(res.att)
        assert any("fewer than 2 valid replicates" in m for m in messages)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        for kind in ("event_study", "group"):
            assert table(res, kind)["se"].isna().all()

    def test_a_domain_that_empties_a_replicate(self, cls):
        """The domain keeps one PSU per stratum, and r0 selects the other three. An
        all-zero replicate is dropped, as for every estimator: the effect is 4, 3
        and 2 in r1 to r3, so the SE is sqrt((1 + 0 + 1) / 4)."""
        selected = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
        rows = []
        for unit in range(12):
            stratum, first, g = unit // 4, unit % 4 < 2, 2 if unit % 2 else 0
            reps = [2.0 * (selected[r][stratum] == first) for r in range(4)]
            for t in (1, 2):
                y = [1.0, 3.0, 5.0][stratum] * (g > 0 and t == 2)
                rows.append((unit, t, g, y, first, 1.0, *reps))
        names = ["r0", "r1", "r2", "r3"]
        df = pd.DataFrame(rows, columns=[*COLUMNS, "first", "w", *names])
        design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="BRR")
        domain, data = design.subpopulation(df, df["first"])
        res, messages = fit(cls, data, None, domain)
        assert res.att == pytest.approx(3.0)
        assert res.se == pytest.approx(np.sqrt(0.5))
        assert res.survey_metadata.df_survey == 2
        assert any(f"1 of 4 {REFITS_FAILED}" in m for m in messages)
        for kind in ("event_study", "group"):
            assert table(res, kind)["se"].iloc[-1] == pytest.approx(np.sqrt(0.5))

    def test_a_dropped_replicate_is_reported_when_no_estimate_keeps_its_variance(self, cls):
        """r0 is all zero within the domain, and r1 keeps only controls there."""
        selected = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
        rows = []
        for unit in range(12):
            stratum, first = unit // 4, unit % 4 < 2
            g = 2 if unit % 2 and stratum == 0 else 0
            reps = [2.0 * (selected[r][stratum] == first) for r in range(4)]
            for t in (1, 2):
                rows.append((unit, t, g, float(unit + 3 * (g > 0 and t == 2)), first, 1.0, *reps))
        names = ["r0", "r1", "r2", "r3"]
        df = pd.DataFrame(rows, columns=[*COLUMNS, "first", "w", *names])
        design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="BRR")
        domain, data = design.subpopulation(df, df["first"])
        res, messages = fit(cls, data, None, domain)
        assert res.att == pytest.approx(3.0)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        assert sum(f"1 of 4 {REFITS_FAILED}" in m for m in messages) == 1
        assert any("from which to estimate: overall ATT (1 of 4)." in m for m in messages)

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    def test_a_replicate_with_only_always_treated_units(self, cls, covariates):
        """Three strata of two PSUs, one of them an always-treated unit; r0 selects
        those three. TwoStageDiD drops them, so its refit has no weight at all."""
        df = panel(0, seed=3, linked=True)
        always = pd.DataFrame(
            [(200 + h, t, 1, 3.0 + t + h) for h in range(3) for t in range(1, 6)],
            columns=COLUMNS,
        )
        df = pd.concat([df, always], ignore_index=True)
        is_always = df["unit"] >= 200
        stratum = np.where(is_always, df["unit"] - 200, df["unit"] % 3)
        selected = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        df["w"], df["x"] = 1.0, np.random.default_rng(0).normal(size=len(df))
        for r in range(4):
            df[f"r{r}"] = 2.0 * (selected[r][stratum] == is_always)
        design = SurveyDesign(
            weights="w", replicate_weights=["r0", "r1", "r2", "r3"], replicate_method="BRR"
        )
        # ImputationDiD has no event study for pretrends with replicate weights.
        res, _ = fit(cls, df, covariates, design, pretrends=cls is TwoStageDiD)
        assert np.isfinite(res.att)
        assert_nan_inference(
            dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
        )
        for kind, name in (("event_study", "event time 0"), ("group", "cohort 4")):
            with pytest.warns(UserWarning, match=f"to estimate: .*{name} .1 of 4.") as caught:
                res.aggregate(kind)
            assert not any("event time -1 " in str(w.message) for w in caught)  # the reference
            out = table(res, kind)
            inference = ["se", "t_stat", "p_value", "conf_int_lower", "conf_int_upper"]
            assert out[inference].isna().all().all()
            assert np.isfinite(out.loc[[0, 1] if kind == "event_study" else [3, 4], "att"]).all()

    def test_silent(self, cls):
        df, design = replicate_panel(5)
        res, messages = fit(cls, df, None, design, rank_deficient_action="silent")
        assert messages == []
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res.aggregate("group")
        assert np.isnan(table(res, "group").loc[3, "se"])

    def test_replicate_without_a_periods_only_controls(self, cls):
        """Same SE as before the linkage check, now with a warning."""
        df = panel(0, seed=2, linked=True)
        df, design = jk1(df[(df["time"] < 5) | (df["first_treat"] > 0) | (df["unit"] >= 87)])
        res, messages = fit(cls, df, None, design)
        assert any(f"1 of 30 {LOST_CELLS}" in m for m in messages)
        np.testing.assert_allclose(
            [res.att, res.se], MAIN[cls.__name__, "only controls"], rtol=1e-8
        )

    def test_ordinary_replicates_are_unchanged(self, cls):
        df, design = jk1(panel(0, seed=2, linked=True))
        res, messages = fit(cls, df, None, design)
        assert messages == []
        np.testing.assert_allclose([res.att, res.se], MAIN[cls.__name__, "jk1"], rtol=1e-8)


@both
def test_multiplier_bootstrap(cls):
    df = panel(5)
    res, _ = fit(cls, df, n_bootstrap=50, seed=1)
    plain, _ = fit(cls, df)
    np.testing.assert_allclose(res.att, plain.att, rtol=1e-12)
    assert np.isfinite(res.se)
    for kind, missing in (("event_study", 2), ("group", 3)):
        got, want = table(res, kind), table(plain, kind)
        np.testing.assert_allclose(got["att"], want["att"], rtol=1e-12)
        assert_nan_row(got.loc[missing])
        estimated = want["se"].notna()
        assert estimated.any() and got.loc[estimated, "se"].notna().all()


@pytest.mark.parametrize("n_bootstrap", [0, 199])
def test_an_unlinked_cohort_does_not_change_a_light_one(n_bootstrap):
    """Cohort 3 has effects 9 and 11 and almost no weight. Cohort 5 is unlinked, so
    its column, and that of event time 2, are empty in the second stage."""
    units = [(3, (2, 3), 1e-17, 9.0), (3, (2, 3), 1e-17, 11.0)]
    units += [(4, (2, 3, 5), 1.0, 1.0), (4, (2, 3, 5), 1.0, 2.0), (5, (1, 7), 1.0, 5.0)]
    units += [(0, range(2, 8), 1.0, 0.0)] * 3
    rows = [
        (i, t, g, effect * (g > 0 and t >= g), w)
        for i, (g, periods, w, effect) in enumerate(units)
        for t in periods
    ]
    df = pd.DataFrame(rows, columns=[*COLUMNS, "w"])
    design = SurveyDesign(weights="w")
    res, _ = fit(TwoStageDiD, df, None, design, n_bootstrap=n_bootstrap, seed=1)
    # Untreated outcomes are all 0, so cohort 3's weight cancels out of its row.
    ref, _ = fit(TwoStageDiD, df.assign(w=1.0), None, design, n_bootstrap=n_bootstrap, seed=1)
    for r in (res, ref):
        assert (r.bootstrap_results is not None) == (n_bootstrap > 0)
    for kind, light, unlinked in (("group", 3, 5), ("event_study", 0, 2)):
        row = table(res, kind).loc[light, INFERENCE].astype(float)
        np.testing.assert_allclose(row["att"], 10.0)
        if not n_bootstrap:
            np.testing.assert_allclose(row["se"], np.sqrt(0.5))
        want = table(ref, kind).loc[light, INFERENCE].astype(float)
        np.testing.assert_allclose(row, want, rtol=1e-8)
        assert_nan_row(table(res, kind).loc[unlinked])


@pytest.mark.parametrize("late_controls", [True, False], ids=["unlinked", "no late controls"])
def test_leads_are_bootstrapped_without_an_overall_att(late_controls):
    """Every treated effect is NaN, but the lead at -2 rests on periods 1 and 2
    alone: minus half the gap between the cohort's and all 60 units' mean change."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(90 if late_controls else 60):
        g, periods = [(3, range(1, 6)), (0, (1, 2)), (0, (3, 4, 5))][i // 30]
        a = rng.normal()
        for t in periods:
            rows.append((i, t, g, a + 0.3 * t + 2.0 * (g > 0 and t >= g) + rng.normal()))
    df = pd.DataFrame(rows, columns=COLUMNS)
    params = dict(pretrends=True, bootstrap_weights="mammen", n_bootstrap=499, seed=1)
    res, messages = fit(TwoStageDiD, df, **params)
    assert res.bootstrap_results is not None
    assert not any("Bootstrap failed" in m for m in messages)
    assert_nan_inference(
        dict(se=res.se, t_stat=res.t_stat, p_value=res.p_value, conf_int=res.conf_int)
    )
    assert np.isnan(res.att)

    y = df[df["unit"] < 60].pivot(index="unit", columns="time", values="y")
    change = (y[2] - y[1]).to_numpy()
    cohort = change[:30]
    lead = (change.mean() - cohort.mean()) / 2
    influence = (change - change.mean()) / 120
    influence[:30] -= (cohort - cohort.mean()) / 60
    weights = generate_bootstrap_weights_batch(
        499, df["unit"].nunique(), "mammen", np.random.default_rng(1)
    )
    draws = lead + weights[:, :60] @ influence
    out = table(res, "event_study")
    row = out.loc[-2]
    np.testing.assert_allclose(row[["att", "se"]].astype(float), [lead, draws.std(ddof=1)])
    np.testing.assert_allclose(
        row[["conf_int_lower", "conf_int_upper"]].astype(float),
        np.percentile(draws, [2.5, 97.5]),
    )
    p_value = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    np.testing.assert_allclose(row["p_value"], p_value)
    assert out.loc[[0, 1, 2], INFERENCE].isna().all().all()
    assert table(res, "group")[INFERENCE].isna().all().all()

    params["rank_deficient_action"] = "silent"
    assert fit(TwoStageDiD, df, **params)[1] == []


# [ATT, SE] from the code before the linkage check (d06ac8e6).
MAIN = {
    ("ImputationDiD", "balanced"): [2.1503618518773417, 0.1872318379079799],
    ("ImputationDiD", "unbalanced"): [2.0694605212802357, 0.19711489280343808],
    ("ImputationDiD", "only controls"): [1.9632380639961586, 0.18448342937320128],
    ("ImputationDiD", "jk1"): [2.1503618518773417, 0.1875902892134065],
    ("TwoStageDiD", "balanced"): [2.150361851877342, 0.18811162731432063],
    ("TwoStageDiD", "unbalanced"): [2.0694605212802353, 0.198020079523689],
    ("TwoStageDiD", "only controls"): [1.9632380639961613, 0.184483429373201],
    ("TwoStageDiD", "jk1"): [2.150361851877344, 0.1875902892134058],
}
