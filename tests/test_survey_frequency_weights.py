"""Frequency weights under a survey design count every copy of a row.

The oracle is the same call on the data written out: each row ``w`` times with frequency 1,
each copy of a unit with a unit id of its own.
"""

import copy
import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff.survey as survey_module
from diff_diff import (
    BaconDecomposition,
    ContinuousDiD,
    DifferenceInDifferences,
    EfficientDiD,
    SunAbraham,
    SurveyDesign,
    TwoWayFixedEffects,
    aggregate_survey,
)
from diff_diff.bootstrap_chunking import iter_survey_multiplier_weight_blocks
from diff_diff.bootstrap_utils import (
    generate_rao_wu_weights,
    generate_survey_multiplier_weights_batch,
)
from diff_diff.linalg import LinearRegression
from diff_diff.sun_abraham import _status_in_unit_draws, _unit_level_design
from diff_diff.survey import (
    SAMPLED,
    _compute_if_variance_fast,
    _compute_stratified_psu_meat,
    _inject_cluster_as_psu,
    _precompute_psu_scaffolding,
    rows_that_vary,
    variance_status,
)
from tests.conftest import assert_nan_inference

N_UNITS, PERIODS = 48, (1, 2, 3, 4)
FIT = ("att", "se", "t_stat", "p_value", "conf_int")

#: Design columns by name. ``lone`` has one unit alone in stratum 9, ``zeros`` a stratum
#: without any copy.
DESIGNS = {
    "weights": {},
    "strata": {"strata": "s"},
    "fpc": {"fpc": "N"},
    "strata_fpc": {"strata": "s", "fpc": "N_s"},
    "census": {"strata": "s", "fpc": "census"},
    "lone_remove": {"strata": "lone", "lonely_psu": "remove"},
    "lone_certainty": {"strata": "lone", "lonely_psu": "certainty"},
    "lone_adjust": {"strata": "lone", "lonely_psu": "adjust"},
    "zeros": {"strata": "zeros", "lonely_psu": "adjust"},
}


def frequencies(kind="mixed"):
    f = np.random.default_rng(1).integers(1, 5, N_UNITS).astype(float)
    f[0] = {"mixed": 3.0, "lone_one": 1.0}.get(kind, f[0])
    f[[7, 19, 33]] = 0.0  # one unit of each cohort
    return f


def panel(f, written_out, by_row=False):
    """Units in three cohorts. ``by_row``: population sizes count rows, not units."""
    rng = np.random.default_rng(0)
    unit = np.arange(N_UNITS)
    cohort = np.array([0, 3, 4])[unit % 3]
    dose = np.where(cohort > 0, 1 + unit % 4 / 2, 0.0)
    level, x = rng.normal(size=N_UNITS), rng.normal(size=(N_UNITS, len(PERIODS)))
    noise = rng.normal(size=(N_UNITS, len(PERIODS)))
    s = unit % 2
    lone = np.where(unit == 0, 9, s)
    zeros = np.where(f == 0, 8, s)
    at = np.repeat(unit, f.astype(int)) if written_out else unit
    each = len(PERIODS) if by_row else 1
    mass = np.bincount(s, weights=f)
    frames = []
    for k, t in enumerate(PERIODS):
        effect = (cohort > 0) * (t >= cohort) * (1 + level + dose)
        y = level + 0.2 * t + effect + 0.5 * x[:, k] + 0.4 * noise[:, k]
        frames.append(
            pd.DataFrame(
                {
                    "unit": np.arange(len(at)),
                    "t": t,
                    "y": y[at],
                    "x": x[at, k],
                    "g": cohort[at],
                    "d": dose[at],
                    "treated": (cohort[at] > 0).astype(int),
                    "post": int(t >= 3),
                    "f": np.ones(len(at)) if written_out else f[at],
                    "s": s[at],
                    "lone": lone[at],
                    "zeros": zeros[at],
                    "N": 3.0 * each * f.sum(),
                    "N_s": 3.0 * each * mass[s[at]],
                    "census": each * np.where(s[at] == 0, mass[0], 2 * mass[1]),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def design_of(name, **kw):
    return SurveyDesign(weights="f", weight_type="fweight", **DESIGNS.get(name, {}), **kw)


def quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def numbers(res, fields=FIT):
    return np.hstack([np.ravel(np.asarray(getattr(res, k), dtype=float)) for k in fields])


def table(frame):
    frame = frame.select_dtypes("number")
    return frame.drop(columns=[c for c in frame if c.startswith(("n_", "N"))]).to_numpy(float)


def did(data, design, **kw):
    res = DifferenceInDifferences().fit(
        data, outcome="y", treatment="treated", post="post", survey_design=design, **kw
    )
    return numbers(res), res.survey_metadata


def twfe(data, design):
    res = TwoWayFixedEffects().fit(
        data, outcome="y", treatment="treated", post="post", unit="unit", survey_design=design
    )
    return numbers(res), res.survey_metadata


def twfe_event_study(data, design, spec="within", unit="unit"):
    res = TwoWayFixedEffects().fit(
        data,
        event_study=True,
        outcome="y",
        treatment="treated",
        time="t",
        unit=unit,
        reference_period=2,
        post_periods=[3, 4],
        spec=spec,
        survey_design=design,
    )
    return table(res.to_dataframe()).ravel(), None  # its df is a column


def sun_abraham(data, design, **kw):
    res = SunAbraham(**kw).fit(data, "y", "unit", "t", "g", survey_design=design)
    return np.hstack([numbers(res), table(res.to_dataframe()).ravel()]), res.survey_metadata


def efficient(data, design):
    res = EfficientDiD().fit(data, "y", "unit", "t", "g", survey_design=design)
    parts = [numbers(res), table(res.to_dataframe()).ravel()]
    for level in ("event_study", "group"):
        parts.append(table(res.aggregate(level).to_dataframe()).ravel())
    return np.hstack(parts), res.survey_metadata


def all_continuous(res):
    """Every estimate and its inference."""
    parts = [numbers(res), table(quiet(res.aggregate, "event_study").to_dataframe()).ravel()]
    parts.append([res.overall_acrt, res.overall_acrt_se])
    for curve in (res.dose_response_att, res.dose_response_acrt):
        parts.append(table(curve.to_dataframe()).ravel())
    return np.hstack(parts)


def continuous(data, design, **kw):
    kw = {"degree": 1, "num_knots": 0, "dvals": np.array([1.2, 2.0]), **kw}
    res = ContinuousDiD(**kw).fit(data, "y", "unit", "t", "g", "d", survey_design=design)
    return all_continuous(res), res.survey_metadata


def assert_same(stored, written_out, rtol=1e-10):
    (a, meta_a), (b, meta_b) = stored, written_out
    assert np.isfinite(b).any()
    np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-13)
    if meta_b is None:
        return
    assert (meta_a.n_psu, meta_a.df_survey) == (meta_b.n_psu, meta_b.df_survey)
    assert meta_a.n_strata == meta_b.n_strata


BY_ROW = {
    "did": did,
    "did_absorb": lambda data, design: did(data, design, absorb=["unit"]),
    "did_covariate": lambda data, design: did(data, design, covariates=["x"]),
    "twfe": twfe,
    "twfe_within": twfe_event_study,
    "twfe_pooled": lambda data, design: twfe_event_study(data, design, "pooled"),
    "twfe_pooled_no_unit": lambda data, design: twfe_event_study(data, design, "pooled", None),
    "sun_abraham_rows": lambda data, design: sun_abraham(data, design, cluster=False),
}
BY_UNIT = {
    "sun_abraham": sun_abraham,
    "efficient": efficient,
    "continuous": continuous,
}


class TestEqualsTheDataWrittenOut:
    @pytest.mark.parametrize(
        "design, kind",
        [
            *((design, "mixed") for design in DESIGNS),
            *((design, "lone_one") for design in DESIGNS if design.startswith("lone")),
        ],
    )
    @pytest.mark.parametrize("name", [*BY_ROW, *BY_UNIT])
    def test_analytical(self, name, design, kind):
        """``lone_one``: the unit alone in its stratum has frequency 1, otherwise 3."""
        fit, by_row = {**BY_ROW, **BY_UNIT}[name], name in BY_ROW
        f = frequencies(kind)
        stored = quiet(fit, panel(f, False, by_row), design_of(design))
        assert_same(stored, quiet(fit, panel(f, True, by_row), design_of(design)))

    @pytest.mark.parametrize("one_post_period", [False, True])
    @pytest.mark.parametrize("zero_dose", [False, True])
    @pytest.mark.parametrize(
        "kw",
        [
            {},
            {"treatment_type": "discrete", "dvals": None},
            {"control_group": "not_yet_treated"},
            {"control_group": "lowest_dose"},
        ],
        ids=["spline", "discrete", "not_yet_treated", "lowest_dose"],
    )
    @pytest.mark.parametrize("design", ["weights", "strata_fpc", "lone_adjust"])
    def test_continuous_did(self, design, kw, zero_dose, one_post_period):
        f = frequencies()
        fits = []
        for written_out in (False, True):
            data = panel(f, written_out)
            at = np.repeat(np.arange(N_UNITS), f.astype(int) if written_out else 1)
            if zero_dose:  # a treated unit without a dose leaves the fit, not the design
                data.loc[np.tile(at, len(PERIODS)) == 1 + one_post_period, "d"] = 0.0
            if kw.get("control_group") == "lowest_dose":  # needs a panel without untreated
                data = data[data["g"] == (4 if one_post_period else 3)]
            elif one_post_period:
                data = data[data["g"] != 3]
            fits.append(quiet(continuous, data, design_of(design), **kw))
        assert_same(*fits, rtol=1e-8)

    @pytest.mark.parametrize("design", ["weights", "strata"])
    def test_one_stored_unit_alone_at_a_dose(self, design):
        """Its copies are as many residuals, as in the written-out data."""
        f = np.maximum(frequencies(), 1)
        f[1] = 8.0
        fits = []
        for written_out in (False, True):
            data = panel(f, written_out)
            at = np.tile(np.repeat(np.arange(N_UNITS), f.astype(int) if written_out else 1), 4)
            data.loc[at == 1, "d"] = 7.0
            data = data[data["g"] != 4]  # cohorts need the same doses
            fits.append(
                quiet(continuous, data, design_of(design), treatment_type="discrete", dvals=None)
            )
        assert_same(*fits, rtol=1e-8)

    def test_a_population_below_the_copies_is_refused(self):
        f = frequencies()
        data = panel(f, False).assign(N=f.sum() - 1)
        assert N_UNITS < f.sum() - 1
        with pytest.raises(ValueError, match="FPC"):
            quiet(continuous, data, design_of("fpc"))

    def test_two_period_case_of_equal_frequencies(self):
        """100 treated and 20 never-treated units that stand for two each."""
        rng = np.random.default_rng(4)
        y = rng.normal(size=(120, 2))

        def data(k, f):
            i = np.repeat(np.arange(120), k)
            return pd.concat(
                pd.DataFrame(
                    {
                        "unit": np.arange(len(i)),
                        "t": t,
                        "y": y[i, t - 1],
                        "treated": (i < 100).astype(int),
                        "post": t - 1,
                        "g": np.where(i < 100, 2, 0),
                        "d": np.where(i < 100, 1.0 + i % 5, 0.0),
                        "f": float(f),
                    }
                )
                for t in (1, 2)
            )

        for fit in (did, continuous):
            stored, written_out = (
                quiet(fit, data(*k), design_of("weights")) for k in [(1, 2), (2, 1)]
            )
            assert_same(stored, written_out, rtol=1e-8)
            once = quiet(fit, data(1, 1), design_of("weights"))
            assert once[0][1] / stored[0][1] == pytest.approx(np.sqrt(2), rel=0.01)

    @pytest.mark.parametrize("design", DESIGNS)
    def test_linear_regression(self, design):
        f = frequencies()
        fits = []
        for written_out in (False, True):
            data = panel(f, written_out, by_row=True)
            resolved = quiet(design_of(design).resolve, data)
            X = np.column_stack([np.ones(len(data)), data["x"], data["treated"]])
            model = LinearRegression(
                include_intercept=False,
                survey_design=resolved,
                weights=resolved.weights,
                weight_type="fweight",
            )
            quiet(model.fit, X, data["y"].to_numpy())
            inference = model.get_inference(1)
            fits.append([inference.coefficient, inference.se, inference.p_value])
        np.testing.assert_allclose(*fits, rtol=1e-10)

    def test_bacon_reports_the_copies(self):
        f = np.maximum(frequencies(), 1)
        metas = [
            quiet(
                BaconDecomposition().fit,
                panel(f, k),
                "y",
                "unit",
                "t",
                "g",
                survey_design=design_of("weights"),
            ).survey_metadata
            for k in (False, True)
        ]
        assert metas[0].n_psu == metas[1].n_psu == len(PERIODS) * f.sum()
        assert metas[0].df_survey == metas[1].df_survey


class TestAggregateSurvey:
    COLUMNS = ("y_mean", "y_se")

    def _cells(self, data, design, **kw):
        out = quiet(aggregate_survey, data, by=["g", "t"], outcomes="y", survey_design=design, **kw)
        return out[0]

    @pytest.mark.parametrize("fast", [True, False])
    @pytest.mark.parametrize("min_n", [2, 40, 10_000])
    @pytest.mark.parametrize("design", DESIGNS)
    def test_cells(self, design, min_n, fast, monkeypatch):
        if not fast:
            monkeypatch.setattr("diff_diff.prep._precompute_psu_scaffolding", lambda resolved: None)
        f = frequencies()
        got, want = (
            self._cells(panel(f, k, by_row=True), design_of(design), min_n=min_n)
            for k in (False, True)
        )
        for column in self.COLUMNS:
            np.testing.assert_allclose(got[column], want[column], rtol=1e-10)
        assert (got["cell_n"] == N_UNITS // 3).all()

    @pytest.mark.parametrize("structure", ["psu", "replicates"])
    def test_small_cells_count_copies_in_every_design(self, structure):
        """``min_n`` counts observations, whatever the sampling units are."""
        f = np.maximum(frequencies(), 1)
        cells = []
        for written_out in (False, True):
            data = panel(f, written_out)
            # A label shared by all copies of a unit
            stored_unit = np.repeat(np.arange(N_UNITS), f.astype(int) if written_out else 1)
            data["psu"] = np.tile(stored_unit, len(PERIODS)) % 12
            if structure == "psu":
                design = design_of("weights", psu="psu")
            else:
                columns = {f"r{j}": data["f"] * (data["psu"] % 4 != j) * 4 / 3 for j in range(4)}
                data = data.assign(**columns)
                design = design_of(
                    "weights", replicate_weights=list(columns), replicate_method="JK1"
                )
            cells.append(self._cells(data, design, min_n=10_000))
        np.testing.assert_allclose(cells[0]["y_se"], cells[1]["y_se"], rtol=1e-10)

    def test_the_formula_and_a_single_row(self):
        data = pd.DataFrame(
            {"g": [1, 1, 2], "t": 1, "y": [0.0, 2.0, 5.0], "f": [2.0, 2.0, 6.0], "p": [0, 1, 2]}
        )
        cells = self._cells(data, design_of("weights", psu="p"), min_n=100)
        cells = cells.set_index("g")
        assert cells.loc[1, "y_se"] == pytest.approx(np.sqrt(1 / 3), rel=1e-12)
        assert np.isnan(cells.loc[2, "y_se"]) and cells.loc[2, "y_mean"] == 5.0


def _rows(f=(3, 1, 2, 4, 1, 2), **columns):
    return pd.DataFrame({"f": np.asarray(f, dtype=float), "r": np.arange(len(f)), **columns})


def _write_out(data):
    k = data["f"].astype(int).to_numpy()
    out = data.loc[np.repeat(data.index, k)].assign(f=1.0)
    return out.reset_index(drop=True), np.repeat(np.arange(len(data)), k)


_STRATA = [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize("error", [-1e-11, 0.0, 1e-11])
def test_min_n_counts_what_the_design_counts(error):
    """Five of five copies are a census, however the three is stored."""
    data = pd.DataFrame({"g": 0, "t": 0, "y": [0.0, 2.0], "f": [2.0, 3.0 + error], "N": 5.0})
    design = SurveyDesign(weights="f", weight_type="fweight", fpc="N")
    cell = quiet(aggregate_survey, data, ["g", "t"], "y", design, min_n=5)[0].iloc[0]
    assert cell["y_se"] == 0.0 and not cell["srs_fallback"]
    small = quiet(aggregate_survey, data, ["g", "t"], "y", design, min_n=6)[0].iloc[0]
    assert small["srs_fallback"] and small["y_se"] == pytest.approx(0.24**0.5, rel=1e-9)


class TestHelpers:
    CASES = [
        ({}, {}),
        ({"strata": "s"}, {"s": _STRATA}),
        ({"fpc": "N"}, {"N": 30.0}),
        ({"strata": "s", "fpc": "N"}, {"s": _STRATA, "N": [5, 5, 6, 6, 9, 9]}),
        *(
            ({"strata": "s", "lonely_psu": rule}, {"s": [0, 1, 2, 2, 2, 2]})
            for rule in ("remove", "certainty", "adjust")
        ),
    ]

    @pytest.mark.parametrize("near", [False, True])
    @pytest.mark.parametrize("design, columns", CASES)
    def test_meat_against_a_loop_over_copies(self, design, columns, near):
        data = _rows(**columns)
        resolved = quiet(design_of("", **design).resolve, data)
        rng = np.random.default_rng(0)
        per_copy = 1 + 1e-7 * rng.normal(size=(6, 2)) if near else rng.normal(size=(6, 2))
        scores = per_copy * data["f"].to_numpy()[:, None]
        meat, computed, _ = _compute_stratified_psu_meat(scores, resolved)
        out, at = _write_out(data)
        strata = out["s"].to_numpy() if "s" in out else np.zeros(len(out))
        want = np.zeros((2, 2))
        for h in np.unique(strata):
            z = per_copy[at[strata == h]]
            n = len(z)
            if n == 1:
                if design["lonely_psu"] == "adjust":
                    gap = z[0] - per_copy[at].mean(axis=0)
                    want += np.outer(gap, gap)
                continue
            f_h = n / out.loc[strata == h, "N"].iloc[0] if "N" in out else 0.0
            gaps = z - z.mean(axis=0)
            want += (1 - f_h) * n / (n - 1) * sum(np.outer(g, g) for g in gaps)
        assert computed
        np.testing.assert_allclose(meat, want, rtol=1e-6 if near else 1e-12)
        fast = _compute_if_variance_fast(scores[:, 0], _precompute_psu_scaffolding(resolved))
        assert fast == pytest.approx(meat[0, 0], rel=1e-12)

    def test_an_fpc_must_cover_the_copies(self):
        data = _rows(N=12.0)
        resolved = design_of("", fpc="N").resolve(data)
        with pytest.raises(
            ValueError, match=r"FPC \(12.0\) is less than the number of PSUs \(13\)"
        ):
            _compute_stratified_psu_meat(np.ones((6, 1)), resolved)
        with pytest.raises(ValueError, match="FPC"):
            generate_survey_multiplier_weights_batch(5, resolved, "webb", np.random.default_rng(0))

    def test_counts_are_whole_numbers(self):
        resolved = design_of("").resolve(_rows([3 - 4e-16, 1, 2 + 1e-11]))
        np.testing.assert_array_equal(resolved.psu_copies, [3, 1, 2])
        named = SurveyDesign(weights="f", weight_type="fweight", psu="p")
        jackknife = SurveyDesign(
            weights="f",
            weight_type="fweight",
            replicate_weights=["r1", "r2"],
            replicate_method="JK1",
        )
        for design in (design_of(""), named, jackknife):
            with pytest.raises(ValueError, match="rounds to 0"):
                design.resolve(_rows([4e-11, 1, 2], p=[0, 1, 2], r1=1.0, r2=2.0))

    def test_designs_without_copies(self):
        data = _rows(p=[0, 0, 1, 1, 2, 2], r1=1.0, r2=2.0)
        for design in (
            SurveyDesign(weights="f"),
            SurveyDesign(weights="f", weight_type="aweight"),
            design_of("", psu="p"),
            design_of("", replicate_weights=["r1", "r2"], replicate_method="JK1"),
        ):
            assert quiet(design.resolve, data).psu_copies is None
        assert design_of("").resolve(data.assign(f=1.0)).psu_copies is None
        by_cluster = _inject_cluster_as_psu(design_of("").resolve(data), data["p"].to_numpy())
        assert by_cluster.psu_copies is None and by_cluster.df_survey == 2

    @pytest.mark.parametrize("bootstrap", [False, True])
    @pytest.mark.parametrize("design, columns", CASES)
    def test_which_units_vary(self, design, columns, bootstrap):
        """By unit, two rows each. Frequency 27 alone in a stratum has a factor that rounds."""
        data = _rows([27, 1, 2, 4, 1, 2], **columns)
        if "N" in data:
            data["N"] *= 10
        out, at = _write_out(data)
        data, out = (pd.concat([d, d], ignore_index=True) for d in (data, out))
        copies, at = np.tile(np.arange(len(at)), 2), np.tile(at, 2)
        by_row, draws = [], []
        for frame, units in [(data, data["r"].to_numpy()), (out, copies)]:
            resolved = quiet(design_of("", **design).resolve, frame)
            if bootstrap:
                by_row.append(_status_in_unit_draws(pd.Series(units), resolved))
                by_unit, drawn, _ = _unit_level_design(pd.Series(units), resolved)
                moved = np.zeros(len(drawn), dtype=bool)
                for seed in range(5 * drawn.any()):
                    weights = quiet(generate_rao_wu_weights, by_unit, np.random.default_rng(seed))
                    moved[drawn] |= weights != by_unit.weights
                draws.append(moved[units])
            else:
                resolved = quiet(_inject_cluster_as_psu, resolved, units, keep_copies=True)
                by_row.append(variance_status(resolved))
                draws.append(rows_that_vary(resolved))
        np.testing.assert_array_equal(by_row[0][at], by_row[1])
        # Of the data written out, whose draws move every copy that is sampled
        np.testing.assert_array_equal(by_row[1] == SAMPLED, draws[1])

    def test_very_large_frequencies(self):
        data = _rows([1e105, 2e105, 3e105])
        resolved = design_of("").resolve(data)
        assert resolved.df_survey == 2**53 - 1
        z = np.array([1.0, -2.0, 1.0]) * 1e105
        meat, _, _ = _compute_stratified_psu_meat(z[:, None], resolved)
        assert meat[0, 0] == pytest.approx(np.sum(z**2 / data["f"]), rel=1e-12)
        weights, _ = generate_survey_multiplier_weights_batch(
            2000, resolved, "rademacher", np.random.default_rng(0)
        )
        assert np.var(weights @ z) == pytest.approx(meat[0, 0], rel=0.15)
        with pytest.raises(ValueError, match="more than the bootstrap can draw"):
            generate_rao_wu_weights(resolved, np.random.default_rng(0))


class TestSubpopulation:
    @pytest.mark.parametrize("calls", [1, 2])
    @pytest.mark.parametrize("design", ["weights", "strata", "lone_adjust"])
    @pytest.mark.parametrize("name", ["did", "sun_abraham", "efficient", "continuous", "aggregate"])
    def test_excluded_copies_stay_in_the_design(self, name, design, calls):
        f = frequencies()
        fits = []
        for written_out in (False, True):
            data = panel(f, written_out, by_row=name in ("did", "aggregate"))
            own = panel(f, False)
            at = np.repeat(np.arange(N_UNITS), f.astype(int) if written_out else 1)
            number = np.tile(at, len(PERIODS))
            assert np.allclose(data["y"], own["y"].to_numpy()[number + N_UNITS * (data["t"] - 1)])
            sub = design_of(design)
            for mask in [number % 5 != 1, number % 7 != 2][:calls]:
                sub, data = sub.subpopulation(data, mask)
            if name == "aggregate":
                cells = quiet(
                    aggregate_survey,
                    data,
                    by=["g", "t"],
                    outcomes="y",
                    survey_design=sub,
                    lonely_psu="adjust",
                )[0]
                fits.append(cells[["y_mean", "y_se"]].to_numpy())
            else:
                fits.append(quiet({**BY_ROW, **BY_UNIT}[name], data, sub))
        if name == "aggregate":
            np.testing.assert_allclose(*fits, rtol=1e-10)
        else:
            assert_same(*fits)

    @pytest.mark.parametrize("odd", [np.nan, np.inf, -np.inf, -1.0])
    def test_unusable_frequencies_outside_the_subpopulation(self, odd):
        data = panel(np.maximum(frequencies(), 1), False)
        out = data["unit"].isin([1, 2])
        data.loc[data["unit"] == 1, "f"] = odd
        data.loc[data["unit"] == 2, "f"] = 2.5
        with (
            np.errstate(invalid="raise"),
            pytest.warns(UserWarning, match=r"8 row\(s\) outside the subpopulation"),
        ):
            sub, frame = design_of("").subpopulation(data, ~out)
        got, meta = quiet(did, frame, sub)
        want, _ = quiet(
            did,
            *reversed(design_of("").subpopulation(data.assign(f=data["f"].where(~out, 0.0)), ~out)),
        )
        np.testing.assert_allclose(got, want)
        assert meta.n_psu == data.loc[~out, "f"].sum()

    def test_an_excluded_unit_with_changing_frequency_is_refused(self):
        data = panel(np.maximum(frequencies(), 1), False)
        data.loc[data["unit"] == 1, "f"] = data["t"].astype(float)
        sub, frame = design_of("").subpopulation(data, data["unit"] != 1)
        with pytest.raises(ValueError, match="varies within units"):
            quiet(sun_abraham, frame, sub)

    def test_without_weights_every_row_counts_once(self):
        data = panel(np.ones(N_UNITS), False)
        kw = dict(weight_type="fweight")
        sub, frame = SurveyDesign(**kw).subpopulation(data, data["unit"] != 1)
        assert sub.resolve(frame).psu_copies is None
        assert sub.resolve(frame).df_survey == len(data) - 1


class TestBootstrapDraws:
    CASES = TestHelpers.CASES + [
        ({"strata": "s", "lonely_psu": "adjust"}, {"s": [0, 1, 2, 2, 3, 2]}),
        ({"strata": "s", "fpc": "N"}, {"s": _STRATA, "N": [4, 4, 60, 60, 3, 3]}),
    ]

    @pytest.mark.parametrize("weight_type", ["rademacher", "mammen", "webb"])
    @pytest.mark.parametrize("design, columns", CASES)
    def test_multipliers_have_the_variance_of_the_design(self, design, columns, weight_type):
        """Exactly, through the second moments of the draws: W = X A with X the raw sums."""
        resolved = quiet(design_of("", **design).resolve, _rows(**columns))
        n_boot = 40_000
        w, ids = generate_survey_multiplier_weights_batch(
            n_boot, resolved, weight_type, np.random.default_rng(0)
        )
        np.testing.assert_array_equal(ids, np.arange(6))
        z = np.random.default_rng(1).normal(size=(6, 4)) * resolved.weights[:, None]
        meat = _compute_stratified_psu_meat(z, resolved)[0]
        draws = w @ z
        sd = np.sqrt(np.diag(meat))
        got = draws.T @ draws / n_boot
        np.testing.assert_allclose(got / np.outer(sd, sd), meat / np.outer(sd, sd), atol=0.04)
        assert np.abs(draws.mean(axis=0) / sd).max() < 0.03

    @pytest.mark.parametrize("weight_type", ["rademacher", "mammen", "webb"])
    @pytest.mark.parametrize("strata", [False, True])
    def test_the_block_size_does_not_change_the_draws(self, strata, weight_type):
        data = _rows(s=_STRATA)
        resolved = design_of("", **({"strata": "s"} if strata else {})).resolve(data)
        full, _ = generate_survey_multiplier_weights_batch(
            11, resolved, weight_type, np.random.default_rng(3)
        )
        for size in (1, 4, 11, 50):
            _, blocks = iter_survey_multiplier_weight_blocks(
                11, resolved, weight_type, np.random.default_rng(3), block_size=size
            )
            np.testing.assert_array_equal(np.vstack([b for _, b in blocks]), full)

    def test_rao_wu_counts_are_multinomial(self):
        f = np.array([3.0, 1, 2, 4, 1, 2, 0])
        resolved = design_of("", strata="s", fpc="N").resolve(
            _rows(f, s=[0, 0, 0, 1, 1, 1, 1], N=[12, 12, 12, 7, 7, 7, 7])
        )
        rng = np.random.default_rng(0)
        w = np.array([generate_rao_wu_weights(resolved, rng) for _ in range(20_000)])
        np.testing.assert_allclose(w.mean(axis=0), f, atol=0.04)
        np.testing.assert_array_equal(w[:, 3:], np.tile(f[3:], (len(w), 1)))  # a census
        z = np.array([1.0, -2.0, 0.5, 0, 0, 0, 0])
        want = _compute_stratified_psu_meat((f * z)[:, None], resolved)[0][0, 0]
        assert np.var(w @ z) == pytest.approx(want, rel=0.04)


class TestBootstrapFits:
    @pytest.mark.parametrize("design", ["weights", "strata_fpc"])
    def test_efficient_did(self, design, ci_params):
        n_boot = ci_params.bootstrap(999, min_n=199)
        data, kw = panel(frequencies(), False), dict(survey_design=design_of(design))
        cols = ("y", "unit", "t", "g")
        exact = quiet(EfficientDiD().fit, data, *cols, **kw)
        boot = quiet(EfficientDiD(n_bootstrap=n_boot, seed=1).fit, data, *cols, **kw)
        assert boot.se == pytest.approx(exact.se, rel=0.40 if n_boot < 100 else 0.15)

    @pytest.mark.parametrize("design", ["weights", "strata", "strata_fpc", "census"])
    def test_continuous_did(self, design, ci_params):
        n_boot = ci_params.bootstrap(999, min_n=199)
        data, design = panel(frequencies(), False), design_of(design)
        est = dict(degree=1, num_knots=0, dvals=np.array([1.2, 2.0]))
        exact, boot = (
            quiet(
                ContinuousDiD(n_bootstrap=b, seed=1, **est).fit,
                *(data, "y", "unit", "t", "g", "d"),
                survey_design=design,
            )
            for b in (0, n_boot)
        )
        rel = 0.40 if n_boot < 100 else 0.15
        assert boot.se == pytest.approx(exact.se, rel=rel)
        assert boot.overall_acrt_se == pytest.approx(exact.overall_acrt_se, rel=rel)
        np.testing.assert_allclose(boot.dose_response_att.se, exact.dose_response_att.se, rtol=rel)

    @pytest.mark.parametrize("weight_type", ["rademacher", "mammen", "webb"])
    def test_saved_fits_replay_their_draws(self, weight_type):
        data, cols = panel(frequencies(), False), ("y", "unit", "t", "g")
        kw = dict(survey_design=design_of("weights"))
        est = EfficientDiD(n_bootstrap=60, seed=1, bootstrap_weights=weight_type)
        res = quiet(est.fit, data, *cols, **kw)
        again = quiet(est.fit, data, *cols, **kw)
        a = quiet(res.aggregate, "event_study").to_dataframe()
        b = quiet(again.aggregate, "event_study").to_dataframe()
        pd.testing.assert_frame_equal(a, b)
        assert np.isfinite(a["se"]).any()

    @pytest.mark.parametrize("n_boot", [0, 60])
    def test_a_fit_saved_before_copies_counted_keeps_its_inference(self, n_boot, monkeypatch):
        """Its design has no ``psu_copies``: the new code reads it by the old rule."""
        data, cols = panel(frequencies(), False), ("y", "unit", "t", "g")
        with monkeypatch.context() as old:
            old.setattr(SurveyDesign, "_frequency_copies", lambda self, data: None)
            res = quiet(
                EfficientDiD(n_bootstrap=n_boot, seed=1).fit,
                data,
                *cols,
                survey_design=design_of("strata"),
            )
            want = quiet(copy.deepcopy(res).aggregate, "event_study").to_dataframe()
        got = quiet(res.aggregate, "event_study").to_dataframe()
        pd.testing.assert_frame_equal(got, want)
        assert res.survey_metadata.df_survey == N_UNITS - 2

    @pytest.mark.parametrize("n_boot", [0, 60])
    def test_an_older_continuous_did_fit_keeps_its_inference(self, n_boot, monkeypatch):
        data, design = panel(frequencies(), False), design_of("strata")
        est = ContinuousDiD(degree=1, num_knots=0, dvals=[1.2, 2.0], n_bootstrap=n_boot, seed=1)
        with monkeypatch.context() as old:
            old.setattr(SurveyDesign, "_frequency_copies", lambda self, data: None)
            res = quiet(est.fit, data, "y", "unit", "t", "g", "d", survey_design=design)
            want = quiet(copy.deepcopy(res).aggregate, "event_study").to_dataframe()
        got = quiet(res.aggregate, "event_study").to_dataframe()
        pd.testing.assert_frame_equal(got, want)
        assert res.survey_metadata.df_survey == N_UNITS - 2

    @pytest.mark.parametrize("design", ["weights", "strata", "strata_fpc"])
    def test_sun_abraham(self, design, ci_params):
        n_boot = ci_params.bootstrap(300, min_n=49)
        data = panel(frequencies(), False)
        cols, kw = ("y", "unit", "t", "g"), dict(survey_design=design_of(design))
        exact = quiet(SunAbraham().fit, data, *cols, **kw)
        boot = quiet(SunAbraham(n_bootstrap=n_boot, seed=1).fit, data, *cols, **kw)
        assert boot.se == pytest.approx(exact.se, rel=0.40 if n_boot < 100 else 0.20)

    def test_sun_abraham_without_clusters_draws_units(self, ci_params):
        """Written out, its bootstrap draws units too, while its analytical variance takes rows."""
        n_boot = ci_params.bootstrap(300, min_n=49)
        cols, kw = ("y", "unit", "t", "g"), dict(survey_design=design_of("weights"))
        est = SunAbraham(cluster=False, n_bootstrap=n_boot, seed=1)
        a, b = (quiet(est.fit, panel(frequencies(), k), *cols, **kw) for k in (False, True))
        assert a.se == pytest.approx(b.se, rel=0.45 if n_boot < 100 else 0.25)


class TestOneStoredUnitOnASide:
    """Identical copies do not show how a side varies."""

    def _data(self, side, f):
        data = panel(np.maximum(frequencies(), 1), False)
        arm = data["g"] > 0 if side == "treated" else data["g"] == 0
        keep = data["unit"] == (1 if side == "treated" else 0)
        data = data[~arm | keep].assign(
            alone=lambda d: np.where(d["unit"] == d["unit"].max(), 1, 0)
        )
        data["alone"] = np.where(keep[data.index], 7, 0)
        data.loc[keep, "f"] = float(f)
        return data.reset_index(drop=True)

    @pytest.mark.parametrize("f", [1, 3])
    @pytest.mark.parametrize("strata", [None, "alone"])
    @pytest.mark.parametrize("side", ["treated", "control"])
    def test_sun_abraham(self, side, strata, f):
        design = design_of("", strata=strata, lonely_psu="adjust")
        for n_boot in (0, 30):
            if n_boot and strata and f == 1:
                continue  # one lonely PSU: no draws under "adjust", which warns (as for pweight)
            res = quiet(
                SunAbraham(n_bootstrap=n_boot, seed=1).fit,
                self._data(side, f),
                "y",
                "unit",
                "t",
                "g",
                survey_design=design,
            )
            assert np.isfinite(res.att)
            assert_nan_inference({k: getattr(res, k) for k in FIT[1:]})

    @pytest.mark.parametrize("f", [1, 3])
    @pytest.mark.parametrize("side", ["treated", "control"])
    def test_efficient_did(self, side, f):
        res = quiet(
            EfficientDiD().fit,
            self._data(side, f),
            "y",
            "unit",
            "t",
            "g",
            survey_design=design_of(""),
        )
        assert_nan_inference({k: getattr(res, k) for k in FIT[1:]})

    @staticmethod
    def _continuous(data, design, n_boot, **kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = ContinuousDiD(treatment_type="discrete", n_bootstrap=n_boot, seed=1, **kw).fit(
                data, "y", "unit", "t", "g", "d", survey_design=design
            )
            es = res.aggregate("event_study").to_dataframe()
        es = es[~es["is_reference"]].set_index("event_time")["se"]
        curves = np.r_[res.overall_acrt_se, res.dose_response_att.se, res.dose_response_acrt.se]
        return res, es, curves, " ".join(str(w.message) for w in caught)

    COPY = "is a copy of a single unit"

    @pytest.mark.parametrize("n_boot", [0, 60])
    @pytest.mark.parametrize("design", ["weights", "strata", "fpc"])
    def test_continuous_did_treated(self, design, n_boot):
        fits = {
            f: self._continuous(self._data("treated", f), design_of(design), n_boot) for f in (1, 3)
        }
        res, es, curves, said = fits[3]
        assert np.isfinite(res.att) and np.isfinite(res.dose_response_att.effects).all()
        assert np.isnan(res.se) and np.isnan(es).all() and np.isnan(curves).all()
        assert_nan_inference({k: getattr(res, k) for k in FIT[1:]})
        assert self.COPY in said
        # Of frequency 1 the controls estimate the unit's error, as before.
        res, _, curves, said = fits[1]
        assert np.isfinite(res.se) == (design == "weights")
        assert np.isfinite(curves).all()
        assert self.COPY not in said

    def test_continuous_did_keeps_what_the_other_cohort_gives(self):
        data = panel(np.maximum(frequencies(), 1), False)
        data = data[(data["g"] != 4) | (data["unit"] == 2)].reset_index(drop=True)
        data.loc[data["unit"] == 2, "f"] = 3.0
        data["d"] = np.where(data["g"] > 0, 2.0, 0.0)  # cohorts need the same doses
        res, es, curves, said = self._continuous(data, design_of("strata"), 0)
        assert np.isnan(res.se) and np.isnan(curves).all()
        # Cohort 4 is observed from two periods before to its first period of treatment
        assert np.isnan(es[0]) and np.isfinite(es[1])
        assert self.COPY in said

    def test_continuous_did_census_stratum(self):
        """All units like it are in the sample: its mean has no sampling variance."""
        data = self._data("treated", 3)
        data["census"] = np.where(data["alone"] == 7, 3.0, 900.0)
        design = design_of("", strata="alone", fpc="census")
        res, es, curves, said = self._continuous(data, design, 0)
        assert np.isfinite(res.se) and np.isfinite(es).all() and np.isfinite(curves).all()
        assert self.COPY not in said

    @pytest.mark.parametrize("f", [1, 3])
    @pytest.mark.parametrize("design", ["weights", "strata"])
    def test_continuous_did_control(self, design, f):
        res, es, curves, _ = self._continuous(self._data("control", f), design_of(design), 0)
        assert np.isfinite(res.att)
        assert np.isnan(res.se) and np.isnan(es).all()

    @pytest.mark.parametrize("f", [1, 3])
    @pytest.mark.parametrize("fit", [did, twfe])
    def test_did_and_twfe(self, fit, f):
        """One treated row after treatment."""
        data = self._data("treated", f)
        data = data[data["t"].isin([2, 3])]
        got, _ = quiet(fit, data, design_of(""))
        assert np.isfinite(got[0])
        se, t_stat, p_value, *ci = got[1:]
        assert_nan_inference({"se": se, "t_stat": t_stat, "p_value": p_value, "conf_int": ci})


class TestUnchanged:
    def test_a_named_psu_holds_all_copies(self, monkeypatch):
        """With ``psu=`` or ``cluster=`` named, frequencies are weights within the PSU."""
        data = panel(frequencies(), False)
        for kw, cluster in [({"psu": "unit"}, None), ({}, "unit")]:
            res = quiet(
                SunAbraham(cluster=cluster).fit,
                data,
                "y",
                "unit",
                "t",
                "g",
                survey_design=design_of("", **kw),
            )
            assert res.survey_metadata.n_psu == N_UNITS
            with monkeypatch.context() as old:
                old.setattr(SurveyDesign, "_frequency_copies", lambda self, data: None)
                want = quiet(
                    SunAbraham(cluster=cluster).fit,
                    data,
                    "y",
                    "unit",
                    "t",
                    "g",
                    survey_design=design_of("", **kw),
                )
            np.testing.assert_array_equal(numbers(res), numbers(want))

    @pytest.mark.parametrize("n_boot", [0, 49])
    def test_continuous_did(self, n_boot, monkeypatch):
        """A named PSU holds all copies, and frequencies of 1 are ordinary units."""
        data = panel(frequencies(), False)
        est = ContinuousDiD(degree=1, num_knots=0, dvals=[1.2, 2.0], n_bootstrap=n_boot, seed=1)
        cols = ("y", "unit", "t", "g", "d")
        for d, kw in [
            (data, {"strata": "s", "psu": "unit"}),
            (data.assign(f=1.0), {"strata": "s"}),
        ]:
            fits = []
            for old in (False, True):
                with monkeypatch.context() as m:
                    if old:
                        m.setattr(SurveyDesign, "_frequency_copies", lambda self, data: None)
                    res = quiet(est.fit, d, *cols, survey_design=design_of("", **kw))
                assert res.survey_metadata.n_psu == N_UNITS
                fits.append(all_continuous(res))
            np.testing.assert_array_equal(*fits)

    def test_sun_abraham_refuses_a_frequency_that_changes_within_a_unit(self):
        data = panel(frequencies(), False).assign(f=lambda d: d["t"].astype(float))
        with pytest.raises(ValueError, match="varies within units"):
            quiet(sun_abraham, data, design_of(""))

    def test_a_design_built_by_hand_counts_rows(self):
        resolved = survey_module.ResolvedSurveyDesign(
            weights=np.array([2.0, 3.0, 1.0]),
            weight_type="fweight",
            strata=None,
            psu=None,
            fpc=None,
            n_strata=0,
            n_psu=0,
            lonely_psu="remove",
        )
        assert resolved.df_survey == 2


@pytest.mark.parametrize("empty_fpc", [0.0, 0.5, 50.0])
def test_population_size_of_a_stratum_without_copies_is_not_read(empty_fpc):
    """Only zero frequencies: the stratum does not exist, whatever its ``fpc`` says."""
    design = SurveyDesign(weights="w", weight_type="fweight", strata="s", fpc="N")
    cell = pd.DataFrame(
        {"c": 1, "t": 1, "y": [0.0, 2, 0], "w": [2, 2, 0], "s": [0, 0, 1], "N": [8, 8, empty_fpc]}
    )

    def cell_se(frame):
        by_cell = aggregate_survey(frame, ["c", "t"], "y", survey_design=design, min_n=2)[0]
        return by_cell["y_se"].iloc[0]

    rng = np.random.default_rng(0)
    panel = pd.DataFrame([(u, t) for u in range(21) for t in (1, 2)], columns=["u", "t"])
    empty = panel["u"] == 20
    panel = panel.assign(
        y=rng.normal(size=len(panel)),
        g=np.where((panel["u"] < 10) | empty, 2, 0),
        post=panel["t"] - 1,
        w=np.where(empty, 0, 2),
        s=np.where(empty, 1, 0),
        N=np.where(empty, empty_fpc, 400.0),
    )
    panel["treat"] = (panel["g"] > 0).astype(int)
    who = dict(outcome="y", unit="u", time="t", first_treat="g", survey_design=design)

    def fits(frame):
        did = DifferenceInDifferences().fit(frame, "y", "treat", "post", survey_design=design)
        yield did
        for cluster in (None, False):
            yield SunAbraham(cluster=cluster).fit(frame, **who)
        yield SunAbraham(n_bootstrap=20, seed=1).fit(frame, **who)
        yield EfficientDiD().fit(frame, **who)
        yield EfficientDiD(n_bootstrap=20, seed=1).fit(frame, **who)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert cell_se(cell) == pytest.approx(np.sqrt(1 / 6), rel=1e-12)
        for with_empty, without in zip(fits(panel), fits(panel[~empty])):
            assert np.isfinite(without.se)
            np.testing.assert_allclose(with_empty.se, without.se, rtol=1e-10)

    # A stratum with copies is still checked.
    with pytest.raises(ValueError, match="FPC"):
        aggregate_survey(cell.assign(N=3.0), ["c", "t"], "y", survey_design=design, min_n=2)


def test_rao_wu_refuses_counts_it_cannot_draw():
    """Rounding would drop the rare rows from every draw, depending on the row order."""
    for weights in ([2**53, 1, 1], [1, 1, 2**53]):
        data = pd.DataFrame({"w": np.array(weights, dtype=float)})
        resolved = SurveyDesign(weights="w", weight_type="fweight").resolve(data)
        with pytest.raises(ValueError, match="more than the bootstrap can draw"):
            generate_rao_wu_weights(resolved, np.random.default_rng(0))
