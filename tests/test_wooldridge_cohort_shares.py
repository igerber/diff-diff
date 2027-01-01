"""The sampling error of the cell and cohort sizes in WooldridgeDiD's averages (#1117).

Paper: Wooldridge (2025), Section 7. Rules: REGISTRY.md, WooldridgeDiD, "Cohort shares in the
standard errors". ``fixtures/wooldridge_fixed_shares.json`` holds the numbers of
``_wooldridge_share_cases.CASES`` as computed at 110cb2a01, before this part of the variance
existed.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import diff_diff._cohort_shares as shares
import diff_diff.wooldridge as wooldridge_module
from diff_diff import DiagnosticReport, SunAbraham, SurveyDesign, WooldridgeDiD
from tests._sun_abraham_share_cases import CASES as SUN_ABRAHAM_CASES
from tests._sun_abraham_share_cases import COLUMNS, share_panel
from tests._wooldridge_share_cases import CASES, FIXTURE, OUTCOME, fit_case, numbers, panel
from tests.conftest import assert_nan_inference

STORED = json.loads(FIXTURE.read_text())
KINDS = {"group": "group_effects", "calendar": "calendar_effects"}
KINDS["event_study"] = "event_study_effects"
INFERENCE = ("se", "t_stat", "p_value", "conf_int")


def _fit(df, call=None, **config):
    columns = {**COLUMNS, "outcome": OUTCOME[config.get("method", "ols")]}
    return WooldridgeDiD(**config).fit(df, **columns, **(call or {}))


def _quiet(df, call=None, **config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(df, call, **config)


def _rows(res, kind="event_study", **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res.aggregate(kind, **kwargs)
    return dict(getattr(res, KINDS[kind]))


def _unit_sums(df, res, keep, by="unit", weight=None, count="rows"):
    """Each unit's (or cluster's) influence through the sizes, written out from the formula.

    ``keep(g, t)`` selects the cells. ``count="units"`` weighs each cell by its cohort's units.
    """
    att = {c: row["att"] for c, row in res.group_time_effects.items() if keep(*c)}
    d = df.assign(m=1.0 if weight is None else df[weight])
    if count == "rows":
        cell = list(zip(d["g"], d["time"]))
        d = d[[c in att for c in cell]]
        effect = np.array([att[c] for c in zip(d["g"], d["time"])])
        average = np.average(effect, weights=d["m"])
        influence = d["m"] * (effect - average) / d["m"].sum()
    else:
        d = d[d["g"].isin({g for g, _ in att})].drop_duplicates("unit")
        n = d["g"].value_counts()
        total = sum(n[g] for g, _ in att)
        average = sum(n[g] * v for (g, _), v in att.items()) / total
        influence = d["g"].map(lambda g: sum(v - average for (h, _), v in att.items() if h == g))
        influence = influence / total
    return influence.groupby(d[by]).sum()


def _by_unit(df, res, keep, **kwargs):
    q = _unit_sums(df, res, keep, **kwargs)
    n = df["unit"].nunique()
    return n / (n - 1) * (q**2).sum()


def _post(g, t):
    return t >= g


def _at(e):
    return lambda g, t: t - g == e


@pytest.fixture(scope="module")
def missing():
    """10% of the rows missing, as in the stored numbers."""
    return panel(drop=0.1)


@pytest.fixture(scope="module")
def balanced():
    return panel()


class TestStoredNumbers:
    @pytest.mark.parametrize("name", CASES)
    def test_fixed_reproduces_them(self, missing, name):
        got = numbers(name, missing, cohort_shares="fixed")
        for key, stored in STORED[name].items():
            np.testing.assert_allclose(got[key], stored, rtol=1e-10, atol=1e-13, err_msg=key)

    @pytest.mark.parametrize("name", CASES)
    def test_estimated_shares_change_the_errors_only(self, missing, name):
        got = numbers(name, missing)
        np.testing.assert_allclose(got["cells"], STORED[name]["cells"], rtol=1e-10, atol=1e-13)
        for key in ("overall", "group", "calendar", "event_study"):
            new, old = np.atleast_2d(got[key]), np.atleast_2d(STORED[name][key])
            np.testing.assert_allclose(new[:, 0], old[:, 0], rtol=1e-10)
        if "logit" not in name and "poisson" not in name and "trends" not in name:
            assert got["overall"][1] > 1.5 * STORED[name]["overall"][1]
        else:
            assert got["overall"][1] != pytest.approx(STORED[name]["overall"][1], rel=1e-3)

    @pytest.mark.parametrize("name", [n for n in CASES if "bootstrap" not in n])
    def test_fit_and_aggregate_agree(self, missing, name):
        res = fit_case(name, missing)
        before = [res.att, res.se, res.p_value, *res.conf_int]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res.aggregate("simple")
        np.testing.assert_allclose(
            [res.att, res.se, res.p_value, *res.conf_int], before, rtol=1e-9, atol=1e-14
        )


SHARED = [
    "hc1_unit",
    "hc1_cluster",
    "hc1_split",
    "hc1_rows",
    "classical",
    "hc2",
    "hc2_bm_unit",
    "hc2_bm_cluster",
    "hc2_bm_split",
    "conley",
    "conley_cluster",
    "survey_psu",
    "survey_split",
]


class TestAgainstSunAbraham:
    """With ``never_treated`` the two fit the same model."""

    @pytest.mark.parametrize("name", SHARED)
    @pytest.mark.parametrize("drop", [0.0, 0.2])
    def test_same_inference(self, name, drop):
        df = share_panel(drop=drop)
        init, call = CASES[name]
        ours = _quiet(df, call, **init, control_group="never_treated")
        other, other_call = SUN_ABRAHAM_CASES[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = SunAbraham(**other).fit(df, **COLUMNS, **other_call)
        np.testing.assert_allclose(
            [ours.att, ours.se, ours.t_stat, *ours.conf_int],
            [theirs.att, theirs.se, theirs.t_stat, *theirs.conf_int],
            rtol=1e-8,
        )
        rows = _rows(ours)
        common = sorted(set(rows) & set(theirs.event_study_effects))
        assert {0, 1, 2} <= set(common)
        for e in common:
            a, b = rows[e], theirs.event_study_effects[e]
            np.testing.assert_allclose(
                [a["att"], a["se"], *a["conf_int"]], [b["effect"], b["se"], *b["conf_int"]], 1e-8
            )


class TestFormula:
    def test_one_event_time_is_multinomial(self, balanced):
        """Balanced panel: w'Vw plus the variance of the effects over the treated units."""
        new = _fit(balanced, control_group="never_treated")
        old = _fit(balanced, control_group="never_treated", cohort_shares="fixed")
        treated = balanced[balanced["g"] > 0].groupby("g")["unit"].nunique()
        n = balanced["unit"].nunique()
        rows, held = _rows(new), _rows(old)
        for e in (0, 1):
            share = treated / treated.sum()
            effect = pd.Series({g: new.group_time_effects[g, g + e]["att"] for g in treated.index})
            first_term = (share * (effect - (share * effect).sum()) ** 2).sum() / treated.sum()
            assert rows[e]["se"] ** 2 == pytest.approx(
                held[e]["se"] ** 2 + n / (n - 1) * first_term, rel=1e-10
            )

    @pytest.mark.parametrize(
        "name",
        [
            "hc1_split",
            "hc1_rows",
            "classical",
            "classical_covariate",
            "hc2",
            "hc2_covariate",
            "hc2_bm_split",
            "logit_split",
            "logit_rows",
            "poisson_split",
            "poisson_rows",
        ],
    )
    def test_no_whole_clusters_adds_the_unit_level_variance(self, missing, name):
        new, old = fit_case(name, missing), fit_case(name, missing, cohort_shares="fixed")
        assert new.se**2 == pytest.approx(old.se**2 + _by_unit(missing, new, _post), rel=1e-9)
        keeps = {
            "group": lambda k: lambda g, t: g == k and t >= g,
            "calendar": lambda k: lambda g, t: t == k and t >= g,
            "event_study": _at,
        }
        for kind, keep in keeps.items():
            rows, held = _rows(new, kind), _rows(old, kind)
            for k in rows:
                share = _by_unit(missing, new, keep(k))
                assert rows[k]["se"] ** 2 == pytest.approx(held[k]["se"] ** 2 + share, rel=1e-9)

    @pytest.mark.parametrize("name", ["survey_rows", "survey_split"])
    def test_survey_without_whole_psus_counts_units(self, missing, name):
        new, old = fit_case(name, missing), fit_case(name, missing, cohort_shares="fixed")
        share = _by_unit(missing, new, _post, weight="w")
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-9)

    def test_joint_by_hand(self, missing):
        """Scores and sizes of a cluster are added before squaring."""
        new = fit_case("hc1_cluster", missing)
        G, n = missing["cl"].nunique(), len(missing)
        cells = list(new._gt_keys)
        D = np.column_stack([(missing["g"] == g) & (missing["time"] == t) for g, t in cells])
        effects = [
            pd.get_dummies(missing[c], drop_first=True).to_numpy(float) for c in ("unit", "time")
        ]
        X = np.hstack([D.astype(float), np.ones((n, 1)), *effects])
        y = missing["y"].to_numpy()
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        size = D.sum(axis=0) * np.array([t >= g for g, t in cells])
        contrast = np.append(size / size.sum(), np.zeros(X.shape[1] - len(cells)))
        scores = (X @ np.linalg.solve(X.T @ X, contrast)) * (y - X @ beta)
        k = X.shape[1] - missing["unit"].nunique() + 1  # unit effects are nested in clusters
        p = pd.Series(scores * np.sqrt(G / (G - 1) * (n - 1) / (n - k))).groupby(missing["cl"])
        q = _unit_sums(missing, new, _post, by="cl") * np.sqrt(G / (G - 1))
        joint = p.sum().add(q, fill_value=0.0)
        assert new.se**2 == pytest.approx((joint**2).sum(), rel=1e-9)

    def test_survey_strata_by_hand(self, missing):
        new, old = fit_case("survey_psu", missing), fit_case(
            "survey_psu", missing, cohort_shares="fixed"
        )
        q = _unit_sums(missing, new, _post, by="cl", weight="w")
        stratum = missing.groupby("cl")["stratum"].first()
        q = q.reindex(stratum.index, fill_value=0.0)
        groups = q.groupby(stratum)
        share = (groups.var() * groups.size()).sum()
        vector, joint, alone = new._contrast(new._post_cells())
        assert alone == pytest.approx(share, rel=1e-9)
        half = len(new._gt_keys)
        cross = 2 * vector[:half] @ joint[:half, half:] @ vector[half:]
        assert new.se**2 == pytest.approx(old.se**2 + share + cross, rel=1e-9)
        assert abs(cross) > 1e-6 * share


#: Cases whose sizes are joint with the scores
JOINT = [
    n
    for n in CASES
    if n.split("_")[0] in ("hc1", "logit", "poisson", "survey") or n.startswith("hc2_bm")
]
JOINT = [n for n in JOINT if not n.endswith(("split", "rows"))]


class TestInfluence:
    """The rows' influence on the cells has the covariance of the cells as its own."""

    @staticmethod
    def _joint(df, name, **config):
        seen = []
        real = wooldridge_module._size_covariance

        def capture(vcov, *args, **kwargs):
            seen.append((vcov, args[-1](), kwargs))
            return real(vcov, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(wooldridge_module, "_size_covariance", capture)
            fit_case(name, df, **config)
        ((vcov, influence, kwargs),) = seen
        if kwargs["survey"] is not None:
            return vcov, shares._survey_variance(influence, kwargs["survey"])
        codes = pd.factorize(kwargs["cluster_ids"])[0]
        sums = shares._group_sums(influence, codes, codes.max() + 1)
        return vcov, sums.T @ sums

    @pytest.mark.parametrize("name", JOINT)
    def test_reproduces_the_covariance_of_the_cells(self, missing, name):
        vcov, again = self._joint(missing, name)
        np.testing.assert_allclose(again, vcov, rtol=1e-7, atol=1e-9 * np.abs(vcov).max())

    @pytest.mark.parametrize("name", ["hc1_covariate", "hc2_bm_covariate", "logit_covariate"])
    def test_dropped_column(self, missing, name, monkeypatch):
        df = missing.assign(x2=2 * missing["x"])
        init, call = CASES[name]
        monkeypatch.setitem(CASES, name, (init, {"exovar": ["x", "x2"]}))
        vcov, again = self._joint(df, name)
        np.testing.assert_allclose(again, vcov, rtol=1e-7, atol=1e-9 * np.abs(vcov).max())
        monkeypatch.setitem(CASES, name, (init, call))
        plain = self._joint(missing, name)[0]
        np.testing.assert_allclose(vcov, plain, rtol=1e-6, atol=1e-9 * np.abs(vcov).max())

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_separated_outcomes(self, missing, method):
        df = missing.copy()
        df.loc[(df["g"] == 0) & (df["time"] == 1), ["binary", "count"]] = 0.0
        df.loc[(df["g"] > 0) & (df["time"] == 1), ["binary", "count"]] = 0.0
        vcov, again = self._joint(df, f"{method}_unit")
        np.testing.assert_allclose(again, vcov, rtol=1e-7, atol=1e-9 * np.abs(vcov).max())

    @pytest.mark.parametrize("method", ["logit", "poisson"])
    def test_jackknife(self, method):
        """Leaving out one cluster at a time estimates the same variance."""
        df = panel(300, seed=3)
        res = _quiet(df, method=method, cluster="cl")
        clusters = df["cl"].unique()
        draws = np.array(
            [_quiet(df[df["cl"] != c], method=method, cluster="cl").att for c in clusters]
        )
        G = len(clusters)
        jackknife = np.sqrt((G - 1) / G * ((draws - draws.mean()) ** 2).sum())
        assert res.se == pytest.approx(jackknife, rel=0.1)


class TestCohortShareWeights:
    @pytest.mark.parametrize("name", ["hc1_rows", "hc1_split", "classical", "poisson_rows"])
    def test_by_hand(self, missing, name):
        """Eqs. 7.4 and 7.6 on an unbalanced panel, with the delta method written out."""
        new, old = fit_case(name, missing), fit_case(name, missing, cohort_shares="fixed")
        rows = _rows(new, weights="cohort_share")
        held = _rows(old, weights="cohort_share")
        n_g = missing[missing["g"] > 0].groupby("g")["unit"].nunique()
        for e, row in rows.items():
            cells = [c for c in new.group_time_effects if c[1] - c[0] == e]
            by_hand = np.average(
                [new.group_time_effects[c]["att"] for c in cells],
                weights=[n_g[g] for g, _ in cells],
            )
            assert row["att"] == pytest.approx(by_hand, rel=1e-12)
            share = _by_unit(missing, new, _at(e), count="units") if len(cells) > 1 else 0.0
            assert row["se"] ** 2 == pytest.approx(held[e]["se"] ** 2 + share, rel=1e-9)
        for res in (new, old):
            res.aggregate("simple", weights="cohort_share")
        share = _by_unit(missing, new, _post, count="units")
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-9)

    @pytest.mark.parametrize("option", ["estimated", "fixed"])
    def test_has_inference_without_a_warning(self, missing, option):
        res = _quiet(missing, cohort_shares=option)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res.aggregate("event_study", weights="cohort_share")
            res.aggregate("simple", weights="cohort_share")
        df = missing["unit"].nunique() - 1
        row = res.event_study_effects[0]
        assert row["p_value"] == pytest.approx(2 * stats.t.sf(abs(row["att"] / row["se"]), df))
        half = stats.t.ppf(0.975, df) * res.se
        np.testing.assert_allclose(res.conf_int, (res.att - half, res.att + half), rtol=1e-10)

    def test_coincides_with_cells_on_balanced_panels(self, balanced):
        res = _fit(balanced)
        by_cell, by_cohort = _rows(res), _rows(res, weights="cohort_share")
        for e, row in by_cohort.items():
            for key in ("att", "se", "p_value"):
                assert row[key] == pytest.approx(by_cell[e][key], rel=1e-8, abs=1e-300)

    def test_one_cohort_has_known_shares(self, missing):
        """The size of a single cohort cancels, also in rounding."""
        df = missing[missing["g"] != 4]
        new, old = _fit(df), _fit(df, cohort_shares="fixed")
        for res in (new, old):
            res.aggregate("simple", weights="cohort_share")
        assert (new.att, new.se, new.p_value) == (old.att, old.se, old.p_value)

    def test_rounding_level_error_is_withheld(self):
        df = share_panel(effects=(1.0, 1.0), noise=0.0)
        df["y"] = df["unit"] + 1.0 * ((df["g"] > 0) & (df["time"] >= df["g"]))
        for option in ("estimated", "fixed"):
            res = _quiet(df, cohort_shares=option)
            with pytest.warns(RuntimeWarning, match="rounding"):
                res.aggregate("event_study", weights="cohort_share")
            for row in res.event_study_effects.values():
                assert np.isfinite(row["att"])
                assert_nan_inference({k: row[k] for k in INFERENCE})

    def test_plot_draws_the_intervals(self, missing):
        plt = pytest.importorskip("matplotlib.pyplot")
        fig, ax = plt.subplots()
        res = _fit(missing)
        res.plot_event_study(weights="cohort_share", ax=ax, show=False)
        bars = [np.asarray(s) for c in ax.collections for s in getattr(c, "get_segments", list)()]
        drawn = sorted((bar[:, 1].min(), bar[:, 1].max()) for bar in bars)
        stored = sorted(row["conf_int"] for row in res.event_study_effects.values())
        np.testing.assert_allclose(drawn, stored, atol=1e-12)
        plt.close(fig)


class TestDegreesOfFreedom:
    @pytest.mark.parametrize("name", ["hc2_bm_unit", "hc2_bm_cluster", "hc2_bm_split"])
    def test_formula(self, missing, name):
        new, old = fit_case(name, missing), fit_case(name, missing, cohort_shares="fixed")
        by = "cl" if name == "hc2_bm_cluster" else "unit"
        draws = missing[by].nunique()

        def used(row):
            """Degrees of freedom behind the interval."""
            half = (row["conf_int"][1] - row["conf_int"][0]) / 2 / row["se"]
            low, high = 1.0, 1e4
            for _ in range(200):
                mid = np.sqrt(low * high)
                low, high = (mid, high) if stats.t.ppf(0.975, mid) > half else (low, mid)
            return low

        overall = [{k: getattr(r, k) for k in ("se", "conf_int")} for r in (new, old)]
        pairs = [(*overall, _post)]
        rows, held = _rows(new), _rows(old)
        pairs += [(rows[e], held[e], _at(e)) for e in rows]
        for row, fixed, keep in pairs:
            q = _unit_sums(missing, new, keep, by=by)
            share = draws / (draws - 1) * (q**2).sum()
            bm, a = used(fixed), fixed["se"] ** 2 / (fixed["se"] ** 2 + share)
            limit = max(bm, min(12, draws) - 1) if name == "hc2_bm_split" else draws - 1
            expected = min(1 / (a**2 / bm + (1 - a) ** 2 / (draws - 1)), limit)
            assert used(row) == pytest.approx(expected, rel=1e-5)
        assert used(overall[0]) != pytest.approx(used(overall[1]), rel=1e-3)

    def test_undefined_bm_df_withholds(self, missing, monkeypatch):
        import diff_diff.linalg as linalg

        monkeypatch.setattr(
            linalg, "_compute_cr2_bm_contrast_dof", lambda X, c, b, m: np.full(m.shape[1], np.nan)
        )
        monkeypatch.setattr(
            wooldridge_module,
            "_compute_cr2_bm_contrast_dof",
            lambda X, c, b, m: np.full(m.shape[1], np.nan),
            raising=False,
        )
        res = _quiet(missing, vcov_type="hc2_bm")
        row = _rows(res)[0]
        assert np.isfinite(res.se) and np.isnan(res.p_value)
        assert np.isfinite(row["se"]) and np.isnan(row["p_value"])


class TestWhenSizesCannotMatter:
    @pytest.mark.parametrize("name", [n for n in CASES if not n.startswith("bootstrap")])
    def test_one_cohort(self, balanced, name):
        df = balanced[balanced["g"] != 4].reset_index(drop=True)
        new = numbers(name, df)
        for key, value in numbers(name, df, cohort_shares="fixed").items():
            np.testing.assert_array_equal(new[key], value, err_msg=key)

    @pytest.mark.parametrize("name", ["hc1_unit", "hc1_split", "hc2_bm_cluster", "survey_psu"])
    def test_group_rows_on_a_balanced_panel(self, balanced, name):
        new, old = fit_case(name, balanced), fit_case(name, balanced, cohort_shares="fixed")
        rows, held = _rows(new, "group"), _rows(old, "group")
        for g in rows:
            np.testing.assert_array_equal(
                [rows[g][k] for k in ("se", "p_value")], [held[g][k] for k in ("se", "p_value")]
            )

    def test_group_rows_with_weights_that_change(self, balanced):
        df = balanced.assign(w=1.0 + (balanced["unit"] % 2) * (balanced["time"] == 5))
        df["y"] += 2.0 * ((df["g"] > 0) & (df["time"] == 5))
        call = {"survey_design": SurveyDesign(weights="w")}
        new, old = _quiet(df, call), _quiet(df, call, cohort_shares="fixed")
        rows, held = _rows(new, "group"), _rows(old, "group")
        for g in (3, 4):
            share = _by_unit(df, new, lambda h, t, g=g: h == g and t >= g, weight="w")
            assert share > 0.01 * held[g]["se"] ** 2
            assert rows[g]["se"] ** 2 == pytest.approx(held[g]["se"] ** 2 + share, rel=1e-9)

    @pytest.mark.parametrize("steps", [(0, 0, 1e-6), (0, 1, 1 + 1e-6), (0.5, 0, 1e-6)])
    @pytest.mark.parametrize("psu", [None, "unit"])
    def test_sizes_that_nearly_cancel(self, psu, steps):
        """Cells of a cohort have almost the same sizes in every unit: what is left of their part
        is small, but not rounding. ``steps``: weight that every other unit adds in periods 3-5.
        """
        df = pd.DataFrame({"unit": np.repeat(np.arange(120), 5), "time": np.tile(range(1, 6), 120)})
        df["g"] = np.where(df["unit"] < 40, 3, 0)
        df["w"] = 1.0 + (df["unit"] % 2) * df["time"].map(dict(zip((3, 4, 5), steps))).fillna(0)
        treated = (df["g"] == 3) & (df["time"] >= 3)
        # effects for which the weights of the two kinds of units nearly cancel
        effect = pd.Series((-1.0, 0.0, 1.0) if steps[1] == 0 else (0.0, -1.0, 1.0), (3, 4, 5))
        effect -= np.average(effect[df["time"][treated]], weights=df["w"][treated])
        df["y"] = np.where(treated, df["time"].map(effect), 0.0)
        df["y"] += 1e-8 * np.random.default_rng(3).normal(size=len(df))
        call = {"survey_design": SurveyDesign(weights="w", psu=psu)}
        new, old = _quiet(df, call), _quiet(df, call, cohort_shares="fixed")
        share = _by_unit(df, new, lambda g, t: t >= g > 0, weight="w")
        assert share > 10 * old.se**2
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=2e-2)
        assert _rows(new, "group")[3]["se"] == pytest.approx(new.se, rel=1e-6)

    @pytest.mark.parametrize("psu", [None, "unit"])
    def test_sizes_that_nearly_cancel_within_strata(self, psu):
        """The units of a stratum contribute almost the same, and the design centres them."""
        df = pd.DataFrame({"unit": np.repeat(np.arange(120), 5), "time": np.tile(range(1, 6), 120)})
        u, t = df["unit"], df["time"]
        df["g"] = np.where(u < 40, 3, 0)
        df["stratum"] = 2 * (u < 40) + u % 2
        df["w"] = 1 + 0.5 * (u // 2 % 2) + u % 2 + 0.25 * (2 * (u % 2) - 1) * (t == 4)
        df["w"] += 3e-8 * (u // 2 % 2) * (t == 5)
        treated = (df["g"] == 3) & (t >= 3)
        effect = pd.Series((0.0, -1.0, 1.0), (3, 4, 5))
        effect -= np.average(effect[t[treated]], weights=df["w"][treated])
        df["y"] = np.where(treated, t.map(effect) + 6e-10, 0.0)
        df["y"] += 2e-10 * np.random.default_rng(3).normal(size=len(df))
        call = {"survey_design": SurveyDesign(weights="w", psu=psu, strata="stratum")}
        new = _quiet(df, call)
        # from the influence of each unit, centred in its stratum
        q = _unit_sums(df, new, lambda g, t: t >= g > 0, weight="w")
        groups = q.groupby(df.groupby("unit")["stratum"].first())
        share = (groups.var() * groups.size()).sum()
        assert share > 50 * _quiet(df, call, cohort_shares="fixed").se ** 2
        assert new._contrast(new._post_cells())[2] == pytest.approx(share, rel=1e-4)
        # the regression's scores by row, added to the sizes' before centring if PSUs are units
        rows = self._score(df)
        if psu is None:
            parts = rows.groupby(df["stratum"])
            expected = (parts.var() * parts.size()).sum() + share
        else:
            both = (
                rows.groupby(df["unit"])
                .sum()
                .add(q, fill_value=0.0)
                .groupby(df.groupby("unit")["stratum"].first())
            )
            expected = (both.var() * both.size()).sum()
        group = _rows(new, "group")[3]
        for row in (group, {k: getattr(new, k) for k in ("att", "se", "p_value", "conf_int")}):
            assert row["se"] == pytest.approx(np.sqrt(expected), rel=1e-5)
            df_t = (600 if psu is None else 120) - 4
            assert row["p_value"] == pytest.approx(
                2 * stats.t.sf(abs(row["att"]) / np.sqrt(expected), df_t), rel=1e-2
            )
            half = stats.t.ppf(0.975, df_t) * np.sqrt(expected)
            np.testing.assert_allclose(
                row["conf_int"], (row["att"] - half, row["att"] + half), atol=1e-3 * half
            )

    @staticmethod
    def _score(df):
        """Influence of each row on the cohort's average through the weighted regression, from the
        full dummy design."""
        treated = (df["g"] > 0) & (df["time"] >= df["g"])
        cells = pd.get_dummies(df["time"].where(treated)).to_numpy(float)
        dummies = [pd.get_dummies(df[c], drop_first=c == "time") for c in ("unit", "time")]
        X = np.column_stack([cells, *(d.to_numpy(float) for d in dummies)])
        root = np.sqrt(df["w"].to_numpy())
        pinv = np.linalg.pinv(X * root[:, None])
        resid = root * df["y"].to_numpy()
        resid = resid - (X * root[:, None]) @ (pinv @ resid)
        share = df["w"][treated].groupby(df["time"]).sum()
        return pd.Series(((share / share.sum()).to_numpy() @ pinv[:3]) * resid, index=df.index)

    @pytest.mark.parametrize("psu", [None, "unit"])
    def test_heavy_cohort_does_not_hide_the_sizes_of_another(self, psu):
        df = pd.DataFrame({"unit": np.repeat(np.arange(120), 5), "time": np.tile(range(1, 6), 120)})
        u, t = df["unit"], df["time"]
        df["g"] = np.array([3, 4, 0])[u // 40]
        df["w"] = 1.0 + 1e-9 * ((df["g"] == 3) & (u % 2 == 1) & (t == 4))
        df.loc[(df["g"] == 4) & (t >= 4), "w"] *= 1e5
        treated = (df["g"] == 3) & (t >= 3)
        effect = pd.Series((-0.5, 1.0, -0.5), (3, 4, 5))
        effect -= np.average(effect[t[treated]], weights=df["w"][treated])
        df["y"] = np.where(treated, t.map(effect) + 4e-11, 0.0)
        df["y"] += 5e-11 * np.random.default_rng(4).normal(size=len(df))
        call = {"survey_design": SurveyDesign(weights="w", psu=psu)}
        new, old = _quiet(df, call), _quiet(df, call, cohort_shares="fixed")
        row, held = (_rows(res, "group")[3] for res in (new, old))
        share = _by_unit(df, new, lambda g, t: g == 3 and t >= g, weight="w")
        assert share > 5 * held["se"] ** 2
        # with units as PSUs the covariance of the two parts counts too; it is small here
        assert row["se"] ** 2 == pytest.approx(held["se"] ** 2 + share, rel=0.15 if psu else 1e-3)
        assert held["p_value"] < 0.01 and 0.2 < row["p_value"] < 0.35
        assert row["conf_int"][0] < 0 < row["conf_int"][1]

    def test_equal_sizes_have_no_part_at_any_scale(self):
        """Units that weigh the cells alike, or in proportion: rounding is not taken for a part."""
        df = share_panel(200, noise=0.3)
        df = df[df["g"] != 4].copy()
        rng = np.random.default_rng(1)
        level = np.exp(3 * rng.normal(size=int(df["unit"].max()) + 1))
        df["w"] = level[df["unit"]] * (1 + 0.1 * df["time"])
        df["y"] += 1e3 * np.sin(df["time"]) * ((df["g"] > 0) & (df["time"] >= df["g"]))
        for psu in (None, "unit"):
            call = {"survey_design": SurveyDesign(weights="w", psu=psu)}
            assert _quiet(df, call).se == _quiet(df, call, cohort_shares="fixed").se

    def test_large_effects_keep_the_variance_of_the_sizes(self):
        df = share_panel(120, noise=0.0)
        level = np.select([df["g"] == 3, df["g"] == 4], [1e12 + 1, 1e12 + 2], 0.0)
        df["y"] = level * ((df["g"] > 0) & (df["time"] >= df["g"]))
        res = _quiet(df, cluster=False)
        cells = [(3, 3), (4, 4)]
        n = df["unit"].nunique()
        treated = df.drop_duplicates("unit")["g"].value_counts()
        s = treated[3] / (treated[3] + treated[4])
        expected = n / (n - 1) * s * (1 - s) / (treated[3] + treated[4])
        assert res._contrast(cells)[2] == pytest.approx(expected, rel=1e-2)
        assert np.isnan(res.se)  # withheld: at rounding level of the outcome


class TestSaturated:
    """As many parameters as rows: an estimate without a variance."""

    @pytest.mark.parametrize("option", ["estimated", "fixed"])
    @pytest.mark.parametrize("survey", [False, True])
    @pytest.mark.parametrize("method", ["ols", "logit", "poisson"])
    def test_estimate_without_inference(self, method, survey, option):
        df = pd.DataFrame({"unit": np.repeat([1, 2], 3), "time": np.tile([1, 2, 3], 2)})
        df["g"] = np.repeat([0, 2], 3)
        outcome = {"ols": "y", "logit": "binary", "poisson": "count"}[method]
        df[outcome] = {
            "ols": [1.0, 2.0, 2.5, 1.5, 4.0, 5.0],
            "logit": [0.2, 0.3, 0.35, 0.25, 0.6, 0.7],
            "poisson": [2.0, 3.0, 4.0, 3.0, 9.0, 7.0],
        }[method]
        call = {"survey_design": SurveyDesign(psu="unit")} if survey else {}
        res = _quiet(df, call, method=method, cohort_shares=option)
        for _ in range(2):
            assert np.isfinite(res.att)
            assert_nan_inference({k: getattr(res, k) for k in INFERENCE})
            _rows(res, "event_study")
            res.aggregate("simple")
        for row in res.event_study_effects.values():
            assert np.isfinite(row["att"])
            assert_nan_inference({k: row[k] for k in INFERENCE})


class TestBootstrap:
    @pytest.mark.parametrize("cluster", [None, "cl", "split"])
    @pytest.mark.parametrize("weights", ["rademacher", "webb", "mammen"])
    def test_matches_the_analytical_error(self, missing, cluster, weights):
        boot = _quiet(missing, cluster=cluster, n_bootstrap=999, seed=2, bootstrap_weights=weights)
        exact = _quiet(missing, cluster=cluster)
        fixed = _quiet(missing, cluster=cluster, cohort_shares="fixed")
        assert boot.se == pytest.approx(exact.se, rel=0.1)
        assert boot.se > 1.4 * fixed.se

    def test_sizes_without_variance_take_no_draws(self, balanced):
        """One treated cohort: same seed, same numbers as with the shares held fixed."""
        df = balanced[balanced["g"] != 4].assign(part=lambda d: (d["unit"] + d["time"]) % 12)
        new, old = (
            _quiet(df, cluster="part", n_bootstrap=20, seed=3, cohort_shares=shares)
            for shares in ("estimated", "fixed")
        )
        assert new.se == old.se > 0

    def test_fixed_is_allowed(self, missing):
        res = _quiet(missing, n_bootstrap=20, seed=1, cohort_shares="fixed")
        assert res.cohort_shares == "fixed" and np.isfinite(res.se)

    def test_simple_cohort_share_stays_refused(self, missing):
        with pytest.raises(ValueError, match="bootstrapped"):
            _quiet(missing, n_bootstrap=20, seed=1).aggregate("simple", weights="cohort_share")


class TestConley:
    @pytest.mark.parametrize("name", ["conley", "conley_covariate", "conley_cluster"])
    def test_kernel_by_hand(self, missing, name):
        new, old = fit_case(name, missing), fit_case(name, missing, cohort_shares="fixed")
        q = _unit_sums(missing, new, _post)
        at = missing.groupby("unit")[["lat", "lon", "cl"]].first().loc[q.index]
        lat, lon = np.radians(at["lat"].to_numpy()), np.radians(at["lon"].to_numpy())
        h = (
            np.sin((lat[:, None] - lat) / 2) ** 2
            + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
        )
        kernel = np.clip(1 - 2 * 6371.01 * np.arcsin(np.sqrt(h)) / 150.0, 0, None)
        if name == "conley_cluster":
            kernel *= at["cl"].to_numpy()[:, None] == at["cl"].to_numpy()
        share = q.to_numpy() @ kernel @ q.to_numpy()
        assert new.se**2 == pytest.approx(old.se**2 + share, rel=1e-4)

    def test_kernel_that_is_not_positive_warns(self):
        """A uniform kernel can give the sizes a negative variance, which lowers an SE.

        Cohort 4 lies at both ends of a line and cohort 3 in the middle, in reach of both ends.
        """
        df = share_panel(200, noise=1.0)
        df["lat"] = np.select([df["g"] == 3, df["g"] == 4], [1.0, 2.0 * (df["unit"] % 2)], 9.0)
        df["lon"] = 0.0
        call = dict(vcov_type="conley", conley_coords=("lat", "lon"), conley_lag_cutoff=0)
        call.update(conley_cutoff_km=1.0, conley_metric="euclidean", conley_kernel="uniform")
        with pytest.warns(UserWarning, match="materially negative eigenvalue"):
            res = _fit(df, **call)
        assert res._contrast(res._post_cells())[2] < 0
        assert np.isnan(res.se) or res.se < _quiet(df, call, cohort_shares="fixed").se

    def test_kernel_is_judged_by_directions_of_the_sizes(self):
        """One cohort, balanced: its sizes are all alike, and their variance is positive."""
        df = share_panel(200, noise=1.0)
        df = df[df["g"] != 4].copy()
        df["lat"], df["lon"] = 1.0 * (df["unit"] % 3), 0.0
        call = dict(vcov_type="conley", conley_coords=("lat", "lon"), conley_lag_cutoff=0)
        call.update(conley_cutoff_km=1.0, conley_metric="euclidean", conley_kernel="uniform")
        told = []
        for option in ("fixed", "estimated"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _fit(df, **call, cohort_shares=option)
            told.append([str(w.message) for w in caught])
        assert told[0] == told[1]

    def test_moving_units(self, missing):
        df = missing.copy()
        df.loc[(df["unit"] < 5) & (df["time"] > 2), "lat"] += 1.0
        with pytest.warns(UserWarning, match="units change location") as record:
            res = _fit(df, **CASES["conley"][0])
        told = [w for w in record if "change location" in str(w.message)]
        assert len(told) == 1 and told[0].filename == __file__
        assert str(told[0].message).startswith("WooldridgeDiD")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res.aggregate("event_study")

    def test_negative_variance(self, missing, monkeypatch):
        real = shares._conley_share_variance
        monkeypatch.setattr(shares, "_conley_share_variance", lambda *a: -50 * real(*a))
        with pytest.warns(UserWarning, match="negative"):
            res = _fit(missing, **CASES["conley"][0])
        assert np.isfinite(res.att)
        assert_nan_inference({k: getattr(res, k) for k in INFERENCE})
        with pytest.warns(UserWarning, match="negative"):
            res.aggregate("event_study")
        assert_nan_inference({k: res.event_study_effects[0][k] for k in INFERENCE})
        assert np.isfinite(res.event_study_effects[2]["se"])  # one cohort

    @pytest.mark.parametrize("seed, cell_has_se", [(1, False), (73, True)])
    def test_reason_follows_the_weights(self, seed, cell_has_se):
        """The variance is negative with one kind of weights only."""
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"unit": np.repeat(np.arange(30), 5), "time": np.tile(range(1, 6), 30)})
        df["g"] = rng.choice([0, 3, 4], 30, p=[0.4, 0.4, 0.2])[df["unit"]]
        df["lat"], df["lon"] = rng.integers(0, 6, 30).astype(float)[df["unit"]], 0.0
        effect = np.where(df["g"] == 3, 1.0, 3.0) * ((df["g"] > 0) & (df["time"] >= df["g"]))
        df["y"] = effect + 0.3 * rng.normal(size=len(df))
        df = df[rng.random(len(df)) > 0.2]
        call = dict(vcov_type="conley", conley_coords=("lat", "lon"), conley_lag_cutoff=0)
        call.update(conley_cutoff_km=1.0, conley_metric="euclidean", conley_kernel="uniform")
        res = _quiet(df, **call)
        for weights in (None, "cohort_share", "cell"):
            if weights is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")  # the result is complete before it warns
                    try:
                        res.aggregate("simple", weights=weights)
                    except UserWarning as told:
                        assert "is negative" in str(told)
            has_se = cell_has_se != (weights == "cohort_share")
            assert np.isfinite(res.att) and np.isfinite(res.se) == has_se
            assert res._headline_se_withheld != has_se
            headline = DiagnosticReport(res).to_dict()["headline_metric"]
            assert ("inference_withheld_reason" in headline) != has_se
            if has_se:
                assert np.isfinite(res.p_value)
            else:
                assert_nan_inference({k: getattr(res, k) for k in INFERENCE})
                assert headline["inference_withheld_reason"].endswith("variance is negative")


class TestEdgeCases:
    def test_different_effects_without_noise(self):
        """Only the sizes vary."""
        df = share_panel(120, noise=0.0)
        df["y"] = np.select([df["g"] == 3, df["g"] == 4], [1.0, 3.0], 0.0) * (df["time"] >= df["g"])
        res = _quiet(df)
        assert res.se**2 == pytest.approx(_by_unit(df, res, _post), rel=1e-6)
        assert np.isfinite(res.p_value)
        same = df.assign(y=1.0 * ((df["g"] > 0) & (df["time"] >= df["g"])))
        assert np.isnan(_quiet(same).se)

    def test_lone_cluster_stays_withheld(self):
        df = share_panel(60)
        only = df.loc[df["g"] == 4, "unit"].min()
        df = df[(df["g"] != 4) | (df["unit"] == only)].reset_index(drop=True)
        with warnings.catch_warnings(record=True) as new_told:
            warnings.simplefilter("always")
            new = _fit(df)
        with warnings.catch_warnings(record=True) as old_told:
            warnings.simplefilter("always")
            old = _fit(df, cohort_shares="fixed")
        assert [str(w.message) for w in new_told] == [str(w.message) for w in old_told]
        a, b = _rows(new, "group"), _rows(old, "group")
        assert np.isnan(a[4]["p_value"]) == np.isnan(b[4]["p_value"])

    def test_no_usable_stratum(self, balanced):
        design = SurveyDesign(weights="w", strata="cl", psu="cl", lonely_psu="remove")
        res = _quiet(balanced, {"survey_design": design})
        assert_nan_inference({k: getattr(res, k) for k in INFERENCE})

    def test_census_has_no_sampling_error(self):
        df = share_panel(60).assign(w=1.0)
        df["fpc"] = float(len(df))
        design = {"survey_design": SurveyDesign(weights="w", fpc="fpc")}
        new, old = _quiet(df, design), _quiet(df, design, cohort_shares="fixed")
        np.testing.assert_array_equal(new.se, old.se)

    def test_rows_without_weight_do_not_split_units(self):
        df = share_panel(240, by_cluster=True).assign(w=1.0)
        df.loc[df["unit"] == 7, "w"] = 0.0
        df["moved"] = np.where((df["unit"] == 7) & (df["time"] == 2), 30, df["cl"])
        rest = df[df["unit"] != 7]  # weights of zero for a whole unit are refused
        half = df.assign(w=1.0)
        half.loc[(half["unit"] == 7) & (half["time"] == 2), "w"] = 0.0
        call = {"survey_design": SurveyDesign(weights="w")}
        a, b = _quiet(half, call, cluster="cl"), _quiet(half, call, cluster="moved")
        assert b.se == pytest.approx(a.se, rel=1e-12)
        assert np.isfinite(_quiet(rest, call, cluster="cl").se)

    def test_cell_without_slopes(self, missing):
        """Only the averages that use it are NaN."""
        df = missing.assign(age=missing["time"] + missing["unit"] % 7)
        new = _quiet(df, {"exovar": ["age"]})
        old = _quiet(df, {"exovar": ["age"]}, cohort_shares="fixed")
        a, b = _rows(new, "calendar"), _rows(old, "calendar")
        assert np.isnan(new.se) == np.isnan(old.se)
        for t in a:
            assert np.isnan(a[t]["se"]) == np.isnan(b[t]["se"])

    @pytest.mark.parametrize(
        "name", ["hc1_unit", "hc1_split", "hc2_bm_cluster", "survey_psu", "hc1_covariate"]
    )
    def test_invariances(self, missing, name):
        base = fit_case(name, missing).se
        shuffled = missing.sample(frac=1, random_state=0)
        assert fit_case(name, shuffled).se == pytest.approx(base, rel=1e-8)
        moved = missing.assign(y=1000.0 + 7.0 * missing["y"])
        assert fit_case(name, moved).se == pytest.approx(7 * base, rel=1e-8)
        later = missing.assign(
            time=missing["time"] + 2000, g=np.where(missing["g"] > 0, missing["g"] + 2000, 0)
        )
        assert fit_case(name, later).se == pytest.approx(base, rel=1e-8)


class TestOption:
    def test_default_and_params(self):
        est = WooldridgeDiD()
        assert est.get_params()["cohort_shares"] == "estimated"
        est.set_params(cohort_shares="fixed")
        assert est.cohort_shares == "fixed"
        with pytest.raises(ValueError, match="cohort_shares must be"):
            est.set_params(cohort_shares="known", alpha=0.1)
        assert (est.cohort_shares, est.alpha) == ("fixed", 0.05)

    @pytest.mark.parametrize("value", ["Fixed", None, True])
    def test_other_values(self, value):
        with pytest.raises(ValueError, match="cohort_shares must be"):
            WooldridgeDiD(cohort_shares=value)

    def test_results(self, missing):
        new, old = _fit(missing), _fit(missing, cohort_shares="fixed")
        assert (new.cohort_shares, old.cohort_shares) == ("estimated", "fixed")
        assert new.to_dict()["cohort_shares"] == "estimated"
        assert "held fixed in the standard errors" in old.summary()
        assert "Cohort shares" not in new.summary()
        assert new._size_vcov is not None and old._size_vcov is None

    def test_old_pickle(self, missing):
        """Results of earlier versions keep their numbers and their warning."""
        old = _fit(missing, cohort_shares="fixed")
        for name in (
            "cohort_shares",
            "_size_vcov",
            "_size_root",
            "_size_draws",
            "_size_split_clusters",
        ):
            del old.__dict__[name]
        res = pickle.loads(pickle.dumps(old))
        assert res.cohort_shares is None and "cohort_shares" not in res.to_dict()
        assert "Cohort shares" not in res.summary()
        stored = np.array(STORED["hc1_unit"]["event_study"])
        got = _rows(res)
        np.testing.assert_allclose([got[e]["se"] for e in sorted(got)], stored[:, 1], rtol=1e-10)
        with pytest.warns(UserWarning, match="4.5.0 or earlier") as record:
            res.aggregate("event_study", weights="cohort_share")
        assert len(record) == 1
        for row in res.event_study_effects.values():
            assert np.isfinite(row["se"]) and np.isnan(row["p_value"])

    def test_pickle_round_trip(self, missing):
        res = _fit(missing)
        again = pickle.loads(pickle.dumps(res))
        assert _rows(again)[0]["se"] == _rows(res)[0]["se"]


@pytest.mark.slow
class TestCoverage:
    """95% intervals for the population effect, cohorts drawn at random."""

    @pytest.mark.parametrize(
        "setting",
        ["unit", "noisy", "missing", "cluster", "sizes", "cohort_share", "logit", "poisson"],
    )
    def test_overall(self, setting):
        from tests._wooldridge_share_cases import coverage

        new, old = coverage(setting, 200)
        assert 0.91 <= new <= 0.985
        if setting not in ("noisy", "logit", "poisson"):
            assert old < 0.88
