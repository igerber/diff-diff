"""Fixed effects on panels where units overlap in a long chain.

Alternating projections need a number of rounds that grows with the square of the chain's
length and gave up after 10,000, with a wrong estimate and a warning (#1185).
``_FixedEffectSystem`` in ``diff_diff.utils`` finishes the job in that case only.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import diff_diff.imputation_aggregation as imputation_module
import diff_diff.spillover as spillover_module
import diff_diff.two_stage_aggregation as two_stage_module
import diff_diff.utils as du
from diff_diff import (
    BaconDecomposition,
    DifferenceInDifferences,
    ImputationDiD,
    SunAbraham,
    SurveyDesign,
    TwoStageDiD,
    TwoWayFixedEffects,
    WooldridgeDiD,
)
from tests.helpers.ragged_panel import first_difference_att, ragged

FIT = dict(outcome="y", treatment="tr", post="post")


# ---------------------------------------------------------------------------
# Exact references
# ---------------------------------------------------------------------------


def _dense_effects(columns, weights, Z):
    """Least-squares effects of all dummies (minimum norm), one column per column of ``Z``."""
    codes = [pd.factorize(np.asarray(c))[0] for c in columns]
    D = np.hstack([np.eye(c.max() + 1)[c] for c in codes])
    root = np.sqrt(np.ones(len(D)) if weights is None else np.asarray(weights, float))[:, None]
    # Levels in units of their weight, twice for the rounding of the first solve
    size = np.linalg.norm(root * D, axis=0)
    unit = np.divide(1.0, size, out=np.zeros_like(size), where=size > 0)
    left, sizes, right = np.linalg.svd(root * D * unit, full_matrices=False)
    keep = sizes > 1e-9 * sizes[0]
    inverse = (right[keep].T / sizes[keep]) @ left[:, keep].T
    effects = np.zeros((D.shape[1], Z.shape[1]))
    for _ in range(3):
        effects += unit[:, None] * (inverse @ (root * (Z - D @ effects)))
    return D, effects


def _dense_residual(columns, weights, Z):
    D, effects = _dense_effects(columns, weights, Z)
    return Z - D @ effects


def _dense_demean(data, variables, group_vars, inplace=False, suffix="", weights=None, **_):
    """:func:`demean_by_groups` by dense least squares."""
    Z = data[variables].to_numpy(dtype=float)
    Z = _dense_residual([data[g] for g in group_vars], weights, Z)
    data = data if inplace else data.copy()
    for j, v in enumerate(variables):
        data[f"{v}{suffix}"] = Z[:, j]
    return data, 0


def _dense_fe_solve(y, unit_codes, time_codes, n_units, n_times, weights=None, *a, **k):
    """:func:`_iterative_fe_solve` by dense least squares, for a connected panel."""
    keep = np.ones(len(y), bool) if weights is None else np.asarray(weights) > 0
    w = None if weights is None else np.asarray(weights, float)[keep]
    u, t = unit_codes[keep], time_codes[keep]
    _, effects = _dense_effects([u, t], w, y[keep][:, None])
    unit_levels, time_levels = pd.unique(u), pd.unique(t)
    alpha, beta = np.full(n_units, np.nan), np.full(n_times, np.nan)
    alpha[unit_levels] = effects[: len(unit_levels), 0]
    beta[time_levels] = effects[len(unit_levels) :, 0]
    return alpha, beta


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def _chain(n_units=150, offsets=(0, 1, 2), seed=0, slope=3.0):
    """Unit ``u`` is seen in periods ``u + offsets``."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame([(u, u + o) for u in range(n_units) for o in offsets], columns=["unit", "t"])
    f["tr"] = rng.integers(0, 2, n_units)[f["unit"]]
    f["post"] = (f["t"] % 7 >= 3).astype(int)
    f["x"] = rng.normal(size=len(f))
    f["y"] = slope * (f["t"] - f["unit"]) + rng.normal(size=len(f)) + 0.5 * f["x"]
    f["w"] = rng.uniform(0.5, 3.0, n_units)[f["unit"]]
    return f


def _customers(days=200, seen=4, seed=1):
    """Two customers join per day and are seen for four days; some adopt on one of three dates."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(
        [(2 * d + k, d, d + o) for d in range(days) for k in range(2) for o in range(seen)],
        columns=["unit", "joined", "t"],
    )
    draw = rng.random(2 * days)[f["unit"]]
    f["g"] = 0
    for date in (50, 100, 150):
        f.loc[(f["joined"] < date - 1) & (f["joined"] + seen > date) & (draw < 0.6), "g"] = date
    f["d"] = ((f["g"] > 0) & (f["t"] >= f["g"])).astype(int)
    f["y"] = (
        2.0 * (f["t"] - f["joined"])
        + rng.normal(size=2 * days)[f["unit"]]
        + rng.normal(size=days + seen)[f["t"]]
        + rng.normal(size=len(f))
        + f["d"]
    )
    f["x"] = rng.normal(size=len(f))
    return f


@pytest.fixture(params=["rust", "python"])
def backend(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(du, "HAS_RUST_BACKEND", False)
    elif not du.HAS_RUST_BACKEND:
        pytest.skip("Rust backend not available")
    return request.param


@pytest.fixture
def takeovers(monkeypatch):
    """Counts how often the solver is built."""
    calls = []
    original = du._FixedEffectSystem

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(du, "_FixedEffectSystem", counted)
    return calls


def _chain_beside_a_large_block():
    """An exactly additive chain with treated rows (ATT 0) and two units with +-1e13."""
    T = 600
    period = 1000 * np.cos(np.pi * (np.arange(T) + 0.5) / T)
    unit = np.r_[np.repeat(np.arange(T - 1), 2), np.arange(6), T, T, T + 1, T + 1]
    t = np.r_[np.repeat(np.arange(T - 1), 2), np.full(6, T - 1), T, T + 1, T, T + 1]
    t[1 : 2 * (T - 1) : 2] += 1
    y = np.zeros(len(t))
    y[:-4] = period[t[:-4]] - period[unit[:-4]]
    y[-10:-4] += [-0.1, 0.0, 0.1, -0.1, 0.0, 0.1]
    y[-4:] = [1e13, -1e13, -1e13, 1e13]
    return pd.DataFrame({"unit": unit, "t": t, "y": y, "g": np.where(unit < 6, T - 1, 0)})


@pytest.fixture(params=["checked", "unchecked"])
def refused(request, monkeypatch):
    """Extreme values are left to the projections and their warning (True). Without that
    check (False), the solver itself still has to get these cases right."""
    if request.param == "unchecked":
        monkeypatch.setattr(du, "_FE_SYSTEM_VALUE_RATIO", np.inf)
    return request.param == "checked"


def _fit(run):
    """``(result, texts of convergence warnings)``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run()
    return res, [str(w.message) for w in caught if "did not converge" in str(w.message)]


def _use_dense(monkeypatch):
    for module in (du, imputation_module, two_stage_module):
        monkeypatch.setattr(module, "demean_by_groups", _dense_demean)
    for module in (imputation_module, two_stage_module):
        monkeypatch.setattr(module, "_iterative_fe_solve", _dense_fe_solve)


def _numbers(res):
    out = []
    for name in ("att", "se", "p_value", "conf_int"):
        value = getattr(res, name, getattr(res, f"overall_{name}", None))
        assert value is not None, name
        out += list(np.atleast_1d(np.asarray(value, dtype=float)))
    assert np.isfinite(out).all()
    return out


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------


class TestDemeaning:
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("effects", [["unit", "t"], ["t", "unit"], ["unit", "t", "block"]])
    @pytest.mark.parametrize("offsets", [(0, 1, 2), (0, 1, 1)])
    def test_chain_matches_dense_projection(
        self, offsets, effects, weighted, backend, takeovers, recwarn
    ):
        f = _chain(320, offsets)
        f["block"] = (f["t"] + f["unit"]) // 9
        w = np.random.default_rng(3).uniform(0.2, 5.0, len(f)) if weighted else None
        out, _ = du.demean_by_groups(f, ["y", "x"], effects, suffix="_dm", weights=w, max_iter=500)
        assert takeovers
        assert not recwarn.list
        exact = _dense_residual([f[e] for e in effects], w, f[["y", "x"]].to_numpy())
        np.testing.assert_allclose(out[["y_dm", "x_dm"]], exact, rtol=0, atol=1e-8)

    def test_disconnected_panel_and_levels_without_weight(self, takeovers, recwarn):
        f = pd.concat([_chain(150), _chain(120, seed=5).assign(unit=lambda d: d["unit"] + 1000)])
        f.loc[f["unit"] >= 1000, "t"] += 1000
        f = f.reset_index(drop=True)
        w = f["w"].to_numpy().copy()
        w[(f["unit"] == 3) | (f["t"] == 1050)] = 0.0
        # A row without weight whose unit and period have some: it moves nothing, and
        # loses the effects fitted on the others.
        k = int(f.index[(f["unit"] == 40) & (f["t"] == 41)][0])
        w[k] = 0.0
        out, _ = du.demean_by_groups(f, ["y"], ["unit", "t"], suffix="_dm", weights=w)
        huge = f.copy()
        huge.loc[k, "y"] = 1e300
        out_huge, _ = du.demean_by_groups(huge, ["y"], ["unit", "t"], suffix="_dm", weights=w)
        assert len(takeovers) == 2
        assert not recwarn.list
        exact = _dense_residual([f["unit"], f["t"]], w, f[["y"]].to_numpy())[:, 0]
        seen = w > 0
        np.testing.assert_allclose(out["y_dm"][seen], exact[seen], rtol=0, atol=1e-8)
        np.testing.assert_allclose(out_huge["y_dm"][seen], exact[seen], rtol=0, atol=1e-8)
        assert out["y_dm"][k] == pytest.approx(exact[k], abs=1e-7)
        assert np.isfinite(out["y_dm"]).all()

    def test_more_steps_than_the_round_budget(self, takeovers, recwarn):
        """The steps needed grow with the chain, so their cap does as well."""
        f = _chain(400, (0, 1, 1))
        out, _ = du.demean_by_groups(f, ["y"], ["unit", "t"], suffix="_dm", max_iter=50)
        assert takeovers and not recwarn.list
        exact = _dense_residual([f["unit"], f["t"]], None, f[["y"]].to_numpy())
        np.testing.assert_allclose(out[["y_dm"]], exact, rtol=0, atol=1e-8)

    def test_column_that_seems_converged_is_finished_too(self, takeovers, recwarn):
        """A tiny outcome meets the absolute tolerance early and used to stop far off."""
        f = _chain()
        f["y"] *= 1e-10
        out, _ = du.demean_by_groups(f, ["y", "x"], ["unit", "t"], suffix="_dm")
        assert takeovers and not recwarn.list
        exact = _dense_residual([f["unit"], f["t"]], None, f[["y"]].to_numpy())
        np.testing.assert_allclose(out[["y_dm"]], exact, rtol=0, atol=1e-18)

    def test_refusal_keeps_the_iterate_and_the_warning(self, monkeypatch):
        f = _chain()
        monkeypatch.setattr(du._FixedEffectSystem, "_solve", lambda s, z, *a: (0 * z, False))
        with pytest.warns(UserWarning, match=r"\(variables: \['y', 'x'\]\) did not converge"):
            out, _ = du.demean_by_groups(f, ["y", "x"], ["unit", "t"], suffix="_dm")
        codes = [f["unit"].to_numpy(), f["t"].to_numpy()]
        n = [f["unit"].nunique(), f["t"].nunique()]
        kept, iters = du._run_map([f["y"].to_numpy()], codes, n, None, 1e-10, 10_000)
        assert iters == [-1]
        np.testing.assert_array_equal(out["y_dm"], kept[0])

    def test_solution_that_still_moves_is_refused(self, monkeypatch):
        """A first solve that claims success half-way: every repeat solve moves the result."""
        f = _chain(100, (0, 1, 1))
        original, calls = du._FixedEffectSystem._solve, []

        def half(self, z, *target):
            effects, _ = original(self, z, *target)
            calls.append(target)
            return effects / 2, True

        codes = [f["unit"].to_numpy(), f["t"].to_numpy()]
        system = du._FixedEffectSystem(codes, [100, 101], None, 10_000, eliminate=0)
        y = f["y"].to_numpy()
        assert system.remove(y) is not None and system.effects(y) is not None
        monkeypatch.setattr(du._FixedEffectSystem, "_solve", half)
        assert system.remove(y) is None
        assert len(calls) == 4
        assert system.effects(y) is None
        assert len(calls) == 8

    def test_large_numbers_in_an_unconnected_part(self, refused, takeovers, recwarn):
        f = _chain_beside_a_large_block()
        f = f[~((f["g"] > 0) & (f["t"] == f["g"]))].reset_index(drop=True)
        out, _ = du.demean_by_groups(f, ["y"], ["unit", "t"], suffix="_dm")
        assert bool(takeovers) != refused and len(recwarn.list) == refused
        if refused:
            return
        np.testing.assert_allclose(out["y_dm"][f["t"] < 600], 0, atol=1e-8)
        np.testing.assert_allclose(out["y_dm"][f["t"] >= 600], [1e13, -1e13, -1e13, 1e13])

    def test_nothing_left_beside_a_chain(self):
        """A residue near the smallest numbers counts as zero, without a numpy warning."""
        f = _chain(60)
        extra = pd.DataFrame({"unit": [90, 90, 91, 91], "t": [90, 91, 90, 91]})
        extra["y"] = [1e-310, 0.0, 0.0, 0.0]
        g = pd.concat([f, extra], ignore_index=True)
        codes = [pd.factorize(g[c])[0] for c in ("unit", "t")]
        size = [c.max() + 1 for c in codes]
        system = du._FixedEffectSystem(codes, size, None, 10_000, eliminate=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out, effects = system.remove(g["y"].to_numpy()), system.effects(g["y"].to_numpy())
        exact = _dense_residual([f["unit"], f["t"]], None, f[["y"]].to_numpy())
        np.testing.assert_allclose(out[:-4], exact[:, 0], rtol=0, atol=1e-8)
        assert np.abs(out[-4:]).max() < 1e-300 and np.isfinite(effects[0]).all()

    @pytest.mark.parametrize("weighted", [False, True])
    def test_which_columns_are_left_to_the_projections(self, weighted, takeovers, recwarn):
        """Nonzero values up to 1e9 apart are fine; rows without weight do not count."""
        f = _chain()
        w = np.ones(len(f))
        f["y"] = np.where(np.arange(len(f)) % 2, 1.0, 0.0)
        f.loc[1, "y"], f.loc[3, "y"] = 0.99e9, 0.0
        if weighted:
            f.loc[5, "y"], w[5] = 1e30, 0.0
        weights = w if weighted else None
        du.demean_by_groups(f, ["y"], ["unit", "t"], suffix="_dm", weights=weights)
        assert len(takeovers) == 1 and not recwarn.list
        f["z"] = f["x"]
        f.loc[1, "y"] = 1.01e9
        with pytest.warns(UserWarning, match="did not converge"):
            du.demean_by_groups(f, ["z", "y"], ["unit", "t"], suffix="_dm", weights=weights)
        assert len(takeovers) == 1

    def test_warning_names_only_the_columns_that_gave_up(self):
        """Weights that rule the solver out say nothing about a column that converged."""
        f = _chain()
        f["z"], w = 0.0, np.ones(len(f))
        w[0] = 1e10
        with pytest.warns(UserWarning, match=r"variables: \['y'\]\) did not converge"):
            du.demean_by_groups(f, ["y", "z"], ["unit", "t"], suffix="_dm", weights=w)

    def test_tiny_numbers_beside_a_large_block(self, refused, takeovers, recwarn):
        """1e-143 beside 1e24, within the contract's range: both parts come out right."""
        f = _chain_beside_a_large_block()
        f = f[~((f["g"] > 0) & (f["t"] == f["g"]))].reset_index(drop=True)
        chain = f["t"] < 600
        f["x"] = np.where(chain, f["y"], 0.0)
        f["y"] *= np.where(chain, 1e-143, 1e11)
        out, _ = du.demean_by_groups(f, ["y", "x"], ["unit", "t"], suffix="_dm")
        assert bool(takeovers) != refused and len(recwarn.list) == refused
        if refused:
            return
        np.testing.assert_allclose(out["y_dm"][chain] * 1e143, 0, atol=1e-8)
        np.testing.assert_allclose(out["x_dm"], 0, atol=1e-8)

    @pytest.mark.parametrize(
        "effects",
        [
            ["unit", "year", "state_year"],
            ["unit", "t", "year", "state_year"],
            ["unit", "state_year", "industry_year"],
            ["unit", "t", "age"],
        ],
    )
    def test_redundant_effects(self, effects, recwarn):
        """What the effects solved for have in common does not cost the result.

        With state-year next to industry-year, rounding decides whether the solver refuses.
        The iteration converges there, so that the fit does not need it.
        """
        f = _chain(200, (0, 1, 2))
        rng = np.random.default_rng(1)
        f["year"] = f["t"] // 4
        f["age"] = f["t"] - f["unit"]
        for name, levels in (("state", 6), ("industry", 4)):
            f[f"{name}_year"] = 100 * f["year"] + rng.integers(0, levels, 200)[f["unit"]]
        codes = [pd.factorize(f[e])[0] for e in effects]
        system = du._FixedEffectSystem(codes, [c.max() + 1 for c in codes], None, 10_000)
        out = system.remove(f["y"].to_numpy())
        exact = _dense_residual([f[e] for e in effects], None, f[["y"]].to_numpy())
        if out is not None or "industry_year" not in effects:
            np.testing.assert_allclose(out, exact[:, 0], rtol=0, atol=1e-7)
        fitted, _ = du.demean_by_groups(f, ["y"], effects, suffix="_dm")
        np.testing.assert_allclose(fitted["y_dm"], exact[:, 0], rtol=0, atol=1e-7)
        assert not recwarn.list

    def test_column_with_nan_leaves_the_others_alone(self, takeovers):
        f = _chain(20)
        plain, _ = du.demean_by_groups(f, ["x"], ["unit", "t"], suffix="_dm")
        f.loc[4, "y"] = np.nan
        with pytest.warns(UserWarning, match=r"\(variables: \['y'\]\) did not converge"):
            out, _ = du.demean_by_groups(f, ["y", "x"], ["unit", "t"], suffix="_dm")
        assert not takeovers
        np.testing.assert_array_equal(out["x_dm"], plain["x_dm"])

        # On a long chain the finite column is finished, the other one warns.
        f = _chain()
        exact = _dense_residual([f["unit"], f["t"]], None, f[["x"]].to_numpy())
        f.loc[4, "y"] = np.nan
        with pytest.warns(UserWarning, match=r"\(variables: \['y'\]\) did not converge"):
            out, _ = du.demean_by_groups(f, ["y", "x"], ["unit", "t"], suffix="_dm")
        np.testing.assert_allclose(out[["x_dm"]], exact, rtol=0, atol=1e-8)

    @pytest.mark.parametrize("cross, refused", [(1e-13, True), (1e-3, False)])
    def test_almost_unlinked_block_is_refused(self, cross, refused):
        """Weights too far apart: the check passes there although the effects are wrong."""
        f = _chain()
        block = pd.DataFrame(
            dict(unit=[900, 900, 901, 901], t=[900, 901, 900, 901], y=[0.0, 1.0, 2.0, 5.0])
        )
        both = pd.concat([f[["unit", "t", "y"]], block], ignore_index=True)
        w = np.r_[np.ones(len(f)), 1.0, cross, cross, 1.0]
        codes = [pd.factorize(both[c])[0].astype(np.intp) for c in ("unit", "t")]
        n = [c.max() + 1 for c in codes]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, beta = du._iterative_fe_solve(both["y"].to_numpy(), *codes, *n, w, method_name="m")
            du.demean_by_groups(both, ["y"], ["unit", "t"], suffix="_dm", weights=w)
        assert len(caught) == (2 if refused else 0)
        if not refused:
            assert beta[-1] - beta[-2] == pytest.approx(2.0, abs=1e-6)

    def test_first_pass_that_runs_out_is_left_alone(self, takeovers, recwarn):
        """With the rescaled pass only the second one decides, and such fits do not warn."""
        f = _chain(40, (0, 1, 1))
        codes = [f["unit"].to_numpy(), f["t"].to_numpy()]
        rng = np.random.default_rng(0)
        n_split = 0
        for i in range(8):
            f["z"] = rng.normal(size=len(f))
            first, iters = du._run_map([f["z"].to_numpy()], codes, [40, 41], None, 1e-10, 10_000)
            size = np.max(np.abs(first[0]))
            second, iters_2 = du._run_map([first[0] / size], codes, [40, 41], None, 1e-12, 10_000)
            if iters[0] < 0 < iters_2[0]:
                n_split += 1
                out, _ = du.demean_by_groups(
                    f, ["z"], ["unit", "t"], suffix="_dm", rescaled_pass=True
                )
                kept = first[0] + size * (second[0] - first[0] / size)
                np.testing.assert_array_equal(out["z_dm"], kept)
        assert n_split and not takeovers and not recwarn.list


class TestEffects:
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("swap", [False, True])
    def test_match_dense_least_squares(self, swap, weighted, takeovers, recwarn):
        """Also for linked pairs outside the sample; the period effects average zero."""
        f = pd.concat([_chain(120, (0, 1)), _chain(90, seed=2).assign(unit=lambda d: d.unit + 500)])
        f.loc[f["unit"] >= 500, "t"] += 500
        # More periods than units, or the other way round
        names = ["t", "unit"] if swap else ["unit", "t"]
        u, t = (pd.factorize(f[c])[0].astype(np.intp) for c in names)
        n_u, n_t = u.max() + 1, t.max() + 1
        w = f["w"].to_numpy() if weighted else None
        y = f["y"].to_numpy() + 50.0
        alpha, beta = du._iterative_fe_solve(y, u, t, n_u, n_t, w, method_name="m")
        assert takeovers and not recwarn.list
        _, effects = _dense_effects([u, t], w, y[:, None])
        a, b = effects[:n_u, 0], effects[n_u:, 0]
        part_u, part_t = du._untreated_graph_components(u, t, n_u, n_t)
        weight = np.ones(len(y)) if w is None else w
        for part in range(2):
            pu, pt = part_u == part, part_t == part
            pairs = alpha[pu][:, None] + beta[pt]
            np.testing.assert_allclose(pairs, a[pu][:, None] + b[pt], rtol=0, atol=1e-6)
            total = np.bincount(t, weights=weight, minlength=n_t)
            assert np.sum(total[pt] * beta[pt]) == pytest.approx(0.0, abs=1e-6 * total.sum())

    def test_refusal_warns(self, monkeypatch):
        f = _chain()
        monkeypatch.setattr(du._FixedEffectSystem, "effects", lambda *a: None)
        codes = [f["unit"].to_numpy(), f["t"].to_numpy()]
        with pytest.warns(UserWarning, match="my label did not converge"):
            alpha, _ = du._iterative_fe_solve(
                f["y"].to_numpy(), *codes, 150, 152, method_name="my label"
            )
        assert np.isfinite(alpha).all()

    @pytest.mark.parametrize("seed", [2, 4])
    def test_added_constant_changes_no_decision(self, seed, takeovers, recwarn):
        f = _chain(100, (0, 1, 1))
        w = 10 ** np.random.default_rng(seed).uniform(0, 9, len(f))
        u, t, y = (f[c].to_numpy() for c in ("unit", "t", "y"))
        fits = [
            du._iterative_fe_solve(y + level, u, t, 100, 101, w, method_name="m")
            for level in (0.0, 1e4, 1e6)
        ]
        assert len(takeovers) == 3 and not recwarn.list
        for unit, period in fits[1:]:
            np.testing.assert_allclose(np.diff(period), np.diff(fits[0][1]), rtol=0, atol=1e-5)
            np.testing.assert_allclose(np.diff(unit), np.diff(fits[0][0]), rtol=0, atol=1e-5)

    @pytest.mark.parametrize("ratio", [1e3, 8e8])
    @pytest.mark.parametrize("heavy", ["seen once", "first period", "whole units"])
    def test_heavy_rows_do_not_hide_light_links(self, heavy, ratio):
        """The outcome is a sum of effects, so the answer is known: accurate, or a refusal."""
        T = 1500
        u = np.repeat(np.arange(T - 1), 2)
        t = u + np.tile([0, 1], T - 1)
        w = np.ones(len(u))
        if heavy == "seen once":
            u, t = np.r_[u, T - 1 + np.arange(T)], np.r_[t, np.arange(T)]
            w = np.r_[w, np.full(T, ratio)]
        elif heavy == "first period":
            w[::2] = ratio
        else:
            w[u % 3 == 0] = ratio
        beta = 1000 * np.cos(np.pi * (np.arange(T) + 0.5) / T)
        beta -= np.average(beta, weights=np.bincount(t, w))
        y = beta[t] + np.random.default_rng(0).normal(size=u.max() + 1)[u]
        system = du._FixedEffectSystem([u, t], [u.max() + 1, T], w, 10_000, eliminate=0)
        found = system.effects(y)
        if found is None:
            assert heavy == "whole units" and ratio == 8e8
        else:
            np.testing.assert_allclose(np.diff(found[1]), np.diff(beta), rtol=0, atol=1e-3)

    def test_unit_without_weight_next_to_a_chain(self):
        """Its rows are gone, and it must not take the place of another unit's row."""
        f = _chain(60, (0, 1, 2))
        u, t = f["unit"].to_numpy(), f["t"].to_numpy()
        w = np.where(u == 30, 0.0, 1.0)
        beta = np.sin(np.arange(62.0))
        beta -= np.average(beta, weights=np.bincount(t, w))
        keep = w > 0
        system = du._FixedEffectSystem([u[keep], t[keep]], [60, 62], w[keep], 10_000, eliminate=0)
        np.testing.assert_allclose(system.effects(beta[t][keep])[1], beta, atol=1e-9)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


class TestDifferenceInDifferences:
    def test_unit_seen_once_with_a_huge_outcome(self, refused, backend, takeovers):
        """Its dummy fits it exactly. It gave the others an SE of 1,011,740 for 63,399."""
        f = _chain(200, slope=15)
        once = f.iloc[:3].assign(unit=[900, 901, 902], t=[2, 3, 4], tr=0, x=0.0, y=0.0)
        once["post"] = once["t"].map(f.drop_duplicates("t").set_index("t")["post"])
        f = pd.concat([f, once], ignore_index=True)
        f["c"] = f["tr"] * f["post"] + 1e-6 * f["x"]
        est = DifferenceInDifferences(cluster="unit", rank_deficient_action="silent")
        results = []
        for y in (0.0, 3e15):
            f.loc[f["unit"] == 900, "y"] = y
            res, warned = _fit(lambda: est.fit(f, **FIT, absorb=["unit", "t"], covariates=["c"]))
            assert bool(warned) == (refused and y > 0)
            results.append(res)
        assert takeovers
        if refused:
            return
        assert results[1].att == pytest.approx(results[0].att, rel=1e-8)
        # The covariate is nearly collinear: rounding alone moves this SE by about 1e-5.
        assert results[1].se == pytest.approx(results[0].se, rel=1e-3)

    @pytest.mark.parametrize("dtype", ["Float64", "Int64", "object"])
    def test_covariate_dtypes(self, dtype, backend, takeovers):
        f = _chain()
        f["c"] = (f["x"] > 0).astype("float64")
        fit = lambda: DifferenceInDifferences(cluster="unit").fit(  # noqa: E731
            f, **FIT, absorb=["unit", "t"], covariates=["c"]
        )
        expected, _ = _fit(fit)
        f["c"] = f["c"].astype(dtype)
        res, warned = _fit(fit)
        assert takeovers and not warned
        assert (res.att, res.se) == (expected.att, expected.se)

    @pytest.mark.parametrize(
        "case", ["plain", "covariate", "weights", "tiny outcome", "tinier outcome"]
    )
    def test_equals_explicit_dummies(self, case, backend, takeovers):
        f, kw = _chain(), {}
        if case == "covariate":
            kw["covariates"] = ["x"]
        elif case == "weights":
            kw["survey_design"] = SurveyDesign(weights="w")
        elif case != "plain":
            f["y"] *= 1e-8 if case == "tiny outcome" else 1e-12
        est = DifferenceInDifferences(cluster=None if case == "weights" else "unit")
        res, warned = _fit(lambda: est.fit(f, **FIT, absorb=["unit", "t"], **kw))
        ref, _ = _fit(lambda: est.fit(f, **FIT, fixed_effects=["unit", "t"], **kw))
        assert takeovers and not warned
        np.testing.assert_allclose(_numbers(res), _numbers(ref), rtol=1e-7)

    def test_replicate_weights(self, takeovers):
        f = _chain()
        names = []
        for r in range(10):
            names.append(f"rep{r}")
            f[names[-1]] = f["w"] * np.where(f["unit"] % 10 == r, 0.0, 10 / 9)
        design = SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")
        est = DifferenceInDifferences()
        res, warned = _fit(lambda: est.fit(f, **FIT, absorb=["unit", "t"], survey_design=design))
        ref, _ = _fit(lambda: est.fit(f, **FIT, fixed_effects=["unit", "t"], survey_design=design))
        assert len(takeovers) > 1 and not warned
        np.testing.assert_allclose(_numbers(res), _numbers(ref), rtol=1e-6)

    def test_slope_within_units_moves_nothing(self):
        """Time since joining is unit plus period: it used to inflate the standard error."""
        est = DifferenceInDifferences(cluster="unit")
        fits = [
            _numbers(est.fit(_chain(slope=s), **FIT, absorb=["unit", "t"])) for s in (0.1, 30.0)
        ]
        np.testing.assert_allclose(fits[0], fits[1], rtol=1e-7)

    @pytest.mark.parametrize("binary", [False, True])
    def test_wild_bootstrap_without_direct_projection(self, binary, monkeypatch, takeovers):
        f = _chain()
        f["cl"] = f["unit"] % 10
        if binary:
            f["y"] = (f["y"] > f["y"].median()).astype(float)
        est = DifferenceInDifferences(
            cluster="cl", inference="wild_bootstrap", n_bootstrap=1024, seed=1
        )
        ref, _ = _fit(lambda: est.fit(f, **FIT, fixed_effects=["unit", "t"]))
        monkeypatch.setattr(du, "_DIRECT_PROJECTION_MAX_LEVELS", 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = est.fit(f, **FIT, absorb=["unit", "t"])
        texts = [str(w.message) for w in caught]
        assert not [t for t in texts if "did not converge" in t or "accurately" in t]
        assert takeovers
        np.testing.assert_allclose(_numbers(res), _numbers(ref), rtol=1e-6)


def test_twfe_with_weights_that_barely_link_the_periods(takeovers):
    """Static TWFE absorbs unit and the 0/1 ``post``: slow when the linking units weigh little."""
    d = ragged(60, separate=(59,))
    d["w"] = np.where(d["kind"] == "both", 1.0, 1000.0)
    for unit_of_x in (1.0, 1e-6):
        f = d.assign(x=unit_of_x * d["x"])
        res, warned = _fit(
            lambda: TwoWayFixedEffects(cluster="c").fit(
                f,
                "y",
                "treated",
                post="post",
                unit="unit",
                covariates=["x"],
                survey_design=SurveyDesign(weights="w"),
            )
        )
        assert not warned
        assert res.att == pytest.approx(first_difference_att(d, d["x"]), abs=1e-7)
    assert takeovers


CUSTOMER_COLS = ("y", "unit", "t", "g")


def _replicates(f):
    f = f.assign(w=1.0 + f["unit"] % 3)
    names = [f"rep{r}" for r in range(8)]
    for r, name in enumerate(names):
        f[name] = f["w"] * np.where(f["unit"] % 8 == r, 0.0, 8 / 7)
    return f, SurveyDesign(weights="w", replicate_weights=names, replicate_method="JK1")


class TestAgainstExactProjection:
    """The same estimator with its iterations replaced by dense least squares."""

    @pytest.mark.parametrize("covariates", [None, ["x"]])
    @pytest.mark.parametrize("estimator", [SunAbraham, ImputationDiD, TwoStageDiD, WooldridgeDiD])
    def test_customers(self, estimator, covariates, monkeypatch, takeovers):
        f = _customers()
        kw = {"exovar" if estimator is WooldridgeDiD else "covariates": covariates}
        res, warned = _fit(lambda: estimator().fit(f, *CUSTOMER_COLS, **kw))
        assert takeovers and not warned
        _use_dense(monkeypatch)
        ref, _ = _fit(lambda: estimator().fit(f, *CUSTOMER_COLS, **kw))
        np.testing.assert_allclose(_numbers(res), _numbers(ref), rtol=1e-6)

    @pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
    def test_replicate_weights(self, estimator, monkeypatch, takeovers):
        f, design = _replicates(_customers())
        res, warned = _fit(lambda: estimator().fit(f, *CUSTOMER_COLS, survey_design=design))
        assert len(takeovers) > 1 and not warned
        _use_dense(monkeypatch)
        ref, _ = _fit(lambda: estimator().fit(f, *CUSTOMER_COLS, survey_design=design))
        np.testing.assert_allclose(_numbers(res), _numbers(ref), rtol=1e-6)

    def test_imputation_att_by_hand(self):
        f = _customers()
        untreated = (f["d"] == 0).to_numpy()
        u, t = f["unit"].to_numpy(), f["t"].to_numpy()
        D = np.hstack([np.eye(u.max() + 1)[u], np.eye(t.max() + 1)[t]])
        fitted = D @ np.linalg.lstsq(D[untreated], f["y"][untreated], rcond=None)[0]
        exact = np.mean((f["y"] - fitted)[~untreated])
        for estimator in (ImputationDiD, TwoStageDiD):
            assert estimator().fit(f, *CUSTOMER_COLS).att == pytest.approx(exact, abs=1e-6)

    def test_pretrends(self, monkeypatch, takeovers):
        f = _customers()
        est = ImputationDiD(pretrends=True)
        res, warned = _fit(lambda: est.fit(f, *CUSTOMER_COLS).pretrend_test())
        assert takeovers and not warned
        _use_dense(monkeypatch)
        ref, _ = _fit(lambda: est.fit(f, *CUSTOMER_COLS).pretrend_test())
        assert res["f_stat"] == pytest.approx(ref["f_stat"], rel=1e-6)
        assert res["p_value"] == pytest.approx(ref["p_value"], rel=1e-6)

    @pytest.mark.parametrize("seed", range(24))
    def test_values_that_must_not_matter(self, seed, monkeypatch):
        """Huge values where they change nothing: same result in the chain."""
        rng = np.random.default_rng(seed)
        n = int(rng.choice([40, 150, 500]))
        f = _chain(n, [(0, 1, 1), (0, 1, 2), (0, 1)][seed % 3])[["unit", "t", "y"]]
        if seed % 4 == 3:  # nothing left once the units are out
            f["y"] = 3.0 + f["unit"] % 5
        f["w"] = 1.0
        parts = [f]
        for kind in rng.permutation(4)[: rng.integers(1, 4)]:
            big = float(10 ** rng.uniform(3, 140)) * rng.choice([-1, 1], 2)
            start, at = 10_000 * (kind + 1), int(rng.integers(0, n))
            unit, t, w = [start, start + 1], [at, at], 1.0
            if kind == 1:  # two rows of one unit in one period
                unit = [start, start]
            elif kind == 2:  # a part of its own
                unit, t = [start, start, start + 1, start + 1], [n + 50, n + 51] * 2
                big = np.r_[big, big[::-1]]
            elif kind == 3:  # rows without weight
                unit, t, w = [0, 1], [at, at], 0.0
            parts.append(pd.DataFrame({"unit": unit, "t": t, "y": big, "w": w}))
        g = pd.concat(parts, ignore_index=True)
        k = len(f)

        def solve(d):
            codes = [pd.factorize(d[c])[0] for c in ("unit", "t")]
            size = [c.max() + 1 for c in codes]
            w = d["w"].to_numpy()
            # Weights only where they matter: both ways of passing them count
            system = du._FixedEffectSystem(codes, size, w, 10_000, eliminate=0)
            keep = w > 0
            pair = du._FixedEffectSystem(
                [c[keep] for c in codes], size, w[keep], 10_000, eliminate=0
            )
            both = pair.effects(d["y"].to_numpy()[keep])
            fitted = None if both is None else both[0][codes[0][:k]] + both[1][codes[1][:k]]
            return system.remove(d["y"].to_numpy()), fitted

        residual, fitted = solve(f)
        assert residual is not None and fitted is not None
        residual_g, fitted_g = solve(g)
        assert residual_g is not None
        np.testing.assert_allclose(residual_g[:k], residual, rtol=0, atol=1e-7)
        assert fitted_g is not None
        np.testing.assert_allclose(fitted_g, fitted, rtol=0, atol=1e-5)

    @pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
    def test_heavy_units_seen_once(self, estimator, takeovers):
        """Weights of 8e8 on units seen once gave an ATT of -719,998 for 0, without a warning."""
        T = 3600
        period = 360_000 * np.cos(np.pi * (np.arange(T) + 0.5) / T)
        link = np.repeat(np.arange(T - 1), 2)
        t = np.r_[link + np.tile([0, 1], T - 1), np.arange(T), np.full(6, T - 1)]
        unit = np.r_[link, T - 1 + np.arange(T), np.arange(6)]
        once = unit >= T - 1
        f = pd.DataFrame({"unit": unit, "t": t, "w": np.where(once, 8e8, 1.0)})
        f["g"] = np.where(unit < 6, T - 1, 0)
        f["y"] = np.where(once, 0.0, period[t])
        f.loc[f.index[-6:], "y"] += [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]
        res, warned = _fit(
            lambda: estimator().fit(
                f, "y", "unit", "t", "g", survey_design=SurveyDesign(weights="w")
            )
        )
        assert takeovers and not warned
        assert res.att == pytest.approx(0, abs=1e-3)

    @pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
    def test_large_numbers_in_an_unconnected_part(self, estimator, refused, takeovers):
        """They set the scale of the check, and hid an ATT of -0.35 for 0 in the chain."""
        f = _chain_beside_a_large_block()
        res, warned = _fit(lambda: estimator().fit(f, "y", "unit", "t", "g"))
        assert bool(takeovers) != refused and bool(warned) == refused
        if not refused:
            assert res.att == pytest.approx(0, abs=1e-6)

    @pytest.mark.parametrize("once", [0.0, 1e20, 1e140])
    @pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
    def test_level_of_one_unit_costs_the_others_nothing(self, estimator, once, refused, takeovers):
        """Its 1e20 went into every period effect, and an ATT of 2.5 became 7."""
        link = np.repeat(np.arange(200), 2)
        unit = np.r_[link, np.repeat(np.arange(200, 204), 2), 204]
        t = np.r_[link + np.tile([0, 1], 200), np.tile([0, 200], 4), 0]
        y = np.r_[3.0 + link % 5, 3, 4, 4, 6, 5, 8, 6, 10, once]
        g = np.where((unit >= 200) & (unit < 204), 200, 0)
        # A second, slow part, so that the solver runs whatever the first one needs
        slow = _chain(150, (0, 1, 1))[["unit", "t", "y"]].assign(g=0)
        slow[["unit", "t"]] += 1000
        f = pd.concat([pd.DataFrame({"unit": unit, "t": t, "y": y, "g": g}), slow])
        res, warned = _fit(lambda: estimator().fit(f, "y", "unit", "t", "g"))
        refused = refused and once > 0
        assert bool(takeovers) != refused and bool(warned) == refused
        if not refused:
            assert res.att == pytest.approx(2.5, abs=1e-6)

    @pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
    def test_huge_outcomes_of_units_seen_once(self, estimator, refused, takeovers):
        """Units seen once are fitted exactly; their size must not loosen the check."""
        f = _chain_beside_a_large_block()
        f.iloc[-4:, f.columns.get_loc("y")] = np.random.default_rng(0).normal(size=4)
        once = pd.DataFrame({"unit": [700, 701], "t": 0, "y": [1e30, -1e30], "g": 0})
        f = pd.concat([once, f], ignore_index=True)
        res, warned = _fit(lambda: estimator().fit(f, "y", "unit", "t", "g"))
        assert bool(takeovers) != refused and bool(warned) == refused
        if not refused:
            assert res.att == pytest.approx(0, abs=1e-6)

    @pytest.mark.parametrize("shock", [2.0**20, 2.0**28, 2.0**40, 2.0**60])
    @pytest.mark.parametrize("estimator", [ImputationDiD, TwoStageDiD])
    def test_period_shock(self, estimator, shock, takeovers):
        """One of 2**60 took all digits of the small units: an ATT of 7 for 2.5, silently."""
        rows = [(u, t, y, 0) for u in (0, 1) for t, y in enumerate([0, 0, shock, shock])]
        for i, (before, after) in enumerate([(3, 4), (4, 6), (5, 8), (6, 10)]):
            rows += [(10 + i, 0, before, 1), (10 + i, 1, after, 1)]
        once = [(t, y) for t, y in ((1, 0), (2, shock), (3, shock)) for _ in range(4)]
        rows += [(100 + i, t, y, 0) for i, (t, y) in enumerate(once)]
        rows += [(1000 + u, 4 + u + k, k, 0) for u in range(150) for k in (0, 1)]
        f = pd.DataFrame(rows, columns=["unit", "t", "y", "g"]).astype({"y": float})
        res, warned = _fit(lambda: estimator().fit(f, "y", "unit", "t", "g"))
        assert bool(takeovers) != bool(warned) and bool(warned) == (shock > 1e9)
        assert res.att == pytest.approx(2.5, abs=1e-6)
        if not warned:
            assert res.se == pytest.approx(0.5590170, abs=1e-6)

    def test_pretrends_with_one_cluster_per_arm(self, takeovers):
        """One cluster on each side: no joint test, also when the direct solve takes over."""
        f = _customers()
        f = f[f["g"].isin([0, 100])].assign(arm=lambda d: (d["g"] > 0).astype(int))
        result = ImputationDiD(cluster="arm", pretrends=True).fit(f, *CUSTOMER_COLS)
        with pytest.warns(UserWarning, match="rests on a single 'arm' cluster"):
            test = result.pretrend_test()
        assert takeovers
        assert np.isnan(test["f_stat"]) and np.isnan(test["p_value"])

    def test_bacon(self, monkeypatch, takeovers):
        f = _customers()
        run = lambda: BaconDecomposition().fit(f, *CUSTOMER_COLS)  # noqa: E731
        res, warned = _fit(run)
        assert takeovers and not warned
        _use_dense(monkeypatch)
        ref, _ = _fit(run)
        assert res.twfe_estimate == pytest.approx(ref.twfe_estimate, rel=1e-7)

    def test_spillover_first_stage(self, takeovers, recwarn):
        """SpilloverDiD needs a balanced panel; its untreated rows can still form a chain."""
        f = _customers()
        u, t = f["unit"].to_numpy(), f["t"].to_numpy()
        untreated = (f["d"] == 0).to_numpy()
        alpha, beta = spillover_module._iterative_fe_subset(f["y"].to_numpy(), u, t, untreated)
        assert takeovers and not recwarn.list
        _, effects = _dense_effects(
            [u[untreated], t[untreated]], None, f.loc[untreated, ["y"]].to_numpy()
        )
        # Codes of the dense effects follow the first appearance in the untreated rows
        a = dict(zip(pd.unique(u[untreated]), effects[:, 0]))
        b = dict(zip(pd.unique(t[untreated]), effects[len(a) :, 0]))
        exact = [a[i] + b[j] for i, j in zip(u, t)]
        np.testing.assert_allclose(alpha[u] + beta[t], exact, rtol=0, atol=1e-6)
