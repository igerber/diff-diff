"""Unit tests for the copy-avoiding ``within_transform`` refactor (PR-C).

Locks the ``inplace``/``suffix`` decoupling, the batch-assignment overwrite
semantics (load-bearing for TWFE's replicate refit, which re-demeans a frame that
already carries the suffix), and the absence of a pandas fragmentation warning on
the many-column path (SunAbraham can demean 100+ interaction columns).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from diff_diff.utils import within_transform
from tests.helpers.refuse_fe_system import refuse_fe_system


def _panel(nu=30, nt=5, k=2, seed=0):
    rng = np.random.default_rng(seed)
    n = nu * nt
    data = {
        "unit": np.repeat(np.arange(nu), nt),
        "time": np.tile(np.arange(nt), nu),
    }
    for j in range(k):
        data[f"v{j}"] = rng.standard_normal(n)
    return pd.DataFrame(data)


def _ref_demean(df, var):
    """Reference unweighted two-way within transform: y - y_i. - y_.t + y_.."""
    s = df[var]
    return (
        s
        - df.groupby("unit")[var].transform("mean")
        - df.groupby("time")[var].transform("mean")
        + s.mean()
    ).values


class TestWithinTransformInplaceSuffix:
    def test_inplace_false_leaves_input_untouched(self):
        df = _panel()
        orig = df.copy()
        out = within_transform(df, ["v0", "v1"], "unit", "time")
        pd.testing.assert_frame_equal(df, orig)  # default inplace=False: input not mutated
        assert out is not df
        assert "v0_demeaned" in out.columns and "v0" in out.columns
        # The unweighted path now uses iterative MAP (exact for unbalanced panels);
        # on this balanced panel it equals the closed-form additive demean to ~1 ULP.
        np.testing.assert_allclose(
            out["v0_demeaned"].values, _ref_demean(df, "v0"), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            out["v1_demeaned"].values, _ref_demean(df, "v1"), rtol=1e-12, atol=1e-12
        )

    def test_inplace_true_suffix_mutates_same_object_keeps_originals(self):
        df = _panel()
        v0_orig = df["v0"].values.copy()
        out = within_transform(df, ["v0", "v1"], "unit", "time", inplace=True)
        assert out is df  # same object, mutated in place (no copy)
        np.testing.assert_array_equal(df["v0"].values, v0_orig)  # original preserved
        np.testing.assert_allclose(
            df["v0_demeaned"].values, _ref_demean(df, "v0"), rtol=1e-12, atol=1e-12
        )

    def test_inplace_true_empty_suffix_overwrites_source(self):
        df = _panel()
        ref = _ref_demean(df, "v0")
        within_transform(df, ["v0"], "unit", "time", inplace=True, suffix="")
        assert "v0_demeaned" not in df.columns
        np.testing.assert_allclose(df["v0"].values, ref, rtol=1e-12, atol=1e-12)

    def test_redemean_existing_suffix_overwrites_no_duplicate(self):
        # The TWFE replicate scenario: a frame that already carries the suffix is
        # re-demeaned. The batch assignment must OVERWRITE the existing column
        # (single label) rather than append a duplicate — a duplicate label would
        # make ``df[col].values`` 2-D and break the downstream np.column_stack.
        df = _panel()
        within_transform(df, ["v0"], "unit", "time", inplace=True)  # adds v0_demeaned
        out = within_transform(df, ["v0"], "unit", "time", inplace=True)  # re-demean
        assert list(out.columns).count("v0_demeaned") == 1
        assert out["v0_demeaned"].values.ndim == 1

    def test_non_inplace_empty_suffix_overwrites_no_duplicate(self):
        # inplace=False + suffix="" targets the existing source column; the concat
        # path must drop the original first so the result has ONE "v0" column
        # (a duplicate label would make .values 2-D), while leaving the input frame
        # unmutated.
        df = _panel()
        ref = _ref_demean(df, "v0")
        out = within_transform(df, ["v0"], "unit", "time", suffix="")
        assert list(out.columns).count("v0") == 1
        assert out["v0"].values.ndim == 1
        np.testing.assert_allclose(out["v0"].values, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(df["v0"].values, _panel()["v0"].values)  # input intact

    def test_non_inplace_redemean_existing_suffix_no_duplicate(self):
        # inplace=False re-demean of a frame that already carries the suffixed
        # column overwrites it (single label), not a duplicate.
        df = within_transform(_panel(), ["v0"], "unit", "time")  # has v0_demeaned
        out = within_transform(df, ["v0"], "unit", "time")  # re-demean, inplace=False
        assert list(out.columns).count("v0_demeaned") == 1
        assert out["v0_demeaned"].values.ndim == 1

    def test_weighted_inplace_matches_non_inplace(self):
        rng = np.random.default_rng(1)
        df = _panel(seed=1)
        w = rng.uniform(0.5, 2.0, len(df))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = within_transform(df.copy(), ["v0"], "unit", "time", weights=w)
            b = df.copy()
            within_transform(b, ["v0"], "unit", "time", weights=w, inplace=True)
        np.testing.assert_array_equal(a["v0_demeaned"].values, b["v0_demeaned"].values)


class TestWithinTransformManyColumns:
    def test_many_columns_no_fragmentation_warning(self):
        # SunAbraham can demean 100+ interaction columns; the default (concat)
        # path must attach them as one consolidated block and NOT trigger pandas'
        # "DataFrame is highly fragmented" PerformanceWarning that per-column
        # inserts would.
        df = _panel(nu=20, nt=4, k=150)
        cols = [f"v{j}" for j in range(150)]
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.PerformanceWarning)
            out = within_transform(df, cols, "unit", "time")  # default inplace=False -> concat
        assert all(f"{c}_demeaned" in out.columns for c in cols)
        assert out is not df


def _unbalanced_panel(seed=0, drop=0.3):
    """Unbalanced two-way panel (some unit-time cells dropped -> non-orthogonal)."""
    rng = np.random.default_rng(seed)
    rows = [(u, t) for u in range(8) for t in range(6) if rng.random() >= drop]
    df = pd.DataFrame(rows, columns=["unit", "time"])
    df["v0"] = rng.standard_normal(len(df))
    return df


class TestWithinTransformConvergence:
    def test_unweighted_unbalanced_matches_full_dummy(self):
        # The unweighted path now iterates (MAP), so it is exact on unbalanced
        # panels. Anchor: FWL slope of v0 on a constant after demeaning must equal
        # the unit+time full-dummy residual mean (both ~0 here); more strongly, the
        # demeaned column is orthogonal to both FE spans.
        df = _unbalanced_panel(seed=2)
        out = within_transform(df, ["v0"], "unit", "time")
        v = out["v0_demeaned"].values
        for g in ("unit", "time"):
            means = pd.Series(v).groupby(df[g].values).transform("mean").values
            assert np.max(np.abs(means)) < 1e-8

    def test_unweighted_nonconvergence_warns(self, monkeypatch):
        refuse_fe_system(monkeypatch)
        # A starved iteration budget on an unbalanced panel must emit the shared
        # "did not converge" UserWarning (the unweighted path could not warn before
        # the MAP refactor; silent return of the iterate is a silent failure).
        df = _unbalanced_panel(seed=3)
        with pytest.warns(UserWarning, match="did not converge"):
            within_transform(df, ["v0"], "unit", "time", max_iter=1, tol=1e-15)


class TestRescaledPass:
    """``rescaled_pass=True``: a second pass on columns of size 1, to 1e-12."""

    @staticmethod
    def _first_difference_residual(d, col):
        """The exact two-way residual of ``d[col]`` on the ragged panel.

        Units seen once are absorbed by their own effect (residual 0). For the units
        seen in both periods the residual is half the deviation of their change from
        the mean change, with opposite signs in the two periods.
        """
        out = np.zeros(len(d))
        both = d["kind"] == "both"
        wide = d[both].pivot(index="unit", columns="t", values=col)
        dev = (wide[2] - wide[1]) - (wide[2] - wide[1]).mean()
        half = (d.loc[both, "unit"].map(dev) / 2).to_numpy()
        out[both.to_numpy()] = np.where(d.loc[both, "t"] == 2, half, -half)
        return out

    @pytest.mark.parametrize("weighted", [False, True])
    def test_the_block_width_changes_no_value(self, weighted, monkeypatch):
        from tests.helpers.ragged_panel import ragged

        d = ragged(20)
        rng = np.random.default_rng(2)
        cols = [f"v{i}" for i in range(7)]
        for i, col in enumerate(cols):
            d[col] = 10.0 ** (i - 3) * rng.normal(size=len(d))
        before = d.copy()
        w = 1.0 + d["c"].to_numpy() % 3 if weighted else None
        whole = within_transform(d, cols, "unit", "t", weights=w, rescaled_pass=True)
        monkeypatch.setenv("DIFF_DIFF_DEMEAN_CHUNK_COLS", "2")
        blocks = within_transform(d, cols, "unit", "t", weights=w, rescaled_pass=True)
        pd.testing.assert_frame_equal(whole, blocks, check_exact=True)
        # The blocks are updated in place; the caller's columns are not
        pd.testing.assert_frame_equal(d, before, check_exact=True)

    def test_a_small_column_reaches_the_projection(self):
        from tests.helpers.ragged_panel import ragged

        d = ragged(60, separate=(59,))
        d["small"] = 1e-9 * d["x"]
        exact = self._first_difference_residual(d, "small")
        one = within_transform(d, ["small"], "unit", "t")["small_demeaned"].to_numpy()
        two = within_transform(d, ["small"], "unit", "t", rescaled_pass=True)
        # One pass stops after the first sweep: its steps are below the tolerance
        assert np.max(np.abs(one - exact)) > 1e-3 * np.max(np.abs(exact))
        np.testing.assert_allclose(two["small_demeaned"], exact, rtol=0, atol=1e-20)

    def test_a_starved_budget_warns_once_for_the_rescaled_pass(self, monkeypatch):
        from tests.helpers.ragged_panel import ragged

        refuse_fe_system(monkeypatch)
        d = ragged(60, separate=(59,))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            within_transform(d, ["x", "y"], "unit", "t", max_iter=1, rescaled_pass=True)
        texts = [str(w.message) for w in caught]
        assert len(texts) == 1, texts
        assert "rescaled pass" in texts[0] and "did not converge" in texts[0]

    def test_a_large_column_does_not_warn_for_the_first_pass(self, monkeypatch):
        from tests.helpers.ragged_panel import ragged

        refuse_fe_system(monkeypatch)
        d = ragged(60, separate=(59,))
        d["large"] = 1e12 * d["x"]
        # With one pass an absolute tolerance is out of reach for this column
        with pytest.warns(UserWarning, match="did not converge"):
            within_transform(d, ["large"], "unit", "t", max_iter=200)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = within_transform(d, ["large"], "unit", "t", max_iter=200, rescaled_pass=True)
        exact = self._first_difference_residual(d, "large")
        # The stop bounds the last step, not the distance to the limit
        scale = np.max(np.abs(exact))
        np.testing.assert_allclose(out["large_demeaned"], exact, rtol=0, atol=1e-9 * scale)

    def test_a_huge_value_on_a_row_without_weight_stays_finite(self):
        from tests.helpers.ragged_panel import ragged

        d = ragged(10, separate=(9,))
        d["small"] = 1e-9 * d["x"]
        w = np.ones(len(d))
        # A row without weight, in a unit seen with weight in the other period
        k = int(np.flatnonzero((d["kind"] == "both") & (d["t"] == 2) & (d["c"] == 3))[0])
        w[k] = 0.0

        def run(value):
            frame = d.copy()
            frame.loc[k, "small"] = value
            return within_transform(frame, ["small"], "unit", "t", weights=w, rescaled_pass=True)[
                "small_demeaned"
            ].to_numpy()

        huge, zero = run(1e300), run(0.0)
        assert np.isfinite(huge).all()
        seen = w > 0
        np.testing.assert_allclose(huge[seen], zero[seen], rtol=1e-10, atol=1e-22)
        # The row without weight loses the unit and period effects fitted on the
        # rows with weight: a weighted dense least-squares fit of the same effects
        units = pd.factorize(d["unit"])[0]
        D = np.zeros((len(d), units.max() + 2))
        D[np.arange(len(d)), units] = 1.0
        D[:, -1] = d["t"] == 2
        coef = np.linalg.lstsq(D[seen], d.loc[seen, "small"].to_numpy(), rcond=None)[0]
        assert zero[k] == pytest.approx(0.0 - D[k] @ coef, rel=1e-9, abs=1e-24)
        assert huge[k] == 1e300 - D[k] @ coef

    def test_no_positive_weight_skips_the_second_pass(self):
        from tests.helpers.ragged_panel import ragged

        d = ragged(10, separate=(9,))
        w = np.zeros(len(d))
        plain = within_transform(d, ["x", "y"], "unit", "t", weights=w)
        rescaled = within_transform(d, ["x", "y"], "unit", "t", weights=w, rescaled_pass=True)
        pd.testing.assert_frame_equal(rescaled, plain)
