"""Unit tests for the entropy-balancing solver (diff_diff/balancing.py).

Entropy balancing (Hainmueller 2012) must achieve exact first-moment balance to the
target whenever the target is in the interior of the control covariate hull, and must
fail loudly (BalanceError) when it is not.
"""

import numpy as np
import pytest

from diff_diff.balancing import BalanceError, entropy_balance


def _treated_control(seed, n_control=200, n_treated=80, k=3, shift=0.6):
    """Two groups whose covariate means differ (treated shifted), so balancing is
    non-trivial but feasible (treated mean stays inside the control spread)."""
    rng = np.random.default_rng(seed)
    Xc = rng.normal(0.0, 1.0, size=(n_control, k))
    Xt = rng.normal(shift, 1.0, size=(n_treated, k))
    return Xc, Xt


class TestEntropyBalance:
    def test_exact_first_moment_balance(self):
        Xc, Xt = _treated_control(seed=1)
        target = Xt.mean(axis=0)
        # before balancing the control means differ from the target
        assert np.max(np.abs(Xc.mean(axis=0) - target)) > 0.1
        w, info = entropy_balance(Xc, target, tol=1e-10)
        assert info["converged"]
        # weighted control means match the treated means to tolerance
        np.testing.assert_allclose(w @ Xc, target, atol=1e-9)
        # weights are a valid nonnegative distribution
        assert np.all(w >= 0)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)
        assert info["max_residual"] < 1e-10
        assert 0 < info["ess"] <= Xc.shape[0]

    def test_trivial_target_is_near_uniform(self):
        Xc, _ = _treated_control(seed=2)
        target = Xc.mean(axis=0)  # already balanced
        w, info = entropy_balance(Xc, target, tol=1e-12)
        assert info["converged"]
        np.testing.assert_allclose(w, np.full(Xc.shape[0], 1.0 / Xc.shape[0]), atol=1e-8)

    def test_base_weights_respected(self):
        Xc, Xt = _treated_control(seed=3)
        target = Xt.mean(axis=0)
        rng = np.random.default_rng(99)
        q = rng.uniform(0.5, 2.0, size=Xc.shape[0])
        w, info = entropy_balance(Xc, target, base_weights=q, tol=1e-10)
        assert info["converged"]
        np.testing.assert_allclose(w @ Xc, target, atol=1e-9)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)

    def test_collinear_covariates_ridge(self):
        # duplicate a column -> singular Hessian; ridge/lstsq must still balance the
        # identified moments without blowing up.
        Xc, Xt = _treated_control(seed=4, k=2)
        Xc = np.column_stack([Xc, Xc[:, 0]])  # 3rd col == 1st
        Xt = np.column_stack([Xt, Xt[:, 0]])
        target = Xt.mean(axis=0)
        w, info = entropy_balance(Xc, target, tol=1e-8)
        assert info["converged"]
        np.testing.assert_allclose(w @ Xc, target, atol=1e-7)

    def test_infeasible_target_raises(self):
        Xc, _ = _treated_control(seed=5, k=2)
        # target far outside the control hull on covariate 0 -> no finite balancing λ
        target = np.array([Xc[:, 0].max() + 5.0, 0.0])
        with pytest.raises(BalanceError) as exc:
            entropy_balance(Xc, target, tol=1e-8, max_iter=100)
        assert exc.value.max_residual >= 1e-8
        assert exc.value.residuals.shape == (2,)

    def test_input_validation(self):
        Xc, _ = _treated_control(seed=6, k=3)
        with pytest.raises(ValueError):
            entropy_balance(Xc, np.zeros(2))  # wrong target length
        with pytest.raises(ValueError):
            entropy_balance(Xc, np.zeros(3), base_weights=np.ones(5))  # wrong q length
        with pytest.raises(ValueError):
            entropy_balance(Xc[:, 0], np.zeros(3))  # 1-D X

    @pytest.mark.parametrize("units", [1e-14, 1e-6, 1e3, 1e12, (1e6, 1e-6)])
    def test_weights_do_not_depend_on_units(self, units):
        Xc, Xt = _treated_control(seed=7, k=2)
        expected, _ = entropy_balance(Xc, Xt.mean(axis=0))
        w, info = entropy_balance(Xc * units, (Xt * units).mean(axis=0))
        assert info["converged"]
        np.testing.assert_allclose(w, expected, atol=1e-9)
        # the reported residual is in the covariate's units
        gap = np.abs(w @ (Xc * units) - (Xt * units).mean(axis=0)).max()
        np.testing.assert_allclose(info["max_residual"], gap, atol=1e-13 * np.max(units))

    @pytest.mark.parametrize("units", [1e-9, 1.0, 1e9])
    def test_infeasible_target_raises_in_any_units(self, units):
        Xc, _ = _treated_control(seed=5, k=2)
        target = np.array([0.0, Xc[:, 1].max() + 5.0])
        with pytest.raises(BalanceError) as exc:
            entropy_balance(Xc * units, target * units, max_iter=100)
        assert exc.value.worst_index == 1

    def test_worst_index_is_judged_in_standard_deviations(self):
        # Column 0 is infeasible; column 1 has far larger units and is nearly balanced.
        Xc, _ = _treated_control(seed=5, k=2)
        target = np.array([Xc[:, 0].max() + 5.0, 0.0])
        units = np.array([1e-6, 1e9])
        with pytest.raises(BalanceError) as exc:
            entropy_balance(Xc * units, target * units, max_iter=100)
        assert exc.value.worst_index == 0

    @pytest.mark.parametrize("value", [0.0, 0.1, 1e6, 1e12])
    def test_constant_column_with_the_same_target_is_ignored(self, value):
        Xc, Xt = _treated_control(seed=8, k=1)
        expected, _ = entropy_balance(Xc, Xt.mean(axis=0))
        constant = np.full((len(Xc), 1), value)
        target = np.append(Xt.mean(axis=0), np.full(7, value).mean())  # equal up to rounding
        w, info = entropy_balance(np.hstack([Xc, constant]), target)
        np.testing.assert_array_equal(w, expected)
        assert info["converged"]

    @pytest.mark.parametrize("value, target", [(0.0, 1e-10), (1e6, 1e6 + 1e-3), (1.0, 2.0)])
    def test_constant_column_with_another_target_raises(self, value, target):
        # The other column is balanceable but starts further away, in standard deviations.
        Xc, Xt = _treated_control(seed=8, k=1)
        X = np.hstack([Xc, np.full((len(Xc), 1), value)])
        with pytest.raises(BalanceError, match="constant") as exc:
            entropy_balance(X, np.append(Xt.mean(axis=0), target))
        assert exc.value.worst_index == 1
        assert exc.value.residuals.shape == (2,)

    def test_only_constant_columns_returns_the_base_weights(self):
        q = np.array([1.0, 2.0, 1.0])
        w, info = entropy_balance(np.zeros((3, 2)), np.zeros(2), base_weights=q)
        np.testing.assert_allclose(w, q / 4)
        assert info["converged"] and info["max_residual"] == 0.0

    @pytest.mark.parametrize("small", [2.0**-4, 2.0**-18, 2.0**-24])
    def test_nearly_equal_columns_are_balanced_on_their_difference(self, small):
        # [x, x + small * z] carries the same information as [x, z].
        x = np.tile([-1024.0, 1024.0], 40)
        z = np.repeat([1.0, 0.0], [16, 64])
        expected, _ = entropy_balance(np.column_stack([x, z]), [0.0, 0.8])
        w, _ = entropy_balance(np.column_stack([x, x + small * z]), [0.0, 0.8 * small])
        assert w @ z == pytest.approx(0.8, abs=1e-5)
        np.testing.assert_allclose(w, expected, atol=1e-6)
        with pytest.raises(BalanceError, match="linear combination") as exc:
            entropy_balance(np.column_stack([x, x]), [0.0, small])
        assert exc.value.worst_index in (0, 1)

    def test_smallest_differences_above_the_rounding_bound(self):
        # The bound is 8 machine epsilons of each column's largest value.
        x = np.tile([-1024.0, 1024.0], 40)
        z = np.repeat([1.0, 0.0], [20, 60])
        for small in (2.0**-28, 2.0**-32, 2.0**-36, 2.0**-37):
            with pytest.raises(BalanceError, match="nearly linearly dependent"):
                entropy_balance(np.column_stack([x, x + small * z]), [0.0, 0.75 * small])
        # One extreme control widens the range of the difference, not its precision.
        cells = [800, 800, 2400, 2400, 1]
        x5 = np.repeat([-1024.0, -1024.0, 1024.0, 1024.0, -1024.0], cells)
        z5 = np.repeat([0.0, 1.0, 0.0, 1.0, -8192.0], cells)
        with pytest.raises(BalanceError, match="nearly linearly dependent"):
            entropy_balance(np.column_stack([x5, x5 + 2.0**-37 * z5]), [-768.0, -768.0 + 2.0**-38])
        with pytest.raises(BalanceError, match="linear combination"):
            entropy_balance(np.column_stack([x, x]), [0.0, 2.0**-37])
        shifted = 2.0**48 + z
        w, _ = entropy_balance(shifted[:, None], [2.0**48 + 0.75])
        assert w @ z == pytest.approx(0.75, abs=1e-7)
        w, _ = entropy_balance(np.column_stack([x, shifted]), [0.0, 2.0**48 + 0.75])
        assert w @ z == pytest.approx(0.75, abs=1e-7)

    @pytest.mark.parametrize("unused", [0.5, 1e9])
    def test_rows_with_zero_base_weight_play_no_part(self, unused):
        X, q = np.array([[0.0], [unused], [1.0]]), np.array([1.0, 0.0, 1.0])
        w, info = entropy_balance(X, [0.9], q)
        np.testing.assert_allclose(w, [0.1, 0.0, 0.9], atol=1e-7)
        assert info["max_residual"] < 1e-7
        with pytest.raises(BalanceError):
            entropy_balance(X, [2.0], q)
        # constant among the rows that count
        with pytest.raises(BalanceError, match="constant"):
            entropy_balance(np.array([[1.0], [unused], [1.0]]), [0.9], q)

    def test_linearly_dependent_columns(self):
        rng = np.random.default_rng(3)
        groups, celsius = rng.integers(0, 3, 90), rng.normal(20.0, 5.0, 90)
        dummies = np.eye(3)[groups]
        X = np.column_stack([dummies, celsius, 1.8 * celsius + 32.0])
        target = np.array([0.2, 0.3, 0.5, 21.0, 1.8 * 21.0 + 32.0])
        w, _ = entropy_balance(X, target)
        expected, _ = entropy_balance(X[:, [0, 1, 3]], target[[0, 1, 3]])
        np.testing.assert_allclose(w, expected, atol=1e-9)
        with pytest.raises(BalanceError, match="linear combination"):
            entropy_balance(X, target + [0.0, 0.0, 0.0, 0.0, 1e-6])

    def test_more_columns_than_rows(self):
        X = np.random.default_rng(4).normal(size=(4, 6))
        w, _ = entropy_balance(X, np.array([0.1, 0.2, 0.3, 0.4]) @ X)
        np.testing.assert_allclose(w, [0.1, 0.2, 0.3, 0.4], atol=1e-7)

    @pytest.mark.parametrize("seed", [1644, 1765, 11024])
    def test_feasible_target_is_not_refused(self, seed):
        # In these the line search stalled on rounding, just above the tolerance.
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(120, 1 + seed % 4))
        target = rng.normal(0.3, 1.0, size=(20, X.shape[1])).mean(axis=0)
        w, _ = entropy_balance(X, target)
        np.testing.assert_allclose(w @ X, target, atol=1e-7)

    def test_column_that_varies_little_next_to_its_level(self):
        X = 1e12 + np.array([[0.0], [0.5], [1.0]])
        w, _ = entropy_balance(X, [1e12 + 0.75])
        np.testing.assert_allclose(w @ (X[:, 0] - 1e12), 0.75, atol=1e-7)
        with pytest.raises(BalanceError):
            entropy_balance(X, [1e12 + 1.25])


@pytest.mark.parametrize("magnitude", [[np.nan], [np.inf], [-1.0], [1.0, 1.0], 1.0])
def test_malformed_target_magnitude_raises(magnitude):
    with pytest.raises(ValueError, match="target_magnitude"):
        entropy_balance(np.zeros((4, 1)), np.array([1.0]), target_magnitude=magnitude)


def test_target_magnitude_only_widens_the_match_of_a_constant_column():
    target = np.array([1e-14])
    with pytest.raises(BalanceError):
        entropy_balance(np.zeros((4, 1)), target)
    weights, _ = entropy_balance(np.zeros((4, 1)), target, target_magnitude=np.array([1e2]))
    np.testing.assert_allclose(weights, 0.25)
