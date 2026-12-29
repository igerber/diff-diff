import warnings

import pytest

from diff_diff import PowerAnalysis


@pytest.mark.parametrize("effect,frac", [(1.5, 0.8), (1.5, 0.9), (0.5, 0.9)])
def test_returned_group_sizes_reach_the_target_power(effect, frac):
    pa = PowerAnalysis()
    plan = pa.sample_size(effect_size=effect, sigma=1, treat_frac=frac)
    real = pa.power(effect, plan.n_treated, plan.n_control, sigma=1).power

    assert real >= 0.8
    assert plan.power == pytest.approx(real)


@pytest.mark.parametrize("alternative, effect", [("less", 5.0), ("greater", -5.0)])
def test_plan_against_the_test_direction_has_the_power_of_the_planned_effect(alternative, effect):
    pa = PowerAnalysis(alternative=alternative)
    with pytest.warns(UserWarning, match="against the direction"):
        plan = pa.sample_size(effect_size=effect, sigma=10)
    assert plan.power == pytest.approx(pa.sample_size(effect_size=-effect, sigma=10).power)
    assert plan.power >= 0.8


def test_plan_without_noise_and_with_a_design_effect_below_one():
    pa = PowerAnalysis()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pa.sample_size(effect_size=0.5, sigma=0).required_n == 4
    with pytest.warns(UserWarning, match="deff") as caught:
        pa.sample_size(effect_size=5, sigma=10, deff=0.8)
    assert len(caught) == 1
