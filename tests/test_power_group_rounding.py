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


@pytest.mark.parametrize("effect,frac", [(0.5, 0.5), (0.45, 0.5), (0.5, 0.8), (3.55, 0.5)])
def test_power_and_sample_size_agree_on_the_required_total(effect, frac):
    pa = PowerAnalysis()
    n_treated = round(100 * frac)
    needed = pa.power(effect, n_treated, 100 - n_treated, sigma=1).required_n
    assert needed == pa.sample_size(effect_size=effect, sigma=1, treat_frac=frac).required_n


def test_float_noise_does_not_add_a_unit_to_either_group():
    pa = PowerAnalysis()
    plan = pa.sample_size(effect_size=1.78, sigma=1, treat_frac=0.28)
    mirrored = pa.sample_size(effect_size=1.78, sigma=1, treat_frac=0.72)
    assert (plan.n_treated, plan.n_control) == (mirrored.n_control, mirrored.n_treated) == (7, 18)


@pytest.mark.parametrize(
    "alternative,effect,expected",
    [("two-sided", -1, 1.0), ("greater", 1, 1.0), ("greater", -1, 0.0), ("less", 0, 0.05)],
)
def test_power_without_noise(alternative, effect, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert PowerAnalysis(alternative=alternative).power(effect, 5, 5, sigma=0).power == expected
