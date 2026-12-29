import pytest

from diff_diff import PowerAnalysis


@pytest.mark.parametrize("effect,frac", [(1.5, 0.8), (1.5, 0.9), (0.5, 0.9)])
def test_returned_group_sizes_reach_the_target_power(effect, frac):
    pa = PowerAnalysis()
    plan = pa.sample_size(effect_size=effect, sigma=1, treat_frac=frac)
    real = pa.power(effect, plan.n_treated, plan.n_control, sigma=1).power

    assert real >= 0.8
    assert plan.power == pytest.approx(real)
