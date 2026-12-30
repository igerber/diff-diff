import pytest

from diff_diff import PowerAnalysis


def test_default_curve_is_not_empty_for_a_very_small_plan():
    curve = PowerAnalysis().sample_size_curve(effect_size=5, sigma=1)

    assert curve["sample_size"].tolist() == [4, 5, 6, 7, 8]


@pytest.mark.parametrize("total, frac, groups", [(4, 0.75, (2, 2)), (10, 0.9, (8, 2))])
def test_a_row_has_the_power_of_its_own_total(total, frac, groups):
    pa = PowerAnalysis()
    curve = pa.sample_size_curve(4.6, sigma=1, sample_sizes=[total], treat_frac=frac)

    assert curve["power"].item() == pytest.approx(pa.power(4.6, *groups, sigma=1).power)
