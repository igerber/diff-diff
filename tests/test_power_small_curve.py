from diff_diff import PowerAnalysis


def test_default_curve_is_not_empty_for_a_very_small_plan():
    curve = PowerAnalysis().sample_size_curve(effect_size=5, sigma=1)

    assert curve["sample_size"].tolist() == [4, 5, 6, 7, 8]
