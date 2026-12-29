import numpy as np
import pandas as pd

from diff_diff import CallawaySantAnna
from diff_diff.visualization._staggered import _extract_staircase_data


def test_cohort_size_counts_units_seen_in_different_periods():
    n = 300
    unit, time = np.repeat(np.arange(n), 6), np.tile(np.arange(6), n)
    cohort = np.array([3, 4, 0])[unit % 3]
    y = np.random.default_rng(1).normal(size=6 * n) + (cohort > 0) * (time >= cohort)
    data = pd.DataFrame({"unit": unit, "time": time, "cohort": cohort, "y": y})
    data = data[(data.unit // 3 + data.time) % 2 == 0]

    results = CallawaySantAnna(allow_unbalanced_panel=True).fit(data, "y", "unit", "time", "cohort")

    counts = _extract_staircase_data(results, None, None, None, None)
    assert [int(c) for _, c in counts] == [100, 100]
