import pandas as pd
import pytest

from diff_diff import SyntheticDiD


@pytest.mark.parametrize("factor", [1.0, 3.0, 1 / 3])
def test_exact_pre_fit_is_a_tie_with_every_placebo(factor):
    data = pd.DataFrame(
        [
            (u, t, int(u < 4), factor * (100 + 0.5 * u + 3 * t))
            for u in range(16)
            for t in range(1, 7)
        ],
        columns=["unit", "period", "tr", "y"],
    )

    results = SyntheticDiD(seed=1).fit(
        data, outcome="y", treatment="tr", unit="unit", time="period", post_periods=[4, 5, 6]
    )

    assert results.pre_fit_placebo_pvalue == 1.0
