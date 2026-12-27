import numpy as np
import pandas as pd

from diff_diff import ImputationDiD


def test_balance_e_ignores_a_cohort_treated_from_the_first_period():
    rng = np.random.default_rng(3)
    unit, year = np.repeat(np.arange(120), 8), np.tile(np.arange(2001, 2009), 120)
    cohort = np.array([2001, 2004, 0])[unit % 3]
    y = 0.1 * year + 1.3 * ((cohort > 0) & (year >= cohort)) + rng.normal(0, 0.3, len(unit))
    data = pd.DataFrame({"unit": unit, "year": year, "cohort": cohort, "y": y})

    result = ImputationDiD().fit(data, "y", "unit", "year", "cohort")
    effects = result.aggregate("event_study", balance_e=0)

    post = effects.att[effects.event_time >= 0]
    assert len(post) and np.isfinite(post).all()
