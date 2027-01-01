"""Standard errors calibrated with placebo dates.

A placebo date is an earlier date at which nothing happened. Running the same calculation
there gives a pure miss. The misses show how far an estimate moves without an effect,
including movements shared by all units, which the spread between units cannot show.

Arrays in, arrays out: nothing here knows about an estimator.
"""

from typing import Any, Tuple

import numpy as np

#: Fewer placebo dates than this give no standard error.
MIN_PLACEBO_DATES = 12


class ShortHistoryError(ValueError):
    """There are too few periods before the launch."""


def placebo_positions(launch: int, length: int, lookback: int) -> np.ndarray:
    """Positions of the placebo dates before position ``launch``, latest first.

    Each date has an outcome window of ``length`` periods from the date on. The windows do
    not overlap each other and end before ``launch``. ``lookback`` is the number of periods
    that a calculation needs before its date.
    """
    return np.arange(launch - length, lookback - 1, -length)


def calibrated_se(variance: Any, misses: Any, miss_variances: Any) -> Tuple[np.ndarray, int]:
    """Standard error and degrees of freedom from a variance and the placebo misses.

    ``SE^2 = mean_j(b_j^2) + max(0, v - mean_j(v_j))``: the mean square of the misses ``b_j``,
    plus the amount by which the variance ``v`` at the launch exceeds the usual one, the mean
    of the ``v_j``. Nothing is subtracted from the misses: shocks that cancel between units
    raise ``v_j`` and leave ``b_j`` alone.
    The misses are taken around zero, so a calculation that is usually off in one direction
    has a larger standard error. ``misses`` and ``miss_variances`` have one row per placebo
    date and one column per estimate. With fewer than :data:`MIN_PLACEBO_DATES` rows the
    standard errors are NaN.
    """
    variance = np.asarray(variance, dtype=float)
    count = len(misses)
    if count < MIN_PLACEBO_DATES:
        return np.full(variance.shape, np.nan), count
    extra = np.maximum(variance - np.mean(miss_variances, axis=0), 0.0)
    return np.sqrt(np.mean(np.square(misses), axis=0) + extra), count
