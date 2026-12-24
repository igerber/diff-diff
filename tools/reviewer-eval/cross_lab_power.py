"""Planning simulation for CROSS_LAB_DESIGN.md: how often is a better reviewer detected?

Each bug has a difficulty shared by both reviewers and a separate deviation per reviewer, all normal
on the logit scale. The candidate's logits are shifted so that its mean catch rate is higher by the
stated improvement. Each reviewer reviews each bug ``REPEATS`` times. The test is one-sided on the
mean of the per-bug differences in catch rate: a paired t-test with one value per bug. It
is a stand-in for planning, not the test the campaign will register. The spreads are
assumptions, to be replaced by the values seen in the pilot.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

SEED = 1
RUNS = 20_000
REPEATS = 2
MEAN_LOGIT = 0.2  # mean catch rate of the control: about 54%
BUG_SPREAD = 1.5  # shared difficulty of a bug
REVIEWER_SPREAD = 0.7  # deviation of one reviewer on one bug
# (bugs, threshold, label)
SETTINGS = (
    (24, 0.025, "full campaign, 2.5% threshold"),
    (6, 0.05, "pilot size, 5% threshold"),
)


def rate(logit):
    return 1 / (1 + np.exp(-logit))


def shift_for(gain, rng):
    """The logit shift that raises the mean catch rate by ``gain``."""
    base = rng.normal(MEAN_LOGIT, np.hypot(BUG_SPREAD, REVIEWER_SPREAD), 200_000)
    low, high = 0.0, 8.0
    for _ in range(40):
        middle = (low + high) / 2
        if rate(base + middle).mean() - rate(base).mean() < gain:
            low = middle
        else:
            high = middle
    return low


def detection(bugs, threshold, gain, rng):
    critical = stats.t.ppf(1 - threshold, bugs - 1)
    shape = (RUNS, bugs)
    difficulty = rng.normal(MEAN_LOGIT, BUG_SPREAD, shape)
    shift = shift_for(gain, rng)
    control = rng.binomial(REPEATS, rate(difficulty + rng.normal(0, REVIEWER_SPREAD, shape)))
    candidate = rng.binomial(
        REPEATS, rate(difficulty + shift + rng.normal(0, REVIEWER_SPREAD, shape))
    )
    gains = (candidate - control) / REPEATS
    error = gains.std(axis=1, ddof=1) / np.sqrt(bugs)
    return float(np.mean(gains.mean(axis=1) > critical * error))


if __name__ == "__main__":
    generator = np.random.default_rng(SEED)
    for count, threshold, label in SETTINGS:
        for improvement in (0.0, 0.1, 0.2, 0.3):
            share = detection(count, threshold, improvement, generator)
            print(f"{label}: improvement {improvement:.0%} detected {share:.2%}")
