"""Fitted event studies shared by the PreTrendsPower tests.

``probe_event_study(G, seed)`` is a TWFE event study clustered by unit with
nine pre-period coefficients (periods 0-8, reference 9, post 10-11). With
fewer clusters than tested coefficients the clustered covariance of the
pre-period block is singular:

- ``G=8, seed=0`` (``singular_event_study``): rank 6 of 9; smallest
  correlation eigenvalue about -1e-13.
- ``G=12, seed=0`` (``near_singular_event_study``): full rank; smallest
  correlation eigenvalue about 6.6e-4.
"""

from functools import lru_cache

from diff_diff import TwoWayFixedEffects, generate_did_data


@lru_cache(maxsize=None)
def probe_event_study(n_units: int, seed: int, scale: float = 1.0):
    df = generate_did_data(
        n_units=n_units, n_periods=12, treatment_period=10, treatment_effect=2.0, seed=seed
    )
    df["outcome"] = df["outcome"] * scale
    return TwoWayFixedEffects().fit(
        df,
        outcome="outcome",
        treatment="treated",
        time="period",
        unit="unit",
        event_study=True,
        spec="pooled",
        post_periods=[10, 11],
        reference_period=9,
    )


def singular_event_study(scale: float = 1.0):
    return probe_event_study(8, 0, scale)


def near_singular_event_study(scale: float = 1.0):
    return probe_event_study(12, 0, scale)


@lru_cache(maxsize=None)
def long_pre_event_study():
    """Same call as ``twfe_long_pre_results`` in ``tests/test_pretrends.py``."""
    df = generate_did_data(
        n_units=50, n_periods=8, treatment_period=6, treatment_effect=2.0, seed=20261024
    )
    return TwoWayFixedEffects().fit(
        df,
        outcome="outcome",
        treatment="treated",
        time="period",
        event_study=True,
        spec="pooled",
        post_periods=[6, 7],
        reference_period=5,
    )
