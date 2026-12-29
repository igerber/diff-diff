"""One-area spillover panel shared by the SpilloverDiD contract tests.

``tests/test_v4_cluster_policy.py`` and ``tests/test_v4_spillover_df_convention.py``
pin values on this panel, so its draws must not change. Tutorial 23 uses a
different panel (``tests/test_t23_spillover_tva_drift.py``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

MAIN_SEED = 23
N_TREATED = 25
N_NEAR = 120
N_FAR = 55
T_PERIODS = 4
FIRST_TREAT = 3
TAU_TOTAL = -7.4
DELTA_1 = -4.5
D_BAR_KM = 100.0
NOISE_SD = 0.5


def _build_t23_panel(seed: int = MAIN_SEED) -> pd.DataFrame:
    """One treated area at the origin, near controls within 80 km, far controls past 200 km."""
    rng = np.random.default_rng(seed)
    n_units = N_TREATED + N_NEAR + N_FAR
    units = [f"u{i:04d}" for i in range(n_units)]
    alpha = rng.normal(0.0, 1.0, size=n_units)
    lambda_t = np.array([0.0, 0.5, 1.0, 1.5])[:T_PERIODS]

    coords = np.empty((n_units, 2))
    is_treated_unit = np.zeros(n_units, dtype=bool)
    is_near_unit = np.zeros(n_units, dtype=bool)
    for i in range(N_TREATED):
        coords[i] = (rng.normal(0, 0.05), rng.normal(0, 0.05))
        is_treated_unit[i] = True
    for i in range(N_TREATED, N_TREATED + N_NEAR):
        coords[i] = (rng.uniform(0.1, 0.7), rng.uniform(-0.3, 0.3))
        is_near_unit[i] = True
    for i in range(N_TREATED + N_NEAR, n_units):
        coords[i] = (rng.uniform(2.0, 3.0), rng.uniform(-0.5, 0.5))

    rows = []
    for i, u in enumerate(units):
        for t in range(1, T_PERIODS + 1):
            D_it = int(is_treated_unit[i] and t >= FIRST_TREAT)
            Ring1_it = int(is_near_unit[i] and t >= FIRST_TREAT)
            y = (
                alpha[i]
                + lambda_t[t - 1]
                + TAU_TOTAL * D_it
                + DELTA_1 * Ring1_it * (1 - D_it)
                + rng.normal(0, NOISE_SD)
            )
            rows.append(
                {
                    "unit": u,
                    "time": t,
                    "lat": coords[i, 0],
                    "lon": coords[i, 1],
                    "ever_treated": int(is_treated_unit[i]),
                    "D": D_it,
                    "y": y,
                }
            )
    return pd.DataFrame(rows)


def _silence_spillover_matmul_warnings():
    """Apply the narrow ``.*encountered in matmul``
    ``RuntimeWarning`` filter. The three matmul warnings ("divide by
    zero" / "overflow" / "invalid value") are an Apple Silicon M4 +
    macOS Sequoia + numpy<2.3 Accelerate BLAS artifact documented at
    ``docs/dev-status.md`` under "RuntimeWarnings — Apple Silicon M4 BLAS
    bug"
    (root cause: Apple BLAS SME kernels corrupt the FP status register;
    tracked as numpy#28687, fixed in numpy>=2.3). They DO NOT fire on
    M3 / Intel / Linux or numpy>=2.3 — so this filter is a no-op there,
    and any platform-specific noise it does silence does not affect
    result correctness."""
    warnings.filterwarnings("ignore", category=RuntimeWarning, message=r".*encountered in matmul")
