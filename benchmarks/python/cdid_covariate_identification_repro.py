#!/usr/bin/env python3
"""ContinuousDiD covariate-adjusted targets the controls do not identify.

With ``covariates=`` each cell's treated counterfactual is ``X_i' gamma_hat``
from the controls' outcome regression. When a covariate is collinear among
the controls only, that regression drops a column the treated units still
reach, and their counterfactual depends on how the covariates are written.
The library withholds what that choice moves: the overall ATT and the dose
targets that use it (REGISTRY, ContinuousDiD, Note #17). The other slopes come
from the treated units alone. This script shows each arm with and without the
guard.

- ``issue``: the process of issue #1004. ``default_rng(0)``; 40 treated units
  with ``x ~ N(0, 1)``, 40 controls at ``x = 1``; draws in the order ``x``,
  dose ``~ U(0.5, 2)``, then the noise as one ``(80, 2)`` array; two periods;
  ``y = x t + 2 d 1{treated, t = 2} + e``; ``degree=1``. The overall ATT is
  fitted with ``x``, ``x + 2`` and ``3 x``; its target is ``2 mean(d)``.
- ``category``: discrete doses 1, 2, 3 (15, 12, 8 treated units), 40
  controls; ``z = 1`` for every third treated unit and 0 elsewhere (no
  control has ``z = 1``), ``x ~ N(0, 1)`` for every unit; outcome
  ``a_i + 0.5 t + 1{t >= 2} 2 d + 0.5 t (z + x) + e``, ``default_rng(0)``.
  Both overall targets, every ATT(d) and ACRT(1) depend on the dropped ``z``
  coefficient; ACRT(2) and ACRT(3) do not.
- ``duplicate``: the category arm plus ``x2 = 2 x``, an identified duplicate:
  nothing changes.

``--without-guard`` turns the guard off, which reproduces the library's output
before it.

Run: ``python benchmarks/python/cdid_covariate_identification_repro.py [--without-guard]``.
"""

import sys
import warnings

import numpy as np
import pandas as pd

from diff_diff import ContinuousDiD


def issue_panel(transform):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=40), np.ones(40)])
    d = np.concatenate([rng.uniform(0.5, 2.0, size=40), np.zeros(40)])
    noise = rng.normal(size=(80, 2))
    rows = []
    for i in range(80):
        g = 2 if i < 40 else 0
        for k, t in enumerate((1, 2)):
            y = x[i] * t + 2 * d[i] * (g == 2 and t == 2) + noise[i, k]
            rows.append((i, t, g, d[i], y, transform(x[i])))
    df = pd.DataFrame(rows, columns=["unit", "period", "first_treat", "dose", "outcome", "x"])
    return df, 2 * d[:40].mean()


def category_panel():
    rng = np.random.default_rng(0)
    doses = [1.0] * 15 + [2.0] * 12 + [3.0] * 8 + [0.0] * 40
    rows = []
    for i, d in enumerate(doses):
        g = 2 if d > 0 else 0
        z = 1.0 if g and i % 3 == 0 else 0.0
        x = rng.normal()
        a = rng.normal()
        for t in (1, 2):
            y = a + 0.5 * t + (2 * d if g and t >= 2 else 0.0) + 0.5 * t * (z + x) + rng.normal()
            rows.append((i, t, g, d, y, z, x, 2 * x))
    cols = ["unit", "period", "first_treat", "dose", "outcome", "z", "x", "x2"]
    return pd.DataFrame(rows, columns=cols)


def fit(data, covariates, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousDiD(estimation_method=kw.pop("method", "reg"), **kw).fit(
            data, "outcome", "unit", "period", "first_treat", "dose", covariates=covariates
        )


def main():
    if "--without-guard" in sys.argv:
        ContinuousDiD._covariate_guard = False
        print("guard: off")
    else:
        print("guard: on")
    for method in ("reg", "dr"):
        for name, tf in (("x", lambda v: v), ("x + 2", lambda v: v + 2), ("3 x", lambda v: 3 * v)):
            df, target = issue_panel(tf)
            r = fit(df, ["x"], method=method, degree=1)
            print(
                f"issue     {method:3s} {name:6s} ATT {r.att:8.4f}  SE {r.se:7.4f}"
                f"  | target {target:.4f}"
            )
    kw = dict(treatment_type="discrete", dvals=np.array([1.0, 2.0, 3.0]))
    for arm, cov in (("category", ["z", "x"]), ("duplicate", ["z", "x", "x2"])):
        r = fit(category_panel(), cov, **kw)
        att, acrt = r.dose_response_att, r.dose_response_acrt
        print(
            f"{arm:9s} ATT(d) {np.round(att.effects, 3)} SE {np.round(att.se, 3)}"
            f"  ACRT(d) {np.round(acrt.effects, 3)} SE {np.round(acrt.se, 3)}"
            f"  overall ATT {r.att:.3f} ACRT {r.overall_acrt:.3f}"
        )


if __name__ == "__main__":
    main()
