"""A two-period panel on which removing unit and time fixed effects converges slowly.

``ragged(n_clusters, separate, unit_of_x, level)``: per cluster ``c``, 2 units seen
in periods 1 and 2 (``kind="both"``), 16 seen in period 1 only and 16 in period 2
only. Clusters 0-19 hold the treated units (the two ``both`` units only).

- ``treated = (c < 20) & both``, ``post = (t == 2)``, ``g = 2 * treated``.
- ``x = treated * post - post + 0.5 * own``, where ``own`` is ``post`` for the
  ``both`` units of the clusters in ``separate``: only those clusters tell ``x``
  from the treatment minus the period effect. With ``separate=()`` the covariate
  is exactly tied to the treatment given the fixed effects.
- ``y = 4 * (x + post) + 0.01 * post * sin(c)``.
- The covariate column is ``unit_of_x * x + level * (1 + c % 7)``.

``n_clusters=59, separate=()`` is the tie (TWFE gave 2.4572 with an SE above
1,000 and no warning before the rescaled pass); ``n_clusters=60, separate=(59,)`` the
identified case.
"""

import numpy as np
import pandas as pd


def ragged(n_clusters=59, separate=(), unit_of_x=1.0, level=0.0):
    rows = [
        (c, f"{c}-{kind}-{j}", t, kind)
        for c in range(n_clusters)
        for kind, n, periods in (("both", 2, (1, 2)), ("one", 16, (1,)), ("two", 16, (2,)))
        for j in range(n)
        for t in periods
    ]
    d = pd.DataFrame(rows, columns=["c", "unit", "t", "kind"])
    treated, post = (d["c"] < 20) & (d["kind"] == "both"), 1.0 * (d["t"] == 2)
    own = post * (d["c"].isin(separate) & (d["kind"] == "both"))
    x = treated * post - post + 0.5 * own
    d["y"] = 4 * (x + post) + 0.01 * post * np.sin(d["c"])
    d["x"] = unit_of_x * x + level * (1 + d["c"] % 7)
    return d.assign(
        g=2 * treated, treated=1.0 * treated, post=(d["t"] == 2).astype(int), w=1.0, s=1
    )


def first_difference_att(d, x):
    """The effect from the two-period changes of the units seen in both periods.

    The units seen once carry nothing once their own effects are removed. ``x`` is
    the covariate on the rows of ``d``; ``d["w"]`` is constant within a unit and
    weights the changes.
    """
    both = d.assign(_x=np.asarray(x, dtype=float))[d["kind"] == "both"]
    wide = both.pivot(index="unit", columns="t", values=["y", "_x"])
    unit = both.groupby("unit")[["treated", "w"]].first().loc[wide.index]
    dy = (wide[("y", 2)] - wide[("y", 1)]).to_numpy()
    dx = (wide[("_x", 2)] - wide[("_x", 1)]).to_numpy()
    X = np.column_stack([np.ones(len(dy)), unit["treated"].to_numpy(), dx])
    root = np.sqrt(unit["w"].to_numpy())
    return np.linalg.lstsq(X * root[:, None], dy * root, rcond=None)[0][1]
