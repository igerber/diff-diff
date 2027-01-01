#!/usr/bin/env python3
"""ContinuousDiD intervals when few PSUs carry a side of the estimate (issues #1015, #1446).

The linear design variance uses deviations from the treated and the control mean. When
one PSU holds most of the weight of a side, that mean follows the PSU, and the PSU's
shock hardly shows. The library deletes one PSU at a time instead (REGISTRY,
ContinuousDiD, Note #21). For each design this script reports, per target, the coverage
of the 95% interval and the mean standard error over the sampling SD of the estimate:
first with the linear variance (the library before the change), then as reported.

Two periods, a shock per PSU with SD 1 and unit noise with SD 0.3, controls in 5 PSUs of
4 and an effect of 2, unless the design says otherwise. "16 of 20 in one PSU": the other
treated units are PSUs of their own. With several cohorts: periods 1 to 5, and per PSU a
random walk (steps with SD 0.6) and a shock per period (SD 0.4), unit noise SD 0.5.
Coverage is of the effect in the population, not at the doses drawn.

``DOSE_DESIGNS`` are about averages over the treated doses and over cohorts, which the
jackknife of issue #1015 left linear (issue #1446): overall ACRT, and ATT(2) and ACRT(2)
when cohorts differ. One dose per treated PSU, U(1, 3) or one of 1, 2, 3, and effect
2 d^2; shocks and noise are independent by period, and their difference has the SD given.
For these the first column is the library with issue #1015's jackknife only. Draws whose
inference the library withholds are left out; their share is printed.

Run: ``python benchmarks/python/cdid_psu_jackknife_coverage.py [--full] [design ...]``
(400 draws, about a minute on eight cores; ``--full`` takes 4000, which the documentation quotes).
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import diff_diff.continuous_did as cdid
from diff_diff import ContinuousDiD, SurveyDesign


def _one_big(k, **more):
    return {"sizes": {2: [k] + [1] * (20 - k), 0: [4] * 5}, **more}


DESIGNS = {
    "10 of 20 treated in one PSU": _one_big(10),
    "16 of 20": _one_big(16),
    "18 of 20": _one_big(18),
    "19 of 20": _one_big(19),
    "16 of 20, treated shocks twice as large": _one_big(16, treated_shock=2.0),
    "16 of 20, effect 3 d, one dose per PSU": _one_big(16, dose="psu", slope=3.0),
    "#1015: 16 of 20, doses U(0.5, 2)": _one_big(16, dose="issue", slope=1.0),
    "#1015: 18 of 20, doses U(0.5, 2)": _one_big(18, dose="issue", slope=1.0),
    "#1015: 19 of 20, doses U(0.5, 2)": _one_big(19, dose="issue", slope=1.0),
    "#1015: 2 sites": {"sites": 2, "noise": 0.25},
    "#1015: 4 sites": {"sites": 4, "noise": 0.25},
    "#1015: 10 sites": {"sites": 10, "noise": 0.25},
    "14 of 20 controls in one PSU, doses 1 and 2": {
        "sizes": {2: [4] * 10, 0: [14, 3, 3]},
        "dose": "two",
        "slope": 2.0,
    },
    "same controls, 2 cohorts, not yet treated": {
        "sizes": {2: [4] * 10, 4: [4] * 10, 0: [14, 3, 3]},
        "fit": {"control_group": "not_yet_treated"},
    },
    "3 cohorts, each mostly one PSU": {
        "sizes": {2: [16, 1, 1, 1, 1], 3: [12, 2, 2], 4: [10, 1, 1], 0: [4] * 6}
    },
    "2 strata, 14 of 20 treated in one PSU": {
        "sizes": {2: [14] + [1] * 6, 0: [4] * 8},
        "strata": 2,
    },
    "8 strata of 2 sites": {"sites": 16, "strata": 8},
    "20 and 20 PSUs of 4": {"sizes": {2: [4] * 20, 0: [4] * 20}},
}
_BIG = [16] + [2] * 6
DOSE_DESIGNS = {
    "#1446: PSUs of 16 and 6 of 2": {"cohorts": [_BIG]},
    "same, PSU shocks with SD 1": {"cohorts": [_BIG], "shock": 1.0},
    "same, effect 2 d": {"cohorts": [_BIG], "linear": True},
    "same, two such cohorts": {"cohorts": [_BIG, _BIG]},
    "PSUs of 16 and 11 of 2, doses 1, 2, 3": {"cohorts": [[16] + [2] * 11], "discrete": True},
    "30 PSUs of 3": {"cohorts": [[3] * 30]},
    "PSUs of 16 and 12 of 2, cohort at random, effect doubled in one": {
        "cohorts": [[16] + [2] * 12],
        "random": True,
    },
    "20 PSUs of 3, cohort at random, effect doubled in one": {
        "cohorts": [[3] * 20],
        "random": True,
    },
}
#: The designs of the slow test in tests/test_continuous_did.py.
TEST_ARMS = {
    "16": "16 of 20",
    "shocks": "16 of 20, treated shocks twice as large",
    "effect": "16 of 20, effect 3 d, one dose per PSU",
    "controls": "14 of 20 controls in one PSU, doses 1 and 2",
    "2 sites": "#1015: 2 sites",
    "4 sites": "#1015: 4 sites",
    "cohorts": "3 cohorts, each mostly one PSU",
    "strata": "2 strata, 14 of 20 treated in one PSU",
}
DOSE_TEST_ARMS = {
    "one cohort": "#1446: PSUs of 16 and 6 of 2",
    "two cohorts": "same, two such cohorts",
    "discrete": "PSUs of 16 and 11 of 2, doses 1, 2, 3",
    "shares": "PSUs of 16 and 12 of 2, cohort at random, effect doubled in one",
}
_JACKKNIFE = cdid._jackknife_means
_DOSE_AVERAGES = ContinuousDiD._attach_dose_averages


def _linear_averages(precomp, *args):
    """The dose mix and the cohort shares as before issue #1446."""
    _DOSE_AVERAGES(precomp, *args)
    jack = precomp["jackknife"]
    jack["value"] = {g: 0.0 * v for g, v in jack["value"].items()}
    jack["mix"] = dict.fromkeys(jack["mix"])
    jack["mix_lost"] = jack["shares_lost"] = False


def _dose_draw(name, seed, versions):
    """``one_draw`` for ``DOSE_DESIGNS``."""
    opt = DOSE_DESIGNS[name]
    rng = np.random.default_rng([seed, 1446])
    size = np.concatenate(opt["cohorts"])
    of = np.repeat(2 + np.arange(len(opt["cohorts"])), [len(c) for c in opt["cohorts"]])
    random = opt.get("random", False)
    if random:
        of = rng.integers(2, 4, len(size))
    drawn = rng.uniform(1, 3, len(size))
    if opt.get("discrete"):  # all three levels: the slope at 3 needs the one at 2
        while len(np.unique(drawn)) != 3:
            drawn = rng.integers(1, 4, len(size)).astype(float)
    psu = np.repeat(np.arange(len(size) + 5), [*size, *[4] * 5])
    first, dose = np.r_[of, np.zeros(5, int)][psu], np.r_[drawn, np.zeros(5)][psu]
    n_periods = 4 if random or len(opt["cohorts"]) > 1 else 2
    period = np.arange(1, n_periods + 1)
    effect = 2 * dose if opt.get("linear") else 2 * dose**2
    if random:
        effect = effect * np.where(first == 3, 2, 1)
    y = rng.normal(0, 0.3 / 2**0.5, (len(psu), n_periods))
    y += rng.normal(0, opt.get("shock", 0.0) / 2**0.5, (len(size) + 5, n_periods))[psu]
    y += effect[:, None] * ((first > 0)[:, None] & (period >= first[:, None]))
    unit = pd.DataFrame(dict(u=np.arange(len(psu)), g=first, d=dose, psu=psu))
    data = pd.concat(unit.assign(t=t, y=y[:, j]) for j, t in enumerate(period))
    if opt.get("discrete"):
        fit = {"treatment_type": "discrete"}
    else:
        fit = {"degree": 2, "num_knots": 0, "dvals": [1.8, 2.0]}
    out = []
    for version in versions:
        attach = _DOSE_AVERAGES if version == "jackknife" else _linear_averages
        ContinuousDiD._attach_dose_averages = staticmethod(attach)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = ContinuousDiD(**fit).fit(
                    data, "y", "u", "t", "g", "d", survey_design=SurveyDesign(psu="psu")
                )
            finally:
                ContinuousDiD._attach_dose_averages = staticmethod(_DOSE_AVERAGES)
        if random:
            a, b = r.dose_response_att, r.dose_response_acrt
            rows = {
                target: (c.effects[1], c.se[1], c.conf_int_lower[1], c.conf_int_upper[1], 12.0)
                for target, c in (("ATT(2)", a), ("ACRT(2)", b))
            }
        else:
            true = 2.0 if opt.get("linear") else 6.0 if opt.get("discrete") else 8.0
            row = (r.overall_acrt, r.overall_acrt_se, *r.overall_acrt_conf_int, true)
            rows = {"overall ACRT": row}
        out.append({key: (e - v, se, lo - v, hi - v) for key, (e, se, lo, hi, v) in rows.items()})
    return out


def one_draw(job):
    """Per version and target: estimate less truth, standard error, interval less truth."""
    name, seed, versions = job
    if name in DOSE_DESIGNS:
        return _dose_draw(name, seed, versions)
    opt = DESIGNS[name]
    rng = np.random.default_rng([seed, 1015])
    if "sites" in opt:
        psu = np.repeat(np.arange(opt["sites"]), 60)
        place = np.tile(np.arange(60), opt["sites"])
        first = np.where(place < np.where(psu % 2 == 0, 40, 20), 2, 0)
    else:
        size = np.concatenate([opt["sizes"][g] for g in opt["sizes"]])
        of = np.repeat(list(opt["sizes"]), [len(v) for v in opt["sizes"].values()])
        psu, first = np.repeat(np.arange(len(size)), size), np.repeat(of, size)
    n, n_psu, on = len(psu), psu.max() + 1, first > 0
    stratum = psu // 2 if "sites" in opt else psu % opt.get("strata", 1)

    kind = opt.get("dose", "one")
    drawn = {
        "one": np.ones(n),
        "two": 1.0 + np.arange(n) % 2,
        "psu": rng.uniform(1, 3, n_psu)[psu],
        "issue": rng.uniform(0.5, 2, n),
    }[kind]
    dose = np.where(on, drawn, 0.0)
    if "slope" in opt:
        effect, acrt = opt["slope"] * dose, opt["slope"]
        att = acrt * {"psu": 2.0, "issue": 1.25, "two": 1.5}[kind]
    else:
        effect, att, acrt = 2.0 * on, 2.0, 2.0

    several = len(np.unique(first)) > 2
    n_periods = 5 if several else 2
    shock = np.zeros((n_psu, n_periods))
    if several:
        shock = np.cumsum(0.6 * rng.normal(size=shock.shape), axis=1)
        shock += 0.4 * rng.normal(size=shock.shape)
        noise = 0.5 * rng.normal(size=(n, n_periods))
    else:
        shock[:, 1] = opt.get("shock", 1.0) * rng.normal(size=n_psu)
        noise = np.zeros((n, 2))
        noise[:, 1] = opt.get("noise", 0.3) * rng.normal(size=n)
    y = shock[psu] * np.where(on, opt.get("treated_shock", 1.0), 1.0)[:, None] + noise
    y += effect[:, None] * (on[:, None] & (np.arange(1, n_periods + 1) >= first[:, None]))
    data = pd.DataFrame(
        {
            "u": np.repeat(np.arange(n), n_periods),
            "t": np.tile(np.arange(1, n_periods + 1), n),
            "y": y.ravel(),
            **{
                key: np.repeat(v, n_periods)
                for key, v in dict(g=first, d=dose, psu=psu, s=stratum).items()
            },
        }
    )
    fit = {"one": {}, "two": {}, "psu": {"degree": 2, "num_knots": 0}, "issue": {"degree": 1}}[kind]
    if not fit:
        fit = {"treatment_type": "discrete"}
    fit = {**fit, **opt.get("fit", {})}
    design = SurveyDesign(psu="psu", **({"strata": "s"} if "strata" in opt else {}))
    out = []
    for version in versions:
        cdid._jackknife_means = _JACKKNIFE if version == "jackknife" else lambda *args: None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ContinuousDiD(**fit).fit(data, "y", "u", "t", "g", "d", survey_design=design)
            rows = {"overall ATT": (r.att, r.se, *r.conf_int, att)}
            if several:
                es = r.aggregate("event_study").to_dataframe().set_index("event_time").loc[0]
                ends = es["conf_int_lower"], es["conf_int_upper"]
                rows["event study e=0"] = (es["att"], es["se"], *ends, att)
        if kind == "two":
            a, b = r.dose_response_att, r.dose_response_acrt
            for target, c, k, value in (
                ("ATT(1)", a, 0, 2.0),
                ("ATT(2)", a, 1, 4.0),
                ("ACRT(1)", b, 0, 2.0),
            ):
                ends = c.conf_int_lower[k], c.conf_int_upper[k]
                rows[target] = (c.effects[k], c.se[k], *ends, value)
            rows["overall ACRT"] = (
                r.overall_acrt,
                r.overall_acrt_se,
                *r.overall_acrt_conf_int,
                acrt,
            )
        cdid._jackknife_means = _JACKKNIFE
        out.append({key: (e - v, se, lo - v, hi - v) for key, (e, se, lo, hi, v) in rows.items()})
    return out


def summarize(results, withheld=False):
    """Per version, ``{target: (coverage, mean SE / sampling SD, share of draws left out)}``.

    A draw is left out when its reported inference (the last version's) is withheld; with ``withheld=False`` that is an error.
    """
    out = []
    for k in range(len(results[0])):
        table = {}
        for target in results[0][0]:
            z = np.array([draws[k][target] for draws in results])
            ok = np.array([np.isfinite(draws[-1][target]).all() for draws in results])
            assert withheld or ok.all()
            # Withheld is NaN in the whole inference, and in the estimate where dose 2 is
            # outside a random cohort's doses or the cohort has too few. Never infinite.
            reported = np.array([draws[-1][target] for draws in results])
            assert np.isnan(reported[~ok, 1:]).all() and not np.isinf(reported).any()
            assert ok.sum() > 1
            z = z[ok]
            assert np.isfinite(z).all()
            cover = np.mean((z[:, 2] <= 0) & (0 <= z[:, 3]))
            left_out = 1 - len(z) / len(results)
            table[target] = (cover, z[:, 1].mean() / z[:, 0].std(ddof=1), left_out)
        out.append(table)
    return out


def measure(name, draws):
    """The reported intervals, in this process (for the test)."""
    results = [one_draw((name, s, ("jackknife",))) for s in range(draws)]
    return summarize(results, withheld=name in DOSE_DESIGNS)[0]


def main():
    names = [a for a in sys.argv[1:] if a != "--full"] or [*DESIGNS, *DOSE_DESIGNS]
    draws = 4000 if "--full" in sys.argv else 400
    print(f"{draws} draws; coverage / mean SE over sampling SD: before, as reported")
    with ProcessPoolExecutor(8) as pool:
        for name in names:
            jobs = [(name, s, ("linear", "jackknife")) for s in range(draws)]
            results = list(pool.map(one_draw, jobs, chunksize=10))
            before, after = summarize(results, withheld=name in DOSE_DESIGNS)
            print(name)
            for target in after:
                cells = (f"{c:.2f} / {q:.2f}" for c, q, _ in (before[target], after[target]))
                left_out = f"   ({after[target][2]:.0%} withheld)" if after[target][2] else ""
                print(f"  {target:16s}" + "   ".join(cells) + left_out, flush=True)


if __name__ == "__main__":
    main()
