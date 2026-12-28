"""Drift test for Tutorial 39 (``docs/tutorials/39_duration_did.ipynb``).

The notebook's own code cells run again and must print what is committed; the numbers in the
prose are checked against the recomputed results. The repeated simulation takes minutes, so
its full rerun is marked slow. Without it, the prose is still checked against the committed
table, and a small version of the simulation checks the direction of every error.
"""

from __future__ import annotations

import ast
import io
import re
from contextlib import redirect_stdout

import numpy as np
import pytest
from scipy.stats import chi2

from tests._tutorial_drift import _read_notebook, notebook_markdown

NB = "docs/tutorials/39_duration_did.ipynb"
SIMULATION = "N_SAMPLES = 100"


# --------------------------------------------------------------------------- #
# Running the notebook's own cells
# --------------------------------------------------------------------------- #
def code_cells():
    return [
        ("".join(cell["source"]), cell["outputs"])
        for cell in _read_notebook(NB)["cells"]
        if cell["cell_type"] == "code"
    ]


def printed(outputs):
    return "".join("".join(out["text"]) for out in outputs if out.get("name") == "stdout")


def without_plots(source):
    """The cell without matplotlib: a cell that draws keeps its functions and its fits."""
    source = source.replace("import matplotlib.pyplot as plt\n", "")
    if "plt." not in source:
        return source
    kept = [
        ast.unparse(node)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) or ast.unparse(node).startswith("by_month = ")
    ]
    return "\n\n".join(kept)


def run(source, namespace):
    out = io.StringIO()
    with redirect_stdout(out):
        exec(compile(source, NB, "exec"), namespace)
    return out.getvalue()


NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def assert_same_output(new, committed):
    """Same words, same whole numbers, and decimals up to one unit in the last digit."""
    assert NUMBER.sub("#", new).split() == NUMBER.sub("#", committed).split()
    for a, b in zip(NUMBER.findall(new), NUMBER.findall(committed)):
        digits = len(b.partition(".")[2])
        allowed = 1.01 * 10**-digits if digits else 0
        assert abs(float(a.replace(",", "")) - float(b.replace(",", ""))) <= allowed


@pytest.fixture(scope="module")
def executed():
    """Namespace after all cells but the simulation, plus (new, committed) output per cell."""
    namespace, outputs = {"__name__": "tutorial_39"}, []
    for source, committed in code_cells():
        if SIMULATION in source:
            continue
        outputs.append((run(without_plots(source), namespace), printed(committed)))
    return namespace, outputs


@pytest.fixture(scope="module")
def prose():
    return " ".join(notebook_markdown(NB).replace(">", " ").split())


def simulation_cell():
    (cell,) = [cell for cell in code_cells() if SIMULATION in cell[0]]
    return cell


@pytest.fixture(scope="module")
def committed_table():
    columns = "truth,DiD,DiD signif,DiD covers,ph,ph covers,trend alarm,cd rejected".split(",")
    rows = {}
    for line in printed(simulation_cell()[1]).splitlines()[2:]:
        name, *values = re.split(r"\s{2,}", line.strip())
        values = " ".join(values).split()
        assert len(values) == len(columns)
        rows[name] = dict(zip(columns, map(float, values)))
    assert list(rows) == ["Perk", "Price rise", "Better service", "Perk, 1,000 per plan"]
    return rows


# --------------------------------------------------------------------------- #
# Outputs and prose
# --------------------------------------------------------------------------- #
def test_cells_print_what_is_committed(executed):
    _, outputs = executed
    assert sum(bool(committed) for _, committed in outputs) >= 8
    for new, committed in outputs:
        assert_same_output(new, committed)


def points(x):
    return f"{100 * x:+.1f}"


def test_perk_numbers_in_prose(executed, prose):
    ns, _ = executed
    did, p_value = ns["standard_did"](ns["perk"]), ns["trend_check"](ns["perk"])
    assert did.conf_int[1] < 0  # significant, although the truth is zero
    assert f"the perk cut cancellations by **{-100 * did.att:.1f} points**" in prose
    assert f"The trend check does warn us (p = {p_value:.3f})" in prose
    before = 100 * ns["by_month"].att[:4]
    assert np.abs(before).max() < 2 and "less than 2 points" in prose
    month_12 = ns["monthly_did"](ns["perk"]).loc[12, "att"]
    assert f'the "effect" grows to {points(month_12)} points in month 12' in prose

    ph = ns["ph_perk"]
    low, high = ph.conf_int
    assert low < 0 < high
    assert f"cancel at {ph.coefficient:.2f} times the rate" in prose
    assert f"**{points(ph.att)} points**, averaged over the months" in prose
    assert f"The interval, {points(low)} to {points(high)} points, includes zero" in prose


def test_true_shares_in_prose(executed, prose):
    ns, _ = executed
    gap = 100 * ns["untouched"]["gap"]
    assert gap.loc[1:5].between(17, 19.05).all()
    assert (gap.loc[5:].diff().dropna() < 0).all()
    assert f"to {gap[12]:.1f} points in month 12" in prose
    assert f"the gap to stay at {gap[5]:.1f} points" in prose
    assert ns["untouched"].loc[5, "Basic still here"] == pytest.approx(0.25, abs=0.01)

    # What a constant gap would need: fewer Basic customers left than there really are.
    needed, really = 100 * ns["untouched"].loc[12, "Premium cancelled"] + gap[5], 100 * (
        ns["untouched"].loc[12, "Basic still here"]
    )
    assert 100 - needed < really
    assert f"{needed:.1f}% of the Basic customers would have to be gone" in prose
    assert f"only {100 - needed:.1f}% would be left. Really {really:.1f}% are left" in prose
    assert np.allclose(ns["basic_rate"][1:] / ns["premium_rate"][1:], 1.5)


def flat_month(perk):
    """Nobody cancels in month 3, so months 2 and 3 are the same."""
    wide = perk.pivot(index="customer", columns="month", values="cancelled")
    wide[3] = wide[2]
    return perk.assign(cancelled=wide.to_numpy().ravel())


def flat_history(perk):
    """Nobody cancels in months 2 to 5."""
    wide = perk.pivot(index="customer", columns="month", values="cancelled")
    for month in range(2, 6):
        wide[month] = wide[1]
    return perk.assign(cancelled=wide.to_numpy().ravel())


def everybody_leaves_at_once(perk):
    """A gap that jumps by 100 points, almost all of it without any variation."""
    data = perk[perk["customer"] % 10_000 < 100].copy()
    leaves = np.where(data["treated"] == 0, 99, np.where(data["customer"] == 0, 4, 3))
    return data.assign(cancelled=(data["month"] >= leaves).astype(int))


@pytest.mark.parametrize("change", [flat_month, flat_history, everybody_leaves_at_once])
def test_trend_check_refuses_what_it_cannot_test(executed, change):
    """An error, never a p-value that a table would count as "no warning"."""
    ns, _ = executed
    with pytest.raises(ValueError, match="No joint test possible"):
        ns["trend_check"](change(ns["perk"]))


def test_gap_grows_when_few_people_leave(executed):
    """The "Few cancellations do not rescue standard DiD" remark, for rates 20 times lower."""
    ns, _ = executed
    left = [ns["share_left"](ns[rate] / 20) for rate in ("premium_rate", "basic_rate")]
    assert min(left[1]) > 0.85
    assert (np.diff(left[0] - left[1]) > 0).all()


def test_choice_of_method_in_prose(executed, prose):
    ns, _ = executed
    rates, fits = ns["monthly_rates"](ns["perk"]), ns["perk_fits"]
    difference = rates["difference"]
    assert (difference.diff().dropna() < 0).all()
    assert f"shrinks from {difference.iloc[0]:.3f} to {difference.iloc[-1]:.3f}" in prose
    assert rates["ratio"].between(1.4, 1.65).all()
    assert fits["cd"].pretest.reject and not fits["ph"].pretest.reject
    assert f"difference is rejected (p = {fits['cd'].pretest.p_value:.3f})" in prose
    assert f"ratio is not (p = {fits['ph'].pretest.p_value:.3f})" in prose

    # "cancelled this month divided by customers at the start of the month"
    simple = 1 - np.exp(-ns["basic_rate"][1:5]), 1 - np.exp(-ns["premium_rate"][1:5])
    assert (simple[0] / simple[1]).mean() == pytest.approx(1.45, abs=0.01)


def test_hand_calculation_is_the_library_result(executed):
    ns, _ = executed
    assert ns["c"] == pytest.approx(ns["ph_perk"].coefficient, rel=1e-9)
    by_hand = ns["imagined"] - ns["basic"][12]
    assert by_hand == pytest.approx(ns["ph_perk"].att_by_period[-1], abs=1e-9)


def test_price_numbers_in_prose(executed, prose):
    ns, _ = executed
    truth = ns["true_price"][ns["after"]].mean()
    did, ph = ns["standard_did"](ns["price"]), ns["ph_price"]
    p_value = ns["trend_check"](ns["price"])
    assert (
        f"a warning for standard DiD (p = {p_value:.3f}), "
        f"none for `ph` (p = {ph.pretest.p_value:.3f})" in prose
    )
    assert did.conf_int[1] < 0 < truth  # the wrong sign, with confidence
    assert f"**reduced** cancellations by {-100 * did.att:.1f} points" in prose
    low, high = ph.conf_int
    assert 0 < low < truth < high
    assert (
        f"**{points(ph.att)} points**, with an interval from {points(low)} to {points(high)} "
        f"that contains the true {points(truth)}" in prose
    )
    assert not ph.pretest.reject

    last = ns["month_12"]
    assert f"about **{10_000 * last['att']:.0f}** of 10,000 Basic sign-ups" in prose
    assert last["att"] == ph.to_dataframe().query("period == 12")["att"].item()
    assert f"about {round(1000 * last['att']) * 10} more had cancelled" in prose
    ends = [round(1000 * last[f"conf_int_{end}"]) * 10 for end in ("lower", "upper")]
    assert f"The plausible range is {ends[0]} to {ends[1]}" in prose


def test_where_it_goes_wrong_in_prose(executed, prose):
    ns, _ = executed
    cd, signup, late = ns["perk_fits"]["cd"], ns["ph_from_signup"], ns["late_window"]
    assert cd.conf_int[1] < 0
    assert f"the false win is back: {points(cd.att)} points" in prose
    assert signup.conf_int[1] < 0 and signup.pretest.reject
    assert f"The estimate is now {points(signup.att)} points" in prose
    first_ratio = ns["monthly_rates"](ns["perk_from_signup"])["ratio"].iloc[0]
    assert f"its ratio is {first_ratio:.2f} instead of about 1.5" in prose
    good_start = ns["duration_did"](ns["perk"], pre_periods=[4, 5])
    assert f"({points(good_start.att)} instead of {points(ns['ph_perk'].att)} points)" in prose
    assert late.conf_int[1] < 0 and late.pretest.reject
    assert f"from {points(signup.att)} to {points(late.att)} points" in prose
    # the fitted ratio averages the rates added up since the start, not the monthly ones
    shares = ns["perk_from_signup"].groupby(["treated", "month"])["cancelled"].mean()
    added_up = -np.log(1 - shares.unstack("treated")).loc[[4, 5]]
    assert late.coefficient == pytest.approx((added_up[1] / added_up[0]).mean(), rel=1e-9)
    assert f"the fitted ratio is {late.coefficient:.2f} instead of 1.5" in prose
    # the window does not change what the pretest looks at
    assert list(late.pretest.periods) == list(signup.pretest.periods) == [1, 2, 3, 4]

    # Standard DiD from sign-up is right by accident, in the population as well.
    gap = ns["share_left"](ns["premium_rate"]) - ns["share_left"](ns["basic_rate"])
    assert abs(gap[6:].mean() - gap[:6].mean()) < 0.001
    from_signup = ns["standard_did"](ns["perk_from_signup"])
    assert abs(from_signup.att) < 0.0005
    assert ns["trend_check"](ns["perk_from_signup"]) < 0.001
    moved = ns["signup_gap"][5] - ns["signup_gap"][0]
    assert f"the gap moved by {100 * moved:.1f} points" in prose
    monthly = ns["monthly_did"](ns["perk_from_signup"]).loc[12, "att"]
    assert f"a false effect of {points(monthly)} points in month 12" in prose
    from_month_1 = ns["standard_did"](ns["perk"]).att
    assert f"goes from {points(from_month_1)} to 0.0 because one month was added" in prose


# --------------------------------------------------------------------------- #
# The repeated simulation
# --------------------------------------------------------------------------- #
def test_simulation_prose_matches_the_committed_table(committed_table, prose):
    perk, price, service, small = committed_table.values()
    large = [perk, price, service]
    assert all(row["DiD covers"] == 0 for row in large)
    assert f"a win for the perk ({perk['DiD']:.1f} instead of 0)" in prose
    assert f"around ({price['DiD']:.1f} instead of {price['truth']:+.1f})" in prose
    assert f"better service ({service['DiD']:+.1f} instead of {service['truth']:.1f})" in prose
    assert all(abs(row["ph"] - row["truth"]) <= 0.15 for row in committed_table.values())

    def spread(column, rows):
        values = [row[column] for row in rows]
        return f"{min(values):.0f}% to {max(values):.0f}%"

    covers = [row["ph covers"] for row in committed_table.values()]
    assert (
        f"contain the truth in {spread('ph covers', committed_table.values())} of the samples, "
        f"{np.mean(covers):.0f}% overall" in prose
    )
    assert f"the trend check warns in {spread('trend alarm', large)} of the samples" in prose
    assert f"wrong method `cd` in {spread('cd rejected', large)}" in prose
    assert small["trend alarm"] == small["cd rejected"]
    assert f"each of them warns in only {small['trend alarm']:.0f}%" in prose
    assert f"useless perk in {small['DiD signif']:.0f}% of those samples" in prose


def test_trend_check_is_the_joint_test_of_the_event_study(executed):
    ns, _ = executed
    results = ns["by_month"]
    gaps, cov = results.att[:4], results.vcov[:4, :4]
    assert list(results.vcov_index[:4]) == [1, 2, 3, 4]
    wald = gaps @ np.linalg.solve(cov, gaps)
    assert ns["trend_check"](ns["perk"]) == pytest.approx(chi2.sf(wald, 4), rel=0.01)


def test_small_simulation_has_the_same_errors(executed):
    namespace = dict(executed[0])
    run(simulation_cell()[0].replace(SIMULATION, "N_SAMPLES = 8"), namespace)
    table = namespace["repeated"]
    table = table.drop(index="Perk, 1,000 per plan")
    assert (table["DiD covers"] == 0).all()
    # The SE of one DurationDiD estimate is at most 0.6 points here, so 0.2 for a mean of 8.
    assert ((table["ph"] - table["truth"]).abs() < 0.9).all()
    assert (table["DiD"] - table["truth"]).abs().min() > 2


@pytest.mark.slow
def test_full_simulation_prints_what_is_committed(executed):
    source, outputs = simulation_cell()
    assert_same_output(run(source, dict(executed[0])), printed(outputs))
