"""Canonical-dataset regression guards for BusinessReport / DiagnosticReport.

Closes BR/DR foundation gap #4 (real-dataset validation): the risk was
that BR/DR's prose could silently diverge from canonical interpretations
of applied work without synthetic-DGP tests catching it. These tests
run BR on four canonical fits and assert direction / verdict / tier
properties that should hold regardless of small data-aggregation
differences between the bundled dataset and the published author
sample.

Assertions are property-level, not exact-match:
- Sign of the point estimate.
- Whether the CI includes zero.
- Pre-trends verdict bin (``no_detected_violation`` vs
  ``clear_violation``).
- HonestDiD sensitivity tier (robust vs fragile, via ``breakdown_M``).
- Cross-estimator consistency (CS and SA produce the same direction
  and verdict on the same data).

These tests use the ``_construct_*`` fallback data from
``diff_diff.datasets`` to avoid network dependency in CI. The
construction targets match the published summary statistics, so
canonical-direction / canonical-verdict properties hold.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from diff_diff import (
    BusinessReport,
    CallawaySantAnna,
    DifferenceInDifferences,
    HonestDiD,
    SunAbraham,
)
from diff_diff.datasets import (
    _construct_card_krueger_data,
    _construct_castle_doctrine_data,
    _construct_mpdta_data,
)


@pytest.fixture(scope="module")
def card_krueger_long():
    """Card-Krueger dataset reshaped wide -> long for DiD fitting."""
    warnings.filterwarnings("ignore")
    ck = _construct_card_krueger_data()
    ck_long = ck.melt(
        id_vars=["store_id", "state", "treated"],
        value_vars=["emp_pre", "emp_post"],
        var_name="period",
        value_name="employment",
    )
    ck_long["post"] = (ck_long["period"] == "emp_post").astype(int)
    return ck_long


@pytest.fixture(scope="module")
def mpdta_panel():
    """Callaway-Sant'Anna benchmark (mpdta) as constructed by the fallback."""
    warnings.filterwarnings("ignore")
    return _construct_mpdta_data()


@pytest.fixture(scope="module")
def castle_panel():
    """Cheng-Hoekstra Castle Doctrine dataset as constructed by the fallback."""
    warnings.filterwarnings("ignore")
    return _construct_castle_doctrine_data()


class TestCardKruegerCanonicalDirection:
    """Card & Krueger (1994): NJ minimum-wage increase vs PA control.

    Canonical finding: no significant disemployment effect; published
    ATT is positive (~+0.59 FTE per store) but the CI includes zero.
    """

    def test_no_significant_disemployment(self, card_krueger_long):
        did = DifferenceInDifferences().fit(
            card_krueger_long,
            outcome="employment",
            treatment="treated",
            post="post",
        )
        br = BusinessReport(
            did,
            outcome_label="FTE employment",
            outcome_unit="FTE",
            treatment_label="the NJ minimum-wage increase",
            outcome_direction="higher_is_better",
            auto_diagnostics=False,
        )
        h = br.to_dict()["headline"]
        # Canonical: positive sign (no disemployment, if anything a
        # small positive lift).
        assert h["sign"] == "positive", (
            f"Card-Krueger canonical finding is a positive ATT; got "
            f"sign={h['sign']!r}, effect={h['effect']!r}"
        )
        # Canonical: CI includes zero -> not statistically significant.
        assert h["ci_lower"] < 0 < h["ci_upper"], (
            f"Card-Krueger canonical finding is CI includes zero; got "
            f"[{h['ci_lower']}, {h['ci_upper']}]"
        )
        assert h["is_significant"] is False
        # BR prose must name this in stakeholder-readable language.
        summary = br.summary().lower()
        assert "consistent with no effect" in summary, (
            f"BR summary must report 'consistent with no effect' on "
            f"Card-Krueger. Got: {summary!r}"
        )

    def test_treatment_label_abbreviation_preserved(self, card_krueger_long):
        """The ``NJ`` abbreviation in the treatment label must survive
        BR's sentence capitalization (regression for the
        ``str.capitalize()`` bug surfaced by this dataset).
        """
        did = DifferenceInDifferences().fit(
            card_krueger_long,
            outcome="employment",
            treatment="treated",
            post="post",
        )
        br = BusinessReport(
            did,
            outcome_label="FTE employment",
            treatment_label="the NJ minimum-wage increase",
            auto_diagnostics=False,
        )
        assert "The NJ minimum-wage increase" in br.headline()


class TestMpdtaCanonicalDirection:
    """Callaway-Sant'Anna benchmark (mpdta): staggered minimum-wage
    increases, log employment outcome.

    Canonical finding: aggregate ATT is negative; pre-trends do not
    reject parallel trends; under HonestDiD the average effect loses
    significance for violations smaller than the largest pre-period change
    (R ``HonestDiD`` agrees on the same coefficients and covariance).
    """

    def test_negative_att_moderate_sensitivity_clean_pretrends(self, mpdta_panel):
        cs = CallawaySantAnna(base_period="universal").fit(
            mpdta_panel,
            outcome="lemp",
            unit="countyreal",
            time="year",
            first_treat="first_treat",
        )
        br = BusinessReport(
            cs,
            outcome_label="Log employment",
            outcome_unit="log_points",
            treatment_label="the state-level minimum wage increase",
            outcome_direction="higher_is_better",
            data=mpdta_panel,
            outcome="lemp",
            unit="countyreal",
            time="year",
            first_treat="first_treat",
        )
        d = br.to_dict()
        h = d["headline"]
        # Canonical direction: ATT on log employment is negative.
        assert (
            h["sign"] == "negative"
        ), f"mpdta canonical finding is negative ATT; got sign={h['sign']!r}"
        # HonestDiD: the result survives violations half as large as the
        # largest pre-period change, but not as large as that change.
        # It is about the average over event times, not the headline ATT.
        assert h["breakdown_M"] is None and d["sensitivity"]["target_is_headline"] is False
        bkd = d["sensitivity"]["breakdown_M"]
        assert (
            isinstance(bkd, (int, float)) and 0.5 < bkd < 1.0
        ), f"mpdta loses significance between M = 0.5 and M = 1; got breakdown_M={bkd!r}"
        # Canonical pre-trends: do not reject PT.
        pt = d["pre_trends"]
        assert pt.get("verdict") == "no_detected_violation", (
            f"mpdta canonical finding is clean pre-trends "
            f"(no_detected_violation); got verdict={pt.get('verdict')!r}"
        )


class TestCastleDoctrineCanonicalDirection:
    """Cheng & Hoekstra (2013): Castle Doctrine / Stand Your Ground
    laws staggered across U.S. states.

    Canonical finding: ~8% INCREASE in homicide rates (no deterrent
    effect; if anything, escalation). HonestDiD sensitivity is
    fragile for the average effect over event times 0 to 4. Event time 5
    rests on one state (Florida), has no standard error and is not in the
    bounds, so they say nothing about the headline ATT, which uses it. The first two pre-periods rest on cohorts of
    one state each and have no standard error. The pre-trend check leaves
    them out, names them, and finds nothing in the others, which have 2 or more
    states each.
    """

    def test_cs_positive_att_pretrends_without_lone_states_fragile_sensitivity(self, castle_panel):
        cs = CallawaySantAnna(base_period="universal", control_group="never_treated").fit(
            castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        br = BusinessReport(
            cs,
            outcome_label="Homicide rate (per 100k)",
            treatment_label="Castle Doctrine law adoption",
            outcome_direction="lower_is_better",
            data=castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        d = br.to_dict()
        h = d["headline"]
        # Canonical direction: homicides went UP (positive ATT).
        assert h["sign"] == "positive", (
            f"Castle Doctrine canonical finding is positive ATT (homicide "
            f"escalation); got sign={h['sign']!r}"
        )
        pt = d["pre_trends"]
        # Was "inconclusive": one-state cohorts no longer decide about the other pre-periods.
        assert pt["verdict"] == "no_detected_violation" and not pt["n_dropped_undefined"]
        assert [row["period"] for row in pt["periods_left_out"]] == [-10, -9]
        assert "can hardly detect a violation" in br.summary()
        assert np.isfinite(cs.se)
        # HonestDiD flags fragility of the event times it covers, not of the headline.
        sens = d["sensitivity"]
        assert sens.get("status") == "computed"
        bkd = sens.get("breakdown_M")
        assert isinstance(bkd, (int, float)) and bkd < 0.5, (
            f"Castle Doctrine canonical finding is fragile sensitivity "
            f"(breakdown_M < 0.5); got breakdown_M={bkd!r}"
        )
        assert sens["event_times_used"] == [0, 1, 2, 3, 4]
        assert sens["event_times_left_out"] == [5]
        assert h["breakdown_M"] is None
        assert "HonestDiD keeps event times 0, 1, 2, 3 and 4 for its analysis" in br.summary()

    def test_treatment_label_proper_noun_preserved(self, castle_panel):
        """ "Castle Doctrine" must survive BR's sentence capitalization
        (regression for the ``str.capitalize()`` bug surfaced by this
        dataset).
        """
        cs = CallawaySantAnna(base_period="universal", control_group="never_treated").fit(
            castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        br = BusinessReport(
            cs,
            outcome_label="Homicide rate (per 100k)",
            treatment_label="Castle Doctrine law adoption",
            outcome_direction="lower_is_better",
            auto_diagnostics=False,
        )
        assert "Castle Doctrine law adoption" in br.headline()

    def test_breakdown_m_below_grid_uses_smallest_m_evaluated_wording(self, castle_panel):
        """Castle Doctrine's breakdown value (about 0.15) lies below
        the default HonestDiD grid, which starts at M=0.5: every grid
        point has the robust CI including zero, so the
        smallest-M-evaluated wording is semantically accurate here. BR's summary must say ``smallest
        M evaluated on the sensitivity grid (M = 0.5)`` and must not
        quote the degenerate ``0x`` multiplier.
        """
        cs = CallawaySantAnna(base_period="universal", control_group="never_treated").fit(
            castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        br = BusinessReport(
            cs,
            outcome_label="Homicide rate (per 100k)",
            treatment_label="Castle Doctrine law adoption",
            outcome_direction="lower_is_better",
            data=castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        summary = br.summary()
        bkd = br.to_dict()["sensitivity"]["breakdown_M"]
        # The effect is significant at M=0, so the value is not 0 although
        # no grid point is robust; it matches the direct search.
        assert isinstance(bkd, (int, float)) and 0 < bkd < 0.5
        direct = HonestDiD().breakdown_value(cs.aggregate("event_study"), tol=1e-6)
        assert bkd == pytest.approx(direct, abs=1e-5)
        # Must not render the degenerate ``0x`` multiplier.
        assert "0x the pre-period variation" not in summary, (
            f"Summary must not quote ``0x`` multiplier on edge-case " f"breakdown. Got: {summary!r}"
        )
        # Must name the smallest evaluated grid point (0.5 for the
        # default grid).
        assert "smallest M evaluated on the sensitivity grid" in summary
        assert "M = 0.5" in summary


class TestCastleDoctrineCrossEstimatorConsistency:
    """Running the same Castle Doctrine dataset through CS and SA must
    agree on the direction and both caution the PT verdict. SA is a natural
    cross-check on the CS finding.
    """

    def test_sa_agrees_with_cs_on_direction_and_pt_caution(self, castle_panel):
        cs = CallawaySantAnna(base_period="universal", control_group="never_treated").fit(
            castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        sa = SunAbraham().fit(
            castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        br_cs = BusinessReport(
            cs,
            outcome_label="Homicide rate",
            treatment_label="Castle Doctrine law adoption",
            outcome_direction="lower_is_better",
            data=castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        br_sa = BusinessReport(
            sa,
            outcome_label="Homicide rate",
            treatment_label="Castle Doctrine law adoption",
            outcome_direction="lower_is_better",
            data=castle_panel,
            outcome="homicide_rate",
            unit="state",
            time="year",
            first_treat="first_treat",
        )
        # Direction must agree: both positive (homicides up).
        assert br_cs.to_dict()["headline"]["sign"] == br_sa.to_dict()["headline"]["sign"]
        assert br_cs.to_dict()["headline"]["sign"] == "positive"
        # One state stands behind the thinnest pre-period. Both withhold its standard
        # error, and the pre-trend check leaves that period out. CS also withholds an event time over several
        # cohorts of one state each.
        rows = sa.event_study_effects
        treated = castle_panel[castle_panel["first_treat"] > 0]
        states = treated.groupby(treated["year"] - treated["first_treat"])["state"].nunique()
        withheld = {e for e, row in rows.items() if np.isnan(row["se"])}
        assert withheld == {e for e in rows if states[e] == 1}
        assert len([e for e in withheld if e < 0]) == 1
        events = cs.aggregate("event_study")
        no_se = np.isnan(events.se) & ~events.is_reference
        sizes = treated.groupby("first_treat")["state"].nunique()
        cohorts_at = treated.groupby(treated["year"] - treated["first_treat"])["first_treat"]
        single = {e for e, g in cohorts_at if (sizes[g.unique()] == 1).all()}
        assert set(events.event_time[no_se]) == single > withheld
        assert np.isfinite(sa.se) and np.isfinite(cs.se)
        for report, left_out in ((br_cs, [-10, -9]), (br_sa, [-10])):
            pt = report.to_dict()["pre_trends"]
            assert pt["verdict"] == "no_detected_violation"
            assert [row["period"] for row in pt["periods_left_out"]] == left_out
            assert "can hardly detect a violation" in report.summary()
