#!/usr/bin/env python3
"""Generate the LinkedIn carousel PDF for ``DurationDiD``.

Same page format, sidebar, footer and type floors as
``generate_bad_controls_carousel.py`` (body >= 16pt, captions >= 13pt, code >= 15pt).

Look: ink and slate on a pale blue background. BLUE is the one accent, as for
``DurationDiD`` in tutorial 39. (Not red or pink: readers take those as "wrong".) It
marks the customers who are still subscribed, and ``DurationDiD``, which works with
the remaining customers. It also highlights the changed plan (slide 2) and the
shrinking difference (slide 3). Standard DiD is always gray. The truth is a dashed ink line.
Basic is a solid ink line, Premium a slate one. One dark slide: the code (slide 9).

Slides:

1.  Cover: did the price increase cost us customers? Introduces the estimator.
2.  Setup: Basic is changed after month 5, Premium is not.
3.  Problem: shares cancelled converge even if Basic never changed.
4.  Method: compare how fast the remaining customers cancel.
5.  Math: three steps, proportional hazards (``ph``).
6.  Results: standard DiD and DurationDiD on two changes with a known true effect.
7.  Assumptions: what each method assumes, and whether it held before the change.
    Only ``ph`` is shown; the ``cd`` option is left to the tutorial (user feedback).
8.  When to use DurationDiD.
9.  Code.
10. Tutorial 39 and ``pip install diff-diff``.

Copy rules (user decisions, December 2026):

- Headlines are full sentences that a person would say. No paired fragments, no
  "gap" as a stock word, no hype, hyphens instead of em dashes.
- The deck introduces the estimator but does not call it new: it shipped in 3.12.0.
- Premium is used to ESTIMATE the counterfactual. It is not the counterfactual:
  Basic customers cancel faster even without a change.
- A rejected parallel trends test counts against standard DiD's assumption, not
  against DurationDiD's, which is about rates and has its own test (slide 7).

Claim discipline (enforced by ``tests/test_duration_did_carousel_claims.py``):

- Every customer number is on the committed surface of
  ``docs/tutorials/39_duration_did.ipynb``. The data are simulated, and every slide
  with numbers from it says so.
- Method claims come from the paper (Deaner and Ku 2026, arXiv:2405.05220v2, a
  working paper): shares converge without any effect and standard DiD misreads that
  (pp. 2, 8); constant ratio of rates (Eq. 2.4); the three steps (Eq. 2.7, 2.15 to
  2.17); the target (p. 6); Assumptions 1 and 2 (p. 6); testing the assumption
  before the change (pp. 22-23).
- Slide 5's average over months 2 to 5 is the library's default, stated as a footnote.
- The deck makes no claim about interval accuracy: the paper has no formal theorem.

Run with::

    python carousel/generate_duration_did_carousel.py

Produces ``carousel/diff-diff-duration-did-carousel.pdf``. Requires ``fpdf2``,
``Pillow`` and ``matplotlib`` (carousel-only dependencies).
"""

import os
import re
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fpdf import FPDF  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stixsans"

WIDTH = 270  # mm, 4:5 portrait like the other decks
HEIGHT = 337.5  # mm
TOTAL_SLIDES = 10

_PYPROJECT = Path(__file__).parent.parent / "pyproject.toml"
_m = re.search(r'^version\s*=\s*"([^"]+)"', _PYPROJECT.read_text(encoding="utf-8"), re.MULTILINE)
if _m is None:
    raise RuntimeError(f"could not parse project version from {_PYPROJECT}")
VERSION_LABEL = "v" + _m.group(1)

INK = (24, 28, 40)
SLATE = (71, 85, 105)
BLUE = (29, 99, 216)
SKY = (125, 200, 255)  # blue on the dark slide
PALE = (234, 243, 255)
GRAY = (100, 100, 112)
LIGHT_GRAY = (168, 165, 175)
WHITE = (255, 255, 255)
SHADOW = (212, 220, 231)
DARK_END = (12, 38, 82)
PANEL = (17, 19, 30)

INK_HEX = "#181c28"
SLATE_HEX = "#64748b"
BLUE_HEX = "#1d63d8"
DID_GRAY_HEX = "#78716c"
RULE_HEX = "#ccd3dd"

# -------------------------------------------------------------------------
# Numbers from the committed tutorial (docs/tutorials/39_duration_did.ipynb, seed 39).
# Never edit one by hand: the claims test finds each on the notebook surface.
# -------------------------------------------------------------------------
N_PER_PLAN = 10_000
LAST_BEFORE = 5
LAST_MONTH = 12
PRICE_FACTOR = 1.3

# True shares WITHOUT any change, months 1 to 12 (percent)
BASIC_CANCELLED = (39.3, 54.7, 64.1, 70.5, 75.2, 78.7, 81.6, 83.9, 85.9, 87.6, 89.0, 90.3)
PREMIUM_CANCELLED = (22.1, 35.9, 45.1, 51.9, 57.1, 61.3, 64.8, 67.8, 70.5, 72.9, 75.1, 77.0)
BASIC_LEFT_5 = 24.8
BASIC_LEFT_12 = 9.7

# Perk sample: rate of Basic divided by rate of Premium, months 2 to 5
MONTHLY_RATIOS = (1.519, 1.488, 1.615, 1.492)
RATIO_C = 1.5209
EXPECTED_LEFT_12 = 0.0959
OBSERVED_LEFT_12 = 0.1019

# (estimate, low, high) in points, average of months 6 to 12
PERK_TRUTH = 0.0
PERK_DID = (-3.0, -3.9, -2.2)
PERK_PH = (-0.4, -1.2, 0.4)
PRICE_TRUTH = 2.0
PRICE_DID = (-1.3, -2.2, -0.4)
PRICE_PH = (1.8, 1.0, 2.5)

EXTRA_12 = (222, 138, 306)
EXTRA_12_TRUTH = 238

# Tests on the months before the perk
P_TREND = 0.001
P_PH = 0.861

CODE = """\
from diff_diff import DurationDiD

results = DurationDiD(
    method="ph",         # constant ratio of rates
    n_bootstrap=999,
    seed=39,
).fit(
    price,               # months 1 to 12
    outcome="cancelled",
    unit="customer",
    time="month",
    treatment="treated",
    last_pre_period=5,   # last month before the change
)
print(results.summary())"""

TUTORIAL_URL = "diff-diff.readthedocs.io/en/latest/tutorials/39_duration_did.html"


class DurationDiDCarouselPDF(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format=(WIDTH, HEIGHT))
        self.set_auto_page_break(False)
        self._temp_files = []

    def cleanup(self):
        for f in self._temp_files:
            try:
                os.unlink(f)
            except OSError:
                pass

    # ----------------------------------------------------------------- page frame
    def _start(self, number, dark=False):
        self.add_page()
        start, end = (INK, DARK_END) if dark else (PALE, WHITE)
        steps = 50
        for i in range(steps):
            share = i / steps
            self.set_fill_color(*(int(a + (b - a) * share) for a, b in zip(start, end)))
            self.rect(0, i * HEIGHT / steps, WIDTH, HEIGHT / steps + 1, "F")

        top, bottom, x = 45, 275, 14
        self.set_draw_color(*(LIGHT_GRAY if dark else INK))
        self.set_line_width(0.6)
        self.line(x, top, x, bottom)
        tick = top + (number - 1) / (TOTAL_SLIDES - 1) * (bottom - top)
        self.set_draw_color(*(SKY if dark else BLUE))
        self.set_line_width(1.2)
        self.line(x - 4, tick, x + 7, tick)

        self.set_font("Helvetica", "B", 12)
        name = "diff-diff "
        name_w, version_w = self.get_string_width(name), self.get_string_width(VERSION_LABEL)
        self.set_xy((WIDTH - name_w - version_w) / 2, HEIGHT - 18)
        self.set_text_color(*(LIGHT_GRAY if dark else GRAY))
        self.cell(name_w, 10, name)
        self.set_text_color(*(SKY if dark else BLUE))
        self.cell(version_w, 10, VERSION_LABEL)

    def _logo(self, y, size=30):
        self.set_font("Helvetica", "B", size)
        self.set_xy(0, y)
        self.set_text_color(*INK)
        self.cell(WIDTH / 2 - 5, 10, "diff", align="R")
        self.set_text_color(*BLUE)
        self.cell(10, 10, "-", align="C")
        self.set_text_color(*INK)
        self.cell(WIDTH / 2 - 5, 10, "diff", align="L")

    # ----------------------------------------------------------------- text
    def _headline(self, y, lines, size=38, color=INK):
        for line in lines:
            self.set_font("Helvetica", "B", size)
            if self.get_string_width(line) > WIDTH - 50:
                raise ValueError(f"headline line too wide: {line!r}")
            self.set_xy(0, y)
            self.set_text_color(*color)
            self.cell(WIDTH, size * 0.42, line, align="C")
            y += size * 0.45
        return y

    def _body(self, y, text, size=19, color=INK, bold=False, margin=34, align="C"):
        self.set_font("Helvetica", "B" if bold else "", size)
        self.set_text_color(*color)
        self.set_xy(margin, y)
        self.multi_cell(WIDTH - 2 * margin, size * 0.5, text, align=align)
        return self.get_y()

    def _note(self, y, text):
        return self._body(y, text, size=14, color=GRAY)

    # ----------------------------------------------------------------- figures
    def _place(self, fig, y, w):
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        self._temp_files.append(path)
        fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True)
        plt.close(fig)
        with PILImage.open(path) as img:
            h = w * img.size[1] / img.size[0]
        self.image(path, (WIDTH - w) / 2 + 3, y, w)
        return y + h

    @staticmethod
    def _clean(ax, keep=("bottom",)):
        for side, spine in ax.spines.items():
            spine.set_visible(side in keep)
            spine.set_color(RULE_HEX)
        ax.tick_params(length=0, labelsize=15, colors=INK_HEX)

    # ----------------------------------------------------------------- slides
    def slide_01_cover(self):
        self._start(1)
        self._logo(24)
        self._headline(52, ["Did the price increase", "cost us customers?"], size=48)

        side, pitch = 7.0, 9.2
        block = 10 * pitch - (pitch - side)
        for left_x, month, left in (
            (WIDTH / 2 - block - 11, LAST_BEFORE, round(BASIC_LEFT_5)),
            (WIDTH / 2 + 11, LAST_MONTH, round(BASIC_LEFT_12)),
        ):
            for k in range(100):
                x, y = left_x + (k % 10) * pitch, 112 + (k // 10) * pitch
                here = k < left
                self.set_fill_color(*(BLUE if here else WHITE))
                self.set_draw_color(*(BLUE if here else LIGHT_GRAY))
                self.set_line_width(0.4)
                self.ellipse(x, y, side, side, "DF")
            self.set_xy(left_x, 206)
            self.set_font("Helvetica", "B", 19)
            self.set_text_color(*INK)
            self.cell(block, 9, f"Month {month}: {left} still here", align="C")
        self._note(219, "Of 100 Basic sign-ups, with no change to the plan. Simulated data.")

        self._body(
            238,
            "Introducing DurationDiD, the diff-diff estimator for outcomes that "
            "happen only once, such as a cancellation.",
            size=21,
            bold=True,
            margin=26,
        )
        self._body(270, "Based on Deaner and Ku (2026).", size=18, color=GRAY)

    def slide_02_setup(self):
        self._start(2)
        y = self._headline(44, ["We compare Basic customers", "with Premium customers"], size=42)
        self._body(
            y + 9,
            "A meal-kit company changes its Basic plan after month 5. Premium stays the same.",
            size=21,
        )

        fig, ax = plt.subplots(figsize=(10, 4.0))
        for row, before, after, label in (
            (1.45, INK_HEX, BLUE_HEX, "Basic"),
            (0, SLATE_HEX, SLATE_HEX, "Premium"),
        ):
            ax.add_patch(Rectangle((0.5, row), LAST_BEFORE, 0.8, color=before, linewidth=0))
            ax.add_patch(
                Rectangle(
                    (LAST_BEFORE + 0.5, row),
                    LAST_MONTH - LAST_BEFORE,
                    0.8,
                    color=after,
                    linewidth=0,
                )
            )
            ax.text(0.2, row + 0.4, label, fontsize=21, weight="bold", ha="right", va="center")
        for x, row, text in (
            (3, 1.85, "old plan"),
            (9, 1.85, "changed plan"),
            (6.5, 0.4, "no change"),
        ):
            ax.text(
                x, row, text, color="white", fontsize=20, weight="bold", ha="center", va="center"
            )
        for m in range(1, LAST_MONTH + 1):
            ax.text(m, -0.3, str(m), fontsize=16, ha="center", va="top")
        ax.text(6.5, -0.8, "Months since sign-up", fontsize=17, ha="center", va="top")
        ax.set_xlim(-2.1, 12.6)
        ax.set_ylim(-1.2, 2.4)
        ax.axis("off")
        y = self._place(fig, 126, 216)

        self._body(
            y + 13,
            "We can't see what Basic customers would have done without the change, "
            "so we use Premium to estimate it.",
            size=21,
            bold=True,
        )
        self._note(278, f"Simulated data, {N_PER_PLAN:,} customers per plan, followed to month 12.")

    def slide_03_problem(self):
        self._start(3)
        y = self._headline(
            40, ["Standard DiD has trouble when", "customers can cancel only once"], size=39
        )
        b5, p5 = BASIC_CANCELLED[LAST_BEFORE - 1], PREMIUM_CANCELLED[LAST_BEFORE - 1]
        b12, p12 = BASIC_CANCELLED[-1], PREMIUM_CANCELLED[-1]
        self._body(
            y + 7,
            "Suppose Basic had never changed. Most of its customers cancel early, "
            "so few are left to cancel later, and Premium catches up.",
        )

        fig, ax = plt.subplots(figsize=(10, 5.5))
        months = np.arange(1, LAST_MONTH + 1)
        ax.plot(months, BASIC_CANCELLED, color=INK_HEX, linewidth=4)
        ax.plot(months, PREMIUM_CANCELLED, color=SLATE_HEX, linewidth=4)
        for m, basic, premium in ((LAST_BEFORE, b5, p5), (LAST_MONTH, b12, p12)):
            ax.plot([m, m], [premium, basic], color=BLUE_HEX, linewidth=3, marker="o", ms=9)
            label_y = 69 if m == LAST_BEFORE else (basic + premium) / 2
            ax.text(
                m + 0.2,
                label_y,
                f"{basic - premium:.0f} points",
                fontsize=19,
                weight="bold",
                color=BLUE_HEX,
                va="center",
            )
            ax.text(m, basic + 2.5, f"{basic:.0f}%", fontsize=17, ha="center", va="bottom")
            ax.text(
                m,
                premium - 3,
                f"{premium:.0f}%",
                fontsize=17,
                ha="center",
                va="top",
                color=SLATE_HEX,
            )
        ax.text(2.0, 60, "Basic", fontsize=20, weight="bold", ha="right")
        ax.text(2.4, 32, "Premium", fontsize=20, weight="bold", color=SLATE_HEX)
        ax.set_ylim(0, 102)
        ax.set_xlim(0.7, 14.1)
        ax.set_xticks(months)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Months since sign-up", fontsize=16, color=INK_HEX)
        ax.set_title("Customers who have cancelled", fontsize=17, loc="left", color=INK_HEX)
        self._clean(ax)
        y = self._place(fig, 115, 220)

        self._body(
            y + 6,
            "Standard DiD expects the difference to stay at 18 points. "
            "It would count the drop to 13 points as an effect.",
            bold=True,
        )
        self._note(285, "Simulated data. See Deaner and Ku (2026), pages 2 and 8.")

    def slide_04_method(self):
        self._start(4)
        y = self._headline(
            40, ["DurationDiD compares", "how fast the remaining", "customers cancel"], size=42
        )
        self._body(
            y + 7,
            "In months 2 to 5, Basic customers cancelled about 1.5 times as fast as "
            "Premium customers.",
        )

        fig, ax = plt.subplots(figsize=(10, 4.9))
        ax.plot([1.6, 5.5], [RATIO_C] * 2, color=BLUE_HEX, linewidth=2.5)
        ax.plot([5.5, 12.4], [RATIO_C] * 2, color=BLUE_HEX, linewidth=2.5, linestyle=(0, (4, 3)))
        for m, ratio in zip(range(2, LAST_BEFORE + 1), MONTHLY_RATIOS):
            ax.plot(m, ratio, "o", color=BLUE_HEX, markersize=15)
            ax.text(m, ratio + 0.13, f"{ratio:.2f}", fontsize=18, weight="bold", ha="center")
        ax.axvline(5.5, ymax=0.93, color=INK_HEX, linewidth=1.5)
        ax.text(5.65, 0.2, "change", fontsize=17, va="center")
        ax.text(
            9,
            RATIO_C + 0.1,
            "assumed to continue\nif nothing had changed",
            fontsize=18,
            color=BLUE_HEX,
            ha="center",
            va="bottom",
        )
        ax.axhline(1, color=SLATE_HEX, linewidth=1.5)
        ax.text(
            12.4,
            0.94,
            "1 = same rate as Premium",
            fontsize=16,
            color=SLATE_HEX,
            ha="right",
            va="top",
        )
        ax.set_ylim(0, 2.3)
        ax.set_xlim(1.4, 12.6)
        ax.set_xticks(range(2, LAST_MONTH + 1))
        ax.set_yticks([0, 1, 2])
        ax.set_xlabel("Months since sign-up", fontsize=16, color=INK_HEX)
        ax.set_title(
            "Cancellation rate of Basic, divided by that of Premium",
            fontsize=17,
            loc="left",
            color=INK_HEX,
        )
        self._clean(ax)
        y = self._place(fig, 130, 220)

        self._body(
            y + 7,
            'With method="ph", DurationDiD assumes that without the change, this ratio would '
            "have stayed the same.",
            bold=True,
        )
        self._note(
            290,
            "We start after month 1, when a discounted first box led to extra cancellations. "
            "Simulated data. Deaner and Ku (2026), equation 2.4.",
        )

    def slide_05_math(self):
        self._start(5)
        self._headline(38, ["The math takes three steps"], size=42)
        self._note(62, "S(t) is the share of customers still subscribed in month t.")

        steps = (
            ("Add up the cancellation rate", r"$R(t) = -\log\, S(t)$", 0.52),
            (
                "Estimate the ratio before the change",
                r"$c = \dfrac{R_{Basic}(t) - R_{Basic}(1)}{R_{Premium}(t) - R_{Premium}(1)}$",
                1.0,
            ),
            (
                "Work out Basic without the change",
                r"$S^{0}_{Basic}(t) = S_{Basic}(1) \times "
                r"\left(\dfrac{S_{Premium}(t)}{S_{Premium}(1)}\right)^{c}$",
                1.0,
            ),
        )
        y = 80
        for i, (title, formula, height) in enumerate(steps, 1):
            box = 20 + 30 * height
            self.set_fill_color(*SHADOW)
            self.rect(36.4, y + 1.4, 204, box, "F")
            self.set_fill_color(*WHITE)
            self.rect(35, y, 204, box, "F")
            self.set_fill_color(*BLUE)
            self.rect(35, y, 3, box, "F")
            self.set_xy(46, y + 5)
            self.set_font("Helvetica", "B", 19)
            self.set_text_color(*BLUE)
            self.cell(10, 10, str(i))
            self.set_text_color(*INK)
            self.cell(170, 10, title)
            fig = plt.figure(figsize=(8.2, 1.35 * height))
            fig.text(0.5, 0.5, formula, fontsize=27, ha="center", va="center", color=INK_HEX)
            fd, path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            self._temp_files.append(path)
            fig.savefig(path, dpi=200, transparent=True)
            plt.close(fig)
            self.image(path, 48, y + 15, 178)
            y += box + 6

        self._body(y + 4, "The effect is this share minus the share observed.", size=20, bold=True)
        effect = round(100 * EXPECTED_LEFT_12, 1) - round(100 * OBSERVED_LEFT_12, 1)
        self._body(
            y + 18,
            f"Example: a loyalty perk, month 12. With c = {RATIO_C:.2f}, we expect "
            f"{100 * EXPECTED_LEFT_12:.1f}% to be left and observe "
            f"{100 * OBSERVED_LEFT_12:.1f}%. The effect is {effect:.1f} points.",
            size=17,
        )
        self._note(
            289,
            "c is averaged over months 2 to 5. Simulated data. Deaner and Ku (2026), Theorem 1.",
        )

    def slide_06_results(self):
        self._start(6)
        y = self._headline(
            40, ["We tested it on two changes", "where we know the true effect"], size=39
        )
        self._body(
            y + 7,
            "A loyalty perk that does nothing, and a price increase that makes customers "
            f"cancel at a {100 * (PRICE_FACTOR - 1):.0f}% higher rate.",
        )

        fig, ax = plt.subplots(figsize=(10, 5.7))
        panels = (
            ("Loyalty perk", PERK_TRUTH, PERK_DID, PERK_PH, 4.2),
            ("Price increase", PRICE_TRUTH, PRICE_DID, PRICE_PH, 0.6),
        )
        for title, truth, did, ph, base in panels:
            ax.text(-7.6, base + 2.35, title, fontsize=21, weight="bold")
            ax.plot(
                [truth] * 2,
                [base - 0.45, base + 1.95],
                color=INK_HEX,
                linewidth=2.5,
                linestyle=(0, (4, 3)),
            )
            ax.text(
                truth,
                base + 2.05,
                f"true effect {self._points(truth)}",
                fontsize=17,
                ha="center",
                va="bottom",
            )
            for row, label, (est, low, high), color in (
                (base + 1.25, "Standard DiD", did, DID_GRAY_HEX),
                (base + 0.1, "DurationDiD", ph, BLUE_HEX),
            ):
                ax.plot([low, high], [row, row], color=color, linewidth=5, solid_capstyle="round")
                ax.plot(est, row, "o", color=color, markersize=16)
                ax.text(
                    est,
                    row + 0.28,
                    self._points(est),
                    fontsize=19,
                    weight="bold",
                    color=color,
                    ha="right" if abs(est - truth) < 0.5 else "center",
                    va="bottom",
                )
                ax.text(-7.6, row, label, fontsize=19, color=color, va="center", weight="bold")
        ax.axhline(3.55, color=RULE_HEX, linewidth=1)
        ax.set_xlim(-7.7, 3.6)
        ax.set_ylim(-0.2, 7.2)
        ax.set_yticks([])
        ax.set_xticks([-4, -2, 0, 2], ["-4", "-2", "0", "+2"])
        self._clean(ax)
        y = self._place(fig, 106, 222)
        self._note(
            y + 2,
            "Effect on the share cancelled, in points, average of months 6 to 12, "
            "with 95% intervals.",
        )

        extra, low, high = EXTRA_12
        self._body(
            y + 23,
            f"By month 12, DurationDiD finds {extra} more cancellations per {N_PER_PLAN:,} "
            f"sign-ups after the price increase (95% interval {low} to {high}). "
            f"The true number is {EXTRA_12_TRUTH}.",
            size=18,
            margin=24,
        )
        self._note(290, f"Simulated data, {N_PER_PLAN:,} customers per plan in each case.")

    @staticmethod
    def _points(value):
        return "0" if value == 0 else f"{value:+.1f}"

    def slide_07_assumptions(self):
        self._start(7)
        y = self._headline(40, ["Check the months before", "the change first"], size=42)
        self._body(
            y + 7,
            "Both methods assume that something stays the same without the change. "
            "If it was already moving before, don't rely on the estimate.",
            margin=26,
        )

        cards = (
            (
                "Standard DiD",
                GRAY,
                "The difference between the plans in the share of customers who have "
                "cancelled stays the same.",
                "The difference was already moving",
                P_TREND,
                "So we should not rely on the -3.0 estimate.",
            ),
            (
                'DurationDiD (method="ph")',
                BLUE,
                f"Basic customers keep cancelling about {RATIO_C:.1f} times as fast as "
                "Premium customers.",
                "No sign that the ratio was moving",
                P_PH,
                "The check found no problem in these months.",
            ),
        )
        y = 114
        for name, color, assumes, finding, p, meaning in cards:
            self.set_fill_color(*SHADOW)
            self.rect(29.4, y + 1.4, 216, 74, "F")
            self.set_fill_color(*WHITE)
            self.rect(28, y, 216, 74, "F")
            self.set_fill_color(*color)
            self.rect(28, y, 3, 74, "F")
            self.set_xy(38, y + 6)
            self.set_font("Helvetica", "B", 22)
            self.set_text_color(*color)
            self.cell(190, 10, name)
            for label, text, row in (
                ("Assumes", assumes, 21),
                ("Before the perk", f"{finding} (p = {p:.3f}). {meaning}", 47),
            ):
                self.set_xy(38, y + row)
                self.set_font("Helvetica", "B", 16)
                self.set_text_color(*GRAY)
                self.cell(48, 8.5, label)
                self.set_xy(88, y + row)
                self.set_font("Helvetica", "", 17.5)
                self.set_text_color(*INK)
                self.multi_cell(150, 8.5, text, align="L")
            y += 81

        self._note(
            283,
            "A small p-value means that the data contradict the assumption. "
            "Loyalty perk example, simulated data. Deaner and Ku (2026), section 3.2.",
        )

    def slide_08_when(self):
        self._start(8)
        self._headline(44, ["When to use DurationDiD"], size=42)
        items = (
            (
                "The outcome happens once and is permanent.",
                "A customer cancels, a patient leaves hospital, somebody finds a job.",
            ),
            (
                "You have a treated group and a comparison group.",
                "The change must not affect the comparison group.",
            ),
            ("There is one start date.", "Nobody reacts to the change before it happens."),
            (
                "Everybody is followed to the end.",
                "You know for each month whether the customer has cancelled.",
            ),
        )
        y = 78
        for title, detail in items:
            self.set_fill_color(*BLUE)
            self.ellipse(38, y + 2.6, 5, 5, "F")
            self.set_xy(51, y)
            self.set_font("Helvetica", "B", 20)
            self.set_text_color(*INK)
            self.cell(185, 10, title)
            self.set_xy(51, y + 12)
            self.set_font("Helvetica", "", 17)
            self.set_text_color(*GRAY)
            self.cell(185, 9, detail)
            y += 35

        self.set_fill_color(*INK)
        self.rect(34, y + 5, 204, 42, "F")
        self._body(
            y + 15,
            "Choose the method and the first month of data before you look at the effect.",
            size=21,
            color=WHITE,
            bold=True,
            margin=46,
        )

    def slide_09_code(self):
        self._start(9, dark=True)
        self._headline(44, ["How to run it in Python"], size=42, color=WHITE)

        lines = CODE.split("\n")
        x, y, w, step = 27, 80, 224, 11.4
        self.set_fill_color(*PANEL)
        self.rect(x, y, w, len(lines) * step + 22, "F")
        self.set_font("Courier", "B", 17)
        char = self.get_string_width("M")
        token = re.compile(r'(#.*$|"[^"]*"|\b\d+\b)')
        for i, line in enumerate(lines):
            column = 0
            for part in token.split(line):
                if not part:
                    continue
                color = WHITE
                if part.startswith("#"):
                    color = LIGHT_GRAY
                elif token.fullmatch(part):
                    color = SKY
                self.set_xy(x + 9 + column * char, y + 11 + i * step)
                self.set_text_color(*color)
                self.cell(char * len(part), 10, part)
                column += len(part)

        self._body(
            y + len(lines) * step + 34,
            "The data have one row per customer and month. "
            "The cancelled column is 1 from the month the customer leaves.",
            size=18,
            color=WHITE,
        )

    def slide_10_close(self):
        self._start(10)
        self._logo(42)
        self._headline(82, ["The full example", "is in tutorial 39"], size=44)
        self._body(132, "It has the code and every customer number in these slides.", size=19)
        self.set_fill_color(*INK)
        self.rect((WIDTH - 160) / 2, 160, 160, 25, "F")
        self.set_xy(0, 167.5)
        self.set_font("Courier", "B", 22)
        self.set_text_color(*WHITE)
        self.cell(WIDTH, 10, "pip install diff-diff", align="C")
        self._body(207, TUTORIAL_URL, size=16, color=BLUE, bold=True, margin=20)
        self._body(224, "github.com/igerber/diff-diff", size=17, bold=True)
        self._body(
            256,
            'Deaner, B., & Ku, H. (2026). "Causal Duration Analysis with Diff-in-Diff." '
            "Working paper, arXiv:2405.05220v2.",
            size=14,
            color=GRAY,
        )


def main():
    pdf = DurationDiDCarouselPDF()
    try:
        pdf.slide_01_cover()
        pdf.slide_02_setup()
        pdf.slide_03_problem()
        pdf.slide_04_method()
        pdf.slide_05_math()
        pdf.slide_06_results()
        pdf.slide_07_assumptions()
        pdf.slide_08_when()
        pdf.slide_09_code()
        pdf.slide_10_close()
        output = Path(__file__).parent / "diff-diff-duration-did-carousel.pdf"
        pdf.output(str(output))
        print(f"PDF saved to: {output}")
    finally:
        pdf.cleanup()


if __name__ == "__main__":
    main()
