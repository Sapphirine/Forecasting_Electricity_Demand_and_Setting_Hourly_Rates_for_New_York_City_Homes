"""Build an intermediate presentation using only pre-July development evidence."""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Pt
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT))

from build_slides import DARK, GRAY, H, INK, LINE, MINT, TEAL, W, WHITE, Deck
from src.forecast import REFIT_END, TZ, VALID, weekly_naive


class CheckpointDeck(Deck):
    """Use the final deck's drawing primitives with separate output and notes."""

    def __init__(self):
        self.ppt = Presentation()
        self.ppt.slide_width = Pt(W)
        self.ppt.slide_height = Pt(H)
        meta = self.ppt.core_properties
        meta.title = "Intermediate project checkpoint: NYC weather-informed electricity pricing"
        meta.author = "Calvin Chou, Rayna Liu and Grace Yao"
        self.pdf = Canvas(str(HERE / "checkpoint.pdf"), pagesize=(W, H), pageCompression=1)
        self.pdf.setAuthor(meta.author)
        self.pdf.setTitle(meta.title)
        self.slide = None
        self.notes = re.split(r"^## ", (HERE / "speaker-notes.md").read_text(), flags=re.M)[1:]
        assert len(self.notes) == 5

    def footer(self, n, dark=False):
        color = MINT if dark else GRAY
        self.line(44, 498, 916, 498, "416068" if dark else LINE)
        self.text(44, 508, "EECS E6893   /   Prepared intermediate checkpoint", 11, color)
        self.text(863, 508, f"{n} / 5", 11, color, w=48)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        self.ppt.save(HERE / "checkpoint.pptx")


def main():
    selector = [("timestamp_utc", "<", REFIT_END.tz_convert("UTC").to_pydatetime())]
    households = pd.read_parquet(ROOT / "data/processed/households.parquet", filters=selector)
    weather = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet", filters=selector)
    context = pd.read_parquet(ROOT / "data/processed/context.parquet", filters=selector)
    joined = households.merge(context[["timestamp_utc"]], on="timestamp_utc", validate="many_to_one")
    portfolio = joined.groupby("timestamp_utc").baseline_kwh.sum()
    assert portfolio.index.max() < REFIT_END and len(joined) == len(households)
    assert (weather.assumed_available_utc <= weather.decision_utc).all()
    validation = pd.read_csv(ROOT / "outputs/forecast/validation.csv").query("target == 'portfolio_kwh'")
    selected = validation.groupby(["family", "inputs"]).validation_mae.min()
    clusters = pd.read_csv(ROOT / "outputs/forecast/cluster_summary.csv").sort_values("cluster")
    shapes = pd.read_csv(ROOT / "outputs/forecast/household_groups.csv")
    validate_hours = portfolio.index >= VALID
    naive = (weekly_naive(portfolio) - portfolio)[validate_hours].abs().mean()
    elapsed = (weather.decision_utc - weather.assumed_available_utc).dt.total_seconds() / 3600

    d = CheckpointDeck()
    d.new(DARK)
    d.text(44, 35, "EECS E6893  /  INTERMEDIATE PROJECT CHECKPOINT", 15, MINT, bold=True)
    d.lines(44, 100, ["Can tomorrow’s weather improve", "how an electricity supplier buys power?"], 38, 55,
            face="Georgia", color=WHITE, w=875)
    d.lines(46, 257, ["New York City · 100 modeled residential customers", "Development evidence through June 29, 2018"], 23, 34, color=MINT)
    d.text(46, 372, "Calvin Chou  ·  Rayna Liu  ·  Grace Yao", 18, WHITE)
    d.text(46, 430, "Prepared retrospective checkpoint at model selection, before the July–December evaluation.", 16, "C2D9D6")
    d.footer(1, True)

    d.head(2, "Aligned data", "One clock for three public sources")
    stats = [
        (44, "ResStock", f"{len(joined):,}", "household-hours", ["100 occupied NYC dwellings", "Hourly energy sums four", "quarter-hour records."]),
        (347, "NYISO Zone J", f"{len(portfolio):,}", "market hours", ["Real-time and day-ahead prices", "join to physical UTC hours,", "including the spring transition."]),
        (647, "NOAA / NWS", f"{weather.cycle_utc.nunique()}", "forecast cycles selected", ["One eligible LaGuardia cycle", "per delivery day. Interpolate", "valid times within that cycle."]),
    ]
    for x, name, value, label, detail in stats:
        d.line(x, 136, x + 247, 136, TEAL, 2)
        d.text(x, 150, name, 18, INK, bold=True, w=260)
        d.text(x, 196, value, 32, TEAL, bold=True)
        d.text(x, 243, label, 16, GRAY)
        d.lines(x, 298, detail, 15, 24, color=INK)
    d.rect(44, 403, 872, 62, "E3ECE6")
    d.text(59, 413, "Availability test", 14, TEAL, bold=True)
    d.text(59, 436, f"Assumed weather delivery preceded the prior-day 04:00 purchase cutoff by {elapsed.min():.0f}–{elapsed.max():.0f} hours.", 17, INK)

    d.head(3, "Household grouping", "Flexible appliance shares differ across the cohort")
    d.text(44, 121, "Two K-means groups from pre-April 30 load shapes and eligible appliance shares", 16, GRAY)
    x0, x1, y0, y1 = 50, 544, 180, 369
    cols = [f"hour_{h:02d}" for h in range(24)]
    avg = shapes.groupby("group")[cols].mean() * 100
    bottom, top = 0, max(8, np.ceil(avg.max().max()))
    for v in [0, 4, 8]:
        yy = y1 - (y1 - y0) * v / top
        d.line(x0, yy, x1, yy, LINE)
        d.text(x0, yy - 20, f"{v}%", 11, GRAY)
    for group, color in [("Lower flex", "#ad623e"), ("Higher flex", "#007a70")]:
        xs = np.linspace(x0, x1, 24)
        ys = y1 - (y1 - y0) * (avg.loc[group].to_numpy() - bottom) / (top - bottom)
        for a, b in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            d.line(*a, *b, color.lstrip("#"), 2.6)
    d.text(53, 378, "00:00", 12, GRAY)
    d.text(506, 378, "23:00", 12, GRAY)
    d.text(53, 417, "Mean hourly share of the modeled household’s daily load", 14, GRAY)
    d.line(589, 168, 589, 451, LINE)
    for i, r in enumerate(clusters.itertuples()):
        y = 184 + 115 * i
        clr = "AD623E" if r.group == "Lower flex" else TEAL
        d.text(614, y, f"{r.group}  ·  {r.households} dwellings", 19, clr, bold=True)
        d.text(614, y + 40, f"{r.mean_flex_share:.2%} eligible appliance energy", 16, INK)
        d.text(614, y + 65, f"{r.mean_evening_share:.1%} evening-use share", 15, GRAY)

    d.head(4, "Validation result", "Weather helped ridge on the development period")
    d.text(44, 121, f"Mean absolute error across {validate_hours.sum():,} hours, May 1–June 29 (portfolio kWh)", 17, GRAY)
    rows = [("Weekly persistence", naive, "819497"),
            ("Ridge · history", selected["ridge", "no_weather"], "BF846A"),
            ("Ridge · weather", selected["ridge", "weather"], TEAL),
            ("Trees · history", selected["boosted_trees", "no_weather"], "BF846A"),
            ("Trees · weather", selected["boosted_trees", "weather"], TEAL)]
    for i, (label, value, color) in enumerate(rows):
        y = 173 + 48 * i
        d.text(44, y, label, 17, INK)
        length = 285 * value / 13
        d.rect(240, y + 2, length, 18, color)
        d.text(250 + length, y - 2, f"{value:.2f}", 16, INK, bold=True)
    d.line(595, 160, 595, 445, LINE)
    d.text(620, 178, "Freeze ridge", 27, TEAL, bold=True)
    d.lines(621, 233, ["Select one common family by", "mean validation MAE across arms.", "Ridge penalty 300 in both arms."], 16, 25, color=INK)
    d.lines(621, 346, ["Weather increased validation error", "for the best boosted-tree model."], 15, 24, color=GRAY)

    d.head(5, "Next evaluation", "Questions the held-out replay must answer")
    items = [
        ("01", "What does the supplier save?", "Compare signed day-ahead and real-time procurement on matched July–December dates."),
        ("02", "What moves during peak hours?", "Compare flat, time-of-use, capped wholesale and peak-aware tariffs using the same homes."),
        ("03", "Who pays for protection?", "Reconcile household monthly caps and supplier-funded rebates, then inspect group differences."),
    ]
    for i, (number, title, text) in enumerate(items):
        y = 143 + 99 * i
        d.line(44, y - 11, 916, y - 11, LINE)
        d.text(44, y, number, 17, TEAL, bold=True)
        d.text(94, y - 2, title, 20, INK, bold=True)
        d.text(94, y + 33, text, 15, GRAY)
    d.rect(44, 432, 872, 45, DARK)
    d.text(57, 443, "Freeze settings before testing. Preserve the cutoff, energy-conservation and settlement checks.", 15, WHITE)
    d.save()


if __name__ == "__main__":
    main()
