"""Verify the published report’s format and locate evidence for the Lecture 11, page 4 rubric."""

import argparse
import hashlib
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from package_project import files

# Arrow selects the compatible C++ runtime before MuPDF loads its shared library.
import pyarrow.parquet  # noqa: F401
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]


DELIVERABLES = ROOT / "deliverables"
AUTHORS = ("Calvin Chou", "Rayna Liu", "Grace Yao")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def words(value):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())


def check_authors(text, source):
    for author in AUTHORS:
        require(author in text, f"{source} is missing {author}")


def two_column_body(page):
    middle = page.rect.width / 2
    # Find overlapping body paragraphs separated by the center gutter.
    blocks = [
        block
        for block in page.get_text("blocks")
        if len(block[4].split()) >= 12 and block[2] - block[0] >= page.rect.width / 4
    ]
    left = [b for b in blocks if b[2] < middle]
    right = [b for b in blocks if b[0] > middle]
    return any(min(a[3], b[3]) - max(a[1], b[1]) >= 20 for a in left for b in right)


def check_citations(source):
    body, refs = source.split(r"\begin{thebibliography}", 1)
    expanded = re.sub(
        r"\\input\{([^}]+)\}",
        lambda part: (ROOT / "report" / (part[1] + ".tex")).read_text(),
        body,
    )
    cited = [
        key.strip()
        for group in re.findall(r"\\cite\{([^}]+)\}", expanded)
        for key in group.split(",")
    ]
    numbered = re.findall(r"\\bibitem\{([^}]+)\}", refs)
    require(
        list(dict.fromkeys(cited)) == numbered,
        "References must follow first citation order",
    )
    return len(numbered)


def verify_archive(path):
    expected = {
        "nyc-electricity-project/" + f.relative_to(ROOT).as_posix(): f for f in files()
    }
    with ZipFile(path) as archive:
        require(
            sorted(archive.namelist()) == sorted(expected),
            "Archive membership differs from the release",
        )
        for name, source in expected.items():
            with archive.open(name) as packed, source.open("rb") as local:
                require(
                    hashlib.file_digest(packed, "sha256").digest()
                    == hashlib.file_digest(local, "sha256").digest(),
                    f"Archive data differ from working copy for {name}",
                )
    print(
        f"All {len(expected)} archived files match the working release byte for byte."
    )


def check_publication_data(pdf, text, source):
    """Compare every table row and the principal claims to the release ledgers."""
    import report_validation as rv

    data = rv.exhibits()
    expected = rv.render()
    require(
        (ROOT / "report/validation.tex").read_text() == expected,
        "Printed data file differs from the current ledgers. Rebuild the report.",
    )

    # IEEEtran wraps table text by column, while the PDF stores cells separately.
    def plain(t):
        t = unicodedata.normalize("NFKC", t)
        return "".join(t.replace("−", "-").split())

    printed = plain(text)
    matched_rows = 0
    for name, raw in data.items():
        if name.endswith("Rows"):
            for row in raw.strip().splitlines():
                row = row.removesuffix(r"\\").replace("&", " ")
                row = (
                    row.replace(r"\ensuremath{-}", "-")
                    .replace(r"\%", "%")
                    .replace(r"\$", "$")
                )
                require(
                    plain(row) in printed, f"The report lacks this {name} row {row}"
                )
                matched_rows += 1
    for label in (
        "Order",
        "Response",
        "Both",
        "Rate",
        "Reduction",
        "Energy",
        "Gap",
        "BreakEven",
        "Funded",
        "Increase",
        "OldGap",
        "DailyCreditCut",
        "DailyCreditSave",
        "DailyCreditLoss",
        "GrossCreditLoss",
        "FullCreditCut",
        "Revenue",
        "BestCost",
        "Limit",
        "CityGap",
        "Covariance",
        "Largest",
        "UpperSaving",
        "UpperVolume",
        "UpperWorse",
        "ExtraCut",
        "ExtraLow",
        "ExtraHigh",
        "SplineFixed",
        "SplineWide",
        "WeatherWide",
        "OrderLo",
        "OrderHi",
        "OrderP",
        "ResponseLo",
        "ResponseHi",
        "DispatchGap",
        "PilotPeak",
        "PilotTou",
        "MeterSaving",
        "MeterTrees",
        "Shape",
        "Uniform",
        "HistoryHours",
        "HistoryDays",
        "RecentOne",
        "RecentTwo",
    ):
        value = data[label].replace(r"\ensuremath{-}", "-")
        require(plain(value) in printed, f"Stale main-text result {label} ({value})")
    # These conclusions and machine measurements are outside the generated tables.
    lookup = rv.nested(100, "policies", "policy")
    tariffs = rv.nested(100, "rates/summary", "policy")
    panel = rv.csv("dispatch_bounds").iloc[0]
    cloud = pd.read_csv(
        ROOT / "outputs/gpu_benchmark/gcp_cloud/cloud_engine_summary.csv"
    )
    jobs = cloud.query(
        "homes==250000 and query=='all_months' and engine=='bigquery_serverless'"
    ).set_index("phase")
    timing = jobs.loc["uncached"]
    additional = [
        f"{-tariffs.at['flat', 'margin_usd']:,.2f}",
        f"{lookup.at['WW', 'net_usd'] - lookup.at['WH', 'net_usd']:.2f}",
        f"{tariffs.at['peak', 'margin_delta_usd']:.2f}",
        f"{panel.price_intervals:,.0f}",
        f"{panel.non_300s_intervals:,.0f}",
        f"{timing.bytes_processed / 1e9:.2f} GB",
        f"{timing.slot_ms / 1000:.2f} slot-seconds",
        f"{timing.seconds:.2f}~s",
        f"{jobs.at['bi_repeat', 'seconds']:.2f}~s",
        "2.19 billion",
        "delays only",
        "day-ahead",
        "capacity",
        "pretraining",
    ]
    for term in additional:
        require(
            plain(term.replace("~", " ")) in printed,
            f"Missing scope or measured value {term}",
        )
    fixed_rates = pd.read_csv(
        ROOT / "investigations/thermal_capacity/results/summary.csv"
    ).query("case=='backup' and group=='eligible' and wet=='delay'")
    fixed_rates = fixed_rates.set_index(["scenario", "price"], verify_integrity=True)
    original = fixed_rates.loc[("cooling", "own")]
    upgrade = fixed_rates.loc[("upgrade12", "own")]
    transferred = fixed_rates.loc[("upgrade12", "cross")]
    for term in (
        f"{original.monitored:,.0f}",
        f"{upgrade.monitored:,.0f}",
        f"{original.relief_kw:.1f}",
        f"{upgrade.relief_kw:.1f}",
        f"{transferred.relief_kw:.1f}",
        f"{transferred.flat_peak_kw / 1000:.2f} MW",
        f"{transferred.hourly_peak_kw / 1000:.2f} MW",
    ):
        require(plain(term) in printed, f"Stale equipment sensitivity result {term}")
    bill_doc = ROOT / "report/figures/bill-panel.png"
    require(
        bill_doc.exists() and any(page.get_images() for page in pdf),
        "Missing the dashboard screenshot",
    )
    for name in (
        "system-architecture",
        "purchase-path",
        "recovery-limit",
        "rates-vs-tou",
    ):
        require("figures/" + name + ".pdf" in source, f"Missing vector exhibit {name}")
        with pymupdf.open(ROOT / "report/figures" / (name + ".pdf")) as chart:
            require(
                len(chart) == 1
                and chart[0].get_drawings()
                and not chart[0].get_images(),
                f"{name} should be a one-page vector drawing",
            )
    page_size = pymupdf.Rect(0, 0, 612, 792)
    for n, page in enumerate(pdf, 1):
        require(page.rect == page_size, f"Report page {n} is not US Letter")
        for block in page.get_text("blocks"):
            require(
                pymupdf.Rect(24, 22, 588, 770).contains(block[:4]),
                f"Content in page {n} margin {block[:4]}",
            )
        for link in page.get_links():
            require(
                link["kind"]
                in {pymupdf.LINK_URI, pymupdf.LINK_GOTO, pymupdf.LINK_NAMED},
                f"Unexpected link on report page {n}",
            )
            if "uri" in link:
                require(
                    link["uri"].startswith(("https://", "http://")),
                    f"Local link in report page {n}",
                )
    require(
        "??" not in text and "\ufffd" not in text, "Unresolved reference or character"
    )
    print(
        f"Matched {matched_rows} rows across all ten printed tables and checked the main results."
    )


def check_temporal_print(text):
    """Check the new forecast rows and retail estimates against their ledgers."""
    def plain(value):
        value = unicodedata.normalize("NFKC", value).replace("−", "-")
        return "".join(value.replace("$", "").split())

    printed = plain(text)

    def expect(value):
        if plain(value) not in printed:
            raise ValueError(f"Missing or stale temporal comparison in report: {value}")

    validation = ROOT / "outputs" / "validation"
    ledger = validation / "paired_years"
    forecasts = pd.read_csv(ledger / "forecast_summary.csv").set_index("cohort")
    blocks = (
        pd.read_csv(ledger / "block_sensitivity.csv")
        .query("block_days == 28")
        .set_index("cohort")
    )
    monthly = pd.read_csv(ledger / "monthly_scores.csv")
    cohorts = [("first 250 homes", "First 250"), ("other 250 homes", "Next 250")]
    for cohort, label in cohorts:
        info = forecasts.loc[cohort]
        if (
            info.start,
            info.end,
            info.days,
            info.hours,
            info.months_with_lower_mae,
        ) != ("2018-01-08", "2018-12-31", 358, 8592, 12):
            raise ValueError("Changed dates or monthly accuracy claim")
        expect(
            f"{label}, {info.test_year} {info.hours:,} {info.history_mae_kwh:.2f} "
            f"{info.weather_mae_kwh:.2f} {info.procurement_saving_usd:,.2f}"
        )
        interval = blocks.loc[cohort]
        if max(interval.max_history_order_mw, interval.max_weather_order_mw) >= 0.5:
            raise ValueError("The 250-home whole-MW bid changed")
        expect(f"{interval.observed_mae_improvement:.2f}")
        expect(f"[{interval.mae_lo_kwh:.2f}, {interval.mae_hi_kwh:.2f}]")
        expect(
            f"[{interval.daily_saving_lo_usd:.2f}, {interval.daily_saving_hi_usd:.2f}]"
        )
    february = monthly.query("month == '2018-02'")
    if len(february) != 2 or (february.procurement_saving_usd >= 0).any():
        raise ValueError("The two February procurement losses no longer hold")

    meter = (
        pd.read_csv(validation / "measured/scores.csv")
        .query("family == 'direct'")
        .set_index("model")
    )
    past, issued = meter.loc["selected_past"], meter.loc["selected_issued"]
    if not past.hours == issued.hours == 7328:
        raise ValueError("Changed metered support")
    expect(
        f"390 apartments, 2022 {past.hours:,.0f} {past.mae_kwh:.2f} "
        f"{issued.mae_kwh:.2f} {past.cost_usd - issued.cost_usd:,.2f}"
    )
    retail = (
        pd.read_csv(ledger / "retail_summary.csv")
        .query("period == 'all'")
        .set_index("reference")
    )
    response = (
        pd.read_csv(ledger / "retail_intervals.csv")
        .query("block_days == 28 and contrast == 'response'")
        .set_index("family")
    )
    for ref in ("spring_2012", "strip_2017"):
        terms = retail.loc[ref]
        if (
            terms.fallback_HH != terms.fallback_WW
            or terms.days != 358
            or abs(terms.response_usd) >= 0.1
        ):
            raise ValueError("Check complete-period fallback or appliance saving")
        expect(f"{int(terms.participating)} households")
        expect(f"{100 * terms.flat_usd_kwh:.4f}")
        expect(f"{int(terms.fallback_HH)}")
        expect(f"{terms.order_usd:.2f}")
        expect(
            ("-" if terms.response_usd < 0 else "+") + f"{abs(terms.response_usd):.3f}"
        )
        bounds = response.loc[ref]
        expect(f"[{bounds.total_lo_usd:.2f}, {bounds.total_hi_usd:.2f}]")
    cadence = pd.read_csv(ledger / "refit_schedule.csv").set_index("schedule")
    weekly, monthly = cadence.loc["weekly"], cadence.loc["monthly"]
    expect(f"{weekly.purchase_saving_usd:.2f}")
    expect(f"{monthly.purchase_saving_usd:.2f}")
    expect(f"{monthly.past_mae_kwh - monthly.issued_mae_kwh:.2f}")
    print(
        "Matched all three new Table III rows, block intervals, February costs, retail estimates and whole-MW conditions."
    )


def check_report():
    source = (ROOT / "report/report.tex").read_text()
    require(
        re.search(r"\\documentclass(?:\[[^\]]*\])?\{IEEEtran\}", source),
        "Expected the IEEEtran document class in the submitted report source",
    )
    reference_count = check_citations(source)
    abstract = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", source, re.S)
    require(
        abstract and 155 <= len(abstract[1].split()) <= 185,
        "Expected an approximately 170-word abstract",
    )
    log = DELIVERABLES / "report.log"
    if log.is_file():
        widths = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log.read_text())
        require(
            all(float(width) <= 5 for width in widths),
            f"Overfull report boxes: {widths}",
        )
    project_title = re.search(r"\\title\{([^}]+)\}", source)
    require(project_title, "Missing title in the IEEE report source")
    with pymupdf.open(DELIVERABLES / "report.pdf") as pdf:
        require(
            len(pdf) == 9, f"The final report must span nine pages; found {len(pdf)}"
        )
        title_page = pdf[0].get_text()
        check_authors(title_page, "Report title page")
        require(
            " ".join(words(project_title.group(1))) in " ".join(words(title_page)),
            "Report title mismatch",
        )
        require(
            re.search(r"(?im)^abstract\b", title_page),
            "Abstract missing from the title page",
        )
        text = "\n".join(page.get_text() for page in pdf)
        require(
            "$-" not in text and re.search(r"(?<![\d.])[−-]0\.000(?!\d)", text) is None,
            "Printed monetary sign or negative zero is malformed",
        )
        headings = re.findall(r"(?m)^[IVX]+\. ([A-Z][A-Z &/–-]+)$", text)
        for name in (
            "INTRODUCTION",
            "RELATED WORK",
            "DATA",
            "METHOD",
            "SYSTEM OVERVIEW",
            "EXPERIMENT",
            "CONCLUSION",
        ):
            require(
                any(name in heading for heading in headings),
                f"Missing report section: {name}",
            )
        require("REFERENCES" in text.splitlines(), "Missing bibliography")
        check_publication_data(pdf, text, source)
        check_temporal_print(text)
        n_columns = sum(two_column_body(page) for page in pdf)
        require(
            n_columns * 2 > len(pdf),
            "A majority of report pages lack paired body-text columns",
        )
        figures = len(re.findall(r"(?m)^Fig\. \d+\.", text))
        tables = len(re.findall(r"(?m)^TABLE [IVX]+$", text))
        require(
            figures == 5 and tables == 10,
            "Expected numbered figure and table captions in the report",
        )
        print(
            f"Report checked: {len(pdf)} pages, two-column body text on {n_columns} pages, "
            f"{figures} numbered figures, {tables} numbered tables and {reference_count} ordered references."
        )
        print(
            "Verified the printed title, all authors, abstract, scored section headings, "
            "references and IEEEtran source."
        )


def check_slides(rendered=None):
    import json
    from pptx import Presentation
    from pptx.util import Pt

    deck = Presentation(DELIVERABLES / "slides.pptx")
    require(
        (deck.slide_width, deck.slide_height) == (Pt(960), Pt(540)),
        "Wrong PowerPoint dimensions",
    )
    notes = re.split(
        r"^## ", (ROOT / "presentation/speaker-notes.md").read_text(), flags=re.M
    )[1:]
    times = [
        "0:00–0:30",
        "0:30–1:05",
        "1:05–1:40",
        "1:40–2:15",
        "2:15–2:50",
        "2:50–3:25",
        "3:25–4:00",
        "4:00–4:40",
        "4:40–5:05",
        "5:05–5:25 · Live Demo 5:25–6:50",
    ]
    require(len(notes) == 10, "Expected ten timed speaker-note sections")
    demo_times = re.findall(r"Live Demo Step [1-4] \((\d+:\d+–\d+:\d+)", notes[-1])
    require(
        demo_times == ["5:25–5:50", "5:50–6:10", "6:10–6:25", "6:25–6:50"],
        "Expected four consecutive live demo steps ending at 6:50",
    )
    for n, (section, clock) in enumerate(zip(notes, times), 1):
        require(
            section.splitlines()[0].startswith(f"{n} · ")
            and section.splitlines()[0].endswith(clock),
            f"Incorrect timing for slide {n}",
        )

    def verified(name, index=None):
        return pd.read_csv(
            ROOT / "outputs/validation" / (name + ".csv"), index_col=index
        )

    area = pd.read_parquet(ROOT / "outputs/validation/market_hours.parquet").tz_convert(
        "America/New_York"
    )
    hours = area.loc["2018-07":"2018-12"]
    require(
        len(hours) == 4417
        and (hours.decision < hours.da_release).all()
        and (hours.da_release < hours.post).all(),
        "Recheck market timeline",
    )
    profiles = len(pd.read_csv(ROOT / "data/citywide/cohort.csv"))
    records = len(area) * profiles
    cycles = pd.read_csv(ROOT / "data/weather/klga_gfs_mos.csv.gz").runtime.nunique()
    paired = verified("paired_years/forecast_summary", "cohort").loc[
        ["first 250 homes", "other 250 homes"]
    ]
    first = paired.iloc[0]
    retail = (
        verified("paired_years/retail_summary")
        .query("period == 'all'")
        .set_index("reference")
    )
    spring, prior = retail.loc[["spring_2012", "strip_2017"]].itertuples()
    rounded = verified("paired_years/block_sensitivity", "cohort").loc[paired.index]
    require(
        paired.models.eq(250).all()
        and paired.training.str.startswith("2012 only").all()
        and paired.start.eq("2018-01-08").all()
        and paired.end.eq("2018-12-31").all()
        and paired.days.eq(358).all()
        and paired.hours.eq(8592).all()
        and (paired.weather_mae_kwh < 0.60 * paired.history_mae_kwh).all()
        and paired.months_with_lower_mae.eq(12).all()
        and rounded.standalone_rounded_total_saving_usd.eq(0).all()
        and rounded[["max_history_order_mw", "max_weather_order_mw"]]
        .lt(0.5)
        .all()
        .all(),
        "Recheck 2012 training, 2018 forecast results and stand-alone bids",
    )
    require(
        retail.hours.eq(first.hours).all()
        and retail.days.eq(first.days).all()
        and (retail.order_usd - first.procurement_saving_usd).abs().lt(1e-6).all()
        and -0.10 < spring.response_usd < 0 < prior.response_usd < 0.10,
        "Recheck 250-home retail effects against the first forecast group",
    )
    metered = verified("measured/scores").query("family=='direct'").set_index("model")
    daily = verified("nested/100/daily")
    bid = (
        verified("bid_increments")
        .query("source=='ResStock' and pair=='original'")
        .set_index("homes")
    )
    rates = verified("nested/100/rates/summary", "policy")
    peak = rates.loc["peak"]
    upper = (
        verified("nested/100/recovery")
        .query(
            "period=='season' and order=='W' and scope=='any_hour' and reference=='development' and allowance==0.02"
        )
        .iloc[0]
    )
    therm = [
        verified("thermal/" + s + "/responses", "response").loc["joint"]
        for s in ("cooling", "upgrade12")
    ]
    evidence = json.loads((ROOT / "outputs/stream/evidence.json").read_text())
    reads = (
        verified("spark/summary")
        .query("homes==250000 and phase=='gcs'")
        .set_index("query")
    )
    tests = verified("matched/tariffs").query("batch==12854").set_index("engine")
    require(
        bid.at[100, "first_nonzero_hours"] == bid.at[100, "second_nonzero_hours"] == 0
        and bid.at[1000, "switched_hours"] > 0
        and 0.45
        < bid.at[1000, "standalone_usd"] / bid.at[1000, "fractional_usd"]
        < 0.55,
        "Whole-MW demo no longer holds",
    )
    require(
        therm[0].nyca_kw > 0 > therm[1].nyca_kw, "Recheck statewide peak directions"
    )
    require(
        evidence["maximum_abs_hourly_cost_error_usd"] < 1e-6
        and evidence["maximum_abs_monthly_margin_error_usd"] < 1e-6,
        "Recheck stream agreement",
    )
    markers = {
        1: [
            *AUTHORS,
            "2012",
            "250 simulated homes in 2018",
            *[f"${v:.2f}" for v in paired.procurement_saving_usd],
            f"{area.zone_j_mw.max():,.0f} megawatts",
            area.zone_j_mw.idxmax().strftime("%b %-d, %Y"),
        ],
        2: [
            f"{profiles:,}",
            f"{cycles:,}",
            f"{4 * records / 1e6:.1f} million",
            f"{records / 1e6:.1f} million",
            "390 apartments",
            "ResStock 2025.1",
            "ResStock 2024.2",
            "Two groups of 250 homes",
            "100-home pricing study",
        ],
        3: [
            "4 a.m.",
            "5 a.m.",
            "11 a.m.",
            "4 p.m.",
            "Cost ($) = [order × day-ahead price + (use − order) × real-time price] / 1,000",
            "kWh, prices in $/MWh",
        ],
        4: [
            "2012 data",
            "January 8 to December 31, 2018",
            f"{first.hours:,} hours",
            "390 metered apartments",
            "Manhattan, 2022",
            f"{metered.at['selected_issued', 'hours']:,} hours",
            *[
                f"{v:.2f} kWh"
                for row in paired.itertuples()
                for v in (row.history_mae_kwh, row.weather_mae_kwh)
            ],
            *[
                f"{metered.at['selected_' + m, 'mae_kwh']:.2f} kWh"
                for m in ["past", "issued"]
            ],
        ],
        5: [
            f"{evidence['hourly_settlements']:,} hourly",
            f"{evidence['household_bills']:,} bills",
            f"{evidence['microbatch_events']} events",
        ],
        6: [
            f"{reads.at[k, 'median']:.2f} s"
            for k in ("july_timestamp", "july_partition")
        ]
        + [f"{v:.2f} s" for v in tests.seconds]
        + [
            f"{tests.at['cuda', 'setup_s']:.2f}",
            f"{tests.at['cuda', 'schedules'] / 1e6:.1f} million",
            f"{250000 * len(area) / 1e9:.2f} billion",
        ],
        7: [
            f"${daily.HW_purchase_usd.sum():.2f}",
            f"${daily.HW_response_usd.sum():.5f}",
            f"${bid.at[100, 'standalone_usd']:.2f}",
            f"${daily.HW_combined_usd.nlargest(5).sum():.2f}",
            f"${daily.HW_combined_usd.sum():.2f}",
            f"${spring.order_usd:.2f}",
            f"{-spring.response_usd * 100:.1f}¢",
            f"{prior.response_usd * 100:.1f}¢",
            f"{spring.days} days",
            f"{len(daily)} days",
            "July to December",
        ],
        8: [
            v
            for row in rates.loc[["cost", "peak", "tou_matched"]].itertuples()
            for v in (
                f"{row.average_cut_kw:.3f} kW",
                f"{int(row.worse_days)} days",
                f"${row.saving_usd:.2f}",
            )
        ],
        9: [f"{v:.1f} kW" for t in therm for v in (t.cut_kw, abs(t.nyca_kw))]
        + [
            area.nyca_mw.idxmax().strftime("%B %-d"),
            area.zone_j_mw.idxmax().strftime("%B %-d"),
        ],
        10: [
            f"${v:,.2f}"
            for v in (
                upper.max_receipts_usd,
                upper.min_cost_usd,
                upper.min_cost_usd - upper.max_receipts_usd,
            )
        ]
        + [f"{peak.paying_more:.0f} of {peak.months:.0f} bills"],
    }

    info = (DELIVERABLES / "project-information.txt").read_text(encoding="utf-8")
    check_authors(info, "project information")
    require(
        info.splitlines()[0] == deck.core_properties.title, "Project title mismatch"
    )
    for term in [
        "2012 simulations",
        f"{first.hours:,} hours",
        f"{metered.at['selected_issued', 'hours']:,} hours in 2022",
        *[
            f"{row.history_mae_kwh:.2f} to {row.weather_mae_kwh:.2f} kWh"
            for row in paired.itertuples()
        ],
        f"{metered.at['selected_past', 'mae_kwh']:.2f} to {metered.at['selected_issued', 'mae_kwh']:.2f} kWh",
        *[f"${v:.2f}" for v in paired.procurement_saving_usd],
        f"{-spring.response_usd * 100:.1f} cents",
        f"{prior.response_usd * 100:.1f} cents",
        "docs/paired-years.md",
        f"${daily.HW_combined_usd.sum():.2f}",
        markers[7][0],
        markers[8][3],
        markers[8][6],
        markers[10][2],
        f"${bid.at[1000, 'standalone_usd']:.2f}",
        "dashboard/demo.html#pricing",
    ]:
        require(term in info, f"Project information missing {term}")
    from collections import Counter

    def check_pages(pdf, native=False):
        require(
            len(pdf) == len(deck.slides) == 10,
            "Expected ten final slides in both formats",
        )
        for n, (slide, page, section) in enumerate(zip(deck.slides, pdf, notes), 1):
            ppt_text = " ".join(s.text for s in slide.shapes if s.has_text_frame)
            require(
                slide.has_notes_slide
                and slide.notes_slide.notes_text_frame.text
                == section.strip().replace("**", ""),
                f"Embedded notes differ from the timed script on slide {n}",
            )
            require(
                abs(page.rect.width - 960) < 0.1 and abs(page.rect.height - 540) < 0.1,
                f"Wrong slide size on {n}",
            )
            page_text = page.get_text()
            require(
                Counter(words(ppt_text)) == Counter(words(page_text)),
                f"PDF and PowerPoint text differ on slide {n}",
            )
            for v in markers[n]:
                require(
                    v in ppt_text and v in page_text, f"Missing result {v} on slide {n}"
                )
            if n == 1:
                check_authors(page_text, "title slide")
                require(
                    words(deck.core_properties.title)
                    == words(" ".join(page_text.splitlines()[1:4])),
                    "Slide title mismatch",
                )
            spans = [
                pymupdf.Rect(span["bbox"])
                for block in page.get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
                if span["text"].strip()
            ]
            for i, bbox in enumerate(spans):
                require(page.rect.contains(bbox), f"Clipped PDF text on slide {n}")
                require(
                    all((bbox & other).get_area() < 0.5 for other in spans[:i]),
                    f"Overlapping text on slide {n}",
                )
        print(
            ("Native rendering" if native else "PDF and PPTX")
            + " passed 10 slide checks for evidence, timing, notes, text and bounds."
        )

    with pymupdf.open(DELIVERABLES / "slides.pdf") as pdf:
        check_pages(pdf)
    if rendered:
        with pymupdf.open(rendered) as pdf:
            check_pages(pdf, native=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--archive",
        type=Path,
        metavar="ZIP",
        help="Compare all archived files to the release in this working copy.",
    )
    scope.add_argument(
        "--report-only",
        action="store_true",
        help="Check the compiled article when building it independently.",
    )
    parser.add_argument(
        "--rendered-pptx",
        type=Path,
        help="Also check a presentation PDF exported with an independent renderer",
    )
    args = parser.parse_args()
    check_report()
    if not args.report_only:
        check_slides(args.rendered_pptx)
    if args.archive:
        verify_archive(args.archive)


if __name__ == "__main__":
    main()
