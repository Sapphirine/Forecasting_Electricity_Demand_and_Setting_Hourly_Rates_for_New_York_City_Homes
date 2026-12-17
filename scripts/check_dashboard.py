"""Browser smoke test for the packaged replay; optionally save demo screen captures."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import csv
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def check_research_replay(page):
    """Check displayed values against the separate settlement ledger for every combination."""
    for equipment in ("upgrade12", "cooling"):
        base = ROOT / "outputs/validation/thermal" / equipment
        with (base / "responses.csv").open() as f:
            joint = next(row for row in csv.DictReader(f) if row["response"] == "joint")
        expect(page.locator("#peakSplit")).to_contain_text(f"{float(joint['cut_kw']):,.1f}")
        page.select_option("#waterfallScale", equipment)
        expect(page.locator("#scaleNote")).to_contain_text(f"{joint['worse_peak_days']} days")
        with (base / "finances.csv").open() as f:
            bills = {r["policy"]: r for r in csv.DictReader(f)}
        for method in ("flat_deadband", "flat_control", "joint_ramp"):
            for field in ("cost_usd", "monthly_rebates_usd", "monthly_margin_usd"):
                expect(page.locator("#waterfallTable")).to_contain_text(f"{float(bills[method][field]):,.2f}".lstrip("-"))
    expect(page.locator("#marketPeriod")).to_have_value("2026-Nov")
    for period, values in [
        ("2026-Nov", ("57.87 MW", "60.82 MW", "−$19,576", "−$7,735")),
        ("2026-Jan-Oct", ("148.53 MW", "141.29 MW", "$1,739,277", "$23,069")),
        ("historical", ("120.92 MW", "115.31 MW", "$4,418,891", "$1,554,305")),
    ]:
        page.select_option("#marketPeriod", period)
        for value in values:
            expect(page.locator("#marketStudy")).to_contain_text(value)
    page.select_option("#marketPeriod", "2026-Nov")
    expect(page.locator("#todayAdoption")).to_have_value("0")
    expect(page.locator("#todayLoadChartLegend")).not_to_contain_text("Assumed load")
    with (ROOT / "outputs/gcp_review/checks/demo_settlement.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    shares = page.locator("#todayAdoption option").evaluate_all("opts => opts.map(o => o.value)")
    assert len(shares) == 6 and page.locator("#todayDay option").count() == 8
    for row in rows:
        if float(row["share"]) == 0:
            page.select_option("#todayDay", row["date"])
        page.select_option("#todayAdoption", next(s for s in shares if float(s) == float(row["share"])))
        shown = page.locator("#todayKpis strong").all_text_contents()
        for i, key in enumerate(("fixed_order_saving_usd", "graph_saving_usd", "shift_saving_usd")):
            value = float(row[key])
            prefix = "+" if value > 0 else "−" if value < 0 else ""
            assert shown[i] == f"{prefix}${abs(value):,.0f}", (row, key, shown[i])
    expect(page.locator("#todayLoadChartLegend")).to_contain_text("Assumed load")
    page.select_option("#todayDay", "2026-07-02")
    page.select_option("#todayAdoption", "0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Optional Chromium executable path")
    parser.add_argument("--screens", type=Path, help="Save stills for the report and introduction video")
    parser.add_argument("--page", type=Path, default=ROOT / "dashboard/demo.html")
    args = parser.parse_args()
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        with playwright.chromium.launch(executable_path=args.browser) as browser:
            page = browser.new_page(viewport={"width": 1360, "height": 875}, device_scale_factor=1, offline=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("requestfailed", lambda req: errors.append(req.url + " " + str(req.failure)))
            page.on("response", lambda res: errors.append(f"{res.status} {res.url}") if res.status >= 400 else None)
            page.goto(args.page.resolve().as_uri())
            expect(page.locator("#content")).to_be_visible()
            def ready():
                expect(page.locator("#status")).to_be_empty()
                expect(page.locator("#content")).to_be_visible()
            def capture(name):
                if args.screens:
                    page.screenshot(path=args.screens / (name + ".png"))
            ready()
            capture("overview")
            check_research_replay(page)
            page.select_option("#weatherClass", "hot")
            ready()
            capture("hot")
            page.select_option("#forecast", "no_weather")
            ready()
            expect(page.locator("#pair")).to_contain_text("History only")
            page.select_option("#group", "Lower flex")
            ready()
            expect(page.locator("#kpis")).to_contain_text("Selected group")
            expect(page.locator("#demandLegend")).not_to_contain_text("Scheduled purchase")
            page.select_option("#allowance", "0.0")
            ready()
            page.locator("#bills").scroll_into_view_if_needed()
            capture("ledger")
            page.select_option("#weatherClass", "any")
            page.select_option("#day", "2018-11-04")
            page.select_option("#group", "all")
            page.select_option("#response", "zero")
            ready()
            expect(page.locator("#daystamp")).to_contain_text("25 delivery hours")
            expect(page.locator("#kpis")).to_contain_text("0.0 kWh")
            with page.expect_download() as download:
                page.click("#download")
            text = Path(download.value.path()).read_text()
            assert "portfolio_purchase_kwh" in text and "portfolio_forecast" not in text
            assert text.count("\n") == 25 and "01:00 EDT" in text and "01:00 EST" in text
            page.select_option("#policy", "flat")
            ready()
            assert page.locator("#response option").count() == 1
            page.select_option("#policy", "risk1_price")
            ready()
            expect(page.locator("#forecast")).to_have_value("challenger")
            expect(page.locator("#allowance option")).to_have_count(1)
            expect(page.locator("#pairTitle")).to_have_text("How does this design compare?")
            expect(page.locator("#pair")).to_contain_text("Original design")
            page.select_option("#group", "Higher flex")
            page.select_option("#forecast", "incumbent")
            ready()
            expect(page.locator("#daystamp")).to_contain_text("25 delivery hours")
            expect(page.locator("#bills")).to_contain_text("Net customer charges")
            page.set_viewport_size({"width": 390, "height": 844})
            page.select_option("#todayAdoption", "1.00")
            page.select_option("#marketPeriod", "historical")
            expect(page.locator("#todayKpis")).to_contain_text("+$1,002,107")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1")
            assert not errors, errors
            print("Passed GCP results, 48 fixed-order scenarios, local dashboard controls, group scope, paired comparison, cap, DST, CSV download and phone layout.")


if __name__ == "__main__":
    main()
