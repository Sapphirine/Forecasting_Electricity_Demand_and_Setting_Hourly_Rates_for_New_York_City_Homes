"""Reconcile the complete offline history, displayed costs and CSV with the GCP run."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "outputs/gcp_review"
NY = "America/New_York"
ORDERS = ["blend", "neural_combined", "blend_single5", "blend_graph5"]


def check_history(site=ROOT / "dashboard"):
    ledger = pd.read_parquet(REVIEW / "forecasts/ledger.parquet")
    test = ledger.loc[ledger.period == "test"]
    orders = pd.read_parquet(REVIEW / "policy/orders.parquet")
    source = test.join(orders[["blend_single5", "blend_graph5"]]).tz_convert(NY)
    raw = (site / "data/market-history.js").read_text()
    payload = json.loads(
        raw.removeprefix("window.ZONE_J_HISTORY=").strip().removesuffix(";")
    )
    assert payload["timeZone"] == NY
    assert len(source) == 43080 and len(payload["days"]) == 1795
    assert list(payload["days"]) == list(
        pd.date_range("2022-01-01", "2026-11-30").strftime("%Y-%m-%d")
    )
    records = []
    joined = {}
    for year in range(2022, 2027):
        if year != 2026:
            js = (site / f"data/market-{year}.js").read_text()
            prefix = f'window.ZONE_J_HISTORY.years["{year}"]='
            assert js.startswith(prefix)
            part = json.loads(js[len(prefix):].strip().removesuffix(";"))
        else:
            part = payload["years"][str(year)]
        assert all(day.startswith(str(year)) for day in part)
        joined.update(part)
    assert list(joined) == payload["days"]
    for day, (epoch, rows) in joined.items():
        local = pd.Timestamp(day, tz=NY)
        assert epoch == local.timestamp()
        assert (
            len(rows) == (local + pd.DateOffset(days=1) - local).total_seconds() / 3600
        )
        records.extend(rows)
    np.testing.assert_allclose(source[payload["columns"]], records, rtol=0, atol=1e-9)
    return source


def costs(records, strategy):
    order = records[strategy]
    charge = (
        (order - records.blend).abs() / 2
        if strategy.startswith("blend_")
        else order * 0
    )
    da, rt, load = records.da_usd_mwh, records.rt_usd_mwh, records.zone_load_mw
    p7 = records.operator_mw * da + (load - records.operator_mw) * rt
    cost = order * da + (load - order) * rt + charge
    return charge, p7, cost


def signed(value):
    sign = "+" if value > 0 else "−" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def check_comparison(page, records):
    """Reconcile the four rows against costs grouped by New York delivery day."""
    expect(page.locator("#mx-coverage")).to_contain_text(f"{len(records):,} hours")
    rows = page.locator("#mx-orders tbody tr")
    expect(rows).to_have_count(4)
    blend = costs(records, "blend")[2]
    for i, strategy in enumerate(ORDERS):
        charge, p7, cost = costs(records, strategy)
        daily = (p7 - cost).groupby(records.index.normalize()).sum()
        worst = daily.idxmin()
        worst_label = f"{worst:%b} {worst.day}, {worst.year}"
        row = rows.nth(i)
        expect(row.locator("th")).to_have_text(page.locator(f"#mx-order [value={strategy}]").inner_text())
        expect(row.locator("td")).to_have_text([
            signed(daily.sum()), signed((blend - cost).sum()), f"${charge.sum():,.0f}",
            f"{signed(daily.min())} {worst_label}",
        ])
        expect(row.locator("time")).to_have_attribute("datetime", str(worst.date()))


def check_ranges(page, url, source):
    page.goto(url + "#mx-comparison")
    check_comparison(page, source.loc["2026-11-26"])
    expect(page.locator("#mx-orders tbody tr:last-child td").nth(1)).to_have_text("−$536")
    submit = page.locator("#mx-compare button[type=submit]")
    page.fill("#mx-start", "2024-12-31")
    page.fill("#mx-end", "2025-01-02")
    assert page.evaluate("Object.keys(ZONE_J_HISTORY.years)") == ["2026"]
    submit.click()
    check_comparison(page, source.loc["2024-12-31":"2025-01-02"])
    assert page.evaluate("Object.keys(ZONE_J_HISTORY.years)") == ["2024", "2025", "2026"]
    assert page.url == url + "#mx-comparison"
    check_costs(page, source.loc["2026-11-26"], "blend", export=True)
    page.select_option("#mx-event", "2026-11-01")
    check_comparison(page, source.loc["2024-12-31":"2025-01-02"])
    page.click("#mx-sync")
    check_comparison(page, source.loc["2026-11-01"])
    page.fill("#mx-start", "2026-11-02")
    submit.click()
    expect(page.locator("#mx-coverage")).to_contain_text("on or after")
    expect(page.locator("#mx-orders")).to_be_hidden()
    page.fill("#mx-start", "2022-01-01")
    page.fill("#mx-end", "2026-11-30")
    submit.click()
    check_comparison(page, source)
    page.set_viewport_size({"width": 320, "height": 850})
    panel = page.locator("#mx-comparison")
    assert panel.evaluate("e => e.scrollWidth <= e.clientWidth")
    labels = panel.locator("thead th").all_text_contents()[1:]
    assert panel.locator("tbody tr").first.locator("td").evaluate_all(
        "cells => cells.map(c => c.dataset.label)"
    ) == labels
    # Exclude a truncated regular day, while retaining a genuine 23-hour day.
    page.evaluate("ZONE_J_HISTORY.years['2026']['2026-03-07'][1].pop()")
    page.fill("#mx-start", "2026-03-07")
    page.fill("#mx-end", "2026-03-08")
    submit.click()
    expect(page.locator("#mx-coverage")).to_contain_text("1 of 2 days")
    check_comparison(page, source.loc["2026-03-08"])
    page.fill("#mx-end", "2026-03-07")
    submit.click()
    expect(page.locator("#mx-coverage")).to_contain_text("No complete days")
    expect(page.locator("#mx-orders tbody tr")).to_have_count(0)


def check_costs(page, records, strategy, *, export=False):
    order = records[strategy]
    da, rt, load = records.da_usd_mwh, records.rt_usd_mwh, records.zone_load_mw
    charge, p7, cost = costs(records, strategy)
    gain = p7 - cost
    expect(page.locator("#mx-saved")).to_have_text(signed(gain.sum()))
    expect(page.locator("#mx-cost")).to_have_text(f"${cost.sum():,.0f}")
    expect(page.locator("#mx-baseline")).to_have_text(f"${p7.sum():,.0f}")
    expect(page.locator("#mx-fees")).to_have_text(f"${charge.sum():,.0f}")
    expect(page.locator("#mx-peak")).to_have_text(f"{load.max():,.0f} MW")
    expect(page.locator("#mx-range")).to_contain_text(f"{len(records):,} hours")
    if not export:
        return
    with page.expect_download() as queued:
        page.click("#mx-export")
    download = queued.value
    assert download.suggested_filename.endswith(f"-{strategy}.csv")
    csv = pd.read_csv(download.path())
    assert len(csv) == len(records)
    assert pd.DatetimeIndex(csv.timestamp_utc).equals(records.index.tz_convert("UTC"))
    assert csv.hour_ny.tolist() == list(records.index.strftime("%H:%M %Z"))
    assert csv.date_ny.tolist() == list(records.index.strftime("%Y-%m-%d"))
    assert csv.order.eq(strategy).all()
    for field, expected in {
        "selected_mw": order,
        "day_ahead_usd_mwh": da,
        "real_time_usd_mwh": rt,
        "zone_load_mw": load,
        "included_fee_usd": charge,
        "p7_cost_usd": p7,
        "selected_cost_usd": cost,
        "savings_vs_p7_usd": gain,
        "cumulative_savings_usd": gain.cumsum(),
    }.items():
        np.testing.assert_allclose(csv[field], expected, rtol=0, atol=1e-6)


def check_explorer(page, url, source):
    page.goto(url + "?marketDate=2026-11-01#marketExplorer")
    expect(page.locator("#mx-date")).to_have_value("2026-11-01")
    expect(page.locator("#mx-plot svg")).to_be_visible()
    check_costs(page, source.loc["2026-11-01"], "blend", export=True)
    plot = page.locator("#mx-plot")
    plot.press("Home")
    for expected in ["01:00 EDT", "01:00 EST", "02:00 EST"]:
        plot.press("ArrowRight")
        expect(page.locator("#mx-time")).to_have_text(expected)
    page.select_option("#mx-event", "2026-03-08")
    expect(page.locator("#mx-range")).to_contain_text("23 hours")
    plot.press("Home")
    plot.press("ArrowRight")
    plot.press("ArrowRight")
    expect(page.locator("#mx-time")).to_have_text("03:00 EDT")
    page.select_option("#mx-event", "2025-07-30")
    expect(page.locator("#mx-rt")).to_contain_text("$3,207.74")
    page.select_option("#mx-event", "2026-05-12")
    expect(page.locator("#mx-rt")).to_contain_text("−$42.63")
    page.select_option("#mx-event", "2026-11-30")
    expect(page.locator("#mx-next")).to_be_disabled()
    page.click("#mx-prev")
    expect(page.locator("#mx-date")).to_have_value("2026-11-29")
    page.click("#mx-next")
    page.click('#marketExplorer [data-period="ytd"]')
    expect(page.locator("#mx-cumulative")).to_have_text("+$934,755")
    check_comparison(page, source.loc["2026"])
    for strategy in ORDERS:
        page.select_option("#mx-order", strategy)
        check_costs(
            page, source.loc["2026"], strategy, export=strategy == "blend_graph5"
        )
    for view in ["demand", "prices", "savings"]:
        page.click(f'#marketExplorer [data-view="{view}"]')
        expect(page.locator("#mx-legend")).not_to_be_empty()
    plot.press("Home")
    page.click("#mx-drill")
    expect(page.locator("#mx-date")).to_have_value("2026-01-01")
    check_costs(page, source.loc["2026-01-01"], "blend_graph5")
    page.fill("#mx-date", "2024-02-29")
    check_costs(page, source.loc["2024-02-29"], "blend_graph5")
    page.fill("#mx-date", "2022-01-01")
    expect(page.locator("#mx-prev")).to_be_disabled()
    page.select_option("#mx-event", "2026-11-26")
    page.select_option("#mx-order", "blend")
    expect(page.locator("#mx-saved")).to_have_text("+$66,765")
    for width in [1360, 1024, 810, 390, 320]:
        page.set_viewport_size({"width": width, "height": 850})
        assert page.locator("#marketExplorer").evaluate(
            """section => {
              const tabs = section.querySelector('.mx-toolbar > div');
              const csv = section.querySelector('#mx-export');
              return section.scrollWidth <= section.clientWidth + 1 &&
                tabs.lastElementChild.getBoundingClientRect().right <= csv.getBoundingClientRect().left;
            }"""
        ), f"Market controls overflow at {width}px"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", default=os.environ.get("REPLAY_CHROMIUM"))
    parser.add_argument("--page", type=Path, default=ROOT / "dashboard/demo.html")
    args = parser.parse_args()
    source = check_history(args.page.resolve().parent)
    with sync_playwright() as playwright:
        with playwright.chromium.launch(executable_path=args.browser) as browser:
            page = browser.new_page(
                viewport={"width": 1360, "height": 900}, timezone_id="Asia/Tokyo", offline=True
            )
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("requestfailed", lambda req: errors.append(req.url + " " + str(req.failure)))
            check_explorer(page, args.page.resolve().as_uri(), source)
            check_ranges(page, args.page.resolve().as_uri(), source)
            assert not errors, errors
    print(
        "Verified 43,080 market hours, four orders, custom ranges, missing days, both DST changes, YTD, hourly CSV and mobile controls."
    )


if __name__ == "__main__":
    main()
