"""Drive the complete pricing experiment in an offline Chromium browser."""

import argparse
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def numbers(element):
    return [
        float(s.replace("$", "").replace(",", "").replace("−", "-").split()[0])
        for s in element.all_text_contents()
    ]


def orders(page, n):
    folder = VAL / "nested" / str(n)
    q = pd.read_parquet(folder / "orders.parquet").set_index("timestamp_utc")
    flats = (
        pd.read_parquet(folder / "hourly.parquet")
        .query("policy=='flat'")
        .set_index("timestamp_utc")
    )
    spread = flats.rt_usd_mwh - flats.da_usd_mwh
    days = q.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
    effects = pd.read_csv(folder / "effects.csv").set_index("pair")
    page.click("[data-compare=orders]")
    page.select_option("#pc-size", str(n))
    for model, a, b in (
        ("HW", "no_weather_kwh", "weather_kwh"),
        ("PF", "same_past", "same_issued"),
    ):
        page.select_option("#pc-model", model)
        for rule in ("fractional", "whole"):
            page.select_option("#pc-round", rule)
            before, after = q[a] / 1000, q[b] / 1000
            if rule == "whole":
                before, after = np.floor(before + 0.5), np.floor(after + 0.5)
            savings = ((after - before) * spread).groupby(days).sum()
            last = (
                (before != after).sum()
                if rule == "whole"
                else effects.at[model, "response_usd"]
            )
            expected = [
                (q[a] - q.actual_kwh).abs().mean(),
                (q[b] - q.actual_kwh).abs().mean(),
                savings.sum(),
                last,
            ]
            np.testing.assert_allclose(
                numbers(page.locator("#pc-figures strong")),
                expected,
                atol=0.0051,
                rtol=0,
            )
            with page.expect_download() as queued:
                page.click("#pc-export")
            csv = pd.read_csv(queued.value.path())
            require(csv.day.tolist() == savings.index.tolist(), "Changed price dates")
            np.testing.assert_allclose(csv.purchase_usd, savings, atol=1e-7, rtol=0)
            np.testing.assert_allclose(
                csv.cumulative_usd, savings.cumsum(), atol=1e-7, rtol=0
            )
            plot = page.locator("#pc-plot")
            for key, date in [
                ("Home", "Jul 1"),
                ("ArrowRight", "Jul 2"),
                ("End", "Dec 31"),
            ]:
                plot.press(key)
                expect(page.locator("#pc-cursor")).to_contain_text(date)


def compare(page, n):
    folder = VAL / "nested" / str(n)
    table = pd.read_csv(folder / "rates/caps.csv")
    behavior = pd.read_csv(folder / "rates/incentives.csv")
    require(len(behavior) == 48, "Missing credit scenarios")
    prices = pd.read_csv(folder / "rates/recovery_prices.csv").set_index(
        ["policy", "allowance"]
    )
    months = (
        pd.read_csv(folder / "rates/recovery_months.csv")
        .set_index(["policy", "allowance"])
        .sort_index()
    )
    rates = pd.read_csv(folder / "rates/summary.csv").set_index("policy")
    reference = table.query("policy=='flat'").net_usd.iloc[0]
    page.click("[data-compare=tariffs]")
    require(len(rates) == 11 and len(table) == 44, "Missing policy or bill limit")
    for key in rates.index:
        page.select_option("#pc-rate", key)
        for row in table[table.policy == key].itertuples():
            value = (
                str(round(100 * row.allowance))
                if np.isfinite(row.allowance)
                else "none"
            )
            page.select_option("#pc-cap", value)
            actual = numbers(page.locator("#pc-outcomes strong"))
            np.testing.assert_allclose(
                actual,
                [
                    rates.at[key, "average_cut_kw"],
                    rates.at[key, "saving_usd"],
                    row.net_usd - reference,
                    row.margin_usd,
                ],
                atol=0.0051,
                rtol=0,
            )
            expect(page.locator("#pc-incidence")).to_contain_text(
                f"{int(row.paying_more):,} higher"
            )
            money = numbers(page.locator("#pc-money td"))
            np.testing.assert_allclose(
                money,
                [
                    reference,
                    row.net_usd + row.rebate_usd,
                    row.rebate_usd,
                    row.net_usd,
                    rates.at[key, "cost_usd"],
                    row.margin_usd,
                ],
                atol=0.0051,
                rtol=0,
            )
            index = (key, row.allowance)
            available = behavior[
                (behavior.policy == key) & (behavior.allowance == row.allowance)
            ]
            control = page.locator("#pc-incentives")
            if available.empty:
                expect(control).to_be_hidden()
            else:
                expect(control).to_be_visible()
                control.evaluate("el => el.open=true")
                costs = available.set_index("rule").loc[
                    ["gross", "to_date", "full_month"]
                ]
                cols = [
                    "shifted_kwh",
                    "average_cut_kw",
                    "saving_usd",
                    "net_gain_usd",
                    "worse_than_passive",
                ]
                rendered = np.array(
                    numbers(page.locator("#pc-choice-table td"))
                ).reshape(len(cols), 3)
                for j, c in enumerate(cols):
                    np.testing.assert_allclose(
                        rendered[j], costs[c], rtol=0, atol=0.0501 if j == 0 else 0.0051
                    )
                expect(page.locator("#pc-choice-source")).to_have_attribute(
                    "href", f"../outputs/validation/nested/{n}/rates/incentives.csv"
                )
            entry = prices.loc[index]
            collection = months.loc[index].sort_values("month")
            for mode in ("actual", "prior", "fixed", "reset"):
                page.select_option("#pc-reference", mode)
                values = numbers(page.locator("#pc-receipts td"))
                price = {
                    "prior": entry.prior_reference_cents,
                    "reset": entry.funded_reference_cents,
                }.get(mode, entry.old_reference_cents)
                rise = (
                    entry.adder_cents
                    if mode == "fixed"
                    else price - entry.old_reference_cents
                )
                margin = collection[mode + "_margin_usd"]
                above = collection[mode + "_above"].sum()
                np.testing.assert_allclose(
                    values[:2], [rise, price], atol=0.000051, rtol=0
                )
                np.testing.assert_allclose(
                    values[2:], [margin.sum(), above], atol=0.0051, rtol=0
                )
                bars = page.locator("#pc-months div span:last-child")
                np.testing.assert_allclose(numbers(bars), margin, atol=0.0051, rtol=0)
                expect(page.locator("#pc-month-note")).to_contain_text(
                    f"{(margin < -1e-7).sum()} of 6"
                )
    for kind, source in [("price", "prices"), ("month", "months")]:
        expect(page.locator(f"#pc-{kind}-source")).to_have_attribute(
            "href", f"../outputs/validation/nested/{n}/rates/recovery_{source}.csv"
        )
    page.click("[data-compare=weight]")
    expect(page.locator("#pc-scatter circle")).to_have_count(9)
    plot = page.locator("#pc-lambda")
    weights = pd.read_csv(folder / "balanced/summary.csv")
    rows = weights[weights.policy.str.startswith("balanced_")].copy()
    rows["weight"] = rows.policy.str.removeprefix("balanced_").astype(float)
    for i, r in enumerate(rows.sort_values("weight").itertuples()):
        plot.press("Home" if i == 0 else "ArrowRight")
        expect(page.locator("#pc-weight-value")).to_contain_text(f"${r.weight:,.2f}")
        np.testing.assert_allclose(
            numbers(page.locator("#pc-frontier td")),
            [r.average_cut_kw, r.worse_days, r.saving_usd, r.shifted_kwh, r.margin_usd],
            atol=0.051,
            rtol=0,
        )


def rehearse(page):
    """Follow the citywide market, order, tariff and bill sequence in the live script."""
    expect(page.locator("#mx-date")).to_have_value("2026-11-30")
    expect(page.locator("#mx-order")).to_have_value("blend")
    expect(page.locator("[data-period=day]")).to_have_attribute("aria-pressed", "true")
    page.click("[data-period=ytd]")
    expect(page.locator("#mx-saved")).to_have_text("+$934,755")
    expect(page.locator("#mx-range")).to_contain_text("334 days")
    page.click('.demo-nav a[href="#pricing"]')
    expect(page.locator("#pc-title")).to_be_in_viewport()
    expect(page.locator("#pc-size")).to_have_value("100")
    expect(page.locator("#pc-model")).to_have_value("HW")
    expect(page.locator("#pc-round")).to_have_value("fractional")
    plot = page.locator("#pc-plot")
    plot.click()
    plot.press("End")
    expect(page.locator("#pc-cursor")).to_contain_text("Dec 31")
    expect(page.locator("#pc-cursor")).to_contain_text("$125.35")
    page.select_option("#pc-round", "whole")
    expect(plot).to_contain_text("No order changes")
    page.select_option("#pc-size", "1000")
    expect(page.locator("#pc-figures")).to_contain_text("$597.35")
    expect(page.locator("#pc-matrix")).to_contain_text("$1,188.55")
    page.select_option("#pc-size", "100")
    page.select_option("#pc-round", "fractional")
    page.click("[data-compare=tariffs]")
    expect(page.locator("#pc-rate")).to_have_value("peak")
    expect(page.locator("#pc-cap")).to_have_value("2")
    outcomes = page.locator("#pc-outcomes")
    expect(outcomes).to_contain_text("10 days")
    page.select_option("#pc-rate", "cost")
    expect(outcomes).to_contain_text("35 days")
    page.select_option("#pc-rate", "peak")
    expect(outcomes).to_contain_text("−$1,176.78")
    expect(page.locator("#pc-bill-panel #pc-incidence")).to_contain_text("401 higher")
    page.select_option("#pc-cap", "0")
    expect(outcomes).to_contain_text("−$1,280.56")
    expect(outcomes).to_contain_text("0.334 kW")
    expect(page.locator("#pc-incidence")).to_contain_text("0 higher")
    page.select_option("#pc-cap", "2")


def layout(page):
    for width in (1366, 810, 540, 390, 320):
        page.set_viewport_size(dict(width=width, height=850))
        for key in ("orders", "tariffs", "weight"):
            page.click(f"[data-compare={key}]")
            if key == "tariffs":
                page.select_option("#pc-rate", "peak")
                page.select_option("#pc-cap", "2")
                page.locator("#pc-incentives").evaluate("el => el.open=true")
                expect(page.locator("#pc-choice-table")).to_be_visible()
            require(
                page.evaluate("""() => {
                const el = document.querySelector("#pricing");
                return el.scrollWidth<=el.clientWidth+1 && document.documentElement.scrollWidth<=innerWidth+1;
            }"""),
                f"Pricing overflow for {width}px {key}",
            )
    page.set_viewport_size(dict(width=1366, height=850))


def resilience(page):
    # Missing Jan 1 used to select a negative slice offset. Score the available
    # rows only and ensure the visible label warns about the incomplete year.
    page.evaluate("delete window.ZONE_J_HISTORY.years['2026']['2026-01-01']")
    page.locator("#mx-date").fill("2026-01-03")
    page.locator("#mx-date").dispatch_event("change")
    page.click("[data-period=ytd]")
    expect(page.locator("#mx-message")).to_contain_text("missing 1 day")
    expect(page.locator("#mx-range")).to_contain_text("48 hours")
    page.select_option("#mx-event", "2022-12-24")
    expect(page.locator("#mx-plot svg")).to_be_visible()
    expect(page.locator("#mx-export")).to_be_enabled()
    page.select_option("#weatherClass", "any")
    page.evaluate("""() => {
        const append = document.head.append.bind(document.head);
        document.head.append = script => {
            if (!script.src.endsWith('2018-11-02.js')) return append(script);
            document.head.append = append;
            queueMicrotask(() => script.dispatchEvent(new Event('load')));
        };
    }""")
    page.select_option("#day", "2018-11-02")
    expect(page.locator("#status")).to_contain_text("retry")
    page.locator("#day").dispatch_event("change")
    expect(page.locator("#daystamp")).to_contain_text("2018-11-02")
    for i in range(5, 19):
        page.select_option("#day", f"2018-11-{i:02d}")
    expect(page.locator("#daystamp")).to_contain_text("2018-11-18")
    expect(page.locator("script[src^='data/2018-']")).to_have_count(0)
    expect(page.locator("#kpis")).to_contain_text("vs unshifted")
    page.click(".demo-nav a[href='#experiments']")
    expect(page.locator("#experiments")).to_have_attribute("data-ready", "true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser")
    p.add_argument("--page", type=Path, default=ROOT / "dashboard/demo.html")
    args = p.parse_args()
    with (
        sync_playwright() as pw,
        pw.chromium.launch(executable_path=args.browser) as browser,
    ):
        page = browser.new_page(viewport=dict(width=1366, height=850), offline=True)
        errors = []
        requested = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda r: errors.append(r.url))
        page.on("request", lambda r: requested.append(urlsplit(r.url).path))
        page.goto(args.page.resolve().as_uri() + "#pricing")
        expect(page.locator("#content")).to_be_visible()
        expect(page.locator("#pc-order-panel #pc-plot svg")).to_be_visible()
        require(
            not any(s.endswith(("/data/lab.js", "/market-2022.js")) for s in requested),
            "Initial delivery requires an unrelated study bundle",
        )
        page.goto(args.page.resolve().as_uri() + "?marketDate=2026-11-30#marketExplorer")
        rehearse(page)
        for n in (100, 1000, 12854):
            orders(page, n)
            compare(page, n)
        layout(page)
        resilience(page)
        require(not errors, errors)
    print(
        "Rehearsed all four steps. Verified 12 daily exports, 132 bill comparisons, 528 reference scenarios, 144 household responses, 27 peak penalties, five widths, retries and partial-year input."
    )


if __name__ == "__main__":
    main()
