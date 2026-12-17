"""Exercise offline navigation, article links, search and legacy bookmarks."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
from pathlib import Path
from urllib.parse import urlsplit, unquote

from playwright.sync_api import expect, sync_playwright
from build_site_index import SITE, PAGES, index_rows


def check_font(page):
    """Wait for the actual webfont before checking layout or leaving a page."""
    assert page.evaluate("""async () => {
        const sample = '600 18px "Source Sans 3"';
        const faces = await document.fonts.load(sample);
        await document.fonts.ready;
        return faces.length > 0 && faces.every(font => font.status === 'loaded')
               && document.fonts.check(sample);
    }"""), "Expected the local Source Sans 3 face"


def check_interactions(page, home, demo):
    """Check the interaction paths used in the market presentation and on phones."""
    page.set_viewport_size({"width": 1440, "height": 810})
    page.goto(home)
    check_font(page)
    expect(page.locator("#snapshot figcaption")).to_contain_text("5,587 MW")
    page.locator("#snapshot-chart").press("Home")
    expect(page.locator("#snapshot-chart")).to_have_attribute("aria-valuenow", "1")
    page.keyboard.press("/")
    expect(page.locator("#site-query")).to_be_focused()
    page.fill("#site-query", "nonexistent-us-market-section")
    expect(page.locator(".site-search [role=status]")).to_contain_text("No matches")
    page.fill("#site-query", "thermostat")
    page.keyboard.press("ArrowDown")
    expect(page.locator(".hits a").first).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(".site-search")).to_be_hidden()

    page.goto(demo + "?marketDate=2026-11-30&period=ytd#marketExplorer")
    check_font(page)
    plot = page.locator("#mx-plot")
    expect(plot.locator("svg")).to_be_visible()
    # Moving across the plot to the drill-down button must keep a clicked date.
    plot.click(position={"x": 355, "y": 95})
    when = page.locator("#mx-time").inner_text()
    plot.hover(position={"x": 610, "y": 100})
    expect(page.locator("#mx-time")).to_have_text(when)
    plot.press("Escape")
    expect(page.locator("#mx-plot[data-pinned]")).to_have_count(0)

    # Navigation begins from the current position and ends below the sticky bar.
    page.emulate_media(reduced_motion="no-preference")
    assert page.evaluate("""() => {
        const start = scrollY;
        document.querySelector('.demo-nav a[href="#pricing"]').click();
        return scrollY === start;
    }""")
    page.wait_for_function("""() => {
        const target = document.querySelector('#pricing');
        return Math.abs(target.getBoundingClientRect().top -
            parseFloat(getComputedStyle(target).scrollMarginTop)) < 1.5;
    }""")
    expect(page.locator("#pricing")).to_be_focused()
    expect(page.locator(".demo-nav [aria-current]")).to_have_attribute("href", "#pricing")
    page.emulate_media(reduced_motion="reduce")
    assert page.evaluate("""() => {
        document.querySelector('.demo-nav a[href="#todaySection"]').click();
        const target = document.querySelector('#todaySection');
        return Math.abs(target.getBoundingClientRect().top -
            parseFloat(getComputedStyle(target).scrollMarginTop)) < 1.5;
    }""")
    page.locator("#todayLoadChart").press("End")
    for chart in ("todayLoadChart", "todayPriceChart"):
        expect(page.locator("#" + chart)).to_have_attribute("aria-valuenow", "24")
    expect(page.locator("#todayDetail")).to_contain_text("23:00")

    # An empty local year file cannot leave the previous totals downloadable.
    page.evaluate("""() => {
        const append = document.head.append.bind(document.head);
        document.head.append = tag => {
            if (!tag.src.endsWith("market-2024.js")) return append(tag);
            document.head.append = append;
            queueMicrotask(() => tag.dispatchEvent(new Event("load")));
        };
    }""")
    page.fill("#mx-date", "2024-02-29")
    expect(page.locator("#mx-retry")).to_be_visible()
    expect(page.locator("#mx-saved")).to_have_text("—")
    expect(page.locator("#mx-export")).to_be_disabled()
    page.click("#mx-retry")
    expect(page.locator("#mx-range")).to_contain_text("Feb 29, 2024")
    expect(page.locator("#mx-export")).to_be_enabled()
    expect(page.locator("#mx-retry")).to_be_hidden()

    page.set_viewport_size({"width": 390, "height": 844})
    header = page.locator(".wf-table th").all_text_contents()
    labels = page.locator(".wf-table tbody tr").first.locator("td[data-label]")
    assert labels.evaluate_all("cells => cells.map(c => c.dataset.label)") == header[1:]
    assert labels.evaluate_all("""cells => cells.every(c =>
        getComputedStyle(c, '::before').content.includes(c.dataset.label))""")
    page.click('a[href="#comparisons/strictPolicy"]')
    expect(page.locator("#comparisonStudy")).to_have_value("strictPolicy")
    expect(page.locator("#experiments h2").first).to_be_in_viewport()
    page.emulate_media(reduced_motion="no-preference")


def check_site(page, site):
    home = (site / "index.html").as_uri()
    demo = (site / "demo.html").as_uri()
    targets = {}
    links = set()
    for name in PAGES:
        path = site / (name + ".html")
        page.goto(path.as_uri())
        check_font(page)
        expect(page.locator("main h1")).to_have_count(1)
        expect(page.locator(".primary a")).to_have_count(5)
        expect(page.locator(".primary a[aria-current]")).to_have_attribute("href", path.name)
        ids = page.locator("[id]").evaluate_all("nodes => nodes.map(n=>n.id)")
        assert len(ids) == len(set(ids)), path
        targets[path.name] = set(ids)
        links.update(page.locator("a[href]").evaluate_all("nodes => nodes.map(n=>n.href)"))
        if name == "methods":
            expect(page.locator(".contents a")).to_have_count(8)
            page.locator(".contents a").last.click()
            expect(page.locator("#november h2")).to_be_in_viewport()
            toggle = page.locator("#november details").first
            toggle.locator("summary").click()
            expect(toggle).to_have_attribute("open", "")
        for width in [1366, 992, 876, 810, 390, 320]:
            page.set_viewport_size({"width":width, "height":835})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), (name, width)
            if width >= 876:
                assert page.evaluate("""document.querySelector('.primary').getBoundingClientRect().right
                                        < document.querySelector('.find').getBoundingClientRect().left"""), width
            else:
                page.locator(".menu-button").click()
                expect(page.locator(".primary")).to_be_visible()
                page.keyboard.press("Escape")
                expect(page.locator(".primary")).not_to_be_visible()
        page.set_viewport_size({"width":1366, "height":845})
    rows = index_rows(site)
    assert page.evaluate("window.GRID_INDEX") == rows, "Rebuild with scripts/build_site_index.py"
    links.update((site / row[0].split("#")[0]).as_uri() + "#" + row[0].split("#")[1] for row in rows)
    for href in links:
        parsed = urlsplit(href)
        if parsed.scheme == "file":
            dest = Path(unquote(parsed.path))
            assert dest.is_file() and dest.is_relative_to(site.parent), href
            if dest.name in targets and parsed.fragment:
                assert parsed.fragment.split("/")[0] in targets[dest.name], href

    page.goto(home)
    check_font(page)
    page.click(".find")
    page.fill("#site-query", "thermostat")
    page.locator('.hits a[href="methods.html#thermostats"]').click()
    check_font(page)
    expect(page.locator("#thermostats h2")).to_be_in_viewport()
    page.set_viewport_size({"width":390, "height":844})
    page.click(".menu-button")
    page.click('.primary a[href="demo.html"]')
    expect(page.locator("#mx-saved")).to_have_text("+$66,765")
    check_font(page)
    page.click(".events li:first-child a")
    expect(page.locator("#mx-saved")).to_have_text("+$934,755")
    page.click(".events li:last-child a")
    expect(page.locator("#mx-rt")).to_contain_text("$3,207.74")
    page.goto(demo + "?marketDate=2026-11-30&period=ytd#marketExplorer")
    expect(page.locator("#mx-saved")).to_have_text("+$934,755")
    check_font(page)
    page.goto(home + "#pricing")
    expect(page.locator("#pc-figures")).to_contain_text("$125.35")
    check_font(page)
    assert page.url == demo + "#pricing"
    page.goto(home + "?policy=risk1_price&date=2018-09-24")
    expect(page.locator("#policy")).to_have_value("risk1_price")
    check_font(page)
    expect(page.locator("#householdSection h2").first).to_be_in_viewport()
    page.goto((site / "lab.html").as_uri() + "#comparisons/strictPolicy")
    expect(page.locator("#comparisonStudy")).to_have_value("strictPolicy")
    expect(page.locator("#experiments h2").first).to_be_in_viewport()
    check_font(page)
    check_interactions(page, home, demo)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--site", type=Path, default=SITE)
    args = parser.parse_args()
    with sync_playwright() as pw, pw.chromium.launch(executable_path=args.browser) as browser:
        page = browser.new_page(viewport={"width":1366, "height":845}, offline=True)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("requestfailed", lambda request: errors.append((request.url,request.failure)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        count = check_site(page, args.site.resolve())
        assert not errors, errors
        print(f"Verified 5 pages, local font, 6 screen widths, {count} search entries, bookmarks, smooth and reduced motion, pinned charts, retry and phone labels.")


if __name__ == "__main__":
    main()
