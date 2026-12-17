"""Exercise the offline research interface and optional local question endpoint."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import json
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

ROOT=Path(__file__).resolve().parents[1]


def check_study_comparisons(page, url, site):
    page.click("[data-panel=comparisons]")
    studies = page.locator("#comparisonStudy option").evaluate_all("opts => opts.map(o => o.value)")
    assert {"scaling", "hierarchy", "weather", "quanto", "network", "grid", "chronos", "finetuning", "calibration", "archivedIntervals",
            "peakControls", "strictForecast", "strictPolicy", "matchedMeters", "midnight", "priceClock",
            "graphCvar", "regularizedRamp", "chronosMint", "jointTariffs", "winterPreheating", "thermal", "clock", "clusters", "contracts", "equity", "engines", "schedules", "verifier"} <= set(studies)
    assert {"rosterClock","shapes","weatherPairs","residualOrders","seasonal","weatherValue","increments","displacement","billGroups","conditions","protected","billLimit","incentives","recoveryPrice","recovery","meterTest","release",
            "trading","contextTests","delayed","thermostat","equipmentLimits","thermalBills",
            "matchedSpark","matchedCUDA","matchedScan"} <= set(studies)
    for key in studies:
        page.select_option("#comparisonStudy", key)
        measures = page.locator("#comparisonMetric option").evaluate_all("opts => opts.map(o => o.value)")
        for measure in measures:
            page.select_option("#comparisonMetric", measure)
            assert page.locator("#comparisonChart rect").count(), (key, measure)
            assert "NaN" not in page.locator("#comparisonChart").inner_text()
        for link in page.locator("#comparisonSource, #comparisonOtherSources a").all():
            source = link.get_attribute("href")
            assert (site / source).is_file(), source
    page.select_option("#comparisonStudy", "shapes")
    expect(page.locator("#comparisonFilters [name=tuning]")).to_have_value("published_penalty")
    expect(page.locator("#comparisonChart")).to_contain_text("5.8475")
    page.select_option("#comparisonFilters [name=tuning]", "selected")
    expect(page.locator("#comparisonChart")).to_contain_text("6.4077")
    page.select_option("#comparisonStudy", "weatherPairs")
    expect(page.locator("#comparisonFilters [name=family]")).to_have_value("manhattan")
    page.select_option("#comparisonMetric", "estimated_total")
    expect(page.locator("#comparisonChart")).to_contain_text("1,121.49")
    page.select_option("#comparisonStudy", "residualOrders")
    expect(page.locator("#comparisonChart")).to_contain_text("35.78")
    page.select_option("#comparisonStudy", "seasonal")
    expect(page.locator("#comparisonChart")).to_contain_text("-44.41")
    page.select_option("#comparisonFilters [name=block_days]", "7")
    expect(page.locator("#comparisonChart")).to_contain_text("38.77")
    page.select_option("#comparisonStudy", "recovery")
    expect(page.locator("#comparisonChart")).to_contain_text("-674.62")
    page.select_option("#comparisonFilters [name=roster]", "12854")
    expect(page.locator("#comparisonSource")).to_have_attribute("href", "../outputs/validation/nested/12854/recovery.csv")
    page.select_option("#comparisonStudy", "billLimit")
    page.select_option("#comparisonFilters [name=allowance]", "Uncapped")
    page.select_option("#comparisonMetric", "credited")
    assert set(page.locator("#comparisonChart .comparison-value").all_text_contents()) == {"0"}
    page.select_option("#comparisonStudy", "thermostat")
    expect(page.locator("#comparisonChart")).to_contain_text("168.56")
    page.select_option("#comparisonFilters [name=equipment]", "upgrade12")
    expect(page.locator("#comparisonChart")).to_contain_text("306.84")
    page.select_option("#comparisonStudy", "strictPolicy")
    expect(page.locator("#comparisonFilters [name=period]")).to_have_value("2026-Nov")
    expect(page.locator("#comparisonFilters [name=anchor]")).to_have_value("blend")
    expect(page.locator("#comparisonChart")).to_contain_text("-19,576")
    page.select_option("#comparisonStudy", "strictForecast")
    expect(page.locator("#comparisonFilters [name=period]")).to_have_value("fresh_2026_11")
    expect(page.locator("#comparisonChart")).to_contain_text("60.817")
    page.select_option("#comparisonStudy", "peakControls")
    page.select_option("#comparisonFilters [name=scenario]", "upgrade12")
    expect(page.locator("#comparisonChart")).to_contain_text("285.53")
    page.select_option("#comparisonStudy", "midnight")
    expect(page.locator("#comparisonChart")).to_contain_text("565.65")
    page.select_option("#comparisonFilters [name=scenario]", "upgrade12")
    expect(page.locator("#comparisonChart")).to_contain_text("617.37")
    page.select_option("#comparisonStudy", "chronos")
    page.select_option("#comparisonFilters [name=adaptation]", "Full fine-tuning")
    page.select_option("#comparisonFilters [name=domain]", "zonej")
    expect(page.locator("#comparisonNote")).to_contain_text("MW")
    expect(page.locator("#comparisonSource")).to_have_attribute("href", "../outputs/tsfm/full_finetune/multiscale_by_scale.csv")
    page.select_option("#comparisonStudy", "equity")
    page.select_option("#comparisonFilters [name=cohort]", "upgrade12")
    page.select_option("#comparisonFilters [name=stratum]", "vintage")
    assert page.locator("#comparisonChart rect").count() >= 2
    page.click("#comparisonTables summary")
    page.select_option("#resultTable", "tariff_economics/borough_equity.csv")
    page.fill("#resultSearch", "Bronx")
    page.click("#resultNext")
    expect(page.locator("#resultCount")).to_contain_text("11–20")
    expect(page.locator("#resultRows tbody tr").first).to_contain_text("Bronx")
    page.fill("#resultSearch", "no-such-study-row")
    expect(page.locator("#resultCount")).to_have_text("No matching rows")
    page.click("#comparisonTables summary")
    base = url.split("#")[0]
    if "gpu_benchmark/gcp_cloud/cloud_engine_summary.csv" in page.evaluate(
        "Object.keys(window.EXPERIMENTS.study_tables)"
    ):
        page.select_option("#comparisonStudy", "cloud")
        expect(page.locator("#comparisonStudy")).to_have_value("cloud")
        expect(page.locator("#comparisonTitle")).to_have_text("What does an exact city-scale query cost?")
        page.select_option("#comparisonFilters [name=engine]", "dataproc_spark_28vcpu")
        page.select_option("#comparisonFilters [name=query]", "july_partition")
        expect(page.locator("#comparisonChart rect")).to_have_count(2)
    page.select_option("#comparisonStudy", "jointTariffs")
    for scenario in ("cooling", "upgrade12"):
        page.select_option("#comparisonFilters [name=scenario]", scenario)
        page.select_option("#comparisonMetric", "daily_peak_cut_kw")
        expect(page.locator("#comparisonSource")).to_have_attribute("href", f"../outputs/thermal_bilevel/{scenario}/summary.csv")
        expect(page.locator("#comparisonChart .comparison-whisker")).to_have_count(12)
        expect(page.locator("#comparisonNote")).to_contain_text("12,854 homes")
    page.select_option("#comparisonStudy", "winterPreheating")
    expect(page.locator("#comparisonChart rect")).to_have_count(4)
    expect(page.locator("#comparisonSource")).to_have_attribute("href", "../outputs/thermal_bilevel/winter_diagnostics.csv")
    page.goto(base + ("&" if "?" in base else "?") + "panel=comparisons&study=thermal")
    expect(page.locator("#comparisonStudy")).to_have_value("thermal")
    expect(page.locator("#comparisons")).to_be_visible()
    page.select_option("#comparisonFilters [name=scenario]", "upgrade12_electrified_heating_2r2c")
    expect(page.locator("#comparisonChart")).to_contain_text("2.2633")
    expect(page.locator("#comparisonChart .comparison-whisker")).to_have_count(18)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser")
    p.add_argument("--site", type=Path, default=ROOT/"dashboard")
    p.add_argument("--url",default=(ROOT/"dashboard/demo.html").as_uri())
    p.add_argument("--screenshot",type=Path)
    a=p.parse_args()
    with sync_playwright() as p, p.chromium.launch(executable_path=a.browser) as browser:
        page=browser.new_page(viewport={"width":1360,"height":850}, offline=a.url.startswith("file:"))
        errors=[]
        page.on("pageerror",lambda ex: errors.append(str(ex)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.on("requestfailed", lambda req: errors.append(req.url + " " + str(req.failure)))
        page.on("response", lambda res: errors.append(f"{res.status} {res.url}") if res.status >= 400 else None)
        page.goto(a.url if '#' in a.url else a.url+'#experiments')
        expect(page.locator("#intervalChart svg")).to_be_visible()
        if a.screenshot:
            page.screenshot(path=a.screenshot)
        page.select_option("#model","temporal_weather_cpu");page.select_option("#forecastDay","2018-11-04")
        expect(page.locator("#forecastStats")).to_contain_text("25 hours")
        page.click("[data-panel=challenge]")
        expect(page.locator("#challengeResults")).to_contain_text("156.58")
        expect(page.locator("#challengeResults")).to_contain_text("146.61")
        page.select_option("#challengeYear","2022")
        expect(page.locator("#challengeResults")).to_contain_text("114.90")
        page.select_option("#challengeStudy","new250")
        expect(page.locator("#challengeResults")).to_contain_text("8.99")
        page.select_option("#challengeStudy","monthly")
        expect(page.locator("#challengeResults")).to_contain_text("28.46")
        page.select_option("#challengeStudy","cityRetail")
        expect(page.locator("#challengeStats")).to_contain_text("19.88")
        page.select_option("#challengeStudy","retail")
        expect(page.locator("#challengeStats")).to_contain_text("576")
        page.select_option("#challengeStudy","partitions")
        spark = page.evaluate("EXPERIMENTS.partition_times.find(r => r.engine === 'spark8' && r.study === 'citywide12854' && r.query === 'all_months')")
        expect(page.locator("#challengeResults")).to_contain_text(f"{spark['median']:.3f}")
        expect(page.locator("#challengeStats")).to_contain_text(f"{spark['household_hours']:,}")
        page.select_option("#challengeStudy","domain")
        expect(page.locator("#challengeStats")).to_contain_text("600 of 600")
        expect(page.locator("#challengeResults")).to_contain_text("264.21")
        page.select_option("#challengeStudy","dflGrid")
        for label in ("Purchase reference", "Combined forecast", "Issued P-7"):
            expect(page.locator("#challengeResults")).to_contain_text(label)
        expect(page.locator("#challengeArchBox")).to_contain_text("different reference orders")
        expect(page.locator("#challengeResults")).to_contain_text("+$0.0217")
        expect(page.locator("#challengeResults")).to_contain_text("−$0.0009")
        page.select_option("#challengeStudy","electrification")
        expect(page.locator("#challengeStats")).to_contain_text("408.9")
        page.click("a[href^='demo.html?policy=risk1_price']")
        expect(page.locator("#policy")).to_have_value("risk1_price")
        expect(page.locator("#daystamp")).to_contain_text("2018-09-24")
        page.evaluate("document.fonts.ready")
        page.go_back()
        check_study_comparisons(page, a.url, a.site.resolve())
        page.click("[data-panel=housing]")
        for study in page.evaluate("window.HOUSING"):
            page.select_option("#housingStudy", study["key"])
            expect(page.locator("#housingTable tbody tr")).to_have_count(len(study["rows"]))
            expect(page.locator("#housingTable")).to_contain_text(study["rows"][0][1])
            expect(page.locator("#housingDetail")).to_have_text(study["interpretation"])
            expect(page.locator("#housingScores")).to_have_attribute("href", "../" + study["scores"])
        page.click("[data-panel=hedges]");page.select_option("#rule","q90")
        expect(page.locator("#riskStats")).to_contain_text("$12,849.72")
        page.select_option("#arm","no_weather")
        expect(page.locator("#riskChart .point")).to_have_count(6)
        page.click("[data-panel=replication]");expect(page.locator("#repBars")).to_contain_text("9.80")
        page.select_option("#study","grid");page.select_option("#studyYear","2025")
        expect(page.locator("#repBars")).to_contain_text("265.03")
        page.select_option("#study","monthly");expect(page.locator("#repStats")).to_contain_text("4,146")
        page.click("#repDetail a")
        expect(page.locator("#housingStudy")).to_have_value("registry")
        expect(page.locator("#housingTable")).to_contain_text("28.458")
        expect(page.locator("#housingTable")).to_contain_text("30.239")
        page.click("[data-panel=replication]")
        page.select_option("#study","full");expect(page.locator("#repStats")).to_contain_text("12,854")
        page.click("[data-panel=transfer]");expect(page.locator("#transferStats")).to_contain_text("900")
        page.click("[data-panel=audit]");expect(page.locator("#revisionTable tbody tr")).to_have_count(3)
        page.select_option("#auditArm","no_weather");expect(page.locator("#revisionTable tbody tr")).to_have_count(2)
        page.click("[data-panel=evidence]")
        expect(page.locator("#evidenceScope")).to_have_value("all")
        cards = [card for path in ("outputs/evidence/cards.json", "outputs/evidence/housing/cards.json")
                 for card in json.loads((ROOT / path).read_text())]
        assert page.locator("#card option").evaluate_all("opts => opts.map(o => o.value)") == [card["id"] for card in cards]
        rebound = next(card for card in cards if card["id"] == "cluster_rebound")
        page.select_option("#card", rebound["id"])
        expect(page.locator("#answer")).to_contain_text(rebound["answer"])
        for source in rebound["sources"]:
            link = page.locator("#answer a", has_text=source["path"])
            expect(link).to_have_attribute("title", "SHA-256 " + source["sha256"])
        page.select_option("#card","margin")
        expect(page.locator("#answer")).to_contain_text("1,415.57")
        page.select_option("#evidenceScope", "housing")
        page.select_option("#card", "mfred_forecast")
        expect(page.locator("#answer")).to_contain_text("8.11")
        page.select_option("#evidenceScope", "release")
        release_cards = [card for name in ("systems_cards", "thermal_cards")
                         for card in json.loads((ROOT / f"outputs/evidence/{name}.json").read_text())]
        assert page.locator("#card option").evaluate_all("opts => opts.map(o => o.value)") == [c["id"] for c in release_cards]
        for card in release_cards:
            page.select_option("#card", card["id"])
            expect(page.locator("#answer")).to_contain_text(card["answer"])
            for source in card["sources"]:
                expect(page.locator("#answer a", has_text=source["path"])).to_have_attribute("title", "SHA-256 " + source["sha256"])
        page.select_option("#evidenceScope", "benchmark")
        if "ask=1" in a.url:
            page.fill("#question","How much did rebates cost under the two percent cap?")
            page.click("#freeForm button");expect(page.locator("#answer .source").first).to_be_visible(timeout=60000)
        page.set_viewport_size({"width":390,"height":844})
        for panel in ["forecasts","challenge","comparisons","housing","hedges","replication","transfer","audit","evidence"]:
            page.click(f"[data-panel={panel}]")
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1"),panel
        page.click("[data-panel=comparisons]")
        for key in ("strictForecast", "strictPolicy", "matchedMeters", "peakControls", "midnight", "priceClock"):
            page.select_option("#comparisonStudy", key)
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1"),key
        assert not errors,errors
    print("Research viewer passed study charts, cohort filters, full table search, public source links, "
          "ledger and evidence controls, and phone layouts with zero browser errors.")


if __name__=="__main__":main()
