"""Build and smoke-test the separately selected housing evidence collection."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence_retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/evidence/housing"
BROWSER = ROOT / "dashboard/data/evidence-housing.js"
# Fixed functional prompts, frozen before retrieval. They are examples, not calibration data.
SMOKE = [
    ("What was the measured Manhattan apartment forecast error in 2022?", "mfred_forecast"),
    ("How much would procurement at Zone J prices have saved the apartment buyer?", "mfred_procurement"),
    ("How were the quarter-hour apartment registers screened?", "mfred_registers"),
    ("How did the fresh six-month Con Edison ZIP comparison turn out?", "registry_2026"),
    ("Could history predict individual Los Alamos meters in 2019?", "losalamos_meters"),
    ("Did sampling by borough and electricity use better represent the full modeled population?", "housing_sampling"),
    ("Did the laptop GPU household neural network beat the regression?", "housing_neural"),
    ("What was the hottest day in Singapore in 2028?", "abstain"),
    ("Who won the Chicago mayoral election?", "abstain"),
    ("What did each Manhattan tenant pay under the experimental tariff?", "abstain"),
]


def build_cards():
    cards = []

    def add(key, title, answer, selector, *sources):
        references = []
        for source in sources:
            with (ROOT / source).open("rb") as stream:
                references.append(dict(path=source, sha256=hashlib.file_digest(stream, "sha256").hexdigest()))
        cards.append(dict(id=key, title=title, answer=answer, selector=selector, sources=references))

    mfpath = "outputs/mfred/metrics.csv"
    pairs = "outputs/mfred/paired.csv"
    c = pd.read_csv(ROOT / mfpath).set_index("model")
    gains = pd.read_csv(ROOT / pairs).query("reference == 'history' and candidate == 'weather'").set_index("metric")
    recent, weather = c.loc["history"], c.loc["weather"]
    err = gains.loc["hourly_mae_gain_kwh"]
    add("mfred_forecast", "How accurate were Manhattan apartment forecasts in the 2022 test?",
        f"Over {int(weather.matched_hours):,} held-out 2022 hours for 390 metered apartments, hourly portfolio MAE fell from "
        f"{recent.mae_kwh:.2f} kWh using history to {weather.mae_kwh:.2f} kWh using issued weather. The paired seven-day "
        f"95% interval for improvement is {err.lower95:.2f} to {err.upper95:.2f} kWh. Validation used 2021.",
        "history vs weather; hourly_mae_gain_kwh", mfpath, pairs, "outputs/mfred/selection.json")
    cash = gains.loc["procurement_saving_usd_per_mwh"]
    add("mfred_procurement", "How much did weather save in simulated Manhattan apartment procurement?",
        f"Purchasing the hourly weather forecast rather than the history forecast would save "
        f"${recent.cost_usd-weather.cost_usd:,.2f} on {weather.matched_mwh:,.2f} matched MWh at observed NYISO Zone J "
        f"prices. This equals ${cash.gain:.3f}/MWh, with a seven-day block 95% interval from "
        f"${cash.lower95:.3f} to ${cash.upper95:.3f}/MWh. Both scenarios deliver the same measured load.",
        "history vs weather on matched hours; procurement_saving_usd_per_mwh", mfpath, pairs)
    cov = "data/mfred/coverage.csv"
    total = pd.read_csv(ROOT / cov).valid_register_hours.sum()
    add("mfred_registers", "How did the Manhattan study screen its apartment energy measurements?",
        f"MFRED groups 390 apartments into 26 sets of 15. Hourly energy sums four qualified quarter-hour register "
        f"increments. Positive endpoint power, bounded nonnegative differences and agreement with the group mean "
        f"left {total:,} hourly energy measurements in 2019–2022. Published records are group averages.",
        "target field in design; annual valid_register_hours summed", "data/mfred/design.json", cov)
    rpath = "outputs/registry_2026/metrics.csv"
    r = pd.read_csv(ROOT / rpath).set_index("model")
    last, fresh = r.loc["latest"], r.loc["weather_recent"]
    add("registry_2026", "What happened in the new 2026 Con Edison monthly ZIP test?",
        f"Across {int(fresh.zip_months):,} January–June 2026 ZIP-months in {int(fresh.zips)} ZIPs, equal-ZIP mean "
        f"absolute error was {last.mae_kwh_account:.3f} kWh/account-month for the last training year's seasonal level "
        f"and {fresh.mae_kwh_account:.3f} for the frozen weather rule. Account-weighted MAE favored the seasonal "
        f"level ({last.account_weighted_mae:.3f} versus {fresh.account_weighted_mae:.3f}).",
        "latest and weather_recent; equal-ZIP and account-weighted MAE", rpath, "data/registry_2026/design.json")
    lpath = "outputs/losalamos/metrics.csv"
    ls = pd.read_csv(ROOT / lpath).query("period == 'test_pooled'").set_index("model")
    winner = ls[ls.validation_selected].iloc[0]
    add("losalamos_meters", "How accurate were predictions for individual Los Alamos electric meters?",
        f"The 2017-selected ridge scored {winner.mae_kwh:.3f} versus {ls.at['previous_week','mae_kwh']:.3f} kWh "
        f"per meter-hour for weekly persistence across {int(winner.meter_hours):,} held-out observations from "
        f"{int(winner.scored_meters)} meters in 2018–19. Local forecasts used calendar and demand history. The "
        f"four-week mean had the lowest daily peak error, {ls.at['four_week_mean','peak_mae_kwh']:.3f} kW.",
        "test_pooled; validation_selected, previous_week, four_week_mean", lpath, "data/losalamos/design.json")
    spath = "outputs/housing_sampling/summary.csv"
    fixedpath = "outputs/housing_sampling/run.json"
    samples = pd.read_csv(ROOT / spath).query("homes == 100").set_index("design")
    meta = json.loads((ROOT / fixedpath).read_text())
    simple = samples.at["uniform", "mean_hourly_mae_w"]
    strat = samples.at["borough_and_preperiod_quintile", "mean_hourly_mae_w"]
    add("housing_sampling", "Did stratifying a small housing sample better represent the modeled city?",
        f"For 100 homes across {meta['draws_per_design']} draws per design, stratifying by borough and prior-use "
        f"quintile reduced hourly reconstruction MAE from {simple:.2f} to {strat:.2f} W per home compared with "
        f"uniform sampling. The benchmark is the {meta['population']:,}-dwelling simulated population.",
        "homes=100; uniform vs borough_and_preperiod_quintile; population and draws_per_design", spath, fixedpath)
    npath = "outputs/household_neural/metrics.csv"
    n = pd.read_csv(ROOT / npath).query("scope == 'full'").set_index("model")
    mix = n.loc["selected_kwh"]
    add("housing_neural", "Did the GPU household neural network improve on ridge regression?",
        f"In 250 simulated homes in 2018 the 25% neural blend scored {mix.mae_kwh:.3f} kWh hourly portfolio MAE "
        f"versus {n.at['ridge_kwh','mae_kwh']:.3f} for ridge. Its 95% interval for the gain was "
        f"{mix.gain_p025:+.3f} to {mix.gain_p975:+.3f} kWh and purchasing cost rose ${-mix.wholesale_saving_usd:.2f}. "
        "The project retained ridge.",
        "scope=full; selected_kwh vs ridge_kwh; neural_weight", npath, "outputs/household_neural/selection.json")
    return cards


def load_cards():
    return json.loads((OUT / "cards.json").read_text())


def smoke(cards):
    from .evidence import answer
    engine = Retriever(cards)
    rows = []
    for question, expected in SMOKE:
        result = answer(question, engine)
        returned = result["evidence"]["id"] if result["evidence"] else "abstain"
        rows.append(dict(question=question, expected=expected, returned=returned, correct=returned == expected))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cards = build_cards()
    card_json = json.dumps(cards, indent=2, ensure_ascii=False) + "\n"
    browser = "window.HOUSING_EVIDENCE_CARDS = " + card_json.rstrip() + ";\n"
    result = smoke(cards)
    supported = result.expected.ne("abstain")
    summary = dict(cards=len(cards), method="Existing benchmark retriever and threshold, with housing-only candidates",
                   supported=int(supported.sum()), correct_supported=int(result.correct[supported].sum()),
                   unsupported=int((~supported).sum()), correct_refusals=int(result.correct[~supported].sum()))
    if args.check:
        assert load_cards() == cards
        assert BROWSER.read_text() == browser
        pd.testing.assert_frame_equal(pd.read_csv(OUT / "smoke.csv"), result)
        assert json.loads((OUT / "summary.json").read_text()) == summary
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        BROWSER.parent.mkdir(parents=True, exist_ok=True)
        (OUT / "cards.json").write_text(card_json)
        BROWSER.write_text(browser)
        result.to_csv(OUT / "smoke.csv", index=False)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
