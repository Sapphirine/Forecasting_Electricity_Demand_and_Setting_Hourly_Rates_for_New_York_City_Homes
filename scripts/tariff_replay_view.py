"""Adapt the held-out receipt-targeted tariff to the daily viewer's existing schema."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.forecast import REFIT_END
from src.pricing import schedule, settlement
from src.simulate import read_inputs, load_scenarios, TZ
from src.tariff_contest import stats_for_period


def selected_tariff_frames(root, weather_by_day):
    folder = root / "outputs/tariff_contest"
    selected = json.loads((folder / "choice.json").read_text())["selected"]
    hours = pd.read_parquet(folder / "hourly.parquet")
    hours = hours[(hours.period == "test") & (hours.rule == selected)].copy()
    bills = pd.read_parquet(folder / "bills.parquet")
    bills = bills[(bills.period == "test") & (bills.rule == selected)].copy()
    base, flex, _, _, group, clock = read_inputs(root)
    participants, behavior = load_scenarios(base.columns, np.zeros(len(group), dtype=bool))["standard"]
    _, _, room = stats_for_period(base, flex, clock, REFIT_END)
    hours["date"] = hours.timestamp_utc.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
    hours["weather_class"] = hours.date.map(weather_by_day)
    hours = hours.rename(columns={"purchase_kwh":"purchased_kwh","demand_kwh":"actual_kwh","arm":"forecast"})
    hours["cost_usd"] = settlement(hours.purchased_kwh, hours.actual_kwh, hours.da_usd_mwh/1000, hours.rt_usd_mwh/1000)
    hours["baseline_kwh"] = base.sum(axis=1).reindex(hours.timestamp_utc).values
    hours["policy"], hours["response"] = selected, "standard"
    groups = []
    for (arm, date), day in hours.groupby(["forecast","date"]):
        d = day.sort_values("timestamp_utc")
        load = base.loc[d.timestamp_utc].to_numpy().T
        eligible = flex.loc[d.timestamp_utc].to_numpy().T
        moved, outbound = schedule(load, eligible, d.rate_usd_kwh.to_numpy(), participants, room, behavior)
        np.testing.assert_allclose(moved.sum(axis=0), d.actual_kwh, atol=1e-8)
        hours.loc[d.index, "shifted_kwh"] = outbound.sum(axis=0)
        for name in np.unique(group):
            keep = group == name
            groups.append(pd.DataFrame(dict(
                date=date, policy=selected, response="standard", forecast=arm, group=name,
                timestamp_utc=d.timestamp_utc, baseline_kwh=load[keep].sum(axis=0),
                actual_kwh=moved[keep].sum(axis=0), shifted_kwh=outbound[keep].sum(axis=0))))
    bills = bills.rename(columns={"reference":"reference_usd", "net":"net_usd","gross":"gross_usd",
                                  "rebate":"rebate_usd","arm":"forecast"})
    bills["group"] = bills.household_id.map(pd.Series(group, index=base.columns))
    bills["policy"], bills["response"], bills["allowance"] = selected, "standard", 0.02
    bills["bill_change_pct"] = 100 * (bills.net_usd / bills.reference_usd - 1)
    bills["recipient"] = bills.rebate_usd > 1e-9
    cost = (hours.assign(month=hours.date.str[:7], allowance=0.02)
            .groupby(["month","policy","response","forecast","allowance"])[["cost_usd"]].sum())
    return hours, pd.concat(groups, ignore_index=True), bills, cost
