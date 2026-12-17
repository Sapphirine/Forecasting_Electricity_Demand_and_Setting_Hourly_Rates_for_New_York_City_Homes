"""Package the verified replay into browser-readable daily files, usable from file://."""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["policy", "response", "forecast"]


def write_js(path, variable, contents):
    serialized = json.dumps(contents, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    path.write_text(f"{variable}={serialized};\n", encoding="utf-8")


def series(v):
    return np.asarray(v, dtype=float).round(6).tolist()


def ledger(g):
    return {
        "ref": g.reference_usd.sum(), "gross": g.gross_usd.sum(), "net": g.net_usd.sum(),
        "rebate": g.rebate_usd.sum(), "recipients": int(g.recipient.sum()), "count": len(g),
        "median": g.bill_change_pct.median(), "p90": g.bill_change_pct.quantile(.9),
    }


def main():
    source = ROOT / "outputs/policy"
    out = ROOT / "dashboard/data"
    out.mkdir(exist_ok=True, parents=True)
    hours = pd.read_parquet(source / "hourly.parquet").sort_values("timestamp_utc")
    groups = pd.read_parquet(source / "group_hourly.parquet").sort_values("timestamp_utc")
    bills = pd.read_parquet(source / "household_monthly.parquet")
    costs = pd.read_csv(source / "portfolio_monthly.csv").set_index(["month", *KEY, "allowance"])
    context = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    forecasts = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index("timestamp_utc")
    if (ROOT / "outputs/tariff_contest/choice.json").exists():
        from tariff_replay_view import selected_tariff_frames
        weather_by_day = hours.groupby("date").weather_class.first()
        h, g, b, c = selected_tariff_frames(ROOT, weather_by_day)
        hours = pd.concat([hours, h], ignore_index=True).sort_values("timestamp_utc")
        groups = pd.concat([groups, g], ignore_index=True).sort_values("timestamp_utc")
        bills = pd.concat([bills, b], ignore_index=True)
        costs = pd.concat([costs, c])
    group_lookup = dict(tuple(groups.groupby(["date", *KEY], sort=False)))
    group_names = ["all", *sorted(bills.group.unique())]
    index = {
        "count": bills.household_id.nunique(), "dates": [], "groups": group_names,
        "cases": hours[KEY].drop_duplicates().sort_values(KEY).values.tolist(),
        "allowances": [str(float(x)) for x in sorted(bills.allowance.unique())],
        "defaultAllowance": "0.02", "monthly": {},
    }
    for keys, b in bills.groupby(["month", *KEY, "allowance"], sort=False):
        month, policy, response, forecast, limit = keys
        case = "|".join((policy, response, forecast))
        amounts = {"all": ledger(b), **{g: ledger(x) for g, x in b.groupby("group")}}
        index["monthly"].setdefault(month, {}).setdefault(case, {})[str(float(limit))] = {
            "groups": amounts, "cost": float(costs.at[keys, "cost_usd"])
        }
    for date, day in hours.groupby("date", sort=True):
        utc = pd.DatetimeIndex(day.timestamp_utc.drop_duplicates().sort_values())
        local = utc.tz_convert("America/New_York")
        wx = day.weather_class.iat[0]
        d = {
            "hours": local.strftime("%H:%M %Z").tolist(), "weatherClass": wx,
            "da": series(context.loc[utc, "da_usd_mwh"] / 10),
            "rt": series(context.loc[utc, "rt_usd_mwh"] / 10),
            "temp": float(context.loc[utc, "temp_c"].mean()),
            "forecastTemp": float(forecasts.loc[utc, "forecast_temp_c"].mean()),
            "base": {}, "cases": {},
        }
        for key, s in day.groupby(KEY, sort=False):
            assert s.timestamp_utc.is_unique and len(s) == len(utc)
            name = "|".join(key)
            group = group_lookup[(date, *key)]
            curves = {}
            def add_group(name, frame):
                d["base"].setdefault(name, series(frame.baseline_kwh))
                curves[name] = {"load": series(frame.actual_kwh), "shift": float(frame.shifted_kwh.sum())}
            add_group("all", s)
            for g, v in group.groupby("group"):
                add_group(g, v)
            # The ledger records the committed order, including any adjustment.
            d["cases"][name] = {"groups": curves, "rate": series(s.rate_usd_kwh * 100),
                                "order": series(s.purchased_kwh), "cost": float(s.cost_usd.sum())}
        index["dates"].append([date, wx])
        if "defaultDate" not in index and d["cases"]["optimized|standard|weather"]["groups"]["all"]["shift"] > 1:
            index["defaultDate"] = date
        write_js(out / (date + ".js"), f"window.replayDays[{json.dumps(date)}]", d)
    index.setdefault("defaultDate", index["dates"][0][0])
    write_js(out / "index.js", "window.REPLAY", index)
    from build_market_replay import build as build_market
    from build_pricing import build as build_pricing
    build_market()
    build_pricing()
    print(f"Packaged {len(index['dates'])} delivery days and {len(index['cases'])} matched or diagnostic cases.")


if __name__ == "__main__":
    main()
