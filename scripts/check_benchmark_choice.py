"""Rebuild the purchase comparisons in docs/benchmark-choice.md from frozen orders."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/New_York"
HOURS = pd.date_range(
    "2018-07-01", "2019-01-01", freq="h", inclusive="left", tz=TZ
).tz_convert("UTC")
ORDERS = {
    "no_weather_kwh": "H",
    "weather_kwh": "W",
    "same_past": "P",
    "same_issued": "F",
}


def daily_savings(folder, prices):
    orders = pd.read_parquet(folder / "orders.parquet").set_index("timestamp_utc")
    if not orders.index.equals(HOURS):
        raise ValueError(f"Unexpected hours in {folder}")
    q = orders[list(ORDERS)].rename(columns=ORDERS).join(prices, validate="one_to_one")
    if not np.isfinite(q.to_numpy()).all():
        raise ValueError(f"Missing order or price in {folder}")
    spread = q.rt_usd_mwh - q.da_usd_mwh
    hourly = pd.DataFrame(
        {a + b: (q[b] - q[a]) * spread / 1000 for a in "HP" for b in "WF"}
    )
    dates = hourly.index.tz_convert(TZ).tz_localize(None).normalize()
    daily = hourly.groupby(dates).sum()

    published = pd.read_csv(
        folder / "daily.csv", parse_dates=["date"], index_col="date"
    )
    effects = pd.read_csv(folder / "effects.csv", index_col="pair")
    pd.testing.assert_index_equal(daily.index, published.index, check_names=False)
    for pair in ("HW", "PF"):
        np.testing.assert_allclose(
            daily[pair], published[pair + "_purchase_usd"], atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            daily[pair].sum(), effects.at[pair, "purchase_usd"], atol=1e-8, rtol=0
        )
    return daily


def table_rows():
    prices = pd.read_parquet(
        ROOT / "data/processed/context.parquet",
        columns=["timestamp_utc", "da_usd_mwh", "rt_usd_mwh"],
    ).set_index("timestamp_utc")
    for homes in (100, 1000, 12854):
        folder = ROOT / "outputs/validation/nested" / str(homes)
        daily = daily_savings(folder, prices)
        four_weeks = daily.rolling(28).sum().dropna().lt(0)
        week = daily.rolling(7).sum().dropna().lt(0)
        if (len(daily), len(four_weeks), len(week)) != (184, 157, 178):
            raise ValueError(f"Incomplete delivery dates for {homes} homes")
        december = four_weeks.loc["2018-12"].sum()
        for pair in daily:
            yield (
                f"| {homes:,} | {pair[0]} → {pair[1]} | ${daily[pair].sum():,.2f} | "
                f"{four_weeks[pair].sum()} | {december[pair]} | {week[pair].sum()} |"
            )


if __name__ == "__main__":
    table = "\n".join(table_rows())
    print(table)
    if table not in (ROOT / "docs/benchmark-choice.md").read_text(encoding="utf-8"):
        raise ValueError("The published benchmark table differs from the replay")
