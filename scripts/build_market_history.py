"""Pack verified hourly Zone J test data for the offline market explorer."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "outputs/gcp_review"
TARGET = ROOT / "dashboard/data/market-history.js"
TIME_ZONE = "America/New_York"
ORDER_COLUMNS = ["blend_single5", "blend_graph5"]
COLUMNS = [
    "zone_load_mw",
    "operator_mw",
    "da_usd_mwh",
    "rt_usd_mwh",
    "neural_combined",
    "blend",
    *ORDER_COLUMNS,
]


def market_rows():
    ledger = pd.read_parquet(REVIEW / "forecasts/ledger.parquet")
    test = ledger.loc[ledger.period == "test"]
    orders = pd.read_parquet(REVIEW / "policy/orders.parquet")
    expected = pd.date_range(
        "2022-01-01", "2026-12-01", inclusive="left", tz=TIME_ZONE, freq="h"
    ).tz_convert("UTC")
    assert len(expected) == 43080 and test.index.equals(expected)
    assert orders.index.equals(expected)
    shared = test.columns.intersection(orders.columns)
    np.testing.assert_allclose(test[shared], orders[shared], rtol=0, atol=1e-8)
    data = test.join(orders[ORDER_COLUMNS])[COLUMNS].tz_convert(TIME_ZONE)
    assert np.isfinite(data).all().all()
    dates = data.index.normalize()
    for column in ORDER_COLUMNS:
        shift = data[column] - data.blend
        assert (shift.abs() <= 0.05 * data.blend + 1e-8).all()
        assert shift.groupby(dates).sum().abs().max() < 1e-7
    return data


def build():
    rows = market_rows()
    # One array per local day. Store the UTC start to preserve both fall-back hours.
    # Use the ledger's native precision for savings and for reconciliations.
    days = {
        day.strftime("%Y-%m-%d"): [int(day.timestamp()), group.values.tolist()]
        for day, group in rows.groupby(rows.index.normalize())
    }
    assert len(days) == 1795
    # Open the current study year immediately. Earlier years load on demand.
    parts = {}
    for year in sorted({k[:4] for k in days}):
        values = {k: v for k, v in days.items() if k.startswith(year)}
        if year == "2026":
            parts[year] = values
        else:
            side = TARGET.with_name(f"market-{year}.js")
            js = json.dumps(values, allow_nan=False, separators=(",", ":"))
            side.write_text(f'window.ZONE_J_HISTORY.years["{year}"]=' + js + ";\n", encoding="utf-8")
    payload = dict(timeZone=TIME_ZONE, columns=COLUMNS, days=list(days), years=parts)
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    TARGET.write_text("window.ZONE_J_HISTORY=" + encoded + ";\n", encoding="utf-8")
    print(
        f"Packed {len(rows):,} hourly records across {len(days):,} local days in {TARGET.name}."
    )


if __name__ == "__main__":
    build()
