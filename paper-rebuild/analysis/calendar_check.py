"""Check date concentration while preserving each month and using common support."""

if not __debug__:
    raise RuntimeError(
        "This command needs assertion checks. Disable Python optimization."
    )

import numpy as np
import pandas as pd
from aggregation import OUT, ROOT, TZ, stats, weights


def run():
    d = pd.read_parquet(OUT / "hourly_2022_selected.parquet").set_index("timestamp_utc")
    dates = d.index.tz_convert(TZ).tz_localize(None).normalize()
    old = pd.read_parquet(ROOT / "outputs/mfred_hierarchy/scaling_daily.parquet")
    calendar = pd.date_range("2022-01-01", "2022-12-31")

    wt = np.hstack(
        [weights((calendar.month == m).sum(), seed=6893 + m) for m in range(1, 13)]
    )
    assert np.all(wt.sum(axis=1) == 365)

    def daily(x):
        return x.groupby(dates).sum().reindex(calendar, fill_value=0).values

    base = (
        old[old.groups == 1]
        .groupby("local_date")
        .sum(numeric_only=True)
        .reindex(calendar)
    )
    assert np.allclose(daily(d.sum_energy), base.actual_kwh)
    out = []
    for name, w in [("by_month", wt), ("all", weights(365))]:
        g0 = (
            100
            * (w @ (base.history_abs_kwh - base.weather_abs_kwh).values)
            / (w @ base.actual_kwh.values)
        )
        v0 = (
            1000
            * (w @ (base.history_cost_usd - base.weather_cost_usd).values)
            / (w @ base.actual_kwh.values)
        )

        def calc(prefix):
            y = d[prefix + "energy"]
            h = d[prefix + "history"]
            a = d[prefix + "weather"]
            z = w @ daily(y)
            return 100 * (w @ daily(abs(y - h) - abs(y - a))) / z, (
                w @ daily(d.spread * (a - h))
            ) / z

        gd, vd = calc("")
        gs, vs = calc("sum_")
        np.testing.assert_allclose(v0, vs, atol=1e-9)
        out.append(
            dict(
                method=name,
                **stats(
                    gain=gd - g0,
                    cancellation=gs - g0,
                    refit=gd - gs,
                    change=vd - v0,
                    value=vd,
                ),
            )
        )
    pd.DataFrame(out).to_csv(OUT / "calendar.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))
    # Check the largest price spreads under a ranked rather than threshold definition.
    x = d.spread * (d.weather - d.history) / 1000
    y = (abs(d.energy - d.history) - abs(d.energy - d.weather)) / 1000
    ix = d.spread.abs().nlargest(78).index
    print("Top 78", x.loc[ix].sum() / x.sum(), y.loc[ix].sum() / y.sum())
    v = (
        pd.DataFrame({"saving_usd": x, "gain_mwh": y, "hours": 1})
        .groupby(dates)
        .sum()
        .reindex(calendar, fill_value=0)
    )
    v.index.name = "date"
    v.to_csv(OUT / "daily.csv")
    print("Largest daily contributions to savings", v.nlargest(4, "saving_usd"))


if __name__ == "__main__":
    run()
