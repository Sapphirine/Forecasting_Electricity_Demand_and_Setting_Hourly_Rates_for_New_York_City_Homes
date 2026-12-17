"""Replicate LADPU endpoint comparisons, primary retail schedules and fault replay."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import hashlib
import json
import os
import tempfile
from aggregation import OUT, ROOT, stats, weights, np, pd, Path, threadpool_limits
from src import losalamos_weather as lw
from src import forecast, simulate, stream_replay


def ladpu():
    p = lw.read_panel()
    rows = []
    old = pd.read_csv(ROOT / "outputs/losalamos_weather/metrics.csv")
    for clock in ("mountain", "fixed_mst"):
        wx = pd.read_parquet(ROOT / f"data/losalamos_weather/{clock}.parquet")
        days, f, audit = lw.stage(p, wx, 2018)
        assert (audit.last_fit_label_end <= audit.cutoff).all()
        for year, k in [(2018, 119), (2019, 117), (2019, 118)]:
            subset = f[days.year == year]
            eligible = np.isfinite(subset[:, :, :, 1:]).all(axis=(1, 3))
            err = np.full((len(subset), 24, k, 3), np.nan)
            rosters = set()
            for i in np.flatnonzero(eligible.sum(axis=1) >= k):
                ids = np.flatnonzero(eligible[i])[:k]
                z = subset[i][:, ids, :]
                valid = np.isfinite(z).all(axis=(1, 2))
                err[i, valid] = 1000 * (z[valid, :, 1:] - z[valid, :, :1])
                if valid.any():
                    rosters.add(tuple(ids))
            n = np.isfinite(err).all(axis=(2, 3)).sum(axis=1)
            dates = days[days.year == year][n > 0]
            w = weights(len(n))

            def mean(x):
                return (w @ np.nansum(x, axis=1)) / (w @ n)[:, None]

            single = mean(np.abs(err).mean(axis=2))
            summed = mean(abs(err.mean(axis=2)))
            common = mean(err.mean(axis=2) ** 2)
            within = mean(err.var(axis=2))
            np.testing.assert_allclose(
                common + within, mean((err**2).mean(axis=2)), atol=1e-5
            )
            if year == 2018:
                ref = old[
                    (old.clock == clock)
                    & (old.scope == "same_119")
                    & (old.period == "test_2018")
                ].set_index("size")
                for arr, size in [(single, 1), (summed, k)]:
                    for j, name in enumerate(lw.ARMS):
                        np.testing.assert_allclose(
                            arr[0, j],
                            1000 * ref.loc[size, name + "_mae_kwh_per_meter"],
                            atol=1e-6,
                        )
            for col in [0, 2]:

                def g(x):
                    return x[:, col] - x[:, 1]

                rows.append(
                    dict(
                        year=year,
                        size=k,
                        clock=clock,
                        history=lw.ARMS[col],
                        groups=len(rosters),
                        first=dates.min(),
                        last=dates.max(),
                        days=len(dates),
                        hours=n.sum(),
                        single_H=single[0, col],
                        single_W=single[0, 1],
                        agg_H=summed[0, col],
                        agg_W=summed[0, 1],
                        **stats(
                            single=g(single),
                            aggregate=g(summed),
                            change=g(summed) - g(single),
                            common=g(common),
                            within=g(within),
                        ),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "losalamos.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def tariffs():
    for path, key in [
        ("outputs/policy/parameters.json", "sha256"),
        ("outputs/mfred_hierarchy/run.json", "inputs_sha256"),
    ]:
        for file, h in json.loads((ROOT / path).read_text())[key].items():
            assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == h, file
    ref = ROOT / "outputs/policy"
    ctx = (
        pd.read_parquet(ROOT / "data/processed/context.parquet")
        .set_index("timestamp_utc")
        .sort_index()
    )
    wx = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index(
        "timestamp_utc"
    )
    homes = pd.read_parquet(ROOT / "data/processed/households.parquet")
    frame = ctx.join(wx, validate="one_to_one")
    frame["portfolio_kwh"] = homes.groupby("timestamp_utc").baseline_kwh.sum()
    pred, _, _, spec = forecast.fit_target(frame, "portfolio_kwh")
    print("Retail refit", spec)
    assert (wx.assumed_available_utc < wx.decision_utc).all()
    saved = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index(
        "timestamp_utc"
    )
    assert saved.index.equals(pred.index)
    for a in ("weather", "no_weather", "actual", "naive"):
        np.testing.assert_allclose(pred[a], saved[a + "_kwh"], atol=1e-7, rtol=0)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "policy"
        local.mkdir()
        simulate.run(ROOT, local)
        for name in [
            "summary.csv",
            "daily.csv",
            "household_monthly.parquet",
            "hourly.parquet",
        ]:
            rd = pd.read_csv if name.endswith("csv") else pd.read_parquet
            pd.testing.assert_frame_equal(
                rd(local / name), rd(ref / name), atol=1e-7, rtol=1e-10
            )
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        stream_replay.experiment(ROOT, Path(tmp) / "journal", OUT / "stream")
    hourly = pd.read_parquet(ref / "hourly.parquet").query(
        "response=='standard' and forecast in ['weather','no_weather']"
    )
    bills = pd.read_parquet(ref / "household_monthly.parquet").query(
        "response=='standard' and allowance==0.02"
    )
    rows = []
    cost = {}
    load = {}
    for (arm, policy), f in hourly.groupby(["forecast", "policy"]):
        f = f.set_index("timestamp_utc").sort_index()
        assert f.index.equals(pred.index)
        c = ctx.loc[f.index]
        assert (f.purchase_cutoff_utc < f.tariff_posted_utc).all()
        assert (f.tariff_posted_utc < f.index).all()
        np.testing.assert_allclose(f.purchased_kwh, pred[arm])
        total = (
            c.da_usd_mwh * f.purchased_kwh
            + c.rt_usd_mwh * (f.actual_kwh - f.purchased_kwh)
        ) / 1000
        np.testing.assert_allclose(total, f.cost_usd, atol=1e-8)
        t = f.actual_kwh.groupby(f.date).max()
        cost[arm, policy] = total.groupby(f.date).sum().values
        load[arm, policy] = f.actual_kwh
        r = bills[(bills.forecast == arm) & (bills.policy == policy)]
        assert len(r) == 600
        reb = (r.gross_usd - 1.02 * r.reference_usd).clip(lower=0)
        np.testing.assert_allclose(reb, r.rebate_usd, atol=1e-8)
        np.testing.assert_allclose(
            r.gross_usd.sum(), f.actual_kwh @ f.rate_usd_kwh, atol=1e-7
        )
        rows.append(
            dict(
                arm=arm,
                policy=policy,
                mae=abs(pred[arm] - pred.actual).mean(),
                cost=total.sum(),
                shifted=f.shifted_kwh.sum(),
                max=t.max(),
                daily_peak=t.mean(),
                receipts=r.net_usd.sum(),
                rebate=reb.sum(),
                margin=r.net_usd.sum() - total.sum(),
                gap=total.sum() - 1.02 * r.reference_usd.sum(),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "retail.csv", index=False)

    def diff(p):
        return cost["no_weather", p] - cost["weather", p]

    wh = diff("flat")
    full = diff("optimized")
    assert len(wh) == 184
    np.testing.assert_allclose(
        wh.sum(),
        (c.rt_usd_mwh - c.da_usd_mwh) @ (pred.weather - pred.no_weather) / 1000,
    )
    np.testing.assert_allclose(
        (full - wh).sum(),
        c.rt_usd_mwh
        @ (load["no_weather", "optimized"] - load["weather", "optimized"])
        / 1000,
    )
    contrasts = {
        "flat": wh,
        "optimized": full,
        "interaction": full - wh,
        "flat_minus_search": cost["weather", "flat"] - cost["weather", "optimized"],
    }
    result = [
        dict(outcome=k, total=x.sum(), **stats(day=weights(184) @ x / 184))
        for k, x in contrasts.items()
    ]
    pd.DataFrame(result).to_csv(OUT / "retail_contrasts.csv", index=False)
    print(frame.round(5))
    print(result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        ladpu()
        tariffs()
