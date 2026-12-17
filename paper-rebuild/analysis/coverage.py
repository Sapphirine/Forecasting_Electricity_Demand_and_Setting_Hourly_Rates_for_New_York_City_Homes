"""Address missing meter histories and price extremes without imputing any delivery."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from aggregation import (
    OUT,
    ROOT,
    np,
    pd,
    weights,
    stats,
    daily,
    TZ,
    GROUPS,
    mfred,
    METER_FEATURES,
    prepare_inputs,
    threadpool_limits,
)
from src import forecast


def main():
    panel, m, w, common, split = prepare_inputs()
    hr = panel.index
    yr = hr.tz_convert(TZ).year
    df = w["point"]
    history = mfred.features(panel.actual_kwh, m, strict_cutoff=True)["history"]
    ok = history.notna().all(axis=1)
    train = split["refit"]
    new = (yr == 2022) & panel.actual_kwh.notna()
    assert (new & ok).equals(split["test"])
    assert df[yr == 2022].notna().all().all()
    extra = np.asarray(~ok[new])
    assert extra.sum() == 771
    alpha = pd.read_csv(ROOT / "outputs/mfred_hierarchy/scaling_validation.csv").query(
        "selected"
    )
    roster = (
        pd.read_csv(ROOT / "outputs/mfred_hierarchy/scaling_members.csv")
        .query("groups==1")
        .set_index("members")
    )
    omitted = ok & (yr == 2022) & ~new
    assert omitted.sum() == 55
    spread = (m.rt_usd_mwh - m.da_usd_mwh).values / 1000
    assert np.isfinite(spread[ok & (yr == 2022)]).all()
    purchases = []
    core = []
    for g in GROUPS + ["total"]:
        y = panel[g + "_kwh"] if g != "total" else panel.actual_kwh
        pid = roster.at[g, "portfolio_id"] if g != "total" else "g26_r00"
        h = mfred.features(y, m, strict_cutoff=True)["history"]
        q = [y[new].values]
        price = []
        for arm, x in [("history", h), ("weather", h.join(df))]:
            a = alpha.loc[
                (alpha.portfolio_id == pid) & (alpha.arm == arm), "alpha"
            ].item()
            pred = np.empty(new.sum())
            original = mfred.fit_predict(
                x, y, "ridge_" + str(int(a)), train, (yr == 2022) & ok
            )
            missing = np.asarray(omitted[(yr == 2022) & ok])
            pred[~extra] = original[~missing]
            price.append(original * spread[(yr == 2022) & ok])
            pred[extra] = mfred.fit_predict(
                x.drop(columns=METER_FEATURES), y, "ridge_100", train, new & ~ok
            )
            q.append(pred)
        core.append(np.column_stack(q))
        purchases.append(price[1] - price[0])
    prices = np.asarray(purchases)
    savings = []
    for label, mask in [
        ("matched", ~missing),
        ("missing_delivery", missing),
        ("issued", np.ones(len(missing), bool)),
    ]:
        summed = prices[:-1, mask].sum()
        direct = prices[-1, mask].sum()
        savings.append(
            dict(
                hours=mask.sum(),
                series=label,
                summed=summed,
                direct=direct,
                difference=direct - summed,
            )
        )
    pd.DataFrame(savings).to_csv(OUT / "issued.csv", index=False)
    print(savings)
    core = np.array(core)
    y, h, a = core.transpose(2, 0, 1)
    covariance = []
    for label, prediction in [("history", h), ("weather", a)]:
        err = (y - prediction)[:-1, ~extra]
        corr = np.corrcoef(err)
        cov = np.cov(err, ddof=0)
        np.testing.assert_allclose(cov.sum(), np.var(err.sum(axis=0)))
        covariance.append(
            dict(
                model=label,
                avg_pair_corr=corr[np.triu_indices(26, 1)].mean(),
                diagonal=np.trace(cov),
                cross=cov.sum() - np.trace(cov),
                variance=cov.sum(),
                mean_error=err.sum(axis=0).mean(),
            )
        )
    pd.DataFrame(covariance).to_csv(OUT / "correlations.csv", index=False)
    bench = pd.read_parquet(OUT / "hourly_2022_selected.parquet")
    np.testing.assert_allclose(
        core[-1, ~extra], bench[["energy", "history", "weather"]], atol=1e-7
    )
    clocks = hr[new].tz_convert(TZ)
    day = clocks.dayofyear.to_numpy() - 1
    s = (m.rt_usd_mwh - m.da_usd_mwh).values[new]
    accepted = ~extra
    tail = np.abs(s) >= np.quantile(abs(s[accepted]), 0.99)
    assert tail[accepted].sum() == 78
    data = []
    for k, mask in [
        ("matched", accepted),
        ("nonextreme", accepted & ~tail),
        ("full", np.ones(len(day), bool)),
    ]:

        def blocks(z):
            return weights(365) @ daily(z[mask], day[mask], 365)

        def sample(y, h, a):
            def total(z):
                return blocks(z.sum(axis=0))

            u = total(y)
            assert np.all(u > 0)
            return np.array(
                [
                    100 * total(abs(y - h) - abs(y - a)) / u,
                    total(s * (a - h)) / u,
                    total(np.maximum(s * (y - h), 0) - np.maximum(s * (y - a), 0)) / u,
                ]
            )

        sep = sample(y[:-1], h[:-1], a[:-1])
        agg = sample(*[z[:-1].sum(axis=0, keepdims=True) for z in (y, h, a)])
        direct = sample(y[-1:], h[-1:], a[-1:])
        for name, z in [
            ("separate", sep),
            ("sum", agg),
            ("direct", direct),
            ("pooling", agg - sep),
            ("refit", direct - agg),
            ("change", direct - sep),
        ]:
            data.append(
                dict(
                    hours=mask.sum(),
                    case=k,
                    method=name,
                    **stats(gain=z[0], signed=z[1], dual=z[2]),
                )
            )
    pd.DataFrame(data).to_csv(OUT / "coverage.csv", index=False)
    print(pd.DataFrame(data).round(5).to_string(index=False))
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
    x = forecast.features(frame, "portfolio_kwh", "weather")
    base = forecast.features(frame, "portfolio_kwh", "no_weather")
    past = x.filter(regex="^previous_")
    cases = {
        "history": base,
        "history_past": base.join(past),
        "history_mos": x.drop(columns=past.columns),
        "history_both": x,
    }
    rows = []
    for label, features in cases.items():
        q = forecast.replay_model(
            frame, "portfolio_kwh", "ridge", 300, features
        ).prediction
        p = frame.loc[q.index]
        if label == "history":
            q0 = q
        rows.append(
            dict(
                inputs=label,
                hours=len(q),
                mae=abs(p.portfolio_kwh - q).mean(),
                saving=(q - q0) @ (p.rt_usd_mwh - p.da_usd_mwh) / 1000,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "retail_weather.csv", index=False)
    print(rows)
    h = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet").query(
        "policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']"
    )
    for col in ["rate_usd_kwh", "actual_kwh", "cost_usd"]:
        p = h.pivot(index="timestamp_utc", columns="forecast", values=col)
        z = p.no_weather - p.weather
        print(
            "days differing",
            col,
            (abs(z).groupby(z.index.tz_convert(TZ).date).max() > 1e-9).sum(),
        )
        if col == "actual_kwh":
            print(
                "abs daily response cost",
                abs(
                    (z * ctx.loc[z.index, "rt_usd_mwh"] / 1000)
                    .groupby(z.index.tz_convert(TZ).date)
                    .sum()
                ).sum(),
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
