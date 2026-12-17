"""Decompose levels, calculate price sensitivities and attach time-block intervals."""

from aggregation import OUT, ROOT, stats, weights, daily, np, pd, TZ
from src import mfred
from src.mfred_data import GROUPS
from src.mfred_hierarchy import prepare_inputs
from threadpoolctl import threadpool_limits


def evaluate():
    panel, market, w, common, split = prepare_inputs()
    saved = pd.read_parquet(OUT / "hourly_2022_selected.parquet").set_index(
        "timestamp_utc"
    )
    m = market.loc[saved.index]
    s = saved.spread.to_numpy()
    p = m.da_usd_mwh.to_numpy()
    dates = saved.index.tz_convert(TZ).tz_localize(None).normalize()
    c = dates.dayofyear.to_numpy() - 1

    def blocks(z):
        return weights(365) @ daily(z, c, 365)

    def calc(e, h, a):
        y = blocks(e)
        out = {}
        for tag, q in [("h", h), ("w", a)]:
            out["err_" + tag] = 100 * blocks(abs(e - q)) / y
            out["one_" + tag] = blocks(p * e + s * (e - q)) / y
            out["two_" + tag] = blocks(p * e + np.maximum(s * (e - q), 0)) / y
        return out

    saved_alpha = pd.read_csv(
        ROOT / "outputs/mfred_hierarchy/scaling_validation.csv"
    ).query("selected and groups==1")
    roster = (
        pd.read_csv(ROOT / "outputs/mfred_hierarchy/scaling_members.csv")
        .query("groups==1")
        .set_index("members")
    )
    all_groups = []
    for g in GROUPS:
        y = panel[g + "_kwh"]
        hist = mfred.features(y, market, strict_cutoff=True)["history"]
        qs = []
        for name, x in [("history", hist), ("weather", hist.join(w["point"]))]:
            penalty = saved_alpha.loc[
                (saved_alpha.portfolio_id == roster.at[g, "portfolio_id"])
                & (saved_alpha.arm == name),
                "alpha",
            ].item()
            qs.append(
                mfred.fit_predict(
                    x, y, "ridge_" + str(int(penalty)), split["refit"], split["test"]
                )
            )
        all_groups.append(np.column_stack([y[split["test"]], *qs]))
    all_groups = np.asarray(all_groups)
    np.testing.assert_allclose(
        all_groups.sum(axis=0),
        saved[["sum_energy", "sum_history", "sum_weather"]],
        atol=1e-7,
    )
    # For separate settlement, sum each group's signed or absolute deviation before time averaging.
    u, h, a = all_groups.transpose(2, 0, 1)
    e = u.sum(axis=0)
    totals = calc(e, h.sum(axis=0), a.sum(axis=0))
    separate = totals.copy()
    for tag, q in [("h", h), ("w", a)]:
        separate["err_" + tag] = 100 * blocks(abs(u - q).sum(axis=0)) / blocks(e)
        separate["two_" + tag] = blocks(
            p * e + np.maximum(s * (u - q), 0).sum(axis=0)
        ) / blocks(e)
    direct = calc(*saved[["energy", "history", "weather"]].values.T)

    # At the average spread, the netting gain comes only from the quantity
    # of extra cancellation. The remainder is the within-sample covariance.
    def cancel(q):
        return np.abs(u - q).sum(axis=0) - np.abs((u - q).sum(axis=0))

    kh, kw = cancel(h), cancel(a)
    np.testing.assert_array_less(-1e-8, np.minimum(kh, kw))
    y = blocks(e)
    extra = kw - kh
    average = blocks(abs(s)) / blocks(np.ones(len(s)))
    volume = average * blocks(extra) / (2 * y)
    full = blocks(abs(s) * extra) / (2 * y)
    timing = full - volume
    np.testing.assert_allclose(
        full,
        totals["two_h"] - totals["two_w"] - separate["two_h"] + separate["two_w"],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        timing,
        blocks((abs(s) - average[0]) * extra) / (2 * y)
        + (average[0] - average) * blocks(extra) / (2 * y),
        atol=1e-10,
    )
    pd.DataFrame(
        [stats(abs_spread=average, volume=volume, timing=timing, total=full)]
    ).to_csv(OUT / "timing.csv", index=False)
    pd.DataFrame(
        dict(
            timestamp_utc=saved.index,
            spread_usd_mwh=s,
            history_cancel_kwh=kh,
            weather_cancel_kwh=kw,
            delivered_kwh=e,
        )
    ).to_csv(OUT / "cancellation.csv", index=False)
    records = []
    for label, z in [
        ("separate", separate),
        ("pooled", totals),
        ("direct", direct),
        ("pool_saving", {k: separate[k] - totals[k] for k in totals}),
        ("direct_saving_vs_pool", {k: totals[k] - direct[k] for k in totals}),
    ]:
        records.append(dict(method=label, **stats(**z)))
    pd.DataFrame(records).to_csv(OUT / "levels.csv", index=False)
    print(pd.DataFrame(records).round(4).to_string(index=False))
    fees = []
    for fee in [0.0, 0.5, 1.0, 5.0, 10.0]:

        def benefits(level):
            return (
                level["one_h"]
                - level["one_w"]
                + fee * (level["err_h"] - level["err_w"]) / 100
            )

        fees.append(
            dict(
                fee=fee,
                **stats(
                    change=benefits(direct) - benefits(separate),
                    pooling=benefits(totals) - benefits(separate),
                ),
            )
        )
    pd.DataFrame(fees).to_csv(OUT / "fees.csv", index=False)
    fractions = np.arange(0, 1.001, 0.05)

    # Revalue fixed orders with a continuous cap on favorable deviation receipts.
    def curve(g):
        return np.stack(
            [
                (1 - r) * (g["one_h"] - g["one_w"]) + r * (g["two_h"] - g["two_w"])
                for r in fractions
            ]
        )

    small, big, pool = map(curve, [separate, direct, totals])
    pd.DataFrame(
        [
            dict(
                fraction=r,
                **stats(
                    change=big[i] - small[i],
                    pooling=pool[i] - small[i],
                    refitting=big[i] - pool[i],
                ),
            )
            for i, r in enumerate(fractions)
        ]
    ).to_csv(OUT / "price_curve.csv", index=False)
    for yr in (2020, 2021, 2022):
        f = pd.read_parquet(OUT / f"hourly_{yr}_fixed.parquet")
        print(
            "dispatch recoveries",
            yr,
            market.loc[f.timestamp_utc, "rt_price_from_dispatch"].sum(),
        )
    g = pd.read_csv(OUT / "groups.csv")
    print("simple group means", g[["gain", "value"]].mean())
    print(
        "total minus equal means",
        g.value.mean(),
        direct["one_h"][0] - direct["one_w"][0] - g.value.mean(),
    )
    print("separate leads", sum(g.gain > 0), sum(g.value > 0))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
