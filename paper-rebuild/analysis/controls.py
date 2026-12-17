"""Nonlinear model, pre-order temperature and settlement-rule checks at both endpoints."""

if not __debug__:
    raise RuntimeError(
        "This command needs assertion checks. Disable Python optimization."
    )

from aggregation import (
    OUT,
    ROOT,
    TZ,
    np,
    pd,
    weights,
    stats,
    daily,
    prepare_inputs,
    GROUPS,
    mfred,
    threadpool_limits,
)
from concurrent.futures import ThreadPoolExecutor


from src.inference import hac, holm


def portfolio_diagnostics(arr, spread, dates, calendar, rule):
    """Daily ratio contributions for paired tests, retaining empty days.

    Each column has its own denominator (sum of rounded registers or grand
    register). Linearize each ratio separately before taking differences.
    Quantile intervals continue to resample numerator and denominator together.
    """

    def influence(block):
        actual, h, w = block.transpose(2, 0, 1)
        u = daily(actual.sum(axis=1), dates, len(calendar))
        z = spread[:, None]
        values = {}
        for label, x in {
            "accuracy_pp": 100 * (abs(actual - h) - abs(actual - w)),
            "order_usd_mwh": z * (w - h),
            "stress_usd_mwh": np.maximum(0.0, z * (actual - h))
            - np.maximum(0.0, z * (actual - w)),
        }.items():
            numerator = daily(x.sum(axis=1), dates, len(calendar))
            ratio = numerator.sum() / u.sum()
            values[label] = ratio + (numerator - ratio * u) / u.mean()
        return pd.DataFrame(values, index=calendar)

    groups = influence(arr[:, :-1, :])
    pooled = influence(arr[:, :-1, :].sum(axis=1, keepdims=True))
    direct = influence(arr[:, [-1], :])
    joined = {}
    for name, tab in [
        ("pooling", pooled - groups),
        ("refitting", direct - pooled),
        ("change", direct - groups),
    ]:
        for kind, values in tab.items():
            if name == "pooling" and kind == "order_usd_mwh":
                np.testing.assert_allclose(values, 0, rtol=0, atol=1e-9)
                continue  # Exact identity. There is no statistical test.
            if name == "refitting" and kind == "order_usd_mwh":
                continue  # The same test as the full change at common prices.
            joined[(rule, name, kind)] = values
    return pd.DataFrame(joined)


def evaluate():
    panel, market, w, common, split = prepare_inputs()
    y = panel[[g + "_kwh" for g in GROUPS] + ["actual_kwh"]]
    wx = w["point"]
    f = pd.read_parquet(ROOT / "data/mfred/observed_temperature.parquet")
    lag = market.decision_utc - 2 * mfred.HOUR
    raw = f[["lga_temp_c", "jfk_temp_c"]].mean(axis=1, skipna=False).asfreq("h")
    for name in ["lga_report_utc", "jfk_report_utc"]:
        stamps = f[name].dropna()
        assert (stamps.dt.floor("h") == stamps.index).all()
    assert (raw.index.to_series().diff().dropna() == mfred.HOUR).all()
    # Permit past reports with a full dissemination hour and finite observed history.
    extra = pd.DataFrame(index=panel.index)
    for t in (1, 24, 72):
        extra[f"avg_{t}h"] = (
            raw.rolling(t, min_periods=t).mean().reindex(lag).to_numpy()
        )
    extra["lag_48h"] = raw.reindex(panel.index - 48 * mfred.HOUR).to_numpy()
    assert (
        (panel.index - 48 * mfred.HOUR) + 2 * mfred.HOUR < market.decision_utc
    ).all()

    def one(args):
        col, rule, year = args
        obs = y[col]
        base = mfred.features(obs, market, strict_cutoff=True)["history"]
        ok = common.copy()
        if rule in ("seasonal", "seasonal_recent"):
            # Let every hour of the day have its own annual and semiannual shape.
            phase = (
                (obs.index.tz_convert(TZ).dayofyear.to_numpy() - 1) * 2 * np.pi / 365.25
            )
            features = {
                f"annual_{j}_{k}_{h}": base[f"hour_{h}"] * fn(j * phase)
                for j in (1, 2)
                for k, fn in (("sin", np.sin), ("cos", np.cos))
                for h in range(24)
            }
            base = base.join(pd.DataFrame(features))
        if rule in ("recent", "matched", "seasonal_recent"):
            ok &= extra.notna().all(axis=1)
            if rule in ("recent", "seasonal_recent"):
                base = base.join(extra)
        yrs = obs.index.tz_convert(TZ).year
        cutoff = market.loc[yrs == year, "decision_utc"].min()
        t = ok & (yrs < year) & (obs.index + mfred.HOUR < cutoff)
        ev = ok & (yrs == year)
        out = [obs.loc[ev].values]
        for arm, x in [("history", base), ("weather", base.join(wx))]:
            if rule == "trees":
                model = mfred.estimator("boost_15")
            elif rule == "selected":

                def score(a):
                    p = mfred.fit_predict(
                        x, obs, "ridge_" + str(a), split["train"], split["validation"]
                    )
                    return abs(p - obs[split["validation"]]).mean()

                model = mfred.estimator("ridge_" + str(min([1, 100, 1000], key=score)))
            else:
                model = mfred.estimator("ridge_100")
            pred = np.maximum(0.0, model.fit(x[t], obs[t]).predict(x[ev]))
            out.append(pred)
        return np.stack(out, 1), ev

    rows = []
    pairs = {}
    tests_by_day = []
    comparisons = []
    spikes = []
    groups = []
    for rule, year in [
        ("selected", 2022),
        ("trees", 2022),
        ("matched", 2022),
        ("recent", 2022),
        ("seasonal", 2022),
        ("seasonal_recent", 2022),
        ("fixed", 2020),
        ("fixed", 2021),
        ("fixed", 2022),
    ]:
        with ThreadPoolExecutor(max_workers=4) as ex:
            predictions = list(ex.map(one, [(c, rule, year) for c in y]))
        ev = predictions[0][1]
        m = market.loc[ev]
        arr = np.stack([x[0] for x in predictions], axis=1)
        if rule in ("selected", "fixed"):
            saved = pd.read_parquet(OUT / f"hourly_{year}_{rule}.parquet")
            np.testing.assert_allclose(
                arr[:, -1, :], saved[["energy", "history", "weather"]], atol=1e-7
            )
            np.testing.assert_allclose(
                arr[:, :-1, :].sum(axis=1),
                saved[["sum_energy", "sum_history", "sum_weather"]],
                atol=1e-7,
            )
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
        ds = m.index.tz_convert(TZ).tz_localize(None).normalize()
        c = days.get_indexer(ds)
        s = (m.rt_usd_mwh - m.da_usd_mwh).to_numpy()
        n = len(days)

        if rule in ("selected", "matched", "seasonal_recent") and year == 2022:
            tests_by_day.append(portfolio_diagnostics(arr, s, c, days, rule))

        def fold(z):
            return weights(n, block) @ daily(np.sum(z, axis=1), c[mask], n)

        def calc(matrix):
            y0, h, a = matrix.transpose(2, 0, 1)
            u = fold(y0)
            diff = abs(y0 - h) - abs(y0 - a)
            gain = 100 * fold(diff) / u
            value = fold(s[mask, None] * (a - h)) / u
            dual = (
                fold(
                    np.maximum(0, s[mask, None] * (y0 - h))
                    - np.maximum(0, s[mask, None] * (y0 - a))
                )
                / u
            )
            np.testing.assert_allclose(
                dual, (value + fold(abs(s[mask, None]) * diff) / u) / 2, atol=1e-8
            )
            return np.stack([gain, value, dual])

        selections = [("", np.ones(len(s), dtype=bool))]
        if rule in ("selected", "trees"):
            selections.append(("_trim", np.abs(s) < np.quantile(np.abs(s), 0.99)))
        tests = [(suffix, mask, 7) for suffix, mask in selections]
        if rule in ("selected", "trees"):
            tests += [("", selections[0][1], 28)]
        for suffix, mask, block in tests:
            values = arr[mask]
            assert np.array_equal(
                s[mask], (m.rt_usd_mwh - m.da_usd_mwh).to_numpy()[mask]
            )
            base = calc(values[:, :-1, :])
            direct = calc(values[:, [-1], :])
            pooled = calc(values[:, :-1, :].sum(axis=1, keepdims=True))
            for label, xx in [
                ("groups", base),
                ("pooled", pooled),
                ("direct", direct),
                ("pooling", pooled - base),
                ("refitting", direct - pooled),
                ("change", direct - base),
            ]:
                if block == 7:
                    rows.append(
                        dict(
                            rule=rule + suffix,
                            year=year,
                            contrast=label,
                            hours=mask.sum(),
                            **stats(gain=xx[0], value=xx[1], dual=xx[2]),
                        )
                    )
                if rule in ("selected", "trees"):
                    k = (suffix, block, label)
                    if rule == "selected":
                        pairs[k] = xx
                    for group, values in (
                        [(rule, xx), ("trees_minus_ridge", xx - pairs[k])]
                        if rule == "trees"
                        else [(rule, xx)]
                    ):
                        comparisons.append(
                            dict(
                                model=group,
                                trimmed=bool(suffix),
                                block=block,
                                contrast=label,
                                **stats(
                                    gain=values[0], value=values[1], dual=values[2]
                                ),
                            )
                        )
        if rule == "selected":
            for k in range(26):
                a = arr[:, k, :]
                u, h, wthr = a.T
                groups.append(
                    dict(
                        group=GROUPS[k],
                        energy=u.sum(),
                        gain=100 * (abs(u - h) - abs(u - wthr)).sum() / u.sum(),
                        value=s @ (wthr - h) / u.sum(),
                    )
                )
            for label, data in [
                ("direct", arr[:, -1, :]),
                ("pooled", arr[:, :-1, :].sum(axis=1)),
            ]:
                y0, h, a = data.T
                select = abs(s) >= np.quantile(abs(s), 0.99)
                for name, ix in [
                    ("all", np.ones(len(s), bool)),
                    ("extreme", select),
                    ("rest", ~select),
                    ("dec23_24", (ds.month == 12) & np.isin(ds.day, [23, 24])),
                ]:
                    spikes.append(
                        dict(
                            method=label,
                            subset=name,
                            count=ix.sum(),
                            threshold=np.quantile(abs(s), 0.99),
                            dollars=(s * (a - h))[ix].sum() / 1000,
                            mwh=y0[ix].sum() / 1000,
                            error_reduction_kwh=(abs(y0 - h) - abs(y0 - a))[ix].sum(),
                        )
                    )
    contributions = pd.concat(tests_by_day, axis=1)
    daily_tests = []
    for length in (7, 14, 28):
        for (rule, term, metric), x in contributions.items():
            se, p = hac(x, length - 1)
            daily_tests.append(
                dict(
                    rule=rule,
                    contrast=term,
                    metric=metric,
                    days=len(x),
                    block=length,
                    estimate=x.mean(),
                    hac_se=se,
                    p=p,
                )
            )
    corrections = pd.DataFrame(daily_tests)
    corrections["p_holm"] = corrections.groupby("block").p.transform(holm)
    corrections.to_csv(OUT / "calendar_tests.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "controls.csv", index=False)
    pd.DataFrame(spikes).to_csv(OUT / "spikes.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "groups.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
