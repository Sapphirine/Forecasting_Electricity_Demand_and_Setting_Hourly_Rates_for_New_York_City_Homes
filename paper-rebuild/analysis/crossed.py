"""Cross the 04:00 committed quantity with the forecast used for 16:00 rate design."""

from aggregation import ROOT, OUT, np, pd, TZ, weights, stats
from src import simulate as sim
from src import pricing as pr


def choose(
    order, estimate, da, expected, load_share, flex_share, participants, room, config
):
    # Replace only the demand estimate for the risk signal, predicted load and bill proxy.
    # The contracted quantity remains in the cost screen for every candidate.
    base = load_share * estimate
    best = np.inf
    winner = np.full_like(da, config["flat"])
    for alpha, beta in pr.CANDIDATES:
        rates = np.clip(
            config["base"][alpha, beta]
            + alpha * (da - da.mean())
            + beta * config["flat"] * pr.risk_signal(estimate),
            *config["bounds"],
        )
        use, _ = pr.schedule(base, flex_share * estimate, rates, participants, room)
        demand = use.sum(axis=0)
        cost = np.sum(da * order + expected * (demand - order))
        receipts = np.minimum(use @ rates, base.sum(axis=1) * config["flat"]).sum()
        if receipts < cost - 1e-8:
            continue
        obj = cost + sim.LAMBDA * demand.max()
        if obj < best - 1e-9:
            best = obj
            winner = rates
    return winner, not np.isfinite(best)


def run():
    base, flex, ctx, pred, _, local = sim.read_inputs(ROOT)
    cfg, shares, room, spreads, _, vulnerable = sim.fit_pricing(base, flex, ctx, local)
    active, _ = sim.load_scenarios(base.columns, vulnerable)["standard"]
    orig = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet").query(
        "policy=='optimized' and response=='standard'"
    )
    target = {
        a: orig[orig.forecast == v].set_index("timestamp_utc")
        for a, v in [("H", "no_weather"), ("W", "weather")]
    }
    rows = []
    bills = {}

    def tally(day, key, use, rates, baseline):
        month = (key, day.month)
        bills.setdefault(month, np.zeros((2, len(active))))
        bills[month] += np.stack([use @ rates, baseline.sum(axis=1) * cfg["flat"]])

    standard = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet").query(
        "response=='standard' and forecast=='weather'"
    )
    comparators = {
        k: d.set_index("timestamp_utc") for k, d in standard.groupby("policy")
    }
    for date, c in ctx[local.month >= 7].groupby(local[local.month >= 7].date):
        utc = c.index
        hours = utc.tz_convert(TZ).hour.values
        slot = hours + 24 * (date.weekday() >= 5)
        load_share, flex_share = (
            np.column_stack([shares[k][i] for k in slot]) for i in range(2)
        )
        da = c.da_usd_mwh.values / 1000
        rt = c.rt_usd_mwh.values / 1000
        baseline = base.loc[utc].values.T
        possible = flex.loc[utc].values.T
        q = {
            "H": pred.loc[utc, "no_weather_kwh"].values,
            "W": pred.loc[utc, "weather_kwh"].values,
        }
        for i, order in q.items():
            for j, estimate in q.items():
                rates, fall = choose(
                    order,
                    estimate,
                    da,
                    da + spreads[hours],
                    load_share,
                    flex_share,
                    active,
                    room,
                    cfg,
                )
                use, moved = pr.schedule(baseline, possible, rates, active, room)
                load = use.sum(axis=0)
                cost = da * order + rt * (load - order)
                np.testing.assert_allclose(
                    use.sum(axis=1), baseline.sum(axis=1), atol=1e-8
                )
                if i == j:
                    old = target[i].loc[utc]
                    np.testing.assert_allclose(old.rate_usd_kwh, rates, atol=1e-10)
                    np.testing.assert_allclose(old.cost_usd, cost, atol=1e-8)
                tally(date, i + j, use, rates, baseline)
                rows.append(
                    dict(
                        day=date,
                        policy=i + j,
                        cost=cost.sum(),
                        peak=load.max(),
                        fallback=fall,
                        shifted=moved.sum(),
                        gross=(use @ rates).sum(),
                    )
                )
        # Apply identical ex ante feasibility and the same flat fallback to fixed rates.
        order = q["W"]
        flat = cfg["flat"]
        for name, rates in {
            "tou": np.clip(
                cfg["tou_base"] + 0.55 * flat * ((hours >= 16) & (hours < 21)),
                *cfg["bounds"],
            ),
            "wholesale": np.clip(
                cfg["wholesale_base"] + da - da.mean(), *cfg["bounds"]
            ),
        }.items():
            original = comparators[name].loc[utc]
            np.testing.assert_allclose(original.rate_usd_kwh, rates, atol=1e-10)
            predicted, _ = pr.schedule(
                load_share * order, flex_share * order, rates, active, room
            )
            expense = np.sum(
                da * order + (da + spreads[hours]) * (predicted.sum(axis=0) - order)
            )
            receipts = np.minimum(
                predicted @ rates, (load_share * order).sum(axis=1) * flat
            ).sum()
            fall = receipts < expense - 1e-8
            if fall:
                rates = np.full_like(da, flat)
            use, moved = pr.schedule(baseline, possible, rates, active, room)
            load = use.sum(axis=0)
            cost = da * order + rt * (load - order)
            reference = comparators["flat"].loc[utc] if fall else original
            np.testing.assert_allclose(cost, reference.cost_usd, atol=1e-8)
            tally(date, name + "_screen", use, rates, baseline)
            rows.append(
                dict(
                    day=date,
                    policy=name + "_screen",
                    cost=cost.sum(),
                    peak=load.max(),
                    fallback=fall,
                    shifted=moved.sum(),
                    gross=(use @ rates).sum(),
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "crossed_daily.csv", index=False)
    z = d.groupby("policy").agg(
        {
            "cost": "sum",
            "peak": "mean",
            "fallback": "sum",
            "shifted": "sum",
            "gross": "sum",
        }
    )
    z["credits"] = [
        sum(
            np.maximum(0, b[0] - 1.02 * b[1]).sum()
            for (key, m), b in bills.items()
            if key == name
        )
        for name in z.index
    ]
    z["margin"] = z.gross - z.credits - z.cost
    base_rates = (
        pd.read_csv(OUT / "retail.csv").query("policy=='optimized'").set_index("arm")
    )
    np.testing.assert_allclose(
        z.loc[["HH", "WW"], "margin"],
        base_rates.loc[["no_weather", "weather"], "margin"],
        atol=1e-8,
    )
    z.to_csv(OUT / "crossed.csv")
    print(z)
    p = d.pivot(index="day", columns="policy", values="cost")
    comparisons = {}
    for i, j in [("HH", "HW"), ("WH", "WW"), ("HH", "WH"), ("HW", "WW")]:
        x = (p[i] - p[j]).values
        comparisons[i + "-" + j] = dict(
            period=x.sum(),
            absolute_days=abs(x).sum(),
            **stats(mean=weights(len(p)) @ x / len(p)),
        )
    df = pd.DataFrame(comparisons).T
    df.to_csv(OUT / "crossed_contrasts.csv")
    print(df)


if __name__ == "__main__":
    run()
