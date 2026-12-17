"""Independent clock, settlement and household checks for the domain ablations."""

import json

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .domain_inputs import (
    COOL_PATH,
    ROOT,
    TZ,
    WEATHER,
    cooling_forecast,
    historical_price_paths,
    historical_prices,
    pre_cool,
)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-8)


def verify(folder):
    hours = pd.read_parquet(folder / "hourly.parquet").sort_values(
        ["scenario", "timestamp_utc"]
    )
    bills = pd.read_parquet(folder / "bills.parquet")
    summary = pd.read_csv(folder / "summary.csv").set_index("scenario")
    trace = (
        pd.read_parquet(folder / "purchase_inputs.parquet")
        .set_index("timestamp_utc")
        .sort_index()
    )
    financing = pd.read_csv(folder / "monthly_finance.csv")
    compact = pd.read_parquet(COOL_PATH)
    compact.columns = compact.columns.astype(int)
    close(
        compact.sum(axis=1),
        pd.read_parquet(ROOT / "data/thermal/portfolio_cooling.parquet").cooling_kwh,
    )
    if (
        len(compact) != 8760
        or compact.columns.nunique() != 100
        or compact.min().min() < 0
    ):
        raise ValueError("Invalid household cooling source coverage")
    if (
        not trace.index.is_unique
        or len(trace) != 4417
        or not (trace.history_end_utc <= trace.decision_utc).all()
        or not (trace.forecast_fit_last_utc <= trace.decision_utc).all()
        or not (trace.forecast_weather_available_utc <= trace.decision_utc).all()
    ):
        raise ValueError("Invalid forecasting lineage")
    sets = {name: d.set_index("timestamp_utc") for name, d in hours.groupby("scenario")}
    ref = sets["selected_point"]
    if (
        len(sets) != 10
        or len(bills) != 600 * len(sets)
        or bills.duplicated(["scenario", "month", "household_id"]).any()
    ):
        raise ValueError("Incomplete comparison population")
    for name, h in sets.items():
        pd.testing.assert_index_equal(h.index, trace.index)
        energy_cost = (
            h.rt_usd_kwh * h.delivered_kwh
            + (h.da_usd_kwh - h.rt_usd_kwh) * h.purchase_kwh
        )
        close(h.cost_usd, energy_cost)
        b = bills.query("scenario == @name")
        close(b.net_usd, np.minimum(b.gross_usd, 1.02 * b.reference_usd))
        close(
            b.net_with_fixed_cap_usd,
            np.minimum(b.gross_usd, 1.02 * b.fixed_reference_usd),
        )
        close(b.rebate_usd, b.gross_usd - b.net_usd)
        close(b.gross_usd.sum(), h.delivered_kwh.dot(h.retail_rate_usd_kwh))
        close(b.reference_usd.sum(), h.baseline_kwh.dot(h.reference_rate_usd_kwh))
        close(summary.loc[name, "cost_usd"], energy_cost.sum())
        close(summary.loc[name, "margin_usd"], b.net_usd.sum() - energy_cost.sum())
        m = financing.query("scenario == @name").set_index("month")
        assert len(m) == 6 and m.index.is_unique
        close(
            m.margin_usd,
            b.groupby("month").net_usd.sum() - h.groupby(h.date.str[:7]).cost_usd.sum(),
        )
        close(m.fixed_cap_margin_usd.sum(), summary.loc[name, "fixed_cap_margin_usd"])
        close(summary.loc[name, "peak_kw"], h.delivered_kwh.max())
        close(
            summary.loc[name, "mean_daily_peak_kw"],
            h.groupby("date").delivered_kwh.max().mean(),
        )
        if len(h.groupby("date")) != 184 or h.groupby("date").size().max() != 25:
            raise ValueError("Incorrect calendar/DST coverage")
    # Cross-check both original tariff paths and the newer selected path against independent published ledgers.
    original = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet").query(
        "forecast=='weather' and response=='standard'"
    )
    selected_choice = json.loads(
        (ROOT / "outputs/tariff_contest/choice.json").read_text()
    )["selected"]
    selected = pd.read_parquet(ROOT / "outputs/tariff_contest/hourly.parquet").query(
        "arm=='challenger' and period=='test'"
    )
    selected = (
        selected[selected.rule == selected_choice]
        .set_index("timestamp_utc")
        .sort_index()
    )
    close(ref.delivered_kwh, selected.demand_kwh)
    close(ref.retail_rate_usd_kwh, selected.rate_usd_kwh)
    close(ref.purchase_kwh, selected.purchase_kwh)
    for label, policy in [("fixed_flat", "flat"), ("fixed_peak", "optimized")]:
        old = (
            original[original.policy == policy].set_index("timestamp_utc").sort_index()
        )
        h = sets[label]
        close(h.delivered_kwh, old.actual_kwh)
        close(h.cost_usd, old.cost_usd)
        close(h.retail_rate_usd_kwh, old.rate_usd_kwh)
    for scenario, signal in [
        ("aware_buy", "aware_purchase_kwh"),
        ("path_buy", "path_purchase_kwh"),
    ]:
        h = sets[scenario]
        close(h.purchase_kwh, trace[signal])
        close(h.retail_rate_usd_kwh, ref.retail_rate_usd_kwh)
        close(h.delivered_kwh, ref.delivered_kwh)
        close(
            h.groupby("date").purchase_kwh.sum(), ref.groupby("date").purchase_kwh.sum()
        )
        close(
            h.cost_usd - ref.cost_usd,
            (h.purchase_kwh - ref.purchase_kwh) * (h.da_usd_kwh - h.rt_usd_kwh),
        )
    for name in ("hvac_05", "hvac_10", "hvac_15"):
        h = sets[name]
        close(h.purchase_kwh, ref.purchase_kwh)
        close(h.retail_rate_usd_kwh, ref.retail_rate_usd_kwh)
        close(
            h.delivered_kwh - ref.delivered_kwh,
            h.early_cooling_kwh - h.actual_displacement_kwh,
        )
        if (h.actual_displacement_kwh > h.planned_displacement_kwh + 1e-8).any():
            raise ValueError("Cooling displaced beyond the initial plan")
        daily = h.groupby("date")[
            ["planned_displacement_kwh", "early_cooling_kwh"]
        ].sum()
        if (
            daily.planned_displacement_kwh > daily.early_cooling_kwh * 0.95 + 1e-8
        ).any():
            raise ValueError("Cooling run lacks the specified electrical losses")
    # Independent 30-complete-day reconstruction and pre-clearing price timing at EACH forecast origin.
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    base = (
        pd.read_parquet(ROOT / "data/processed/households.parquet")
        .groupby("timestamp_utc")
        .baseline_kwh.sum()
    )
    for day, series in trace.groupby(trace.index.tz_convert(TZ).date):
        decision = series.decision_utc.iloc[0]
        date = series.index[0].tz_convert(TZ).normalize()
        first = date - pd.DateOffset(days=31)
        last = date - pd.DateOffset(days=1)
        hist = ctx.loc[(ctx.index >= first) & (ctx.index < last), "da_usd_mwh"]
        expected = max(
            0.01,
            1.20
            * hist.dot(base.reindex(hist.index))
            / base.reindex(hist.index).sum()
            / 1000,
        )
        close(
            sets["indexed_peak"].loc[series.index, "reference_rate_usd_kwh"], expected
        )
        past = ctx[ctx.interval_end_utc <= decision]
        price, rate, end = historical_prices(past, base, series.index)
        close(series.expected_da_usd_kwh, price)
        close(expected, rate)
        assert end <= decision
        paths = historical_price_paths(past, series.index, price)
        for path in paths:
            assert np.isfinite(path).all()
    # Physically truncate market data at the 04:00 deadline; reproduce both purchasing rules on
    # the hottest and DST dates. The actual cleared price curve cannot enter this calculation.
    from .pricing import schedule
    from .simulate import fit_pricing, read_inputs, load_scenarios
    from .tariff_contest import posted

    homes, flex, market, _, _, clock = read_inputs(ROOT)
    fixed, means, room, _, _, vulnerable = fit_pricing(homes, flex, market, clock)
    participants, _ = load_scenarios(homes.columns, vulnerable)["standard"]
    for date in ["2018-08-29", "2018-11-04"]:
        t = ref[ref.date == date].index
        s = trace.loc[t]
        cutoff = s.decision_utc.iloc[0]
        before = market.loc[market.interval_end_utc <= cutoff]
        estimates, _, _ = historical_prices(before, base, t)
        paths = historical_price_paths(before, t, estimates)
        slots = t.tz_convert(TZ)
        slots = slots.hour + 24 * int(slots[0].dayofweek >= 5)
        q = s.baseline_purchase_kwh.to_numpy()
        projected, eligible = (
            np.stack([means[k][j] for k in slots], axis=1) * q for j in [0, 1]
        )
        purchases = []
        for price in [estimates, *paths]:
            rate = posted(
                selected_choice,
                q,
                price,
                fixed["flat"],
                projected,
                eligible,
                participants,
                room,
            )
            moved, _ = schedule(projected, eligible, rate, participants, room)
            purchases.append(moved.sum(axis=0))
        close(s.aware_purchase_kwh, purchases[0])
        close(s.path_purchase_kwh, np.mean(purchases[1:], axis=0))
    # Perturb all future cooling labels. The prior temperature analogs and early energy allocations are invariant;
    # zero target cooling must waste every commitment, while leaving the original plan intact.
    wx = pd.read_parquet(WEATHER).set_index("timestamp_utc")
    for date in ["2018-07-01", "2018-08-29", "2018-11-04"]:
        h = ref[ref.date == date]
        cutoff = trace.loc[h.index, "decision_utc"].iloc[0]
        altered = compact.copy()
        altered.loc[altered.index >= cutoff] = 0
        expected = cooling_forecast(compact, wx, h.index)
        close(expected, cooling_forecast(altered, wx, h.index))
        rate = h.retail_rate_usd_kwh.to_numpy()
        full = np.ones(compact.shape[1], bool)
        test_room = np.full(len(full), 0.1)
        early, promised, useful = pre_cool(
            expected, compact.loc[h.index].values.T, rate, 0.15, full, test_room
        )
        early2, promised2, useful2 = pre_cool(
            expected, altered.loc[h.index].values.T, rate, 0.15, full, test_room
        )
        close(early, early2)
        close(promised, promised2)
        close(useful2, 0)
        assert (useful <= promised + 1e-10).all()
    print(
        f"Verified {len(hours):,} hourly scenario rows, {len(bills):,} household bills, all 184 purchase clocks, published control paths, and cooling forecast invariance."
    )
