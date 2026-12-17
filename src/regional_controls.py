"""Compare matched pre-bid policies on New York City settlement spreads.

The operator quantity is used in training. At test time every comparison
uses one fixed base schedule and the same daily turnover, neutrality and
hourly constraints. All learned weights stop before November 2021 calibration.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

from .dfl_procurement import ZeroSumAllocatorNet, expected_shortfall
from .inference import paired
from .market_clock import OUT, ROOT, TZ, local_gate
from .multizone_archive import PANEL, SLUGS, file_vintages, read_month
from .multizone_cvar import projected_delta
from .multizone_nyiso import project_daily
from .purchase_contest import CAP, FRICTION, daily_outcomes, full_local_days

WINDOW = 56
RISK, TAIL = 0.15, 0.05
SEEDS = (6893, 6894, 6895)
REVIEW = ROOT / "outputs/gcp_review"
ZONE = SLUGS.index("nyc")
HOUR = pd.Timedelta(hours=1)


def dates(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()


def eligible_rows(delivery, released, decision, window=WINDOW):
    """Calendar dates are sorted, archive release proxies need not be ordered."""
    if (
        len(delivery) != len(released)
        or not delivery.is_monotonic_increasing
        or delivery.has_duplicates
    ):
        raise ValueError("Expected unique and sorted civil dates")
    i = np.flatnonzero(
        (released < decision)
        & (delivery < decision.tz_convert(TZ).tz_localize(None).normalize())
    )
    if len(i) < window:
        raise ValueError("Insufficient eligible full-day prices")
    return i[-window:]


def archives():
    directory = ROOT / "data/gcp_review/november"
    manifest = {
        a["name"]: a["sha256"]
        for a in json.loads((directory.parent / "sources.json").read_text())
    }
    extra, releases = {}, {}
    for key, label in (("da", "damlbmp"), ("rt", "rtlbmp")):
        path = directory / f"20261101{label}_zone_csv.zip"
        if sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
            raise ValueError(f"Unverified November prices in {path}")
        extra[key] = read_month(path, key)
        releases[key] = file_vintages(path)
    november = pd.DataFrame(
        {"sp_" + z: extra["rt"]["rt_" + z] - extra["da"]["da_" + z] for z in SLUGS}
    )
    days = pd.Series(november.index.tz_convert(TZ).date, index=november.index)
    november["spread_label_available_utc"] = pd.concat(
        [
            days.map(releases["da"]),
            days.map(releases["rt"]),
            pd.Series(november.index + HOUR, index=days.index),
        ],
        axis=1,
    ).max(axis=1)
    hist = pd.read_parquet(
        PANEL, columns=["timestamp_utc", *november.columns]
    ).set_index("timestamp_utc")
    all_prices = pd.concat([hist, november]).sort_index()
    if not all_prices.index.equals(
        pd.date_range(
            "2017-01-01", "2026-12-01", tz=TZ, freq="h", inclusive="left"
        ).tz_convert("UTC")
    ):
        raise ValueError("A physical price hour is missing")
    if all_prices.spread_label_available_utc.isna().any():
        raise ValueError("Missing price publication proxy")
    return all_prices


def sample(prices, ledger):
    """Each analog is a released, unbroken 24-hour vector. Skip DST source days.

    Target DST days keep all physical hours. The two fall 01:00 targets use
    the same scenario column. An unavailable zone excludes that source date
    for both feature sets. Dispatch-derived NY prices can settle but cannot
    populate otherwise missing regional feature vectors.
    """
    zones = ["sp_" + s for s in SLUGS]
    grouped = prices.groupby(dates(prices.index))
    usable = (grouped.size() == 24) & grouped[zones].count().eq(24).all(axis=1)
    clean = prices.loc[dates(prices.index).isin(usable.index[usable])]
    vectors = clean[zones].to_numpy(dtype=float).reshape(-1, 24, len(zones))
    source_days = dates(clean.index[::24])
    release = pd.DatetimeIndex(
        grouped.spread_label_available_utc.max().loc[source_days]
    )
    if not (
        clean.index.tz_convert(TZ).hour.to_numpy().reshape(-1, 24) == np.arange(24)
    ).all():
        raise ValueError("Scenario has incomplete local time support")
    for day, block in ledger.groupby(dates(ledger.index)):
        gate = local_gate(day, 4)
        if (
            not block.decision_utc.eq(gate).all()
            or not (block.operator_available_utc < gate).all()
        ):
            raise ValueError(f"Invalid operator or order timing {day}")
        selection = eligible_rows(source_days, release, gate)
        clock = block.index.tz_convert(TZ).hour.to_numpy()
        paths = vectors[selection][:, clock]
        vintage = dict(
            day=day,
            gate=gate,
            first_analog=source_days[selection[0]],
            last_analog=source_days[selection[-1]],
            latest_release=release[selection].max(),
            scenarios=len(selection),
            hours=len(block),
        )
        spread_stats = np.stack(
            [paths.mean(0), np.abs(paths).mean(0), paths[-1], (paths > 25).mean(0)],
            axis=2,
        )
        angle = 2 * np.pi * clock / 24
        level = block.operator_mw.to_numpy()
        calendar = np.column_stack(
            [
                np.sin(angle),
                np.cos(angle),
                np.sin(2 * angle),
                np.cos(2 * angle),
                np.full(len(block), day.dayofweek >= 5),
                level,
                level / level.mean(),
                np.full(len(block), np.cos(2 * np.pi * day.dayofyear / 365.25)),
            ]
        )
        features = np.column_stack([calendar, spread_stats.reshape(len(block), -1)])
        yield block, paths[:, :, ZONE], features, vintage


def spread_order(base, mean_spread):
    """Risk-neutral optimum via pairwise exchange, allowing no trade.

    Moving a single MWh from the lowest to the highest spread improves
    expected cost if the difference exceeds the full turnover fee.
    """
    base, mean_spread = np.asarray(base, float), np.asarray(mean_spread, float)
    if (
        base.ndim != 1
        or base.shape != mean_spread.shape
        or not len(base)
        or (base < 0).any()
        or not np.isfinite([base, mean_spread]).all()
    ):
        raise ValueError("Expected finite nonnegative purchases and finite spreads")
    order = np.argsort(mean_spread, kind="stable")
    limits = CAP * base
    delta = np.zeros_like(base)
    left, right = 0, len(order) - 1
    while left < right:
        i, j = order[left], order[right]
        if mean_spread[j] - mean_spread[i] <= FRICTION:
            break
        units = min(limits[i], limits[j])
        delta[i] -= units
        delta[j] += units
        limits[i] -= units
        limits[j] -= units
        left += int(limits[i] == 0.0)
        right -= int(limits[j] == 0.0)
    return base + delta


def scenario_order(base, paths, risk=RISK):
    """HiGHS empirical mean plus risk times upper-tail incremental loss.

    LP variables are increases, reductions, a free quantile and the
    scenario excesses. Positive friction makes simultaneous buy/sell
    for the same hour strictly dominated. Optimality is scenario-specific.
    """
    paths = np.asarray(paths, float)
    base = np.asarray(base, float)
    if (
        paths.ndim != 2
        or base.shape != (paths.shape[1],)
        or not paths.size
        or (base < 0).any()
        or not np.isfinite(paths).all()
        or not np.isfinite(base).all()
        or not np.isfinite(risk)
        or risk < 0
    ):
        raise ValueError("Invalid base or scenarios")
    n, h = paths.shape
    losses = np.column_stack((-paths, paths)) + FRICTION / 2
    c = np.r_[losses.mean(axis=0), risk, np.full(n, risk / (n * TAIL))]
    A = np.column_stack((losses, -np.ones(n), -np.eye(n)))
    balance = np.r_[np.ones(h), -np.ones(h), np.zeros(n + 1)]
    bounds = (
        [(0.0, x) for x in np.tile(CAP * base, 2)] + [(None, None)] + [(0.0, None)] * n
    )
    result = linprog(
        c,
        A_ub=A,
        b_ub=np.zeros(n),
        A_eq=balance[None],
        b_eq=[0.0],
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not result.success:
        raise ValueError(result.message)
    delta = result.x[:h] - result.x[h : 2 * h]
    loss = -paths @ delta + FRICTION * np.abs(delta).sum() / 2
    objective = loss.mean() + risk * expected_shortfall(loss)
    np.testing.assert_allclose(objective, result.fun, rtol=1e-9, atol=1e-6)
    if (
        objective > 1e-6
        or abs(delta.sum()) > 1e-7
        or (abs(delta) > CAP * base + 1e-7).any()
    ):
        raise ValueError("Scenario LP violates feasibility or is dominated by no trade")
    return base + delta


def fit_policy(matrix, ledger, seed, all_zones, epochs=45):
    """Hold the parameter count, initialization, fit days and loss fixed."""
    train = ledger.period.eq("fit").to_numpy()
    x = StandardScaler().fit(matrix[train]).transform(matrix).clip(-8, 8)
    if not all_zones:
        excluded = np.arange(len(SLUGS)) != ZONE
        x[:, 8:].reshape(len(x), len(SLUGS), 4)[:, excluded] = 0.0
        if np.any(x[:, 8:].reshape(len(x), len(SLUGS), 4)[:, excluded]):
            raise ValueError("Failed to mask regional inputs")
    torch.manual_seed(seed)
    model = ZeroSumAllocatorNet(x.shape[1], cap=CAP, hidden=32).double()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
    features = torch.as_tensor(x[train], dtype=torch.float64)
    day = dates(ledger.index[train])
    ids = np.arange(len(day))
    pos = pd.Series(ids).groupby(day, sort=True).cumcount().to_numpy()
    rows, unique = day.factorize()
    ix = np.full((len(unique), 25), -1, dtype=int)
    ix[rows, pos] = ids
    mask = torch.as_tensor(ix >= 0)
    q = torch.as_tensor(ledger.operator_mw.to_numpy()[train][ix], dtype=torch.float64)
    spread = ledger.rt_usd_mwh - ledger.da_usd_mwh
    s = torch.as_tensor(spread.to_numpy()[train][ix], dtype=torch.float64)
    for _ in range(epochs):
        raw = CAP * model.net(features).flatten().tanh()
        delta = projected_delta(q, raw[ix], mask, CAP)
        cost = (-s * delta + FRICTION * delta.abs() / 2).sum(1) / 10000
        cvar = (
            model.tau
            + torch.nn.functional.softplus(cost - model.tau, beta=5.0).mean() / TAIL
        )
        loss = cost.mean() + RISK * cvar + 1.5 * (raw**2).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        test = torch.as_tensor(x[~train], dtype=torch.float64)
        return (CAP * model.net(test).flatten().tanh()).numpy()


def build_ledger(prices, pilot):
    ledger = pd.read_parquet(REVIEW / "forecasts/ledger.parquet")
    days = pd.read_csv(REVIEW / "policy/dates.csv")
    days.index = pd.DatetimeIndex(pd.to_datetime(days.timestamp_utc.str[:10]))
    dev, test = days[days.role == "fit"], days[days.role == "test"]
    if len(dev) != 1095 or len(test) != 1795:
        raise ValueError("Unexpected training or test support")
    if pilot:
        dev, test = dev.tail(28), test.head(14)
    ledger = ledger[dates(ledger.index).isin(dev.index.union(test.index))].copy()
    ledger["period"] = np.where(dates(ledger.index).isin(dev.index), "fit", "test")
    idx = ledger.index[ledger.period == "fit"]
    cutoff = local_gate(days.index[days.role == "calibration"].min(), 4)
    if (
        not full_local_days(ledger.index).all()
        or not (prices.loc[idx, "spread_label_available_utc"] < cutoff).all()
        or not (ledger.loc[idx, "load_file_available_utc"] < cutoff).all()
    ):
        raise ValueError("Unreleased training label or incomplete day")
    return ledger


def policies(prices, ledger, pilot):
    inputs, clocks, spread, lp = [], [], [], []
    for block, scenarios, x, audit in sample(prices, ledger):
        inputs.append(x)
        clocks.append(audit)
        if block.period.iat[0] == "fit":
            continue
        q = block.blend.to_numpy()
        spread.append(spread_order(q, scenarios.mean(0)))
        lp.append(scenario_order(q, scenarios))
    features = np.concatenate(inputs)
    test = ledger[ledger.period == "test"]
    published = pd.read_parquet(REVIEW / "policy/orders.parquet").loc[test.index]
    np.testing.assert_array_equal(published.blend, test.blend)
    orders = published[["blend_flat", "blend_single5", "blend_graph5"]].rename(
        columns={
            "blend_flat": "point",
            "blend_single5": "archived_mlp",
            "blend_graph5": "archived_graph",
        }
    )
    orders["spread"] = np.concatenate(spread)
    orders["scenario_cvar"] = np.concatenate(lp)
    for zones in (False, True):
        arm = "all" if zones else "nyc"
        for seed in SEEDS:
            fraction = fit_policy(
                features, ledger, seed, zones, epochs=3 if pilot else 45
            )
            orders[f"{arm}_{seed}"] = project_daily(
                test.index, orders.point.to_numpy(), fraction, CAP
            )
        orders[arm] = orders[[f"{arm}_{s}" for s in SEEDS]].mean(axis=1)
    return orders, pd.DataFrame(clocks)


def score(ledger, orders):
    p = ledger[ledger.period == "test"].copy()
    p["combined"] = p.blend
    pd.testing.assert_index_equal(p.index, orders.index)
    np.testing.assert_array_equal(orders.point, p.blend)
    daily, summary, intervals = [], [], []
    for label, q in orders.items():
        if not ((q - p.blend).abs() <= CAP * p.blend + 1e-6).all():
            raise ValueError("A purchase exceeded the 5% cap")
        rows = daily_outcomes(p, q, p.da_usd_mwh, p.rt_usd_mwh)
        rows["policy"] = label
        daily.append(rows)
    daily = pd.concat(daily).rename_axis("day")
    costs = daily.pivot(columns="policy", values="net_procurement")
    saving = daily.pivot(columns="policy", values="net_saving")
    np.testing.assert_allclose(
        costs.point.to_numpy()[:, None] - costs, saving, rtol=0.0, atol=1e-6
    )
    for period, mask in (
        ("2022-Oct26", costs.index < "2026-11-01"),
        ("Nov26", costs.index >= "2026-11-01"),
        ("Jan-Oct26", (costs.index >= "2026-01-01") & (costs.index < "2026-11-01")),
    ):
        if not mask.any():
            continue
        window = daily[daily.index.isin(costs.index[mask])]
        for label, rows in window.groupby("policy"):
            summary.append(
                dict(
                    period=period,
                    policy=label,
                    days=len(rows),
                    hours=rows.hours.sum(),
                    total_usd=rows.net_procurement.sum(),
                    net_saving_usd=rows.net_saving.sum(),
                    mean_daily_usd=rows.net_saving.mean(),
                    transaction_usd=rows.transaction_cost.sum(),
                    gross_saving_usd=rows.gross_saving.sum(),
                    profitable_days=(rows.net_saving > 0).sum(),
                    worst_day_usd=rows.net_saving.min(),
                    loss_cvar95=expected_shortfall(-rows.net_saving),
                    cost_cvar95=expected_shortfall(rows.net_procurement),
                )
            )
        d = saving.loc[
            mask,
            ["nyc", "all", "spread", "scenario_cvar", "archived_mlp", "archived_graph"],
        ].copy()
        d["all_minus_nyc"] = d["all"] - d.nyc
        d["cvar_minus_spread"] = d.scenario_cvar - d.spread
        d["archived_mlp_minus_graph"] = d.archived_mlp - d.archived_graph
        intervals.append(paired(d, period))
    return daily, pd.DataFrame(summary), pd.concat(intervals, ignore_index=True)


def home_orders(prices):
    """Use the same spread policies in MWh on the 100-home W order. Keep rates flat."""
    ref = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index(
        "timestamp_utc"
    )
    market = (
        pd.read_parquet(ROOT / "data/processed/context.parquet")
        .set_index("timestamp_utc")
        .loc[ref.index]
    )
    # The public operator input is used by the common sampler, never by the LP.
    op = pd.read_parquet(REVIEW / "forecasts/ledger.parquet").loc[ref.index]
    point = ref.weather_kwh / 1000.0
    spread, lp = [], []
    for block, scenarios, _, _ in sample(prices, op):
        q = point.loc[block.index].to_numpy()
        spread.append(spread_order(q, scenarios.mean(0)))
        lp.append(scenario_order(q, scenarios))
    inputs = pd.DataFrame(dict(combined=point, zone_load_mw=ref.actual_kwh / 1000.0))
    result = []
    for strategy, values in (
        ("point", point),
        ("spread", np.concatenate(spread)),
        ("scenario_cvar", np.concatenate(lp)),
    ):
        q = pd.Series(values, index=ref.index)
        daily = daily_outcomes(inputs, q, market.da_usd_mwh, market.rt_usd_mwh)
        result.append(daily.assign(policy=strategy))
    daily = pd.concat(result).rename_axis("day")
    gains = daily.pivot(columns="policy", values="net_saving")[
        ["spread", "scenario_cvar"]
    ]
    return daily, paired(gains, "100-home")


def run(out, pilot=False, check=False):
    out = out / "regional"
    prices = archives()
    ledger = build_ledger(prices, pilot)
    if check:
        orders = pd.read_parquet(out / "orders.parquet")
        clocks = pd.read_csv(
            out / "clocks.csv",
            parse_dates=[
                "day",
                "latest_release",
                "gate",
                "first_analog",
                "last_analog",
            ],
        )
        if (
            len(clocks) != ledger.groupby(dates(ledger.index)).ngroups
            or not (clocks.latest_release < clocks.gate).all()
            or not clocks.scenarios.eq(WINDOW).all()
        ):
            raise ValueError("Unreleased or incomplete scenario history")
        # Re-solve the first day, a DST day, missing-price month and November.
        days = ["2022-01-01", "2022-03-13", "2026-07-20", "2026-11-01", "2026-11-30"]
        audit = ledger[dates(ledger.index).isin(pd.to_datetime(days))]
        for block, scenarios, _, fields in sample(prices, audit):
            q = block.blend.to_numpy()
            np.testing.assert_allclose(
                orders.loc[block.index, "spread"],
                spread_order(q, scenarios.mean(0)),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                orders.loc[block.index, "scenario_cvar"],
                scenario_order(q, scenarios),
                atol=1e-6,
            )
    else:
        out.mkdir(parents=True, exist_ok=True)
        orders, clocks = policies(prices, ledger, pilot)
        orders.to_parquet(out / "orders.parquet", compression="zstd")
        clocks.to_csv(out / "clocks.csv", index=False)
    tables = dict(
        zip(("daily", "summary", "intervals"), score(ledger, orders), strict=True)
    )
    if not pilot:
        tables["home_daily"], tables["home_intervals"] = home_orders(prices)
    for key, frame in tables.items():
        path = out / (key + ".csv")
        if frame.index.name == "day":
            frame = frame.reset_index()
        if check:
            saved = pd.read_csv(path, parse_dates=["day"] if "day" in frame else None)
            pd.testing.assert_frame_equal(
                saved, frame, check_exact=False, atol=1e-6, rtol=1e-10
            )
        else:
            frame.to_csv(path, index=False)
    print(
        tables["summary"]
        .query("period!='Jan-Oct26'")[
            ["period", "policy", "net_saving_usd", "loss_cvar95"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.pilot and args.output == OUT:
        p.error("Choose a scratch output for a pilot")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.output, args.pilot, args.check)
