"""Replay bounded day-ahead hedges against one common realized flat-tariff load."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .weather_forecast import ROOT, TZ

QUANTILES = {"q10": 0.10, "q25": 0.25, "median": 0.50, "q75": 0.75, "q90": 0.90}
BOUND = 0.15
SEED = 6893


def purchase_plan(forecast, truth, cutoffs, arm):
    local = forecast.index.tz_convert(TZ)
    days = local.tz_localize(None).normalize()
    band = local.hour // 6
    plans = []
    for date in days.unique():
        # Complete delivery days end before yesterday's 04:00 purchase cutoff.
        end = date - pd.Timedelta(days=1)
        older = (days >= end - pd.Timedelta(days=28)) & (days < end)
        if days[older].nunique() < 14:
            continue
        today = days == date
        available = forecast.index[older].max() + pd.Timedelta(hours=1)
        if available > cutoffs[today].min():
            raise ValueError("Realized forecast errors exceed the decision cutoff.")
        # Only historical signed forecast errors participate in this computation.
        residual = truth[older] - forecast[older]
        for period in range(4):
            target = today & (band == period)
            history = residual[band[older] == period]
            point = forecast[target].to_numpy()
            for rule, quantile in {"point": None, **QUANTILES}.items():
                adjustment = 0 if quantile is None else history.quantile(quantile)
                if quantile is not None and quantile < 0.5:
                    adjustment = min(0, adjustment)
                if quantile is not None and quantile > 0.5:
                    adjustment = max(0, adjustment)
                q = np.clip(
                    point + adjustment, point * (1 - BOUND), point * (1 + BOUND)
                )
                plans.append(
                    pd.DataFrame(
                        dict(
                            timestamp_utc=forecast.index[target],
                            date=date.date().isoformat(),
                            arm=arm,
                            rule=rule,
                            point_kwh=point,
                            purchase_kwh=q,
                            applied_residual_quantile_kwh=adjustment,
                            prior_residuals=len(history),
                            last_calibration_end_utc=available,
                            decision_utc=cutoffs[target].to_numpy(),
                        )
                    )
                )
    return pd.concat(plans, ignore_index=True)


def expected_shortfall(values, tail=0.05):
    """Mean of empirical upper-tail mass, including a fractional boundary value."""
    losses = np.sort(np.asarray(values))[::-1]
    mass = len(losses) * tail
    count = int(np.floor(mass))
    return (losses[:count].sum() + (mass - count) * losses[count]) / mass


def block_ci(delta):
    delta = np.asarray(delta)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, len(delta), size=(2000, (len(delta) + 6) // 7))
    indices = ((starts[:, :, None] + np.arange(7)) % len(delta)).reshape(2000, -1)[
        :, : len(delta)
    ]
    return np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index(
        "timestamp_utc"
    )
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    scenarios = pd.read_parquet(
        ROOT / "outputs/policy/hourly.parquet",
        columns=[
            "timestamp_utc",
            "forecast",
            "policy",
            "response",
            "actual_kwh",
            "rate_usd_kwh",
            "cost_usd",
        ],
    )
    flat = scenarios.query("policy == 'flat' and response == 'standard'")
    for arm in ["weather", "no_weather"]:
        replay = flat[flat.forecast == arm].set_index("timestamp_utc").loc[pred.index]
        np.testing.assert_allclose(replay.actual_kwh, pred.actual_kwh)
        assert replay.rate_usd_kwh.nunique() == 1
    plans = [
        purchase_plan(pred[f"{arm}_kwh"], pred.actual_kwh, pred.decision_utc, arm)
        for arm in ["weather", "no_weather"]
    ]
    h = pd.concat(plans, ignore_index=True).sort_values(
        ["arm", "rule", "timestamp_utc"]
    )
    h["realized_kwh"] = h.timestamp_utc.map(pred.actual_kwh)
    da = h.timestamp_utc.map(ctx.da_usd_mwh) / 1000
    rt = h.timestamp_utc.map(ctx.rt_usd_mwh) / 1000
    deviation = h.realized_kwh - h.purchase_kwh
    h["shortfall_kwh"] = deviation.clip(lower=0)
    h["surplus_kwh"] = (-deviation).clip(lower=0)
    h["da_cost_usd"] = h.purchase_kwh * da
    h["rt_deviation_usd"] = deviation * rt
    h["cost_usd"] = h.da_cost_usd + h.rt_deviation_usd
    h["relative_to_point_usd"] = (h.purchase_kwh - h.point_kwh) * (da - rt)
    selected = flat.set_index(["forecast", "timestamp_utc"]).cost_usd
    keys = pd.MultiIndex.from_frame(h[["arm", "timestamp_utc"]])
    np.testing.assert_allclose(
        h.cost_usd - h.relative_to_point_usd, selected.reindex(keys), atol=1e-8
    )
    np.testing.assert_allclose(
        h.purchase_kwh + h.shortfall_kwh - h.surplus_kwh, h.realized_kwh, atol=1e-9
    )
    assert (h.last_calibration_end_utc <= h.decision_utc).all()
    h.to_parquet(out / "hourly.parquet", compression="zstd", index=False)
    daily = h.groupby(["arm", "rule", "date"], as_index=False).agg(
        cost_usd=("cost_usd", "sum"),
        delta_usd=("relative_to_point_usd", "sum"),
        shortfall_kwh=("shortfall_kwh", "sum"),
        surplus_kwh=("surplus_kwh", "sum"),
        da_cost_usd=("da_cost_usd", "sum"),
        rt_deviation_usd=("rt_deviation_usd", "sum"),
        demand_kwh=("realized_kwh", "sum"),
        hours=("timestamp_utc", "size"),
    )
    daily.to_csv(out / "daily.csv", index=False)
    rows = []
    for (arm, rule), d in daily.groupby(["arm", "rule"]):
        assert len(d) == 169 and d.hours.sum() == 4057
        lo, hi = block_ci(d.delta_usd)
        rows.append(
            dict(
                arm=arm,
                rule=rule,
                days=len(d),
                hours=d.hours.sum(),
                cost_usd=d.cost_usd.sum(),
                delta_cost_usd=d.delta_usd.sum(),
                mean_daily_cost_usd=d.cost_usd.mean(),
                daily_var95_usd=d.cost_usd.quantile(0.95, interpolation="higher"),
                daily_cvar95_usd=expected_shortfall(d.cost_usd),
                worst_day_usd=d.cost_usd.max(),
                incremental_daily_cvar95_usd=expected_shortfall(d.delta_usd),
                delta_daily_ci95_lo=lo,
                delta_daily_ci95_hi=hi,
                shortfall_kwh=d.shortfall_kwh.sum(),
                surplus_kwh=d.surplus_kwh.sum(),
                demand_kwh=d.demand_kwh.sum(),
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "frontier.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), layout="constrained")
    colors = {"weather": "#08796d", "no_weather": "#a95833"}
    for arm, label in [("weather", "Weather"), ("no_weather", "History only")]:
        d = summary[summary.arm == arm].set_index("rule")
        q = list(QUANTILES)
        axes[0].plot(
            d.loc[q, "mean_daily_cost_usd"],
            d.loc[q, "daily_cvar95_usd"],
            "o-",
            color=colors[arm],
            label=label,
        )
        axes[0].scatter(
            d.loc["point", "mean_daily_cost_usd"],
            d.loc["point", "daily_cvar95_usd"],
            color=colors[arm],
            marker="X",
            s=75,
        )
        for rule in ["q10", "q90"]:
            axes[0].annotate(
                rule.upper(),
                (d.loc[rule, "mean_daily_cost_usd"], d.loc[rule, "daily_cvar95_usd"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=8,
            )
        if arm == "weather":
            r = ["q10", "q25", "point", "median", "q75", "q90"]
            axes[1].barh(
                r, -d.loc[r, "surplus_kwh"] / 1000, color="#839d9d", label="Surplus"
            )
            axes[1].barh(
                r,
                d.loc[r, "shortfall_kwh"] / 1000,
                color=colors[arm],
                label="Shortfall",
            )
    axes[0].scatter([], [], marker="X", color="#58666b", label="Point purchase")
    axes[0].set(
        xlabel="Mean daily procurement ($)",
        ylabel="Worst 5% daily cost, CVaR ($)",
        title="Fixed-load realized costs",
    )
    axes[1].set(
        xlabel="MWh; surplus to the left", title="Weather-arm imbalance volumes"
    )
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
    fig.savefig(out / "hedge_frontier.png", dpi=175)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/hedging")
    run(parser.parse_args().output)
