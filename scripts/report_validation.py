"""Build the numerical exhibits of the IEEE paper from the final settlement ledgers.

Write generated material in the report directory. Check mode uses the same
inputs without modifying the release. Economic identities and the joins below
are independent of the optimizer. Units in source tables are dollars, kWh, kW.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as dates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation"
SUPPLEMENT = ROOT / "paper-rebuild/analysis/results"
PAPER = ROOT / "report"
FIG = PAPER / "figures"
BLUE = "#115784"
RED = "#b64220"
DARK = "#202f3a"
GRAY = "#50616b"
METADATA = {"CreationDate": None, "ModDate": None}
SIZES = (100, 1000, 12854)


def csv(name, key=None):
    return pd.read_csv(VAL / (name + ".csv"), index_col=key)


def nested(n, name, key=None):
    return csv(f"nested/{n}/{name}", key)


def only(frame):
    if len(frame) != 1:
        raise ValueError(f"Expected one result, got {len(frame)}")
    return frame.iloc[0]


def bound(n):
    rows = nested(n, "recovery")
    return only(
        rows.query(
            "period=='season' and order=='W' and scope=='any_hour' and reference=='development' and allowance==0.02"
        )
    )


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)


def audits():
    """Calculate from paired observations, before displaying totals or ratios."""
    for n in SIZES:
        folder = VAL / "nested" / str(n)
        e = nested(n, "effects", "pair")
        hourly = pd.read_parquet(folder / "hourly.parquet")
        charges = hourly.pivot(
            index="timestamp_utc", columns="policy", values="settlement_usd"
        )
        np.testing.assert_equal(charges.shape, (4417, 12))
        for pair, row in e.iterrows():
            x, y = pair
            a, b = x + x, y + y
            keys = [a, x + y, y + x, b]
            check(row.combined_usd, charges[a].sum() - charges[b].sum())
            check(row.combined_usd, row.response_usd + row.purchase_usd)
            check(row.response_usd, row.screen_usd + row.signal_usd)
            check(row.response_usd, row.signal_first_usd + row.screen_second_usd)
            block = hourly[hourly.policy.isin(keys)]
            check(
                block.settlement_usd,
                (
                    block.da_usd_mwh * block.q_kwh
                    + block.rt_usd_mwh * (block.load_kwh - block.q_kwh)
                )
                / 1000,
            )
            if n == 100 and pair == "HW":
                independent = pd.read_csv(
                    SUPPLEMENT / "crossed.csv", index_col="policy"
                )
                check(charges[keys].sum(), independent.loc[keys, "cost"])
        ceiling = bound(n)
        check(ceiling.max_receipts_usd, ceiling.flat_rate * ceiling.kwh * 1.02)
        check(ceiling.min_cost_usd, charges.flat.sum() - ceiling.max_saving_usd)
        check(ceiling.max_margin_usd, ceiling.max_receipts_usd - ceiling.min_cost_usd)
        if ceiling.max_margin_usd >= 0:
            raise ValueError("Reconsider the impossibility claim")
        check(nested(n, "rates/weather").combined_usd.sum(), e.at["HW", "combined_usd"])
        recovery = only(
            nested(n, "rates/recovery_prices").query(
                "policy=='peak' and allowance==0.02"
            )
        )
        bills = pd.read_parquet(folder / "rates/bills.parquet").query("policy=='peak'")
        cost = only(nested(n, "rates/summary").query("policy=='peak'")).cost_usd
        energy = bills.ref / ceiling.flat_rate
        raised = bills.gross + energy * recovery.adder_cents / 100
        funded = np.minimum(
            raised, 1.02 * energy * recovery.funded_reference_cents / 100
        )
        check(funded.sum(), cost)
        check(
            100 * ceiling.flat_rate + recovery.adder_cents,
            recovery.funded_reference_cents,
        )
        check(
            np.minimum(raised, 1.02 * bills.ref).sum() - cost,
            recovery.old_reference_margin_usd,
        )
        check((funded > 1.02 * bills.ref + 1e-8).sum(), recovery.old_ceiling_violations)
        if n == 100 and recovery.old_ceiling_violations != len(funded):
            raise ValueError("Recheck bill incidence after changing the reference")
    levels = pd.read_csv(SUPPLEMENT / "levels.csv", index_col="method")
    for k in ["one_h", "one_w"]:
        check(levels.at["separate", k], levels.at["pooled", k])
    return levels


def number(x, d=2):
    """A typeset negative sign survives both pdfLaTeX and Tectonic."""
    if not np.isfinite(x):
        raise ValueError("Non-finite report value")
    v = f"{abs(x):,.{d}f}"
    return (r"\ensuremath{-}" if x < 0 and round(abs(float(x)), d) > 0 else "") + v


def tabular(rows):
    return "\n".join(" & ".join(row) + r"\\" for row in rows)


def exhibits():
    levels = audits()
    out = {}

    def put(key, value, d=2):
        if key in out or not key.isalpha():
            raise ValueError(key)
        out[key] = number(value, d) if not isinstance(value, str) else value

    h = only(csv("season/hedges").query("arm=='weather' and rule=='q90'"))
    put("UpperSaving", h.saving_usd)
    put("UpperVolume", h.adjustment_mwh)
    put("UpperWorse", h.worse_days, 0)
    d = only(
        csv("season/thermal_tests").query(
            "contrast=='corrected_difference_kw' and block_days==28"
        )
    )
    put("ExtraCut", d["mean"], 1)
    put("ExtraLow", d.lo, 1)
    put("ExtraHigh", d.hi, 1)
    weather = (
        csv("weather_models/scores")
        .query("study=='resstock'")
        .set_index(["tuning", "model"])
    )
    for key, rule, model in (
        ("SplineFixed", "published_penalty", "extended_spline"),
        ("SplineWide", "selected", "extended_spline"),
        ("WeatherWide", "selected", "original_weather"),
    ):
        put(key, weather.loc[(rule, model), "mae_kwh"])
    primary = nested(100, "policies", "policy")
    effect = nested(100, "effects", "pair").loc["HW"]
    for key, col, d in (
        ("Order", "purchase_usd", 2),
        ("Response", "response_usd", 5),
        ("Both", "combined_usd", 2),
        ("Largest", "top5_net_usd", 2),
        ("Screen", "screen_usd", 4),
        ("Signal", "signal_usd", 4),
        ("SignalFirst", "signal_first_usd", 4),
        ("ScreenSecond", "screen_second_usd", 4),
    ):
        put(key, effect[col], d)
    put("Rate", 100 * primary.at["WW", "flat_rate"], 4)
    put("Reduction", 100 * (1 - effect.mae_second_kwh / effect.mae_first_kwh), 1)
    put("Energy", bound(100).kwh / 1000, 2)
    put("Pass", primary.at["WW", "saving_vs_weather_flat_usd"])
    put("Deficit", -primary.at["WW", "margin_usd"])
    put("Ceiling", -primary.at["WW", "ceiling_margin_usd"])
    put("Revenue", bound(100).max_receipts_usd)
    put("BestCost", bound(100).min_cost_usd)
    put("Limit", bound(100).max_saving_usd)
    put("Gap", -bound(100).max_margin_usd)
    put("BreakEven", 100 * bound(100).necessary_flat_usd_kwh, 4)
    put("CityGap", -bound(12854).max_margin_usd, 0)
    change = only(
        nested(100, "rates/recovery_prices").query("policy=='peak' and allowance==0.02")
    )
    put("Funded", change.funded_reference_cents, 4)
    put("Increase", change.adder_cents, 5)
    put("OldGap", -change.old_reference_margin_usd)
    response = (
        nested(100, "rates/incentives")
        .query("policy=='peak' and allowance==0.02")
        .set_index("rule")
    )
    losses = response.worse_than_passive
    if len(response) != 3 or losses.full_month != 0:
        raise ValueError("Missing or inconsistent household choices under the cap")
    check(
        response.at["gross", "saving_usd"],
        only(nested(100, "rates/summary").query("policy=='peak'")).saving_usd,
    )
    put("DailyCreditCut", response.at["to_date", "average_cut_kw"], 3)
    put("DailyCreditSave", response.at["to_date", "saving_usd"])
    put("DailyCreditLoss", losses.to_date, 0)
    put("GrossCreditLoss", losses.gross, 0)
    put("FullCreditCut", response.at["full_month", "average_cut_kw"], 3)
    c = csv("bid_increments")
    c = c[(c.source == "ResStock") & (c.pair == "original")].set_index("homes")
    put("Covariance", c.at[100, "covariance_usd"])
    put("Position", abs(c.at[100, "mean_position_usd"]))
    ci = nested(100, "intervals")
    for label, title in (("purchase", "Order"), ("response", "Response")):
        row = only(ci[(ci.block_days == 28) & (ci.contrast == f"HW_{label}_usd")])
        put(title + "Lo", 184 * row.lo, 2 if label == "purchase" else 3)
        put(title + "Hi", 184 * row.hi, 2 if label == "purchase" else 3)
        put(title + "P", row.p_holm, 3)
    rows = []
    scores = csv("order_scores", "model")
    for key, title in [
        ("naive_kwh", "Last week"),
        ("no_weather_kwh", "Ridge, history"),
        ("weather_kwh", "Ridge, issued"),
        ("same_past", "Trees, recent weather"),
        ("same_issued", "Trees, issued"),
    ]:
        r = scores.loc[key]
        rows.append(
            [
                title,
                number(r.mae),
                number(r.rmse),
                number(r.actual_peak_hour_mae),
                number(r.flat_cost_usd),
            ]
        )
    put("AccuracyRows", tabular(rows))
    dispatch = csv("dispatch_sensitivity", "method")
    check(dispatch.at["hourly", "combined_usd"], effect.combined_usd)
    for name, key in [("Uniform", "uniform"), ("Shape", "quarter_shape")]:
        put(name, dispatch.at[key, "combined_usd"])
    bounds = only(csv("dispatch_bounds"))
    put("DispatchGap", -bounds.best_dispatch_margin_usd)
    put("ArrivalLo", bounds.common_arrival_low_usd)
    put("ArrivalHi", bounds.common_arrival_high_usd)
    put(
        "CrossRows",
        tabular(
            [
                [
                    k,
                    number(r.cost_usd, 3),
                    number(r.avg_peak_cut_kw, 3),
                    number(r.shifted_kwh, 1),
                    number(r.fallback_days, 0),
                    number(r.margin_usd),
                ]
                for k, r in primary.loc[["HH", "HW", "WH", "WW"]].iterrows()
            ]
        ),
    )
    rows = []
    for n in SIZES:
        a = nested(n, "effects", "pair").loc["HW"]
        rows.append(
            [
                number(n, 0),
                number(a.purchase_usd),
                number(a.response_usd, 3),
                number(a.combined_usd),
                number(c.at[n, "standalone_usd"]),
            ]
        )
    put("SizeRows", tabular(rows))
    rates = nested(100, "rates/summary", "policy")
    rows = []
    for key, label in (
        ("flat", "Flat"),
        ("cost", "Cost"),
        ("peak", "Peak"),
        ("tou_matched", "Time of use"),
        ("wholesale_matched", "Wholesale"),
        ("pooled_cost", "Cost, shared"),
        ("pooled", "Peak, shared"),
        ("pooled_tou", "Time of use, shared"),
        ("pooled_wholesale", "Wholesale, shared"),
    ):
        r = rates.loc[key]
        rows.append(
            [
                label,
                number(r.average_cut_kw, 3),
                number(r.worse_days, 0),
                number(r.saving_usd),
                number(r.net_usd - rates.at["flat", "net_usd"]),
                number(r.paying_more, 0),
            ]
        )
    put("RateRows", tabular(rows))
    # Compare matched outcomes on the summer weekday overlap with the pilot.
    panel = pd.read_parquet(VAL / "nested/100/rates/hourly.parquet")
    local = panel.timestamp_utc.dt.tz_convert("America/New_York").dt
    subset = panel[
        (local.month <= 9)
        & (local.dayofweek < 5)
        & (local.hour >= 12)
        & (local.hour < 20)
    ].groupby("policy")
    if not subset.size().eq(520).all():
        raise ValueError("Different summer weekday window")
    pct = 100 * (1 - subset.delivered_kwh.sum() / subset.baseline_kwh.sum())
    put("PilotPeak", pct.peak, 3)
    put("PilotTou", pct.tou_matched, 3)
    caps = nested(100, "rates/caps")
    rows = []
    for _, r in caps[caps.policy == "peak"].iterrows():
        rows.append(
            [
                f"{100 * r.allowance:.0f}" + r"\%"
                if np.isfinite(r.allowance)
                else "None",
                number(r.credited, 0),
                number(r.rebate_usd),
                number(r.p95_usd),
                number(r.max_increase_usd),
                number(r.margin_usd),
            ]
        )
    put("CapRows", tabular(rows))
    control = csv("measured/scores")
    data = control.query("family=='direct'").set_index("model")
    for name, source in (("Old", "selected_past"), ("New", "selected_issued")):
        put("Meter" + name, data.at[source, "mae_kwh"])
    put(
        "MeterSaving",
        data.at["selected_past", "cost_usd"] - data.at["selected_issued", "cost_usd"],
    )
    put(
        "MeterTrees",
        data.at["boost_31_past", "cost_usd"] - data.at["boost_31_issued", "cost_usd"],
    )
    put(
        "GroupRows",
        tabular(
            [
                [
                    title,
                    number(levels.at[key, "err_h"]),
                    number(levels.at[key, "err_w"]),
                    number(levels.at[key, "one_h"], 3),
                    number(levels.at[key, "one_w"], 3),
                ]
                for key, title in (
                    ("separate", "Separate"),
                    ("pooled", "Sum fixed orders"),
                    ("direct", "Fit the sum"),
                )
            ]
        ),
    )
    history = csv("operator_history").sum(numeric_only=True)
    ledger = csv("operator_history_days")
    check(history.days, len(ledger))
    check(history.hours, ledger.hours.sum())
    check(history.first_target_before_gate_days, 0)
    check(
        (
            pd.to_datetime(ledger.first_target_utc)
            <= pd.to_datetime(ledger.purchase_utc) + pd.Timedelta(hours=1)
        ).sum(),
        0,
    )
    check(history.early_mismatched_hours + history.close_mismatched_hours, 0)
    check(history.distinct_close_days + history.distinct_buffered_days, 0)
    put("HistoryHours", history.hours, 0)
    put("HistoryDays", history.days, 0)
    recent = pd.read_parquet(VAL / "operator_hours.parquet")
    leads = recent.groupby("delivery").early_lead.first()
    check(len(leads), leads.isin([1, 2]).sum())
    put("RecentOne", (leads == 1).sum(), 0)
    put("RecentTwo", (leads == 2).sum(), 0)
    op = csv("operator_scores", ["method", "window"])
    put(
        "ClockRows",
        tabular(
            [
                [title]
                + [number(op.at[(key, w), "mae_mw"]) for w in ("2022-Oct26", "Nov26")]
                for key, title in (
                    ("early_mw", "P-7 before 04:00 or 05:00"),
                    ("neural_combined", "Two models"),
                    ("blend", "Three models"),
                    ("later_mw", "P-7 before 08:15"),
                    ("post_mw", "P-7 before 16:00"),
                    ("first_target_mw", "P-7 starting on delivery day"),
                )
            ]
        ),
    )
    thermal = {}
    for key in ("cooling", "upgrade12"):
        base = csv(f"thermal/{key}/responses", "response")
        row = base.loc["joint"]
        ci = only(
            csv(f"thermal/{key}/response_intervals").query(
                "contrast=='joint_kw' and block_days==28"
            )
        )
        bills = csv(f"thermal/{key}/finances", "policy")
        check(
            row.saving_usd,
            bills.at["flat_control", "cost_usd"] - bills.at["joint_ramp", "cost_usd"],
        )
        check(row.cut_kw, ci["mean"])
        thermal[key] = [
            number(-base.at["deadband", "cut_kw"], 1),
            number(row.cut_kw, 1),
            f"[{number(ci.lo, 1)}, {number(ci.hi, 1)}]",
            number(row.worse_peak_days, 0),
            number(row.nyca_kw, 1),
            number(row.zone_j_kw, 1),
            number(row.saving_usd),
            number(bills.at["joint_ramp", "monthly_margin_usd"], 0),
        ]
    put(
        "ThermalRows",
        tabular(
            zip(
                [
                    "Control alone (kW)",
                    "Hourly prices (kW)",
                    "95\\% block interval",
                    "Days above flat control",
                    "At NYCA peak (kW)",
                    "At Zone J peak (kW)",
                    "Cost saving (\\$)",
                    "Energy margin (\\$)",
                ],
                *thermal.values(),
            )
        ),
    )
    spark = csv("spark/summary")
    device = csv("matched/scans")
    rows = []
    for table, col, name, title in [
        (spark, "phase", "gcs", "Spark, GCS"),
        (spark, "phase", "hdfs", "Spark, HDFS"),
        (device, "engine", "arrow", "Arrow, local"),
        (device, "engine", "cuda", "CUDA, local"),
    ]:
        r = table[(table[col] == name) & (table.homes == 250000)].set_index("query")
        rows.append(
            [
                title,
                number(r.at["all_months", "first_s"]),
                number(r.at["all_months", "median"]),
                number(r.at["july_partition", "median"]),
                number(r.at["july_timestamp", "median"]),
            ]
        )
    put("ScanRows", tabular(rows))
    trials = csv("matched/tariffs", ["batch", "engine"])
    put(
        "ComputeRows",
        tabular(
            [
                [
                    number(batch, 0),
                    "NumPy" if engine == "numpy" else "CUDA",
                    number(row.setup_s),
                    number(row.kernel_s),
                    number(row.seconds),
                    number(row.end_to_end_million_schedules_s, 1),
                ]
                for (batch, engine), row in trials.sort_index().iterrows()
            ]
        ),
    )
    return out


def render():
    return (
        "% Generated by scripts/report_validation.py from independently checked ledgers.\n"
        + "\n".join(
            r"\newcommand{\ny" + key + "}{" + value + "}"
            for key, value in exhibits().items()
        )
        + "\n"
    )


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "text.color": DARK,
            "axes.edgecolor": GRAY,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.linewidth": 0.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )


def save(fig, path):
    fig.canvas.draw()
    edges = fig.get_window_extent()
    for ax in fig.axes:
        for obj in [
            *ax.texts,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            ax.title,
            ax.yaxis.label,
            ax.xaxis.label,
        ]:
            if not obj.get_text() or not obj.get_visible():
                continue
            box = obj.get_window_extent(fig.canvas.get_renderer())
            if not edges.contains(box.x0, box.y0) or not edges.contains(box.x1, box.y1):
                raise ValueError(f"Figure clips {obj.get_text()!r} in {path}")
    fig.savefig(path, metadata=METADATA)
    plt.close(fig)


def savings(path):
    d = nested(100, "daily")
    calendar = pd.to_datetime(d.date)
    fig, axes = plt.subplots(2, 1, figsize=(3.48, 2.45), sharex=True)
    fig.subplots_adjust(left=0.108, bottom=0.094, right=0.974, top=0.88, hspace=0.56)
    for i, (key, unit, color, ticks) in enumerate(
        [
            ("purchase", "A    Morning order  /  dollars", BLUE, [0, 50, 100]),
            ("response", "B    Change in delivered load  /  cents", RED, [0, 3, 6]),
        ]
    ):
        ax = axes[i]
        z = d["HW_" + key + "_usd"].cumsum() * (100 if i else 1)
        ax.step(calendar, z, color=color, linewidth=1.2, where="post")
        ax.set_yticks(ticks)
        ax.set_ylim(*((-1, 8.3) if i else (-13, 154)))
        ax.set_xlim(calendar.iloc[0], calendar.iloc[-1] + pd.Timedelta(days=4))
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#dbe1e4", linewidth=0.5)
        ax.axhline(0, color=GRAY, lw=0.5)
        ax.set_title(unit, color=DARK, loc="left", weight="bold", size=8, pad=4)
        ax.plot(calendar.iloc[-1], z.iloc[-1], "o", ms=3, color=color)
        fmt = f"{z.iloc[-1]:.3f}¢" if i else f"${z.iloc[-1]:.2f}"
        ax.annotate(
            fmt,
            (calendar.iloc[-1], z.iloc[-1]),
            textcoords="offset points",
            xytext=(1, 4 if not i else 8),
            ha="right",
            va="bottom",
            color=color,
            fontweight="bold",
            size=7.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
        )
    axes[1].xaxis.set_major_locator(dates.MonthLocator())
    axes[1].xaxis.set_major_formatter(dates.DateFormatter("%b"))
    axes[1].set_xticks(pd.date_range("2018-07-01", "2018-12-01", freq="MS"))
    save(fig, path)


def recovery(path):
    """Express both limits relative to the original reference receipts."""
    b = bound(100)
    anchor = b.flat_rate * b.kwh
    values = [
        0,
        b.max_receipts_usd - anchor,
        b.min_cost_usd - anchor,
        b.flat_cost_usd - anchor,
    ]
    fig, ax = plt.subplots(figsize=(3.48, 1.39))
    fig.subplots_adjust(left=0.07, right=0.958, bottom=0.03, top=0.985)
    ax.set(xlim=(-40, 1255), ylim=(-0.26, 1.4))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    ax.plot(
        [values[0], values[3]],
        [0.58, 0.58],
        color="#ced6dd",
        lw=4,
        solid_capstyle="butt",
    )
    ax.plot(values[1:3], [0.58, 0.58], color=RED, lw=4, solid_capstyle="butt")
    for i, (label, value) in enumerate(
        zip(["Flat bills", "Bill ceiling", "Lowest cost", "Flat-load cost"], values)
    ):
        upper = i in [1, 2]
        side = "center" if upper else ("left" if not i else "right")
        x = value
        ax.plot([x, x], [0.58, 0.92 if upper else 0.26], color=DARK, lw=0.7)
        ax.scatter(x, 0.58, color=DARK if i in (0, 3) else RED, s=16, zorder=3)
        ax.text(x, 1.24 if upper else 0.13, label, va="center", ha=side, size=7.2)
        ax.text(
            x,
            1.05 if upper else -0.07,
            f"${value + anchor:,.2f}",
            va="center",
            ha=side,
            fontweight="bold",
            size=7.6,
        )
    ax.text(
        np.mean(values[1:3]),
        0.30,
        f"Gap  ${-b.max_margin_usd:,.2f}",
        ha="center",
        va="center",
        color=RED,
        weight="bold",
    )
    save(fig, path)


def rate_effects(path):
    """Paired contrasts with common units across the nested portfolios."""
    fig, ax = plt.subplots(figsize=(3.47, 1.75))
    fig.subplots_adjust(left=0.195, right=0.97, bottom=0.235, top=0.79)
    ax.axvline(0, color="#64747e", lw=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dee5e9", lw=0.5)
    for i, (col, title, marker, kind, term, shift) in enumerate(
        [
            (BLUE, "Reserved", "o", "intervals", "tou_matched", 0.13),
            (RED, "Shared", "s", "shared_intervals", "pooled_tou", -0.13),
        ]
    ):
        estimates = []
        for n in SIZES:
            t = nested(n, "rates/" + kind)
            row = only(t[(t.block_days == 28) & (t.contrast == term + "_peak_cut_kw")])
            estimates.append(row[["mean", "lo", "hi"]].to_numpy(float) * 1000 / n)
        mean, low, high = np.asarray(estimates).T
        ax.errorbar(
            mean,
            np.arange(3)[::-1] + shift,
            xerr=[mean - low, high - mean],
            label=title,
            fmt=marker,
            ms=4.2,
            capsize=2,
            color=col,
            lw=1.1,
            markeredgewidth=0.85,
        )
    ax.set_yticks([2, 1, 0], ["100", "1,000", "12,854"])
    ax.set_ylim(-0.48, 2.48)
    ax.set_xlim(-2.39, 1.22)
    ax.set_xticks([-2, -1, 0, 1])
    ax.legend(
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.46, 0.99),
        borderaxespad=0,
        handletextpad=0.4,
    )
    ax.set_xlabel("Additional mean daily peak cut (W/home)", labelpad=3)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = render()
    target = PAPER / "validation.tex"
    plots = {
        "purchase-path.pdf": savings,
        "recovery-limit.pdf": recovery,
        "rates-vs-tou.pdf": rate_effects,
    }
    if args.check:
        if not target.is_file() or target.read_text() != expected:
            raise ValueError("Rebuild report/validation.tex from the numerical ledgers")
        for name in plots:
            if not (FIG / name).is_file():
                raise ValueError(f"Missing figure {name}")
    else:
        FIG.mkdir(parents=True, exist_ok=True)
        setup()
        for name, draw in plots.items():
            draw(FIG / name)
        target.write_text(expected)
    print(
        f"Matched {len(exhibits())} exhibits to settlement, thermal and computing records."
    )


if __name__ == "__main__":
    main()
