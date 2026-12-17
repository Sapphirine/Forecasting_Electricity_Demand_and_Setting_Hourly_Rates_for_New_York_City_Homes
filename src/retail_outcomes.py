"""Independent tests of peak displacement, weather strata and protected-bill incidence.

All policy choices are locked before these comparisons. Day and weather labels
are assigned after delivery. Statistical tests compare the same calendar days.
"""

import argparse
import numpy as np
import pandas as pd

from .market_clock import ROOT, TZ
from .nested_orders import DEST, SIZES
from .inference import paired

TOL = 1e-8
SCREENS = ("HH", "WH", "HW", "WW", "no_peak")
DATES = pd.date_range("2018-07-01", "2018-12-31")
HOURS = pd.date_range(
    "2018-07-01", "2019-01-01", freq="h", tz=TZ, inclusive="left"
).tz_convert("UTC")


def compare_load(flat, loads, previous=None):
    """Daily physical contrasts. Include every tie for the baseline maximum.

    Count a new, higher peak only if the new maximum occurs at an originally
    lower hour. Exclude all flat peaks and their two neighbors from the
    separate rebound measure. The first observation has no prior ramp unless
    the same policy was in effect at the preceding physical hour.
    """
    flat, loads = np.asarray(flat, float), np.asarray(loads, float)
    if (
        flat.ndim != 1
        or loads.ndim != 2
        or loads.shape[0] != len(flat)
        or len(flat) < 2
        or not np.isfinite(loads).all()
        or not np.isfinite(flat).all()
        or np.any(flat < 0)
        or np.any(loads < 0)
    ):
        raise ValueError("Expected nonnegative hourly profiles and matching lengths")
    peak = flat.max()
    old = flat >= peak - TOL
    away = ~(old | np.r_[old[1:], False] | np.r_[False, old[:-1]])
    high = loads.max(axis=0)
    new = loads >= high - TOL
    other = np.any(new & ~old[:, None], axis=0)
    delta = loads - flat[:, None]
    ramps = np.diff(loads, axis=0)
    extra = np.diff(delta, axis=0)
    if previous is None:
        midnight = np.zeros(len(high))
        mask = away[1:]
    else:
        prev_flat, prev_load = previous
        if (
            np.shape(prev_load) != high.shape
            or not np.isfinite(prev_load).all()
            or not np.isfinite(prev_flat)
        ):
            raise ValueError("Missing previous hour")
        midnight = loads[0] - prev_load
        ramps = np.vstack([midnight, ramps])
        extra = np.vstack([midnight - flat[0] + prev_flat, extra])
        mask = away
    return pd.DataFrame(
        dict(
            peak_kw=high,
            cut_kw=peak - high,
            higher=high > peak + TOL,
            different=other & (high > peak + TOL),
            off_peak_kw=np.max(delta[away], axis=0, initial=0),
            rebound_kw_h=np.max(extra[mask], axis=0, initial=0),
            ramp_kw_h=np.max(ramps, axis=0, initial=0),
            midnight_kw_h=midnight,
        )
    )


def common(directory):
    old = pd.read_parquet(directory / "hourly.parquet")
    old = old[old.policy.isin(SCREENS)]
    new = pd.read_parquet(directory / "rates/hourly.parquet")
    tables = {}
    for label, first, second in (
        ("energy", "load_kwh", "delivered_kwh"),
        ("base", "baseline_kwh", "baseline_kwh"),
        ("usd", "settlement_usd", "cost_usd"),
    ):
        tables[label] = pd.concat(
            [
                frame.pivot(index="timestamp_utc", columns="policy", values=key)
                for frame, key in [(old, first), (new, second)]
            ],
            axis=1,
        )
        if (
            not tables[label].columns.is_unique
            or not np.isfinite(tables[label]).all().all()
        ):
            raise ValueError("Duplicate or incomplete policy trajectories")
        pd.testing.assert_index_equal(
            tables[label].index, HOURS, check_names=False, exact=False
        )
    error = tables["base"].subtract(tables["energy"].flat, axis=0)
    np.testing.assert_allclose(error, 0, atol=1e-7, rtol=0)
    return tables["energy"], tables["usd"]


def calendar(directory):
    usage, cost = common(directory)
    day = usage.index.tz_convert(TZ).tz_localize(None).normalize()
    after = pd.read_csv(
        ROOT / "outputs/policy/daily.csv",
        usecols=["date", "weather_class"],
        parse_dates=["date"],
    )
    after = after.drop_duplicates().set_index("date").sort_index()
    pd.testing.assert_index_equal(after.index, DATES, check_names=False, exact=False)
    frames = []
    previous = None
    for date, values in usage.groupby(day):
        tab = compare_load(values.flat.to_numpy(), values.to_numpy(), previous)
        previous = values.flat.iloc[-1], values.iloc[-1].to_numpy()
        tab.index = values.columns
        tab["cost_usd"] = cost.loc[values.index].sum()
        tab["kwh"] = values.sum()
        np.testing.assert_allclose(tab.kwh, tab.at["flat", "kwh"], atol=1e-7, rtol=0)
        tab["date"] = date
        tab["weather"] = after.at[date, "weather_class"]
        tab["hours"] = len(values)
        frames.append(tab.reset_index())
    daily = pd.concat(frames, ignore_index=True)
    cols = [
        "cut_kw",
        "higher",
        "different",
        "off_peak_kw",
        "rebound_kw_h",
        "ramp_kw_h",
        "cost_usd",
    ]
    d = {}
    for m in cols:
        wide = daily.pivot(index="date", columns="policy", values=m).astype(float)
        for base, peak in [
            ("no_peak", "WW"),
            ("cost", "peak"),
            ("pooled_cost", "pooled"),
        ]:
            d[peak + "_minus_" + base + "_" + m] = wide[peak] - wide[base]
    tests = paired(pd.DataFrame(d), "peak_penalty_" + directory.name)
    peaks = (
        daily.groupby("policy")
        .agg(
            days=("date", "size"),
            mean_peak_kw=("peak_kw", "mean"),
            max_kw=("peak_kw", "max"),
            average_cut_kw=("cut_kw", "mean"),
            higher_days=("higher", "sum"),
            new_high_days=("different", "sum"),
            mean_off_peak_kw=("off_peak_kw", "mean"),
            mean_rebound_kw_h=("rebound_kw_h", "mean"),
            mean_ramp_kw_h=("ramp_kw_h", "mean"),
            largest_ramp_kw_h=("ramp_kw_h", "max"),
            peak_to_average=("kwh", "sum"),
        )
        .reset_index()
    )
    peaks["peak_to_average"] = peaks.max_kw * len(HOURS) / peaks.peak_to_average
    selected = peaks.set_index("policy")
    for file, key in [
        (directory / "policies.csv", "avg_peak_cut_kw"),
        (directory / "rates/summary.csv", "average_cut_kw"),
    ]:
        source = pd.read_csv(file).set_index("policy")
        keys = selected.index.intersection(source.index)
        if key == "avg_peak_cut_kw":
            keys = list(SCREENS)
        np.testing.assert_allclose(
            selected.loc[keys, "average_cut_kw"],
            source.loc[keys, key],
            atol=1e-7,
            rtol=0,
        )

    def wide(field):
        return daily.pivot(index="date", columns="policy", values=field)

    weather = after.rename(columns={"weather_class": "weather"})
    weather["hours"] = wide("hours").flat
    weather["purchase_usd"] = (
        pd.read_csv(directory / "daily.csv", parse_dates=["date"])
        .set_index("date")
        .HW_purchase_usd
    )
    weather["combined_usd"] = wide("cost_usd").HH - wide("cost_usd").WW
    weather["demand_usd"] = weather.combined_usd - weather.purchase_usd
    weather["days_saved"] = weather.combined_usd > TOL
    weather["original_cut_kw"] = wide("cut_kw").WW
    weather["deferred_cut_kw"] = wide("cut_kw").peak
    weather["fallback"] = (
        pd.read_parquet(directory / "hourly.parquet")
        .query("policy=='WW'")
        .groupby("date")
        .fallback.max()
    )
    if weather.isna().any().any():
        raise ValueError("Lost delivery dates when attaching weather classes")
    summary = (
        weather.groupby("weather")
        .agg(
            days=("hours", "size"),
            hours=("hours", "sum"),
            purchase_usd=("purchase_usd", "sum"),
            demand_usd=("demand_usd", "sum"),
            combined_usd=("combined_usd", "sum"),
            days_saved=("days_saved", "sum"),
            fallback=("fallback", "sum"),
            mean_original_cut_kw=("original_cut_kw", "mean"),
            mean_deferred_cut_kw=("deferred_cut_kw", "mean"),
        )
        .reset_index()
    )
    return {
        "outcome_days.parquet": daily,
        "peaks.csv": peaks,
        "rebound_intervals.csv": tests,
        "weather.csv": summary,
    }


def incidence(directory):
    """Keep distinct homes, six-month bills and monthly events separate."""
    n = int(directory.name)
    bills = pd.read_parquet(directory / "rates/bills.parquet")
    bills = bills[
        bills.policy.isin(
            ["peak", "cost", "pooled", "tou_matched", "wholesale_matched"]
        )
    ].copy()
    roster = pd.read_csv(
        ROOT / "data/citywide/cohort.csv", nrows=n, keep_default_na=False
    )
    if (
        bills.duplicated(["home", "policy", "month"]).any()
        or not bills.groupby(["home", "policy"]).size().eq(6).all()
        or len(bills) != 30 * n
    ):
        raise ValueError("Expected six distinct monthly bills for every home and rate")
    bills["net"] = np.minimum(bills.gross, 1.02 * bills.ref)
    bills["credit"] = bills.gross - bills.net
    bills["credited"] = bills.credit > TOL
    bills["delta"] = bills.net - bills.ref
    bills["higher"] = bills.delta > TOL
    bills["never_shift"] = np.minimum(bills.no_shift, 1.02 * bills.ref) - bills.ref
    bills["shift_effect"] = bills.delta - bills.never_shift
    if (bills.shift_effect > TOL).any() or (
        bills.loc[~bills.active, "moved"] > TOL
    ).any():
        raise ValueError("Implausible shift benefit")
    seasonal = bills.groupby(
        ["policy", "home", "active", "low_wet", "prior_tou_exposure"], as_index=False
    )[
        [
            "delta",
            "higher",
            "ref",
            "credit",
            "credited",
            "moved",
            "shift_effect",
            "never_shift",
        ]
    ].sum()
    panel = seasonal.merge(
        roster, left_on="home", right_on="household_id", validate="many_to_one"
    )
    if (
        len(panel) != 5 * n
        or panel[["county", "dwelling_type", "heating_fuel"]].isna().any().any()
    ):
        raise ValueError("Missing building information")
    panel["premium_pct"] = np.divide(
        100 * panel.delta, panel.ref, out=np.zeros(len(panel)), where=panel.ref > 0
    )
    panel["pays_more"] = panel.delta > TOL
    panel["pays_less"] = panel.delta < -TOL
    panel["any_credit"] = panel.credited > 0
    panel["any_increase"] = panel.higher > 0
    panel["all_homes"] = "All"
    panels = []
    for var in (
        "all_homes",
        "active",
        "low_wet",
        "prior_tou_exposure",
        "county",
        "dwelling_type",
        "heating_fuel",
    ):
        g = panel.copy()
        g["group"] = g[var].astype(str).replace({"None": "No heating fuel"})
        summary = (
            g.groupby(["policy", "group"])
            .agg(
                homes=("home", "size"),
                paying_more=("pays_more", "sum"),
                paying_less=("pays_less", "sum"),
                months_higher=("higher", "sum"),
                any_increase=("any_increase", "sum"),
                months_credited=("credited", "sum"),
                any_credit=("any_credit", "sum"),
                credit_usd=("credit", "sum"),
                total_usd=("delta", "sum"),
                mean_usd=("delta", "mean"),
                median_usd=("delta", "median"),
                p95_usd=("delta", lambda x: x.quantile(0.95)),
                max_usd=("delta", "max"),
                mean_pct=("premium_pct", "mean"),
                max_pct=("premium_pct", "max"),
                mean_without_shifts_usd=("never_shift", "mean"),
                mean_from_shifts_usd=("shift_effect", "mean"),
                mean_moved_kwh=("moved", "mean"),
            )
            .reset_index()
        )
        summary.insert(1, "attribute", var)
        panels.append(summary)
    out = pd.concat(panels, ignore_index=True)
    policy = pd.read_csv(directory / "rates/summary.csv").set_index("policy")
    flat = (
        pd.read_csv(directory / "policies.csv")
        .set_index("policy")
        .at["flat", "net_usd"]
    )
    for _, g in out.groupby("attribute"):
        totals = g.groupby("policy").sum(numeric_only=True)
        if not (totals.homes == n).all() or (g.max_pct > 2 + 1e-7).any():
            raise ValueError("Household counts or cap changed")
        check = policy.loc[totals.index]
        np.testing.assert_array_equal(totals.months_higher, check.paying_more)
        np.testing.assert_array_equal(totals.months_credited, check.credited)
        np.testing.assert_allclose(
            totals.credit_usd, check.rebate_usd, rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(
            totals.total_usd, check.net_usd - flat, rtol=0, atol=1e-6
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--homes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    args = parser.parse_args()
    for n in args.homes:
        directory = DEST / str(n)
        tables = calendar(directory)
        tables["incidence.csv"] = incidence(directory)
        for name, frame in tables.items():
            path = directory / "rates" / name
            parquet = path.suffix == ".parquet"
            if args.write:
                if parquet:
                    frame.to_parquet(path, index=False)
                else:
                    frame.to_csv(path, index=False)
            read = pd.read_parquet if parquet else pd.read_csv
            pd.testing.assert_frame_equal(
                frame, read(path), atol=1e-7, rtol=1e-11, obj=name
            )
        print(n, "homes")
        print(
            tables["peaks.csv"]
            .query("policy in ['cost','peak','no_peak','WW']")
            .to_string(index=False)
        )
        print(
            tables["incidence.csv"]
            .query("policy=='peak' and attribute=='active'")
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
