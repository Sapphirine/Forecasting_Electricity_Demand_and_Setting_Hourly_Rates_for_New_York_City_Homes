"""Score locked rate tapes on matched household and temporal support."""

from __future__ import annotations

import numpy as np
import pandas as pd

from load_inputs import HERE, ROOT, SCENARIOS, VALID, TZ, DATES, INPUTS, load_equipment, cohorts
from prepare import require
from src.inference import paired

SYSTEM = ROOT / "outputs/validation/market_hours.parquet"
LOCAL_DAYS = DATES.tz_convert(TZ).tz_localize(None).normalize()


def money(load, market):
    return (market.order * market.da_usd_mwh + (load - market.order) * market.rt_usd_mwh) / 1000


def when(load):
    return load.idxmax().tz_convert(TZ).isoformat()


def peak(load):
    return load.groupby(LOCAL_DAYS).max()


def incidences(scenario, cache, folder, masks):
    rows = []

    def flags(price):
        bitmap = np.load(cache / (price + "_band.npy"), allow_pickle=False)
        return np.unpackbits(bitmap, axis=1, count=12854).astype(bool)

    flat = flags("flat")
    for arm in ("own", "cross"):
        shifted = flags(arm)
        for group, select in masks.items():
            if group == "original":
                continue
            a, b = flat[:, select], shifted[:, select]
            x, y = a.sum(0), b.sum(0)
            new, avoided = np.sum(~a & b), np.sum(a & ~b)
            require(int(b.sum()) - int(a.sum()) == int(new) - int(avoided), "Unpaired band flags")
            for price, counts in (("flat", x), (arm, y)):
                check = (
                    pd.read_csv(folder / f"{price}_comfort.csv")
                    .query("group == @group and case == 'backup'")
                    .iloc[0]
                )
                require(
                    (check.any_homes == np.sum(counts > 0)) and (check.home_hours == counts.sum()),
                    "Incorrect band incidence",
                )
            rows.append(
                dict(
                    scenario=scenario,
                    group=group,
                    price=arm,
                    n=int(select.sum()),
                    flat_count=x.sum(),
                    hourly_count=y.sum(),
                    new_hours=new,
                    prevented_hours=avoided,
                    newly_affected=np.sum((x == 0) & (y > 0)),
                    no_longer_affected=np.sum((x > 0) & (y == 0)),
                    more_hours=np.sum(y > x),
                    fewer_hours=np.sum(y < x),
                    no_change=np.sum(y == x),
                    max_more=int((y.astype(int) - x.astype(int)).max()),
                    max_fewer=int((x.astype(int) - y.astype(int)).max()),
                )
            )
    return rows


def analyze(scenario, cache, folder, system):
    x = load_equipment()
    m = pd.read_parquet(cache / "signals.parquet")
    thermal = pd.read_parquet(cache / "thermal.parquet")
    masks = cohorts(scenario, x, thermal.equipped.to_numpy(bool))
    pd.testing.assert_index_equal(m.index, DATES)
    with np.load(INPUTS / (scenario + ".npz"), allow_pickle=False) as physical:
        np.testing.assert_array_equal(physical["household_id"], x.index)
        raw_hvac = physical["hvac_wh"][:, -len(m) :]
    # Retain simulated source HVAC at every noncontrolled home in both comparison arms.
    source_load = m.background + raw_hvac.sum(0) / 1000
    for key, use in masks.items():
        np.testing.assert_allclose(m["restore_" + key], raw_hvac[~use].sum(0) / 1000, atol=1e-7, rtol=0)
    del raw_hvac
    trajectories = {}
    for price in ("flat", "own", "cross"):
        h = pd.read_parquet(folder / f"{price}_hourly.parquet")
        for (case, group), g in h.groupby(["case", "group"]):
            d = g.set_index("timestamp_utc").sort_index()
            pd.testing.assert_index_equal(d.index, DATES)
            require(d.monitored.eq(masks[group].sum()).all(), "Different participation count")
            trajectories[price, case, group] = d
    rows, dates, tapes, quality = [], [], [], []
    nyca, zone = system[["nyca_mw", "zone_j_mw"]].idxmax()
    for (price, case, group), h in trajectories.items():
        if price == "flat":
            continue
        anchor = trajectories["flat", case, group]
        base = m.background + m["restore_" + group]
        flat = base + anchor.hvac_kwh
        controls = base + h.hvac_kwh
        if price == "own":
            quality.append(
                dict(
                    scenario=scenario,
                    case=case,
                    group=group,
                    source_peak_kw=source_load.max(),
                    source_mean_daily_peak_kw=peak(source_load).mean(),
                    source_kwh=source_load.sum(),
                    flat_peak_kw=flat.max(),
                    flat_mean_daily_peak_kw=peak(flat).mean(),
                    flat_kwh=flat.sum(),
                    mean_error_kw=(flat - source_load).mean(),
                    mae_kw=(flat - source_load).abs().mean(),
                    nmae_pct=100 * (flat - source_load).abs().sum() / source_load.sum(),
                )
            )
        responses = {"hvac": 0.0, "delay": m["delay_" + price]}
        if price == "own":
            responses["advance"] = m.advance_own
        for wet, delta in responses.items():
            load = controls + delta
            if wet != "hvac":
                require(delta.groupby(LOCAL_DAYS).sum().abs().max() < 1e-6, "Wet imbalance")
            tag = dict(scenario=scenario, price=price, case=case, group=group, wet=wet)
            hourly_cut = flat - load
            effect = peak(flat) - peak(load)
            savings = money(flat, m) - money(load, m)
            np.testing.assert_allclose(savings, hourly_cut * m.rt_usd_mwh / 1000, atol=1e-8, rtol=0)
            rows.append(
                dict(
                    **tag,
                    monitored=int(h.monitored.iloc[0]),
                    flat_mean_kw=peak(flat).mean(),
                    hourly_mean_kw=peak(load).mean(),
                    relief_kw=effect.mean(),
                    worse_days=int((effect < -1e-8).sum()),
                    jul_sep_kw=effect.iloc[:92].mean(),
                    oct_dec_kw=effect.iloc[92:].mean(),
                    flat_peak_kw=flat.max(),
                    flat_peak_local=when(flat),
                    hourly_peak_kw=load.max(),
                    hourly_peak_local=when(load),
                    max_relief_kw=flat.max() - load.max(),
                    nyca_relief_kw=hourly_cut.loc[nyca],
                    zone_j_relief_kw=hourly_cut.loc[zone],
                    flat_kwh=flat.sum(),
                    hourly_kwh=load.sum(),
                    saved_kwh=hourly_cut.sum(),
                    flat_cost_usd=money(flat, m).sum(),
                    hourly_cost_usd=money(load, m).sum(),
                    saved_usd=savings.sum(),
                    flat_gross_usd=(m.flat * flat).sum(),
                    hourly_gross_usd=(m[price] * load).sum(),
                    flat_backup_kwh=anchor.backup_kwh.sum(),
                    hourly_backup_kwh=h.backup_kwh.sum(),
                    flat_clipped_kwhth=anchor.denied_kwhth.sum(),
                    hourly_clipped_kwhth=h.denied_kwhth.sum(),
                    flat_over_count=anchor.over_count.sum(),
                    hourly_over_count=h.over_count.sum(),
                )
            )
            dates.append(
                pd.DataFrame(
                    dict(
                        date=effect.index,
                        flat_kw=peak(flat),
                        hourly_kw=peak(load),
                        cut_kw=effect,
                        saved_usd=savings.groupby(LOCAL_DAYS).sum(),
                        saved_kwh=hourly_cut.groupby(LOCAL_DAYS).sum(),
                        extra_band_hours=(h.over_count - anchor.over_count).groupby(LOCAL_DAYS).sum(),
                    )
                ).assign(**tag)
            )
            if case == "backup" and group == "eligible" and wet == "delay":
                tapes.append(
                    pd.DataFrame(
                        dict(
                            timestamp_utc=m.index,
                            scenario=scenario,
                            price=price,
                            ordered_kwh=m.order,
                            flat_rate=m.flat,
                            hourly_rate=m[price],
                            flat_load_kw=flat,
                            hourly_load_kw=load,
                            flat_hvac_kw=anchor.hvac_kwh,
                            hourly_hvac_kw=h.hvac_kwh,
                            wet_kw=delta,
                            flat_over=anchor.over_count,
                            hourly_over=h.over_count,
                            saving_usd=savings,
                        )
                    )
                )
    summary = pd.DataFrame(rows)
    old = pd.read_csv(VALID / scenario / "responses.csv").set_index("response")
    for wet, row in [("advance", "joint"), ("delay", "delay_fixed"), ("hvac", "hvac")]:
        here = summary.query("wet == @wet and group=='original' and case=='design'").iloc[0]
        np.testing.assert_allclose(
            [here.relief_kw, here.saved_usd, here.nyca_relief_kw, here.zone_j_relief_kw],
            old.loc[row, ["cut_kw", "saving_usd", "nyca_kw", "zone_j_kw"]].to_numpy(),
            atol=1e-6,
            rtol=0,
        )
    return (
        summary,
        pd.concat(dates, ignore_index=True),
        pd.concat(tapes, ignore_index=True),
        pd.DataFrame(quality),
        pd.DataFrame(incidences(scenario, cache, folder, masks)),
    )


def tests(daily):
    families = []
    for outcome in ["cut_kw", "saved_usd"]:
        z = daily.query("wet == 'delay'").pivot(
            index="date", columns=["scenario", "price", "case", "group"], values=outcome
        )
        effects = {}
        for s in SCENARIOS:
            a = z[s, "own", "backup", "eligible"]
            b = z[s, "cross", "backup", "eligible"]
            effects[f"{s}_own"] = a
            effects[f"{s}_transfer"] = b
            effects[f"{s}_transfer_minus_own"] = b - a
            effects[f"{s}_size_change_only"] = a - z[s, "own", "design", "eligible"]
            effects[f"{s}_eligibility_only"] = (
                z[s, "own", "design", "eligible"] - z[s, "own", "design", "original"]
            )
        effects["difference_eligible"] = effects["upgrade12_own"] - effects["cooling_own"]
        for group in ("common", "common_full"):
            for source, left, right in (
                ("own", "own", "own"),
                ("cooling", "cross", "own"),
                ("upgrade12", "own", "cross"),
            ):
                effects[group + "_" + source] = (
                    z["upgrade12", left, "backup", group] - z["cooling", right, "backup", group]
                )
        families.append(paired(pd.DataFrame(effects), outcome))
    return pd.concat(families, ignore_index=True)


def stress_events(tapes):
    """Check every one-day omission, with no states recomputed after omission."""
    audit, leave_out = [], []
    for (scenario, price), a in tapes.groupby(["scenario", "price"]):
        d = a.set_index("timestamp_utc").sort_index()
        when_peak = d.hourly_load_kw.idxmax()
        row = d.loc[when_peak]
        thermal = row.hourly_hvac_kw - row.flat_hvac_kw
        total = row.hourly_load_kw - row.flat_load_kw
        np.testing.assert_allclose(total, thermal + row.wet_kw, atol=1e-7, rtol=0)
        peak_flat, peak_hourly = peak(d.flat_load_kw), peak(d.hourly_load_kw)
        audit.append(
            dict(
                scenario=scenario,
                price=price,
                peak_local=when_peak.tz_convert(TZ).isoformat(),
                flat_same_hour_kw=row.flat_load_kw,
                posted_peak_kw=row.hourly_load_kw,
                delta_kw=total,
                thermal_delta_kw=thermal,
                wet_delta_kw=row.wet_kw,
                days_above_flat_record=int((peak_hourly > peak_flat.max()).sum()),
                tariff_usd_kwh=row.hourly_rate,
            )
        )
        for date in peak_flat.index:
            f, p = peak_flat.drop(date), peak_hourly.drop(date)
            leave_out.append(
                dict(
                    scenario=scenario,
                    price=price,
                    omitted=date.date(),
                    mean_relief_kw=(f - p).mean(),
                    max_relief_kw=f.max() - p.max(),
                    max_flat_kw=f.max(),
                    max_hourly_kw=p.max(),
                )
            )
    return pd.DataFrame(audit), pd.DataFrame(leave_out)


def main(cache=HERE / "cache", output=HERE / "results"):
    market = pd.read_parquet(SYSTEM)
    sets = [analyze(s, cache / s, output / s, market) for s in SCENARIOS]
    summary, daily, tapes, quality, incidence = [pd.concat(t, ignore_index=True) for t in zip(*sets)]
    intervals = tests(daily)
    peaks, omitted = stress_events(tapes)
    peaks.to_csv(output / "peaks.csv", index=False)
    omitted.to_csv(output / "omissions.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    daily.to_parquet(output / "daily.parquet", index=False, compression="zstd")
    tapes.to_parquet(output / "comparison.parquet", index=False, compression="zstd")
    quality.to_csv(output / "source_comparison.csv", index=False)
    incidence.to_csv(output / "paired_comfort.csv", index=False)
    intervals.to_csv(output / "intervals.csv", index=False)
    print(
        summary.query("case == 'backup' and wet == 'delay'")[
            [
                "scenario",
                "price",
                "group",
                "monitored",
                "flat_mean_kw",
                "hourly_mean_kw",
                "relief_kw",
                "flat_peak_kw",
                "flat_peak_local",
                "hourly_peak_kw",
                "hourly_peak_local",
                "saved_usd",
            ]
        ].to_string(index=False)
    )
    print(
        intervals.query("family == 'cut_kw' and block_days == 28")[
            ["contrast", "mean", "lo", "hi", "p_holm"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
