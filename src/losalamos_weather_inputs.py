"""Prepare locally issued Los Alamos GFS MOS temperature and dewpoint forecast vintages."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .ingest import DATA, source
from .losalamos_inputs import HOURS, transition_days
from .multiyear_sources import WEATHER_URL

INPUT = DATA / "losalamos_weather"
RAW = DATA / "raw/losalamos_weather"
YEARS = range(2014, 2020)
CLOCKS = {"mountain": "America/Denver", "fixed_mst": "Etc/GMT+7"}
HOUR = pd.Timedelta(hours=1)


def archives(offline):
    sources, rows = [], []
    for year in YEARS:
        url = WEATHER_URL.replace("KLGA", "KLAM").format(
            previous=year - 1, end=year + 1
        )
        path = RAW / f"KLAM_{year}.csv"
        info = source(url, path, offline)
        raw = pd.read_csv(
            path, usecols=["runtime", "ftime", "tmp", "dpt", "model", "station"]
        )
        if not (raw.model.eq("GFS").all() and raw.station.eq("KLAM").all()):
            raise ValueError(f"Wrong model or station in {path.name}")
        sources.append(
            dict(
                year=year,
                url=url,
                bytes=info["bytes"],
                sha256=info["sha256"],
                source_rows=len(raw),
            )
        )
        if len(raw):
            rows.append(raw[["runtime", "ftime", "tmp", "dpt"]])
    manifest = pd.DataFrame(sources)
    manfile = INPUT / "source_files.csv"
    if manfile.is_file():
        pd.testing.assert_frame_equal(manifest, pd.read_csv(manfile))
    raw = pd.concat(rows).drop_duplicates()
    if raw.duplicated(["runtime", "ftime"]).any():
        raise ValueError("Conflicting overlapping MOS source years")
    for col in ("runtime", "ftime"):
        raw[col] = pd.to_datetime(raw[col], utc=True)
    good = (
        (raw.ftime > raw.runtime)
        & raw.tmp.between(-100, 150)
        & raw.dpt.between(-120, 110)
    )
    return manifest, raw[good].sort_values(["runtime", "ftime"])


def prepare_runs(raw):
    hours = np.timedelta64(1, "h")
    lookup = {}
    for runtime, group in raw.groupby("runtime", sort=True):
        epoch = runtime.tz_localize(None).to_datetime64()
        leads = np.asarray(
            (group.ftime.dt.tz_localize(None).to_numpy() - epoch) / hours, dtype=int
        )
        values = (group[["tmp", "dpt"]].to_numpy() - 32.0) * (5.0 / 9)
        # Fit a line only between consecutive published leads at most three hours apart.
        hourly = np.full((leads[-1] + 1, 2), np.nan)
        hourly[leads] = values
        pairs = np.diff(leads) == 3
        a, b = leads[:-1][pairs], leads[1:][pairs]
        hourly[a + 1] = (2 * hourly[a] + hourly[b]) / 3
        hourly[a + 2] = (hourly[a] + 2 * hourly[b]) / 3
        lookup[runtime] = hourly
    return lookup


def align(runs, zone):
    issues = pd.DatetimeIndex(list(runs)).sort_values()
    pieces = []
    transitions = set(transition_days())
    for day in HOURS[::24]:
        if day in transitions:
            continue
        decision = (day - pd.Timedelta(hours=20)).tz_localize(zone).tz_convert("UTC")
        start = day.tz_localize(zone).tz_convert("UTC")
        before = issues.searchsorted(decision - 6 * HOUR, side="right")
        for run in reversed(issues[max(0, before - 10) : before]):
            lead = int((start - run) / HOUR)
            selected = runs[run][lead : lead + 24]
            if selected.shape != (24, 2) or not np.isfinite(selected).all():
                continue
            wall = pd.date_range(day, periods=24, freq="h")
            part = pd.DataFrame(selected, columns=["temp_c", "dewpoint_c"], index=wall)
            part["forecast_for_utc"] = pd.date_range(start, periods=24, freq="h")
            part["cycle_utc"] = run
            part["decision_utc"] = decision
            pieces.append(part)
            break
    return pd.concat(pieces).rename_axis("meter_hour")


def validate(w, clock_name):
    if (
        not w.index.is_unique
        or not w.index.is_monotonic_increasing
        or w.isna().any().any()
    ):
        raise ValueError("Invalid prepared weather keys or values")
    zone = CLOCKS[clock_name]
    if (
        not w.index.isin(HOURS).all()
        or w.index.normalize().isin(transition_days()).any()
    ):
        raise ValueError("Weather escaped the ordinary meter-calendar axis")
    targets = w.forecast_for_utc.dt.tz_convert(zone).dt.tz_localize(None)
    decision = (
        (w.index.normalize() - pd.Timedelta(hours=20))
        .tz_localize(zone)
        .tz_convert("UTC")
    )
    if (
        not (targets.to_numpy() == w.index.to_numpy()).all()
        or not (w.decision_utc.to_numpy() == decision.to_numpy()).all()
    ):
        raise ValueError("Forecast valid time or purchase origin shifted")
    if not (w.cycle_utc + 6 * HOUR <= w.decision_utc).all():
        raise ValueError("Forecast would arrive after the decision")
    day = w.groupby(w.index.normalize())
    if not day.size().eq(24).all() or not day.cycle_utc.nunique().eq(1).all():
        raise ValueError("Multiple issue cycles or incomplete daily forecasts")


def check_source_samples(raw):
    """Read original MOS rows directly for eight matched winter and summer delivery days."""
    groups = {
        run: d.set_index("ftime")[["tmp", "dpt"]].sort_index()
        for run, d in raw.groupby("runtime")
    }
    issues = pd.DatetimeIndex(sorted(groups))
    samples = 0
    for clock, zone in CLOCKS.items():
        w = pd.read_parquet(INPUT / f"{clock}.parquet")
        validate(w, clock)
        for year in range(2016, 2020):
            for month in (1, 7):
                day = pd.Timestamp(year, month, 15)
                actual = w.loc[day : day + 23 * HOUR]
                assert len(actual) == 24
                cutoff = (day - 20 * HOUR).tz_localize(zone).tz_convert("UTC")
                wanted = pd.date_range(
                    day.tz_localize(zone).tz_convert("UTC"), periods=24, freq="h"
                )
                for runtime in reversed(
                    issues[
                        (issues <= cutoff - 6 * HOUR) & (issues >= cutoff - 72 * HOUR)
                    ]
                ):
                    frame = groups[runtime]
                    left = frame.index.searchsorted(wanted, side="right") - 1
                    right = frame.index.searchsorted(wanted, side="left")
                    if min(left) < 0 or max(right) >= len(frame):
                        continue
                    if ((frame.index[right] - frame.index[left]) > 3 * HOUR).any():
                        continue
                    x = (frame.index - runtime).total_seconds()
                    t = (wanted - runtime).total_seconds()
                    measured = np.column_stack(
                        [np.interp(t, x, frame[c]) for c in ("tmp", "dpt")]
                    )
                    np.testing.assert_allclose(
                        actual[["temp_c", "dewpoint_c"]],
                        (measured - 32) * 5 / 9,
                        atol=1e-10,
                    )
                    assert actual.cycle_utc.eq(runtime).all()
                    samples += 1
                    break
                else:
                    raise AssertionError(f"Could not reconstruct {day} under {clock}")
    print(
        f"Raw archive verified for {samples} station/clock dates and {samples * 24} hourly forecasts."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--offline", action="store_true", help="Use the six cached public archive files"
    )
    p.add_argument(
        "--check-raw",
        action="store_true",
        help="Independently test the packaged clocks and temperatures against cached published rows",
    )
    a = p.parse_args()
    INPUT.mkdir(parents=True, exist_ok=True)
    manifest, raw = archives(a.offline or a.check_raw)
    if a.check_raw:
        check_source_samples(raw)
        return
    runs = prepare_runs(raw)
    data = {}
    for key, zone in CLOCKS.items():
        w = align(runs, zone)
        validate(w, key)
        path = INPUT / f"{key}.parquet"
        w.to_parquet(path, compression="zstd")
        data[key] = {
            "hours": len(w),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "year_hours": w.groupby(w.index.year).size().to_dict(),
        }
    manifest.to_csv(INPUT / "source_files.csv", index=False)
    (INPUT / "coverage.json").write_text(json.dumps(data, indent=2) + "\n")
    print(manifest[["year", "source_rows"]].to_string(index=False))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
