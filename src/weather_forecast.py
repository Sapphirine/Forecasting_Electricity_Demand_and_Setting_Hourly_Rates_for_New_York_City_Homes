"""Build decision-time hourly weather forecasts from the archived KLGA GFS MOS."""

import argparse
import gzip
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEATHER = ROOT / "data" / "weather"
DIGESTS = {
    "KLGA": "93e17a643d9b6f818feb84212eba33f37413c985a5427c42a51bff8269d16998",
    "KJFK": "05f3b9ffa7d1c5e75920c67007dcbbfd4e282bf401ddfcf8e600098961508993",
}
URL = (
    "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station={station}&model=GFS"
    "&year1=2017&month1=12&day1=28&hour1=0&year2=2019&month2=1&day2=1&hour2=0"
)
TZ = "America/New_York"


def cutoff_for_date(date):
    # Subtract in wall-clock time before localizing, including on DST transition days.
    previous_day = pd.Timestamp(date) - pd.Timedelta(days=1)
    return (previous_day + pd.Timedelta(hours=4)).tz_localize(TZ).tz_convert("UTC")


def select_cycle(runs, hours, cutoff):
    """Use only a complete, pre-cutoff cycle. Interpolate within this vintage."""
    latency = pd.Timedelta(hours=6)
    for run in sorted((r for r in runs if r + latency < cutoff), reverse=True):
        forecasts = runs[run].resample("h").interpolate(method="time", limit_area="inside")
        selected = forecasts.reindex(hours)
        if selected.notna().all().all():
            return run, selected
    raise ValueError(f"No full-day MOS run released before {cutoff}")


def build_weather(download=False, station="KLGA"):
    cache = WEATHER / f"{station.lower()}_gfs_mos.csv.gz"
    digest = DIGESTS[station]
    WEATHER.mkdir(parents=True, exist_ok=True)
    if download or not cache.exists():
        with urlopen(URL.format(station=station), timeout=90) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Archive response differs from the pinned 2018 source.")
        cache.write_bytes(gzip.compress(raw, mtime=0))
    raw = gzip.decompress(cache.read_bytes())
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{station} archive checksum mismatch.")
    data = pd.read_csv(io.BytesIO(raw), usecols=["runtime", "ftime", "tmp", "dpt"])
    data["runtime"] = pd.to_datetime(data["runtime"], utc=True)
    data["ftime"] = pd.to_datetime(data["ftime"], utc=True)
    data = data.drop_duplicates()
    if data.duplicated(["runtime", "ftime"]).any():
        raise ValueError("Conflicting forecasts at the same cycle and valid time.")
    runs = {
        run: group.set_index("ftime")[["tmp", "dpt"]].sort_index()
        for run, group in data.groupby("runtime")
    }
    timeline = pd.date_range("2018-01-01", "2019-01-01", freq="h",
                             inclusive="left", tz=TZ).tz_convert("UTC")
    pieces = []
    for day, hours in pd.Series(timeline, index=timeline).groupby(timeline.tz_convert(TZ).date):
        cutoff = cutoff_for_date(day)
        # Six hours stand in for unrecorded delivery latency. Older eligible cycles
        # are available when a newer archived run fails to bracket the full local day.
        run, selected = select_cycle(runs, hours.index, cutoff)
        part = (selected - 32) * 5 / 9
        part.columns = ["forecast_temp_c", "forecast_dewpoint_c"]
        part["cycle_utc"] = run
        part["assumed_available_utc"] = run + pd.Timedelta(hours=6)
        part["decision_utc"] = cutoff
        pieces.append(part)
    result = pd.concat(pieces).rename_axis("timestamp_utc").reset_index()
    if len(result) != 8760 or not (result.assumed_available_utc < result.decision_utc).all():
        raise ValueError("Weather coverage or forecast availability check failed.")
    name = "day_ahead.parquet" if station == "KLGA" else "day_ahead_jfk.parquet"
    result.to_parquet(WEATHER / name, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Refresh and verify the archive")
    refresh = parser.parse_args().download
    for station in DIGESTS:
        rows = build_weather(refresh, station=station)
        print(f"{station}: {len(rows):,} target hours, {rows.cycle_utc.nunique()} selected cycles.")
