"""Align twelve measured Zone J market years with decision-available airport forecast vintages."""

from concurrent.futures import ThreadPoolExecutor
import zipfile

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import MARKETS, TZ
from .multiyear_sources import INPUT, RAW, WEATHER_YEARS, YEARS, target_sources
from .weather_forecast import cutoff_for_date


def weather_year(year):
    data = pd.read_csv(RAW / f"KLGA_{year}.csv", usecols=["runtime", "ftime", "tmp", "dpt"]).drop_duplicates()
    for c in ("runtime", "ftime"):
        data[c] = pd.to_datetime(data[c], utc=True)
    if data.duplicated(["runtime", "ftime"]).any():
        raise ValueError(f"Ambiguous archived forecast in {year}")
    # A complete archived cycle must bracket every delivery hour; interpolate strictly inside support.
    runs = {}
    for run, group in data.groupby("runtime"):
        g = group.sort_values("ftime")[["ftime", "tmp", "dpt"]].dropna()
        if len(g) > 1:
            runs[run] = (g.ftime.array.asi8.astype(float), g[["tmp", "dpt"]].to_numpy(dtype=float))
    cycles = pd.DatetimeIndex(sorted(runs))
    hours = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left", tz=TZ).tz_convert(
        "UTC"
    )
    days = []
    for day, group in pd.Series(hours, index=hours).groupby(hours.tz_convert(TZ).date):
        cutoff = cutoff_for_date(day)
        out = pd.DataFrame(index=group.index)
        out["decision_utc"] = cutoff
        out["cycle_utc"] = pd.NaT
        out["forecast_temp_c"] = np.nan
        out["forecast_dewpoint_c"] = np.nan
        delivery = group.index.asi8.astype(float)
        last = cycles.searchsorted(cutoff - pd.Timedelta(hours=6), side="right")
        for run in cycles[max(0, last - 12) : last][::-1]:
            valid, values = runs[run]
            if valid[0] <= delivery[0] and valid[-1] >= delivery[-1]:
                out["cycle_utc"] = run
                for j, c in enumerate(["forecast_temp_c", "forecast_dewpoint_c"]):
                    out[c] = (np.interp(delivery, valid, values[:, j]) - 32.0) * 5.0 / 9.0
                break
        days.append(out)
    result = pd.concat(days)
    result["cycle_utc"] = pd.to_datetime(result.cycle_utc, utc=True)
    if ((result.cycle_utc + pd.Timedelta(hours=6)) > result.decision_utc).any():
        raise ValueError("Forecast leakage")
    return result.rename_axis("timestamp_utc")


def monthly_product(spec):
    url, path = spec
    product = url.split("/")[-2]
    _, column, output = MARKETS[product]
    frames = []
    with zipfile.ZipFile(path) as z:
        # Filtering CSV rows at the byte level avoids parsing the ten unrelated zones.
        for name in sorted(s for s in z.namelist() if s.lower().endswith(".csv")):
            with z.open(name) as f:
                header = next(f)
                lines = [line for line in f if b"61761" in line and b"N.Y.C." in line]
                if not lines:
                    raise ValueError(f"No NYC records {name}")
                frames.extend([header] if not frames else [])
                frames.extend(lines)
    import io

    rows = pd.read_csv(io.BytesIO(b"".join(frames)))
    if not (rows.PTID.eq(61761) & rows.Name.eq("N.Y.C.")).all():
        raise ValueError(f"Mixed NYISO zones {path}")
    wall = pd.DatetimeIndex(pd.to_datetime(rows["Time Stamp"]))
    if "Time Zone" in rows:
        offset = rows["Time Zone"].map({"EDT": 4, "EST": 5})
        if offset.isna().any():
            raise ValueError(f"Unknown market offset {path}")
        utc = (wall + pd.to_timedelta(offset.to_numpy(), unit="h")).tz_localize("UTC")
    else:
        utc = wall.tz_localize(TZ, ambiguous="infer").tz_convert("UTC")
    if utc.has_duplicates:
        raise ValueError(f"Duplicate UTC records {path}")
    return pd.Series(pd.to_numeric(rows[column]).to_numpy(), index=utc, name=output)


def main():
    market = [s for s in target_sources() if "mis.nyiso" in s[0]]
    with ThreadPoolExecutor(4) as pool:
        series = list(pool.map(monthly_product, market))
    frame = pd.concat(
        [
            pd.concat([s for s in series if s.name == column]).sort_index()
            for _, _, column in MARKETS.values()
        ],
        axis=1,
    )
    hours = pd.date_range(
        f"{YEARS.start}-01-01", f"{YEARS.stop}-01-01", freq="h", inclusive="left", tz=TZ
    ).tz_convert("UTC")
    if frame.index.has_duplicates or not frame.index.isin(hours).all():
        raise ValueError("Unexpected market timeline")
    frame = frame.reindex(hours)
    if frame.isna().any().any():
        print("Original market gaps", frame.isna().sum().to_dict())
    weather = pd.concat([weather_year(y) for y in WEATHER_YEARS]).sort_index()
    out = weather.join(frame)
    out.to_parquet(INPUT / "context.parquet", compression="zstd")
    print(out.groupby(out.index.tz_convert(TZ).year).count().to_string())


if __name__ == "__main__":
    main()
