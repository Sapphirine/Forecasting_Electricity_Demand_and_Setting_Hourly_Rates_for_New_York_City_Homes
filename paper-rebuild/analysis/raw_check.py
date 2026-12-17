"""Optional source verification from public files. Never writes to the input tree."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from tempfile import TemporaryDirectory
from aggregation import ROOT, OUT, pd, np, Path
from src import mfred_data as md, upgrade_weather
import zipfile
import io


def compare_meters():
    compact = pd.read_parquet(ROOT / "data/mfred/hourly.parquet")
    meta = []
    with TemporaryDirectory() as tmp:
        for y, (i, doi, hashval) in md.FILES.items():
            path = md.acquire(y, Path(tmp))
            tab, c = md.reduce_year(y, path)
            pd.testing.assert_frame_equal(tab, compact.loc[tab.index], check_freq=False)
            meta.append(dict(file_id=i, sha256=hashval, **c))
            print(y, "Verified MFRED", flush=True)
    pd.DataFrame(meta).to_csv(OUT / "raw_meters.csv", index=False)


def compare_prices():
    df = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet")
    times = upgrade_weather.hours_for_year(2022)
    for product, key in [("dam", "da_usd_mwh"), ("rt", "rt_usd_mwh")]:
        files = sorted(
            (ROOT / "data/raw/multiyear/nyiso").glob(
                "2022*" + product + "lbmp_zone_csv.zip"
            )
        )
        assert len(files) == 12
        blocks = []
        for file in files:
            with zipfile.ZipFile(file) as z:
                for name in sorted(z.namelist()):
                    f = pd.read_csv(io.BytesIO(z.read(name)))
                    blocks.append(f.loc[f.PTID == 61761])
        f = pd.concat(blocks)

        stamp = pd.DatetimeIndex(
            pd.to_datetime(f["Time Stamp"], format="%m/%d/%Y %H:%M")
        )
        assert stamp.equals(times.tz_convert(md.TZ).tz_localize(None))
        np.testing.assert_allclose(f["LBMP ($/MWHr)"], df.loc[times, key], atol=1e-8)
        print(product, "all 8760 verified")
    for s in ["KLGA", "KJFK"]:
        w = upgrade_weather.airport_hours(s, 2022)
        if isinstance(w, tuple):
            w = w[0]
        assert w.index.equals(times)
        pd.testing.assert_frame_equal(
            w,
            df.loc[w.index, w.columns],
            check_freq=False,
            check_dtype=False,
            atol=1e-7,
        )
        print(s, "all 8760 verified")


if __name__ == "__main__":
    compare_prices()
    compare_meters()
