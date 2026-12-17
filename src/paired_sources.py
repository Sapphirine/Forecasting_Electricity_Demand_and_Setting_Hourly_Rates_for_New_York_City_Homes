"""Rebuild the compact 250-home tariff inputs from pinned public source objects."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import simulate
from .ingest import DATA, NYISO, TZ, source
from .multiyear_context import monthly_product, weather_year
from .multiyear_homes import select_cohort
from .multiyear_sources import INPUT, RAW, profile_specs, target_sources
from .multizone_archive import file_vintages
from .paired_retail import calibrations
from .retail_validation import alternate_rate

PROJECTION = INPUT / "paired_retail.npz"
REPLICA = DATA / "residential_replication"


def model_ids():
    first = pd.read_csv(INPUT / "paired_models.csv").bldg_id.to_numpy()
    second = pd.read_csv(REPLICA / "models.csv").bldg_id.to_numpy()
    if len(first) != 250 or len(second) != 250 or len(np.unique(np.r_[first, second])) != 500:
        raise ValueError("Expected two disjoint cohorts of 250 models")
    return first, second


def price_sources():
    for product in ("damlbmp", "rtlbmp"):
        for month in range(1, 7):
            name = f"2012{month:02d}01{product}_zone_csv.zip"
            yield f"{NYISO}/{product}/{name}", RAW / "nyiso" / name


def sources(ids, fetch):
    manifests = (
        "prices_2012_sources",
        "market_and_metadata_sources",
        "weather_sources",
        "residential_sources",
    )
    pins = pd.concat(pd.read_csv(INPUT / f"{name}.csv") for name in manifests).set_index(
        "path", verify_integrity=True
    )
    market = []
    weather = []
    for url, path in target_sources():
        name = path.name
        if name in ("KLGA_2012.csv", "KLGA_2018.csv"):
            weather.append((url, path))
        elif (
            name.startswith("NY_metadata_")
            or (name.startswith("2018") and "lbmp_zone" in name)
            or ("201707" <= name[:6] <= "201712" and "damlbmp_zone" in name)
        ):
            market.append((url, path))

    def verify(spec):
        url, path = spec
        pin = pins.loc[str(path.relative_to(DATA))]
        if pin.url != url:
            raise ValueError(f"Unexpected URL for {path.name}")
        actual = source(url, path, offline=not fetch)
        if (actual["bytes"], actual["sha256"]) != (pin.bytes, pin.sha256):
            raise ValueError(f"Changed bytes for {path.name}")

    todo = [*price_sources(), *market, *profile_specs(ids)]
    if len(todo) != 544 or len(weather) != 2:
        raise ValueError("Unexpected source count")
    for spec in weather:
        verify(spec)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(verify, todo))
    return [(url, path) for url, path in market if path.suffix == ".zip"]


def homes(year, ids, history):
    """Convert fixed-standard-time interval ends to hourly UTC starts."""
    end = pd.date_range(f"{year}-01-01 00:15", periods=35040, freq="15min")
    utc = (end[::4] - pd.Timedelta(minutes=15)).tz_localize("Etc/GMT+5").tz_convert("UTC")
    columns = [
        f"out.electricity.{term}.energy_consumption..kwh"
        for term in ("total", "clothes_washer", "clothes_dryer", "dishwasher")
    ]
    base = np.empty((len(ids), len(utc)))
    wet = np.empty_like(base)
    for i, home in enumerate(ids):
        path = RAW / f"profiles_{year}/{home}-0.parquet"
        frame = pq.ParquetFile(path).read(columns=["timestamp", "bldg_id", *columns]).to_pandas()
        values = frame[columns].to_numpy(dtype=float)
        if (
            not frame.bldg_id.eq(home).all()
            or not pd.DatetimeIndex(frame.timestamp).as_unit("ns").equals(end)
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError(f"Invalid model, timestamps or energy in {path.name}")
        hourly = values.reshape(8760, 4, 4).sum(axis=1)
        base[i] = hourly[:, 0]
        wet[i] = hourly[:, 1:].sum(axis=1)
    if (wet > base + 1e-6).any():
        raise ValueError("Appliance energy exceeds household consumption")
    np.testing.assert_allclose(base.sum(axis=0), history.loc[utc], atol=1e-8, rtol=0)
    return utc, base, np.minimum(wet, base)


def check_context(market, context, clocks):
    for year in (2012, 2018):
        guidance = weather_year(year)
        pd.testing.assert_frame_equal(
            guidance, context.loc[guidance.index, guidance.columns], check_freq=False, check_exact=True
        )
    prior = []
    for spec in market:
        prices = monthly_product(spec)
        np.testing.assert_array_equal(prices, context.loc[prices.index, prices.name])
        stamps = file_vintages(spec[1])
        delivery = prices.index.tz_convert(TZ)
        if delivery[0].year == 2017:
            prior.append(prices)
            if max(stamps.values()) >= pd.Timestamp("2018-01-01", tz=TZ):
                raise ValueError("Late 2017 reference price")
        else:
            field = prices.name[:2] + "_release"
            np.testing.assert_array_equal(
                [stamps[d] for d in delivery.date], clocks.loc[prices.index, field].array
            )
    strip = pd.concat(prior).astype("float32").astype("float64")
    np.testing.assert_allclose(1.2 * strip.mean() / 1000, alternate_rate(), atol=1e-12, rtol=0)


def build(context, clocks, history, fetch=False):
    """Verify the two cohorts, then recover calibration and appliance demand for the first."""
    ids, replica = model_ids()
    market = sources(ids, fetch)
    ranked, _ = select_cohort(500)
    np.testing.assert_array_equal(ranked.index, np.r_[ids, replica])
    check_context(market, context, clocks)
    monthly = []
    for spec in price_sources():
        if max(file_vintages(spec[1]).values()) >= pd.Timestamp("2018-01-01", tz=TZ):
            raise ValueError("Late 2012 calibration data")
        monthly.append(monthly_product(spec))
    prices = pd.concat([pd.concat(monthly[:6]), pd.concat(monthly[6:])], axis=1)
    local = pd.date_range("2012-01-01", "2012-07-01", freq="h", tz=TZ, inclusive="left")
    if not prices.index.equals(local.tz_convert("UTC")) or prices.isna().any().any():
        raise ValueError("Incomplete 2012 prices")
    # Stop before June 30. May 1 through June 29 provide 60 calibration days.
    local = local[local < pd.Timestamp("2012-06-30", tz=TZ)]
    prices = prices.loc[local.tz_convert("UTC")].copy()
    prices["zone_load_mw"] = np.nan  # The descriptive high-load threshold is unused.
    before, base, wet = homes(2012, ids, history)
    index = before.get_indexer(prices.index)
    np.testing.assert_array_equal(index, np.arange(4343))
    demand, flex = (
        pd.DataFrame(x[:, : len(local)].T, index=prices.index, columns=ids) for x in (base, wet)
    )
    cfg, shares, room, spreads, _, _ = simulate.fit_pricing(demand, flex, prices, local)
    calibration = prices.da_usd_mwh[local.month >= 5].to_numpy().reshape(60, 24) / 1000
    _, _, eligible = homes(2018, ids, history)
    projection = dict(
        ids=ids,
        flat_2012=np.asarray(cfg["flat"]),
        centered_da_usd_kwh=(calibration - calibration.mean(axis=1, keepdims=True)).ravel(),
        shares=np.stack([shares[k] for k in range(48)]),
        room_kwh=room,
        spread_usd_kwh=spreads,
        wet_kwh=eligible[:, 168:],
    )
    for _, config in calibrations(projection, history):
        full = simulate.fit_pricing(demand, flex, prices, local, flat_override=config["flat"])[0]
        for candidate, value in full["base"].items():
            np.testing.assert_allclose(value, config["base"][candidate], atol=1e-12, rtol=0)
    print("Verified 546 original files, model selection and both tariff calibrations.")
    return projection
