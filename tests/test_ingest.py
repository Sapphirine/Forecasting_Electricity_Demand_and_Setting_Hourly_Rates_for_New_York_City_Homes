"""Full calendar support, both DST days and the final UTC rollover."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.ingest import (
    ENERGY_COLS,
    HOURS,
    STATIONS,
    TZ,
    hourly_household,
    market_series,
    observed_weather,
)
from src.weather_forecast import cutoff_for_date


class ArchivedInputs(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.raw = Path(work.name)

    def test_rounding_fixed_standard_time_and_id(self):
        times = pd.date_range("2018-01-01 00:15", periods=35040, freq="15min")
        frame = pd.DataFrame(dict(timestamp=times, bldg_id=47))
        frame[ENERGY_COLS] = [0.5, 0.15, 0.1, 0.25]
        frame.loc[100, ENERGY_COLS[1]] += 0.002
        frame.loc[times.get_loc("2018-07-01 12:15"), ENERGY_COLS[0]] = 1.5
        path = self.raw / "47-0.parquet"
        frame.set_index("bldg_id").to_parquet(path)
        hourly, audit = hourly_household(path, 47)
        self.assertEqual(audit["clamp_count"], 1)
        self.assertTrue((hourly.flexible_kwh <= hourly.baseline_kwh).all())
        self.assertEqual(hourly.baseline_kwh.max(), 3.0)
        self.assertEqual(
            hourly.loc[hourly.baseline_kwh.idxmax(), "timestamp_utc"],
            pd.Timestamp("2018-07-01 17:00Z"),
        )
        with self.assertRaisesRegex(ValueError, "Profile ID mismatch"):
            hourly_household(path, 48)
        frame.loc[100, ENERGY_COLS[1]] += 0.001
        frame.to_parquet(path, index=False)
        with self.assertRaisesRegex(
            ValueError, "End-use sum exceeds total beyond rounding tolerance"
        ):
            hourly_household(path, 47)
        frame.loc[0, "timestamp"] += pd.Timedelta(minutes=15)
        frame.to_parquet(path, index=False)
        with self.assertRaisesRegex(ValueError, "15-minute timestamps"):
            hourly_household(path, 47)

    def test_weather_quality_carry_and_gap(self):
        station = STATIONS["lga"]
        frame = pd.DataFrame(
            dict(
                STATION=station,
                DATE=HOURS,
                REPORT_TYPE="FM-15",
                TMP="+0200,1",
                DEW="+0100,1",
            )
        )
        folder = self.raw / "noaa"
        folder.mkdir()

        def emit():
            for year, group in frame.groupby(frame.DATE.dt.year):
                group.to_csv(folder / f"{year}-{station}.csv", index=False)

        frame.loc[100:102, "TMP"] = "+9999,9"
        emit()
        values, audit = observed_weather(self.raw, station)
        self.assertEqual(audit["carry_forward_hours"], 3)
        self.assertEqual(values.observed_at.iloc[102], HOURS[99])
        self.assertEqual(values.temp_c.iloc[102], 20.0)
        self.assertEqual(values.observed_at.iloc[-1], HOURS[-1])
        frame.loc[103, "TMP"] = "+9999,9"
        emit()
        with self.assertRaisesRegex(ValueError, "Weather coverage gap exceeds 3 hours"):
            observed_weather(self.raw, station)
        frame.loc[0, "STATION"] = STATIONS["jfk"]
        emit()
        with self.assertRaisesRegex(ValueError, "station ID mismatch"):
            observed_weather(self.raw, station)

    def test_zoned_and_unzoned_nyiso_and_cutoffs(self):
        local = HOURS.tz_convert(TZ)
        frame = pd.DataFrame(
            {
                "Name": "N.Y.C.",
                "PTID": 61761,
                "Time Stamp": local.strftime("%m/%d/%Y %H:%M:%S"),
                "Time Zone": local.strftime("%Z"),
                "LBMP ($/MWHr)": np.arange(len(local)),
            }
        )
        folder = self.raw / "nyiso"
        folder.mkdir()

        def emit(zone):
            with ZipFile(folder / "20180101damlbmp_zone_csv.zip", "w") as f:
                rows = frame if zone else frame.drop(columns=["Time Zone"])
                for day, group in rows.groupby(local.strftime("%Y%m")):
                    f.writestr(day + "damlbmp_zone.csv", group.to_csv(index=False))

        for zone in [True, False]:
            emit(zone)
            prices = market_series(self.raw, "damlbmp")
            self.assertTrue(prices.index.equals(HOURS))
            self.assertEqual(len(prices.tz_convert(TZ).loc["2018-03-11"]), 23)
            fall = prices.tz_convert(TZ).loc["2018-11-04"]
            self.assertEqual(len(fall), 25)
            self.assertEqual(
                list(fall.iloc[1:3].index.strftime("%H %Z")), ["01 EDT", "01 EST"]
            )
            self.assertEqual(fall.iloc[2] - fall.iloc[1], 1)
        frame.loc[0, "Time Zone"] = "EDT"
        emit(True)
        with self.assertRaisesRegex(ValueError, "time zone disagrees"):
            market_series(self.raw, "damlbmp")
        for day, previous, expected, hours in [
            ("2018-03-12", "2018-03-11", "2018-03-11 08:00Z", 23),
            ("2018-11-05", "2018-11-04", "2018-11-04 09:00Z", 25),
        ]:
            cutoff = cutoff_for_date(day)
            self.assertEqual(cutoff, pd.Timestamp(expected))
            self.assertEqual(
                cutoff - cutoff_for_date(previous), pd.Timedelta(hours=hours)
            )
