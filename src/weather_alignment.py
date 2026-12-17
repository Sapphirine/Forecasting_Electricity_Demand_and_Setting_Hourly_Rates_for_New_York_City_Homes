"""Compare historical station readings with simulated building weather inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# This spelling is part of the source release's physical schema.
MODEL_TEMP = "out.outdoor_air_dryblub_temp.c"


def main():
    data = ROOT / "data"
    context = pd.read_parquet(data / "processed" / "context.parquet").set_index("timestamp_utc")
    cohort = pd.read_csv(data / "processed" / "cohort.csv")
    by_house = []
    for row in cohort.itertuples():
        path = data / "raw" / "resstock" / "profiles" / f"{row.household_id}-0.parquet"
        source = pd.read_parquet(path, columns=["timestamp", MODEL_TEMP])
        time = pd.DatetimeIndex(source.timestamp).tz_localize("Etc/GMT+5").tz_convert("UTC")
        # Average the four quarter-hour weather inputs in each physical hour.
        hour = (time - pd.Timedelta(minutes=15)).floor("h")
        modeled = source[MODEL_TEMP].groupby(hour).mean()
        if not modeled.index.equals(context.index) or modeled.isna().any():
            raise ValueError(f"Misaligned building model weather for {row.household_id}")
        for station, field in [("KLGA", "temp_c"), ("KJFK", "temp_jfk_c")]:
            diff = (modeled - context[field]).to_numpy()
            if not np.isfinite(diff).all():
                raise ValueError("Missing observed temperature in station comparison.")
            by_house.append(dict(household_id=row.household_id, county=row.county, station=station,
                                 count=len(diff), signed_sum=diff.sum(), absolute_sum=np.abs(diff).sum(),
                                 squared_sum=np.square(diff).sum()))
    measures = pd.DataFrame(by_house)
    measures = pd.concat([measures, measures.assign(county="All five boroughs")], ignore_index=True)
    result = measures.groupby(["county", "station"]).agg(
        households=("household_id", "nunique"), household_hours=("count", "sum"),
        signed_sum=("signed_sum", "sum"), absolute_sum=("absolute_sum", "sum"),
        squared_sum=("squared_sum", "sum"),
    )
    result["model_minus_station_mean_c"] = result.pop("signed_sum") / result.household_hours
    result["mae_c"] = result.pop("absolute_sum") / result.household_hours
    result["rmse_c"] = np.sqrt(result.pop("squared_sum") / result.household_hours)
    dest = ROOT / "outputs" / "forecast" / "model_weather_alignment.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest)
    print(result.loc["All five boroughs"].to_string())


if __name__ == "__main__":
    main()
