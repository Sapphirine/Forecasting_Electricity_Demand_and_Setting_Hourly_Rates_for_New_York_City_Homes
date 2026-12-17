"""Compare the weekly and monthly refit schedules on the same 100-home orders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import forecast, order_controls

OUT = order_controls.OUT
ARMS = ("past", "issued")
RESULT = OUT / "paired_years" / "refit_schedule.csv"


def compare():
    frame = order_controls.inputs()
    variants = order_controls.features(frame)
    target = frame[order_controls.TARGET]
    tuning = pd.read_csv(OUT / "nested/100/tuning.csv")
    selected = tuning.loc[tuning.matched, ["arm", "family", "parameter"]]
    if set(selected.arm) != set(ARMS) or len(selected) != 2:
        raise ValueError("Expected one frozen specification for each weather arm")
    (family,) = selected.family.unique()
    (parameter,) = selected.parameter.unique()

    weekly = pd.read_parquet(OUT / "orders.parquet")
    np.testing.assert_allclose(weekly.actual_kwh, target.loc[weekly.index], atol=1e-8, rtol=0)
    weeks = weekly.fit_history_end_utc.nunique()
    if len(weekly) != 4417 or weeks != 27:
        raise ValueError("Expected all 4,417 delivery hours and 27 weekly refits")
    if not weekly.fit_history_end_utc.lt(weekly.decision_utc).all():
        raise ValueError("Weekly fit crosses the decision time")

    monthly = []
    starts = pd.date_range(forecast.TEST, periods=6, freq="MS")
    with threadpool_limits(1):
        for start in starts:
            end = start + pd.offsets.MonthBegin(1)
            fit_end = start - pd.DateOffset(days=1)
            test = (frame.index >= start) & (frame.index < end)
            if fit_end >= frame.loc[test, "decision_utc"].min():
                raise ValueError("Monthly fit crosses the first decision cutoff")
            predictions = pd.DataFrame(index=frame.index[test])
            for arm in ARMS:
                x = variants[arm]
                train = (frame.index < fit_end) & x.notna().all(axis=1) & target.notna()
                model = forecast.model(family, int(parameter)).fit(x.loc[train], target.loc[train])
                predictions[arm] = model.predict(x.loc[test]).clip(0)
            monthly.append(predictions)

    month = pd.concat(monthly)
    pd.testing.assert_index_equal(weekly.index, month.index)
    prices = frame.loc[weekly.index, ["rt_usd_mwh", "da_usd_mwh"]]
    spread = (prices.rt_usd_mwh - prices.da_usd_mwh) / 1000
    early = weekly[["same_past", "same_issued"]].set_axis(ARMS, axis="columns")
    rows = []
    for label, fits, orders in (("weekly", weeks, early), ("monthly", len(starts), month)):
        errors = orders.sub(weekly.actual_kwh, axis=0).abs().mean()
        saving = ((orders.issued - orders.past) * spread).sum()
        rows.append(
            dict(schedule=label, refits=fits, hours=len(orders), family=family,
                 parameter=int(parameter), past_mae_kwh=errors.past,
                 issued_mae_kwh=errors.issued, purchase_saving_usd=saving)
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write results to a separate file")
    args = parser.parse_args()
    results = compare()
    if args.output:
        results.to_csv(args.output, index=False)
    else:
        pd.testing.assert_frame_equal(results, pd.read_csv(RESULT), atol=1e-8, rtol=0)
    print(results.to_string(index=False))
