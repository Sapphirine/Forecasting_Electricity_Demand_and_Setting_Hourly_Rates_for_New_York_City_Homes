"""Paired comparisons of the operator benchmark and the two retail decision changes."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TZ = "America/New_York"


def block_interval(daily):
    """Seven-day circular blocks, preserving the physical hours of each sampled date."""
    a = np.asarray(daily)
    n = len(a)
    rng = np.random.default_rng(6893)
    starts = rng.integers(n, size=(4000, (n + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(4000, -1)[:, :n]
    values = a[ix].sum(axis=1)
    return np.quantile(values[:, 0] / values[:, 1], [0.025, 0.975])


def main():
    directory = OUT / "purchase_contest"
    frame = pd.read_parquet(directory / "predictions.parquet").query("period == 'test'")
    rows = []
    for year, data in frame.groupby(frame.index.tz_convert(TZ).year):
        dates = data.index.tz_convert(TZ).date
        for name in [
            "incumbent",
            "local_champion",
            "operator_only",
            "older_operator_only",
        ]:
            error_reduction = (data[name] - data.zone_load_mw).abs() - (
                data.combined - data.zone_load_mw
            ).abs()
            money = (data[name] - data.combined) * (data.da_usd_mwh - data.rt_usd_mwh)
            mae_ci = block_interval(
                pd.DataFrame({"gain": error_reduction, "hours": 1}).groupby(dates).sum()
            )
            cost_ci = block_interval(
                pd.DataFrame({"saving": money, "mwh": data.zone_load_mw})
                .groupby(dates)
                .sum()
            )
            rows.append(
                dict(
                    year=year,
                    comparator=name,
                    mae_reduction_mw=error_reduction.mean(),
                    mae_ci_low=mae_ci[0],
                    mae_ci_high=mae_ci[1],
                    saving_usd_per_mwh=money.sum() / data.zone_load_mw.sum(),
                    saving_ci_low=cost_ci[0],
                    saving_ci_high=cost_ci[1],
                )
            )
    pd.DataFrame(rows).to_csv(directory / "combined_comparisons.csv", index=False)

    directory = OUT / "tariff_contest"
    choice = json.loads((directory / "choice.json").read_text())["selected"]
    old = pd.read_parquet(OUT / "policy/household_monthly.parquet").query(
        "forecast == 'weather' and policy == 'optimized' and response == 'standard' and allowance == 0.02"
    )
    new = pd.read_parquet(directory / "bills.parquet").query(
        "arm == 'challenger' and period == 'test'"
    )
    new = new.loc[new.rule == choice]
    keys = ["month", "household_id"]
    ledger = new.set_index(keys).join(
        old.set_index(keys)[["net_usd", "reference_usd"]],
        how="inner",
        validate="one_to_one",
    )
    if len(ledger) != len(new) or len(ledger) != len(old):
        raise ValueError("Inconsistent billing populations")
    np.testing.assert_allclose(ledger.reference, ledger.reference_usd)
    difference = ledger.net - ledger.net_usd
    out = dict(
        household_months=len(ledger),
        paid_more_than_original=int((difference > 0.005).sum()),
        paid_less_than_original=int((difference < -0.005).sum()),
        net_bill_difference_usd=float(difference.sum()),
        median_month_difference_usd=float(difference.median()),
        at_cap=int(np.isclose(ledger.net, 1.02 * ledger.reference).sum()),
        rebated_household_months=int((ledger.rebate > 1e-8).sum()),
    )
    (directory / "bill_comparison.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
