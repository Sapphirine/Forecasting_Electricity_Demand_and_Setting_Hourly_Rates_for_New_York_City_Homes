"""Price changes from rounding a whole-book hourly bid to the nearest MW.

Sweep the hypothetical fractional position of a larger common base schedule.
This addresses linear, fixed-delivery differences only. There is no observed
outside book. The constant fractional position is a diagnostic, not an estimate.
"""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from aggregation import OUT, np, pd


def compute():
    frame = pd.read_parquet(OUT / "hourly_2022_selected.parquet")
    s = frame.spread.to_numpy()
    counts = []
    summary = []
    for arm in ["", "sum_"]:
        a, b = frame[[arm + "history", arm + "weather"]].to_numpy().T / 1000
        assert (np.abs(a - b) < 1).all()
        # For U uniform on [0,1), E[floor(U+x)] = x. Thus expected absolute
        # integer change is |a-b| when |a-b|<1, by monotonicity.
        base = (b - a) @ s
        labels = "summed" if arm else "direct"
        records = []
        for u in np.arange(1000) / 1000:
            diff = np.floor(u + b + 0.5) - np.floor(u + a + 0.5)
            records.append(
                dict(
                    series=labels,
                    fraction_mw=u,
                    changed_hours=np.count_nonzero(diff),
                    saving=diff @ s,
                )
            )
        counts.extend(records)
        t = pd.DataFrame(records)
        summary.append(
            dict(
                series=labels,
                hours=len(s),
                max_order_mw=max(a.max(), b.max()),
                expected_switches=abs(a - b).sum(),
                expected_fraction=abs(a - b).mean(),
                expected_saving=base,
                min_saving=t.saving.min(),
                max_saving=t.saving.max(),
                switches_if_integer=t.changed_hours.iloc[0],
                savings_if_integer=t.saving.iloc[0],
            )
        )
    pd.DataFrame(counts).to_csv(OUT / "rounded_orders.csv", index=False)
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "rounded_summary.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    compute()
