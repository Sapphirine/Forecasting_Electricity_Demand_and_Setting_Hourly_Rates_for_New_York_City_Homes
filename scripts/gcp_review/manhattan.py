"""Settle archived 390-apartment forecasts on a common set of hours."""

from pathlib import Path

import numpy as np
import pandas as pd

from src import mfred
from src.weather_forecast import TZ

TSFM = Path("outputs/tsfm/l4_auto")


def manhattan(out):
    d = pd.read_parquet("outputs/mfred/predictions.parquet")
    for path in [
        TSFM / "chronos2_mint/forecasts.parquet",
        "outputs/mfred_hierarchy/hierarchy_forecasts.parquet",
    ]:
        f = pd.read_parquet(path).pivot(
            index="timestamp_utc", columns="method", values="AGs01To26"
        )
        pd.testing.assert_index_equal(d.index, f.index)
        d = d.join(f, validate="one_to_one")
    d = d.rename(
        columns={
            "mint_shrinkage": "neural",
            "neural_chronos2_mint_blend": "blend",
            "chronos2_mint_shrink": "chronos",
        }
    )
    np.testing.assert_allclose(d.blend, (d.neural + d.chronos) / 2, atol=1e-10, rtol=0)
    models = ["history", "weather", "neural", "chronos", "blend"]
    assert len(d) == 7712 and d[models].notna().all().all()
    scores, pairs, _ = mfred.scores(d, models, [(a, "blend") for a in models[:-1]])
    scores.to_csv(out / "mfred_scores.csv", index=False)
    pairs.to_csv(out / "mfred_paired.csv", index=False)
    spread = (d.rt_usd_mwh - d.da_usd_mwh) / 1000
    diff = d.neural - d.blend
    bias = spread.mean() * diff.sum()
    cov = (spread - spread.mean()) @ (diff - diff.mean())
    costs = scores.set_index("model").cost_usd
    np.testing.assert_allclose(bias + cov, costs.blend - costs.neural)
    by_day = (spread * diff).groupby(d.index.tz_convert(TZ).date).sum()
    pd.DataFrame(
        [
            dict(
                blend_minus_neural_usd=bias + cov,
                bias_usd=bias,
                covariance_usd=cov,
                largest_date=by_day.idxmax(),
                largest_increase_usd=by_day.max(),
            )
        ]
    ).to_csv(out / "mfred_decomposition.csv", index=False)


if __name__ == "__main__":
    out = Path("build/gcp_review/extras")
    out.mkdir(parents=True, exist_ok=True)
    manhattan(out)
