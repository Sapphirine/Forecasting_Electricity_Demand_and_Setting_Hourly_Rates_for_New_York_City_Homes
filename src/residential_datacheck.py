"""Validation-only challenge for two data feeds added after the residential model lock."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .residential_contest import DATA, OUT, boundaries, design, inputs, ridge_pred


def main():
    observations = pd.read_parquet(DATA / "forecast_upgrade/asof_observations.parquet")
    operator = pd.read_parquet(DATA / "forecast_upgrade/operator.parquet")
    scores = []
    oof = pd.read_parquet(OUT / "validation_predictions.parquet")
    for study in ["primary100", "citywide12854", "paired250"]:
        f = inputs(study)
        paired = study == "paired250"
        x, anch, ok = design(f, paired, strict_cutoff=False)
        source = observations.reindex(f.index)
        assert source.decision_utc.equals(f.decision_utc)
        assert (
            source.last_observation_utc.dropna()
            <= source.decision_utc[source.last_observation_utc.notna()]
        ).all()
        obs = (
            source[
                [
                    "observed_temp_6h_c",
                    "observed_temp_24h_c",
                    "observed_temp_72h_c",
                    "observed_dewpoint_24h_c",
                    "mos_temp_bias_24h_c",
                ]
            ]
            / 10
        )
        obs["obs_missing"] = obs.isna().any(axis=1).astype(float)
        obs = obs.fillna(0)
        sets = {"sky": x["sky"], "sky_observed": x["sky"].join(obs)}
        if not paired:
            op = operator.reindex(f.index)
            assert (
                op.older_available_utc.dropna()
                <= f.decision_utc[op.older_available_utc.notna()]
            ).all()
            grid = (op.older_mw / 1000).rename("operator_gw")
            extra = pd.concat(
                [grid.fillna(0), grid.isna().astype(float).rename("operator_missing")],
                axis=1,
            )
            sets.update(
                sky_grid=x["sky"].join(extra),
                sky_observed_grid=x["sky"].join(obs).join(extra),
            )
        for cut, start, end in boundaries(f, study, "validation"):
            train = (ok & (f.index + pd.Timedelta(hours=1) <= cut)).to_numpy()
            test = (ok & (f.index >= start) & (f.index < end)).to_numpy()
            for label, mat in sets.items():
                _, estimate = ridge_pred(
                    mat, train, test, f.actual.to_numpy(), anch.to_numpy()
                )
                g = (
                    oof[(oof.study == study) & oof.timestamp_utc.isin(f.index[test])]
                    .set_index("timestamp_utc")
                    .reindex(f.index[test])
                )
                assert len(g) == test.sum() and g.boost.notna().all()
                if label == "sky":
                    np.testing.assert_allclose(estimate, g.sky, atol=1e-7)
                deployed = estimate if paired else (estimate + g.boost.to_numpy()) / 2
                scores.append(
                    dict(
                        study=study,
                        fold=str(start.date()),
                        features=label,
                        hours=len(g),
                        absolute_error_kwh=np.abs(deployed - g.actual_kwh).sum(),
                    )
                )
    rows = pd.DataFrame(scores)
    table = (
        rows.groupby(["study", "features"])
        .agg(hours=("hours", "sum"), sum_error=("absolute_error_kwh", "sum"))
        .reset_index()
    )
    table["validation_mae_kwh"] = table.sum_error / table.hours
    table.to_csv(OUT / "supplementary_data_validation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
