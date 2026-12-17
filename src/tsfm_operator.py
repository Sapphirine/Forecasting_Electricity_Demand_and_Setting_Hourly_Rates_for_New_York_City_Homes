"""Region-only Chronos-2 weather plus an already issued NYISO P-7 load forecast."""

import numpy as np
import pandas as pd

from .tsfm_windows import ROOT, HORIZON, NY


def add_operator(pipe, data, ledger, batch_size, context_length):
    from .tsfm_chronos import frames, predict
    import torch

    op = pd.read_parquet(ROOT / "data/forecast_upgrade/operator.parquet").reindex(
        data.index
    )
    companion = pd.read_parquet(ROOT / "outputs/purchase_contest/predictions.parquet")
    raw = op.operator_mw.to_numpy(dtype=np.float32)
    release = pd.DatetimeIndex(op.operator_available_utc).as_unit("ns").asi8
    forecast = np.full(len(data.index), np.nan)
    jobs = data.jobs["validation"] + data.jobs["test"]
    with torch.inference_mode():
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start : start + batch_size]
            windows = [data.window(j, context_length) for j in batch]
            ctx, fwd = frames(*[np.stack(xs) for xs in zip(*(w[:3] for w in windows))])
            past = np.full((len(batch), context_length), np.nan, np.float32)
            known = np.full((len(batch), HORIZON), np.nan, np.float32)
            for i, j in enumerate(batch):
                for positions, arr in [
                    (np.arange(j.start - context_length, j.start), past),
                    (np.arange(j.start, j.start + HORIZON), known),
                ]:
                    valid = (positions >= 0) & (positions < len(raw))
                    available = np.zeros_like(valid)
                    available[valid] = (release[positions[valid]] > 0) & (
                        release[positions[valid]] < j.cutoff.value
                    )
                    arr[i, available] = raw[positions[available]]
                assert np.isfinite(known[i, j.delivery - j.start]).all()
            ctx["p7_mw"] = past.ravel()
            fwd["p7_mw"] = known.ravel()
            pred = predict(pipe, ctx, fwd, batch_size, [0.5])[:, :, 0]
            for i, j in enumerate(batch):
                forecast[j.delivery] = pred[i, j.delivery - j.start]
    index = pd.DatetimeIndex(ledger.timestamp_utc)
    original = companion.loc[index]
    assert (
        original.operator_mw.notna().all()
        and (original.operator_mw == original.operator_only).all()
    )
    ledger["weather_plus_operator"] = (
        pd.Series(forecast, index=data.index).loc[index].to_numpy()
    )
    ledger["operator_available_utc"] = original.operator_available_utc.array
    ledger["operator_only"] = original.operator_only.to_numpy()
    ledger["published_local"] = original.local_champion.to_numpy()
    ledger["published_combined"] = original.combined.to_numpy()
    assert (ledger.operator_available_utc < ledger.cutoff_utc).all()


def scores(ledger):
    name = "weather_plus_operator"
    columns = [
        "baseline",
        "univariate",
        "weather",
        "adapted",
        "published_local",
        "operator_only",
        "published_combined",
        name,
    ]
    held = ledger[ledger.period == "test"].copy()
    held[columns + ["actual"]] = held[columns + ["actual"]].astype(np.float64)
    local = pd.DatetimeIndex(held.timestamp_utc).tz_convert(NY)
    assert (held.operator_available_utc < held.cutoff_utc).all()
    days = local.tz_localize(None).normalize()
    nominal = pd.Series(
        1,
        index=pd.date_range(
            local.min().normalize(),
            local.max().normalize() + pd.DateOffset(days=1),
            inclusive="left",
            freq="h",
        ),
    )
    available = pd.Series(1, index=days).groupby(level=0).sum()
    expected = nominal.groupby(nominal.index.tz_localize(None).normalize()).sum()
    full = available.index[available == expected.reindex(available.index)]
    rows = []
    for period in ["2022_2026", *sorted(set(local.year))]:
        subset = held if period == "2022_2026" else held[local.year == period]
        labels = (
            pd.DatetimeIndex(subset.timestamp_utc)
            .tz_convert(NY)
            .tz_localize(None)
            .normalize()
        )
        for c in columns:
            pred = subset[c]
            peak = (
                pred.groupby(labels).max() - subset.actual.groupby(labels).max()
            ).abs()
            cost = pred * subset.da_usd_mwh + (subset.actual - pred) * subset.rt_usd_mwh
            rows.append(
                dict(
                    period=str(period),
                    model=c,
                    hours=len(subset),
                    mae_mw=(pred - subset.actual).abs().mean(),
                    daily_peak_mae_mw=peak[peak.index.isin(full)].mean(),
                    complete_days=peak.index.isin(full).sum(),
                    procurement_cost_usd=cost.sum(),
                    matched_mwh=subset.actual.sum(),
                )
            )
    return pd.DataFrame(rows)
