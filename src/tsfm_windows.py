"""Hourly forecast origins, archived weather vintages and comparison models for Chronos-2."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import mfred
from .losalamos import LAGS, read_panel
from .residential_contest import inputs as residential_inputs

ROOT = Path(__file__).resolve().parents[1]
HOUR = pd.Timedelta(hours=1)
HORIZON = 48
NY = "America/New_York"
WEATHER = ["forecast_temp_c", "forecast_dewpoint_c"]


@dataclass
class Job:
    series: int
    start: int
    delivery: np.ndarray
    cutoff: pd.Timestamp
    period: str


class Dataset:
    def __init__(
        self, name, timezone, unit, demand, market, rosters, splits, *, release_lag=0
    ):
        self.name, self.timezone, self.unit = name, timezone, unit
        self.index = demand.index
        self.ids, self.scales, self.members = map(list, zip(*rosters))
        self.demand = demand[self.ids].to_numpy(dtype=np.float32)
        assert self.index.equals(market.index) and self.index.is_unique
        assert (np.diff(self.index.as_unit("ns").asi8) == HOUR.value).all()
        self.weather = market[WEATHER].to_numpy(dtype=np.float32)
        self.available = (
            pd.DatetimeIndex(market.cycle_utc + 6 * HOUR).as_unit("ns").asi8
        )
        self.price = market[["da_usd_mwh", "rt_usd_mwh"]].to_numpy()
        self.jobs = {k: [] for k in splits}
        self.splits = splits
        self.release_lag = release_lag
        self.reference = np.full(self.demand.shape, np.nan, dtype=np.float32)
        for period, mask in splits.items():
            by_cutoff = market.loc[mask].groupby("decision_utc", sort=True).indices
            selected = np.flatnonzero(mask)
            for cutoff, local in by_cutoff.items():
                pos = selected[local]
                # Meter readings describe hour beginnings. Exclude intervals ending exactly
                # at issue; for NYISO loads also allow two hours for publication.
                start = self.index.searchsorted(cutoff - (release_lag + 1) * HOUR)
                if start < 48:
                    continue
                assert (self.index[start - 1] + (release_lag + 1) * HOUR) < cutoff
                assert 0 <= pos[0] - start and pos[-1] - start < HORIZON
                assert (self.available[pos] < cutoff.value).all() and (
                    self.available[pos] > 0
                ).all()
                for j in range(len(self.ids)):
                    valid = pos[np.isfinite(self.demand[pos, j])]
                    if len(valid):
                        self.jobs[period].append(Job(j, start, valid, cutoff, period))
        assert all(self.jobs.values())
        for a, b in [("train", "validation"), ("validation", "test")]:
            latest = max(self.index[j.delivery[-1]] for j in self.jobs[a]) + HOUR
            first = min(j.cutoff for j in self.jobs[b])
            assert latest < first, (name, a, latest, first)

    def window(self, job, context_length):
        st = job.start
        left = max(st - context_length, 0)
        past_y = np.full(context_length, np.nan, np.float32)
        past_w = np.full((context_length, 2), np.nan, np.float32)
        past_y[-(st - left) :] = self.demand[left:st, job.series]
        past_w[-(st - left) :] = self.weather[left:st]
        known = (self.available[left:st] > 0) & (
            self.available[left:st] < job.cutoff.value
        )
        past_w[-(st - left) :][~known] = np.nan
        end = min(len(self.index), st + HORIZON)
        future_w = np.full((HORIZON, 2), np.nan, np.float32)
        known = (self.available[st:end] > 0) & (
            self.available[st:end] < job.cutoff.value
        )
        future_w[: end - st][known] = self.weather[st:end][known]
        # Do not pass labels from bridge or end padding to training or calibration.
        q = job.delivery - st
        truth = np.full(HORIZON, np.nan, np.float32)
        truth[q] = self.demand[job.delivery, job.series]
        assert np.isfinite(future_w[q]).all()
        return past_y, past_w, future_w, truth, q

    def physical_ridge(self):
        """Direct scale-specific ridge with issued weather, clock and settled load lags."""
        local = self.index.tz_convert(self.timezone)
        hour = np.asarray(local.hour) * np.pi / 12
        year = np.asarray(local.dayofyear) * (2 * np.pi / 365.25)
        t, d = self.weather.T
        known = np.column_stack(
            [
                np.sin(hour),
                np.cos(hour),
                np.sin(2 * hour),
                np.cos(2 * hour),
                local.weekday >= 5,
                np.sin(year),
                np.cos(year),
                t,
                d,
                np.maximum(t - 18, 0),
                np.maximum(18 - t, 0),
                np.maximum(t - 18, 0) * np.sin(hour),
                np.maximum(t - 18, 0) * np.cos(hour),
            ]
        )
        with threadpool_limits(limits=1):
            for series in range(len(self.ids)):
                y = self.demand[:, series]
                # A missing fixed lag falls back to the latest earlier available value
                # at that lag; only observations ending well before issue enter.
                prior = pd.Series(y).ffill()
                x = np.column_stack(
                    [known, *[prior.shift(lag) for lag in (48, 168, 336)]]
                )
                finite = np.isfinite(x).all(1)
                for stage, fitmask in [
                    ("validation", self.splits["train"]),
                    ("test", self.splits["train"] | self.splits["validation"]),
                ]:
                    training = fitmask & np.isfinite(y) & finite
                    assert training.sum() > 100
                    scaler = StandardScaler().fit(x[training])
                    reg = Ridge(alpha=100, solver="cholesky").fit(
                        scaler.transform(x[training]), y[training]
                    )
                    use = self.splits[stage] & finite
                    self.reference[use, series] = np.maximum(
                        reg.predict(scaler.transform(x[use])), 0
                    )
        for stage in ("validation", "test"):
            for j in self.jobs[stage]:
                assert np.isfinite(self.reference[j.delivery, j.series]).all()


def period_masks(index, market, timezone, val_start, test_start, end):
    local = index.tz_convert(timezone)
    val, test, stop = [
        pd.Timestamp(d, tz=timezone) for d in (val_start, test_start, end)
    ]
    mask = (
        market[WEATHER + ["cycle_utc", "decision_utc"]].notna().all(axis=1).to_numpy()
    )

    def cutoff(date):
        return (date.tz_localize(None) - pd.Timedelta(days=1) + 4 * HOUR).tz_localize(
            timezone
        )

    return dict(
        train=mask & (index + HOUR < cutoff(val)),
        validation=mask & (local >= val) & (index + HOUR < cutoff(test)),
        test=mask & (local >= test) & (local < stop),
    )


def losalamos():
    zone = "America/Denver"
    p = read_panel()
    w = pd.read_parquet(ROOT / "data/losalamos_weather/mountain.parquet").reindex(
        p.index
    )
    # Same pre-issue eligibility rule as losalamos_weather.stage. Freeze meter
    # identities using the last eligible ordinary day BEFORE the 2018 holdout.
    eligible = np.all([p.shift(lag).notna() for lag in LAGS], axis=0)
    per_day = eligible.reshape(-1, 24, p.shape[1]).all(axis=1)
    days = p.index[::24]
    trained = (days < pd.Timestamp("2017-12-30")) & (per_day.sum(1) >= 119)
    members = np.flatnonzero(per_day[np.flatnonzero(trained)[-1]])[:119]
    daily = per_day[:, members].all(1)
    full = np.repeat(daily, 24) & np.isfinite(p.to_numpy()[:, members]).all(1)
    # Seeded nested subsamples: all 119 individual homes, four
    # compositions per scale, then the complete 119-meter portfolio once.
    ordering = np.random.default_rng(6893).permutation(members)
    data, rosters = {}, []
    for size in (1, 5, 15, 30, 60, 119):
        rotations = (
            range(119) if size == 1 else ([0] if size == 119 else [0, 30, 60, 90])
        )
        for rotation in rotations:
            cols = p.columns[np.roll(ordering, -rotation)[:size]].tolist()
            sid = f"n{size:03d}_r{rotation:03d}"
            data[sid] = p[cols].sum(axis=1, min_count=size)
            rosters.append((sid, size, " ".join(cols)))
    y = pd.DataFrame(data, index=p.index)
    w = w.rename(columns={"temp_c": WEATHER[0], "dewpoint_c": WEATHER[1]})
    w["da_usd_mwh"] = w["rt_usd_mwh"] = np.nan
    utc = p.index.tz_localize(zone, ambiguous="NaT", nonexistent="NaT").tz_convert(
        "UTC"
    )
    keep = utc.notna()
    grid = pd.date_range(utc.min(), utc.max(), freq="h", name="timestamp_utc")

    def physical(frame):
        return frame.loc[keep].set_axis(utc[keep]).reindex(grid)

    y, w, full = (
        physical(y),
        physical(w),
        physical(pd.Series(full, index=p.index)).eq(True),
    )
    splits = period_masks(grid, w, zone, "2017-01-01", "2018-01-01", "2019-01-01")
    for stage in ("validation", "test"):
        splits[stage] &= full.to_numpy()
    assert splits["test"].sum() == 7008
    return Dataset("losalamos", zone, "kWh", y, w, rosters, splits)


def manhattan():
    panel, m = mfred.load()
    groups = [c[:-4] for c in panel.columns if c.startswith("AG")]
    subsets = pd.read_csv(ROOT / "outputs/mfred_hierarchy/scaling_members.csv")
    rows = [(s, 15, s) for s in groups]
    data = {s: panel[s + "_kwh"] for s in groups}
    for r in subsets.query("rotation==0 and groups>1").itertuples():
        data[r.portfolio_id] = (
            panel.actual_kwh
            if r.groups == 26
            else panel[[s + "_kwh" for s in r.members.split()]].sum(
                axis=1, min_count=r.groups
            )
        )
        rows.append((r.portfolio_id, r.apartments, r.members))
    splits = period_masks(panel.index, m, NY, "2021-01-01", "2022-01-01", "2023-01-01")
    for stage, file in [
        ("validation", "validation_base"),
        ("test", "weather_predictions"),
    ]:
        fixed = pd.read_parquet(
            ROOT / f"outputs/mfred_hierarchy/{file}.parquet", columns=[]
        ).index
        splits[stage] &= panel.index.isin(fixed)
    return Dataset("mfred", NY, "kWh", pd.DataFrame(data), m, rows, splits)


def residential():
    rows = [
        ("primary100", 100, "primary100"),
        ("citywide12854", 12854, "citywide12854"),
    ]
    m = residential_inputs("primary100")
    y = pd.DataFrame(
        {rows[0][0]: m.actual, rows[1][0]: residential_inputs(rows[1][0]).actual}
    )
    splits = period_masks(y.index, m, NY, "2018-05-01", "2018-07-01", "2019-01-01")
    return Dataset("residential", NY, "kWh", y, m, rows, splits)


def regional():
    m = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet")
    pc = pd.read_parquet(ROOT / "outputs/purchase_contest/predictions.parquet")
    y = m.zone_load_mw.to_frame("nyiso_zone_j")
    rows = [("nyiso_zone_j", "region", "NYISO Zone J")]
    splits = period_masks(y.index, m, NY, "2018-01-01", "2022-01-01", "2026-11-01")
    for stage in ("validation", "test"):
        splits[stage] &= y.index.isin(pc.index[pc.period.eq(stage)])
    return Dataset("zonej", NY, "MW", y, m, rows, splits, release_lag=2)


DATASETS = {
    "residential": residential,
    "zonej": regional,
    "mfred": manhattan,
    "losalamos": losalamos,
}
