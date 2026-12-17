"""Evaluate delivered peak and hour-to-hour ramping for the paired retail policies."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/load_shape'
ARMS = ['no_weather', 'weather']


def hourly_loads():
    main = pd.read_parquet(ROOT / 'outputs/policy/hourly.parquet')
    main = main.loc[main.forecast.isin(ARMS) & main.response.eq('standard')]
    for (arm, policy), series in main.groupby(['forecast', 'policy']):
        yield 'primary_100', arm, policy, series.set_index('timestamp_utc').actual_kwh
    held = pd.read_parquet(ROOT / 'outputs/transfer/hourly.parquet')
    for arm, series in held.groupby('forecast'):
        series = series.set_index('timestamp_utc')
        yield 'transfer_900', arm, 'flat', series.actual_baseline_kwh
        yield 'transfer_900', arm, 'optimized', series.delivered_kwh


def daily_load_shape(delivered):
    power = delivered.sort_index()
    spacing = power.index.to_series().diff().dropna()
    if not np.isfinite(power).all() or not spacing.eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Load-shape metrics need one finite value per consecutive physical hour.')
    change = power.diff()
    local_dates = power.index.tz_convert('America/New_York').date
    hours = pd.DataFrame({'power': power, 'up': change.clip(lower=0), 'down': -change.clip(upper=0)})
    days = hours.groupby(local_dates).agg(hours=('power', 'size'), transitions=('up', 'count'),
                                          peak_kw=('power', 'max'), energy_kwh=('power', 'sum'),
                                          upward_kw=('up', 'sum'), downward_kw=('down', 'sum'))
    days['absolute_kw'] = days.upward_kw + days.downward_kw
    np.testing.assert_allclose(days.absolute_kw.sum(), np.abs(np.diff(power)).sum())
    np.testing.assert_allclose(days.upward_kw.sum() - days.downward_kw.sum(), power.iloc[-1] - power.iloc[0])
    assert days.transitions.sum() == len(power) - 1
    return days.rename_axis('date').reset_index()


def summary(days):
    starts = pd.DatetimeIndex(days.date)
    groups = {'all': np.ones(len(days), bool), 'weekday': starts.weekday < 5, 'weekend': starts.weekday >= 5}
    for name, months in [('summer', [6, 7, 8]), ('fall', [9, 10, 11]), ('winter', [12, 1, 2])]:
        groups[name] = starts.month.isin(months)
    rows = []
    for name, mask in groups.items():
        sample = days.loc[mask]
        count = sample.transitions.sum()
        row = dict(period=name, days=len(sample), hours=sample.hours.sum(), transitions=count,
                   mean_daily_peak_kw=sample.peak_kw.mean(), maximum_peak_kw=sample.peak_kw.max())
        for direction in ['absolute', 'upward', 'downward']:
            row[f'mean_{direction}_ramp_kw'] = sample[f'{direction}_kw'].sum() / count
        rows.append(row)
    return rows


def paired_intervals(all_days):
    comparisons = [('weather', 'flat'), ('no_weather', 'optimized')]
    rows = []
    for cohort, sample in all_days.groupby('cohort'):
        partitions = {key: data.sort_values('date').reset_index(drop=True)
                      for key, data in sample.groupby(['forecast', 'policy'])}
        treatment = partitions['weather', 'optimized']
        n = len(treatment)
        rng = np.random.default_rng(6893)
        # Resample the same seven-day blocks for both sides of every comparison.
        starts = rng.integers(n, size=(4000, (n + 6) // 7, 1))
        draws = ((starts + np.arange(7)) % n).reshape(4000, -1)[:, :n]
        for arm, policy in comparisons:
            control = partitions[arm, policy]
            pd.testing.assert_series_equal(treatment.date, control.date)
            pd.testing.assert_series_equal(treatment.transitions, control.transitions)
            for metric, numerator, denominator in [
                ('mean_daily_peak_kw', 'peak_kw', np.ones(n)),
                ('mean_absolute_ramp_kw', 'absolute_kw', treatment.transitions.to_numpy()),
            ]:
                delta = (treatment[numerator] - control[numerator]).to_numpy()
                estimates = delta[draws].sum(axis=1) / denominator[draws].sum(axis=1)
                low, high = np.quantile(estimates, [0.025, 0.975])
                rows.append(dict(cohort=cohort, treatment='weather_optimized',
                                 control=f'{arm}_{policy}', metric=metric,
                                 difference=delta.sum() / denominator.sum(), lower_95=low,
                                 upper_95=high, days=n, block_days=7, replicates=len(draws)))
    return pd.DataFrame(rows)


def analyze(check=False):
    summaries, daily = [], []
    for cohort, arm, policy, load in hourly_loads():
        keys = dict(cohort=cohort, forecast=arm, policy=policy)
        days = daily_load_shape(load)
        assert len(days) == 184 and days.loc[days.date.astype(str).eq('2018-11-04'), 'hours'].item() == 25
        daily.append(days.assign(**keys))
        summaries.extend({**keys, **metrics} for metrics in summary(days))
    all_days = pd.concat(daily, ignore_index=True)
    for _, group in all_days.groupby(['cohort', 'date']):
        np.testing.assert_allclose(group.energy_kwh, group.energy_kwh.iloc[0], atol=1e-6, rtol=1e-10)
    summary_table = pd.DataFrame(summaries)
    all_days['date'] = all_days.date.astype(str)
    for name, frame in [('daily', all_days), ('summary', summary_table), ('paired_intervals', paired_intervals(all_days))]:
        path = OUT / f'{name}.csv'
        if check:
            pd.testing.assert_frame_equal(pd.read_csv(path), frame, check_exact=False, atol=1e-9, rtol=1e-12)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
    print(summary_table.query("period == 'all' and policy in ['flat','optimized']").to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare fresh calculations to the saved metrics.')
    analyze(parser.parse_args().check)
