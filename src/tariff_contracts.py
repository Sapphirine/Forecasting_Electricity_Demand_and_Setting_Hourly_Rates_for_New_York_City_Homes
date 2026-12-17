"""Retail bill incidence on identical potential hourly schedules.

The zero-response counterfactual follows Borenstein (2013); the quantity hedge
follows Borenstein (2007). Enrollment is a rational bill-expectation scenario,
motivated by the opt-in/default experiment of Fowlie et al. (2021). All money is
nominal USD, intervals are hourly kWh, and month boundaries are New York local.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import torch

from .citywide import read_inputs
from .citywide_inputs import CUTOFF, TEST
from .forecast import TRAIN_END, VALID, features, model
from .ingest import DATA, HOURS, ROOT, TZ
from .simulate import load_scenarios
from .tariff_followers import exact_schedule
from .tariff_inputs import read_development

CONTRACTS = ('unprotected', 'monthly_cap_2pct', 'seasonal_cap_2pct', 'borenstein_twopart_hedged')
UNIVERSAL = 'opt_out_universal'
OPT_IN = 'opt_in_adverse_selection'
BOROUGHS = {'Bronx County': 'Bronx', 'Kings County': 'Brooklyn', 'New York County': 'Manhattan',
            'Queens County': 'Queens', 'Richmond County': 'Staten Island'}


def clock_cells(times):
    local = times.tz_convert(TZ)
    return np.asarray(local.hour + 24 * (local.weekday >= 5))


def baseline_shape(base_wh, times):
    cells = clock_cells(times)
    return np.column_stack([base_wh[:, cells == cell].mean(axis=1) / 1000 for cell in range(48)])


def enrollment_choices(base_wh, dev_times, rates, labels, flat):
    """Expected structural bills over historical posted tariffs; indifference enrolls."""
    pos = dev_times.get_indexer(rates.index)
    assert (pos >= 0).all() and (rates.index < CUTOFF).all() and (rates.index >= VALID).all()
    # A May baseline hedge could have been contracted before the first May quote.
    early = dev_times < TRAIN_END
    shape = baseline_shape(base_wh[:, early], dev_times[early])
    cells = clock_cells(rates.index)
    months = rates.index.tz_convert(TZ).month
    refs, structural, hedge = [], [], []
    for month in sorted(set(months)):
        take = np.flatnonzero(months == month)
        refs.append(base_wh[:, pos[take]].sum(axis=1) / 1000 * flat)
        change, credit = np.empty(len(labels)), np.empty(len(labels))
        for group in np.unique(labels):
            members = np.flatnonzero(labels == group)
            spread = rates.iloc[take, group].to_numpy() - flat
            change[members] = base_wh[np.ix_(members, pos[take])] @ spread / 1000
            credit[members] = shape[np.ix_(members, cells[take])] @ spread
        structural.append(change)
        hedge.append(credit)
    ref, delta, credit = (np.stack(x) for x in (refs, structural, hedge))
    no_protection = delta.sum(axis=0)
    expected = {
        'unprotected': no_protection,
        'monthly_cap_2pct': np.minimum(delta, .02 * ref).sum(axis=0),
        'seasonal_cap_2pct': np.minimum(no_protection, .02 * ref.sum(axis=0)),
        'borenstein_twopart_hedged': (delta - credit).sum(axis=0),
    }
    return expected, {contract: change <= 1e-10 for contract, change in expected.items()}


def matched_weather_delta(base_wh, times, extreme, mild):
    """Within-hour extreme minus mild kW, normalized by dwelling mean kW."""
    hour = times.tz_convert(TZ).hour
    weights = []
    for h in range(24):
        x, y = (hour == h) & extreme, (hour == h) & mild
        if x.any() and y.any():
            weights.append(x / x.sum() - y / y.sum())
    if not weights:
        raise ValueError('Missing pre-test matched clock hours.')
    coef = np.mean(weights, axis=0)
    # Chunk to avoid converting the entire city meter to float64 temporarily.
    result = np.empty(len(base_wh))
    for start in range(0, len(base_wh), 500):
        sl = slice(start, start + 500)
        meter = base_wh[sl]
        result[sl] = meter @ coef / np.maximum(meter.mean(axis=1), 1.)
    return result


def equity_strata(homes, base_wh, times, wx, upgraded):
    """Proxy exposure categories; no individual health or income labels are observed."""
    meta = pd.read_parquet(DATA / 'thermal/dwelling_metadata.parquet').loc[homes.index]
    borough = homes.county.map(BOROUGHS)
    assert borough.notna().all()
    size = np.where(homes.dwelling_type.eq('Multi-Family with 5+ Units'), '5+ units', '1–4 units')
    vintage = np.where(meta['in.vintage'].eq('<1940'), 'pre-1940', '1940 or later')
    temp = wx.loc[times, 'forecast_temp_c'].to_numpy()
    may = times.tz_convert(TZ).month == 5
    hot = matched_weather_delta(base_wh[:, may], times[may], temp[may] >= 23,
                                (temp[may] >= 16) & (temp[may] <= 20))
    cold = matched_weather_delta(base_wh, times, temp <= 0, (temp >= 10) & (temp <= 16))
    equipped = np.ones(len(homes), bool) if upgraded else meta['in.hvac_cooling_type'].ne('None').to_numpy()
    electric = np.ones(len(homes), bool) if upgraded else homes.heating_fuel.eq('Electricity').to_numpy()
    def tiers(delta, eligible, absent):
        cutoff = np.quantile(delta[eligible], 2 / 3)
        return np.where(~eligible, absent, np.where(delta >= cutoff, 'upper third', 'lower two thirds'))
    frame = pd.DataFrame(dict(
        borough=borough.to_numpy(), building_size=size, vintage=vintage,
        building_typology=[f'{s}, {v}' for s, v in zip(size, vintage)],
        cooling_exposure_proxy=tiers(hot, equipped, 'no baseline AC'),
        cold_exposure_proxy=tiers(cold, electric, 'heating fuel other than electricity'),
    ), index=homes.index)
    return frame


def upgrade_purchase(total_wh, context, wx, test_times):
    """Pre-04 ridge-weather purchase fitted to the upgrade portfolio before July."""
    panel = context.join(wx)
    panel['kwh'] = total_wh.sum(axis=0) / 1000
    x = features(panel, 'kwh', 'weather')
    train = (HOURS + pd.Timedelta(hours=1) <= CUTOFF) & x.notna().all(axis=1)
    forecast = wx.loc[test_times]
    assert (forecast.assumed_available_utc < forecast.decision_utc).all()
    assert (test_times - pd.Timedelta(hours=47) <= forecast.decision_utc).all()
    assert HOURS[train].max() + pd.Timedelta(hours=1) <= forecast.decision_utc.min()
    ridge = model('ridge', 300).fit(x.loc[train], panel.loc[train, 'kwh'])
    return np.maximum(0, ridge.predict(x.loc[test_times]))


@dataclass
class Meter:
    name: str
    homes: pd.DataFrame
    base_wh: np.ndarray
    flex_wh: np.ndarray
    dev_wh: np.ndarray
    room: np.ndarray
    test_q: np.ndarray | None
    strata: pd.DataFrame
    shape: np.ndarray


def cohort_meters(dev_times, test_times, context, wx, homes, dev_wh, dev_flex, test_wh, test_flex):
    shape = baseline_shape(dev_wh, dev_times)
    strata = equity_strata(homes, dev_wh, dev_times, wx, False)
    yield Meter('citywide', homes, test_wh, test_flex, dev_wh,
                np.maximum(.05, 3 * dev_flex.mean(axis=1) / 1000), None, strata, shape)
    with np.load(DATA / 'electrification/upgrade12_households_wh.npz') as z:
        upgraded = homes.loc[z['household_id']]
        total_wh = z['total_wh'].T
        flex = z['wet_wh'].T + .65 * z['dhw_wh'].T
    ti, di = HOURS.get_indexer(test_times), HOURS.get_indexer(dev_times)
    assert (ti >= 0).all() and (di >= 0).all()
    development = total_wh[:, di]
    q = upgrade_purchase(total_wh, context, wx, test_times)
    yield Meter('upgrade12', upgraded, total_wh[:, ti], flex[:, ti], development,
                np.maximum(.05, 3 * flex[:, di].mean(axis=1) / 1000), q,
                equity_strata(upgraded, development, dev_times, wx, True),
                baseline_shape(development, dev_times))


def daily_ledger(meter, rates, labels, flat, da, rt, q, device):
    """F, zero-shift bill change, active gain, hedge credit, RT delivery cost change."""
    times = rates.index
    cells = clock_cells(times)
    days = pd.Series(np.arange(len(times)), index=times.tz_convert(TZ).date)
    days = list(days.groupby(level=0, sort=False))
    arrays = {n: np.empty((len(labels), len(days))) for n in ('flat', 'structural', 'active', 'hedge', 'rt_change')}
    cost = np.empty(len(days))
    tensor = lambda a: torch.as_tensor(a, device=device)
    participants = load_scenarios(meter.homes.index, np.zeros(len(labels), bool))['standard'][0]
    room_t, part_t, label_t = map(tensor, (meter.room, participants, labels))
    price = rates.to_numpy()
    for d, (_, day_ix) in enumerate(days):
        sl = slice(day_ix.iloc[0], day_ix.iloc[-1] + 1)
        base = meter.base_wh[:, sl].astype('float64') / 1000
        flex = meter.flex_wh[:, sl].astype('float64') / 1000
        rate = price[sl].T
        delivered, _ = exact_schedule(tensor(base), tensor(flex), tensor(rate), part_t, room_t, groups=label_t)
        moved = delivered.cpu().numpy()
        np.testing.assert_allclose(base.sum(axis=1), moved.sum(axis=1), rtol=0, atol=1e-8)
        household_prices = rate[labels]
        arrays['flat'][:, d] = base.sum(axis=1) * flat
        arrays['structural'][:, d] = np.einsum('ij,ij->i', base, household_prices - flat)
        arrays['active'][:, d] = np.einsum('ij,ij->i', base - moved, household_prices)
        assert arrays['active'][:, d].min() >= -1e-8
        arrays['hedge'][:, d] = np.einsum('ij,ij->i', meter.shape[:, cells[sl]], household_prices - flat)
        arrays['rt_change'][:, d] = (moved - base) @ rt[sl]
        cost[d] = q[sl] @ (da[sl] - rt[sl]) + base.sum(axis=0) @ rt[sl]
    return pd.DatetimeIndex([d for d, _ in days]), arrays, cost


def bootstrap_weights(days, draws):
    """Paired seven-day circular blocks within calendar months; column zero is observed."""
    if draws < 2:
        raise ValueError('At least two bootstrap draws required.')
    rng = np.random.default_rng(6893)
    weights = np.ones((len(days), draws + 1))
    for month in days.to_period('M').unique():
        ix = np.flatnonzero(days.to_period('M') == month)
        n = len(ix)
        starts = rng.integers(0, n, size=(draws, (n + 6) // 7))
        samples = ((starts[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
        weights[ix, 1:] = np.stack([np.bincount(s, minlength=n) for s in samples]).T
    return weights


def groups_matrix(strata):
    keys = [('portfolio', 'all')]
    masks = [np.ones(len(strata), dtype=bool)]
    for column, values in strata.items():
        for value in sorted(values.unique()):
            keys.append((column, value))
            masks.append(values.to_numpy() == value)
    return keys, csr_matrix(np.stack(masks), dtype='float64')


def quantiles(prefix, values):
    lo, hi = np.quantile(values[1:], [.025, .975])
    return {prefix: values[0], prefix + '_ci95_lo': lo, prefix + '_ci95_hi': hi}


def household_months(meter, k, labels, days, ledgers, expectations, choices):
    frames = []
    months = days.to_period('M')
    for month in months.unique():
        keep = months == month
        b = {name: matrix[:, keep].sum(axis=1) for name, matrix in ledgers.items()}
        gross = b['flat'] + b['structural'] - b['active']
        frame = pd.DataFrame(dict(cohort=meter.name, k=k, household_id=meter.homes.index,
                                  cluster=labels, month=str(month), flat_usd=b['flat'],
                                  zero_shift_dynamic_usd=b['flat'] + b['structural'], gross_usd=gross,
                                  structural_change_usd=b['structural'], active_gain_usd=b['active'],
                                  hedge_credit_usd=b['hedge'], hedged_gross_usd=gross - b['hedge'],
                                  monthly_rebate_usd=np.maximum(0, gross - 1.02 * b['flat'])))
        frame['zero_shift_monthly_rebate_usd'] = np.maximum(0, b['structural'] - .02 * b['flat'])
        for name, values in meter.strata.items():
            frame[name] = values.to_numpy()
        for arm in CONTRACTS:
            frame[f'expected_pretest_change_usd_{arm}'] = expectations[arm]
            frame[f'opt_in_{arm}'] = choices[arm]
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    # The six-month cap pays once at the close of December.
    total = result.groupby('household_id')[['gross_usd', 'flat_usd']].sum().reindex(meter.homes.index)
    seasonal = np.maximum(0, total.gross_usd - 1.02 * total.flat_usd)
    result['seasonal_rebate_usd'] = 0.
    last_month = result.month == str(months[-1])
    result.loc[last_month, 'seasonal_rebate_usd'] = seasonal.to_numpy()
    zero_shift = result.groupby('household_id').zero_shift_dynamic_usd.sum().reindex(meter.homes.index)
    result['zero_shift_seasonal_rebate_usd'] = 0.
    result.loc[last_month, 'zero_shift_seasonal_rebate_usd'] = np.maximum(0, zero_shift - 1.02 * total.flat_usd).to_numpy()
    for arm in CONTRACTS:
        if arm == 'borenstein_twopart_hedged':
            zero_adjustment = realized_adjustment = result.hedge_credit_usd
        elif arm in ('monthly_cap_2pct', 'seasonal_cap_2pct'):
            cadence = arm.split('_')[0]
            zero_adjustment = result[f'zero_shift_{cadence}_rebate_usd']
            realized_adjustment = result[f'{cadence}_rebate_usd']
        else:
            zero_adjustment = realized_adjustment = 0.
        result[f'contract_structural_change_usd_{arm}'] = result.structural_change_usd - zero_adjustment
        result[f'contract_active_gain_usd_{arm}'] = result.active_gain_usd + realized_adjustment - zero_adjustment
    return result


def summarize(meter, k, choices, historical_choices, reassigned, flat_cost, days, ledger, draws):
    keys, members = groups_matrix(meter.strata)
    homes = np.asarray(members.sum(axis=1)).ravel().astype(int)
    weights = bootstrap_weights(days, draws)
    ref = (members @ ledger['flat']) @ weights
    wholesale = flat_cost @ weights
    months = days.to_period('M')
    # Reprice household calls in each draw on both the shifted and zero-shift load.
    def calls(excess):
        monthly = np.zeros((len(meter.homes), draws + 1))
        seasonal = np.zeros_like(monthly)
        for month in months.unique():
            take = months == month
            amount = excess[:, take] @ weights[take]
            monthly += np.maximum(amount, 0)
            seasonal += amount
        np.maximum(seasonal, 0, out=seasonal)
        assert (monthly + 1e-8 >= seasonal).all()
        return {'monthly_cap_2pct': monthly, 'seasonal_cap_2pct': seasonal}
    zero_excess = ledger['structural'] - .02 * ledger['flat']
    options = calls(zero_excess - ledger['active'])
    zero_options = calls(zero_excess)
    monthly_excess_payout = options['monthly_cap_2pct'] - options['seasonal_cap_2pct']
    contract_rows, equity_rows = [], []
    universal = np.ones(len(meter.homes), bool)
    seasonal_change = ledger['structural'].sum(axis=1)
    for arm in CONTRACTS:
        if arm in options:
            zero_change = seasonal_change - zero_options[arm][:, 0]
        elif arm == 'borenstein_twopart_hedged':
            zero_change = seasonal_change - ledger['hedge'].sum(axis=1)
        else:
            zero_change = seasonal_change
        winner, loser = zero_change < -1e-9, zero_change > 1e-9
        margin_universal = None
        for mode, enroll in [(UNIVERSAL, universal), (OPT_IN, choices[arm])]:
            selected = members.multiply(enroll).tocsr()
            enrolled = np.asarray(selected.sum(axis=1)).ravel().astype(int)
            structural = (selected @ ledger['structural']) @ weights
            active = (selected @ ledger['active']) @ weights
            hedge = (selected @ ledger['hedge']) @ weights if arm == 'borenstein_twopart_hedged' else np.zeros_like(active)
            rebate = selected @ options[arm] if arm in options else np.zeros_like(active)
            zero_rebate = selected @ zero_options[arm] if arm in options else np.zeros_like(active)
            contract_structural = structural - hedge - zero_rebate
            contract_active = active + rebate - zero_rebate
            change = contract_structural - contract_active
            np.testing.assert_allclose(change, structural - active - hedge - rebate, atol=1e-7)
            assert contract_active.min() >= -1e-7
            receipts = ref + change
            # DA/RT fixed-q baseline cost plus only enrollees' physical RT cost difference.
            selected_all = selected.getrow(0)
            cost = wholesale + (selected_all @ ledger['rt_change'] @ weights).ravel()
            cadence_value = (selected_all @ monthly_excess_payout).ravel()
            margin = receipts[0] - cost
            if mode == UNIVERSAL:
                margin_universal = margin
            erosion = margin_universal - margin
            winners = np.asarray(selected @ winner.astype(float), dtype=int).ravel()
            losers = np.asarray(selected @ loser.astype(float), dtype=int).ravel()
            if arm in options:
                paid = options[arm][:, 0] > 1e-9
                recipients = np.asarray(selected @ paid.astype(float), dtype=int).ravel()
            else:
                recipients = np.zeros_like(homes)
            common = dict(cohort=meter.name, k=k, contract=arm, enrollment=mode,
                          bootstrap_draws=draws, block_days=7)
            historical_enroll = universal if mode == UNIVERSAL else historical_choices[arm]
            contract_rows.append(dict(**common, homes=homes[0], enrolled_homes=enrolled[0],
                                      prior_group_enrolled_homes=int(historical_enroll.sum()),
                                      prior_group_enrollment_share=historical_enroll.mean(),
                                      prior_group_decision_disagreements=int((enroll != historical_enroll).sum()),
                                      refit_reassigned_homes=int(reassigned.sum()), refit_reassigned_share=reassigned.mean(),
                                      enrollment_share=enrolled[0] / homes[0], rebated_homes=recipients[0],
                                      enrolled_structural_winners=winners[0], enrolled_structural_losers=losers[0],
                                      household_months=homes[0] * months.nunique(),
                                      flat_reference_usd=ref[0, 0], hedge_credit_usd=hedge[0, 0],
                                      **quantiles('structural_change_usd', structural[0]),
                                      **quantiles('active_gain_usd', active[0]),
                                      **quantiles('contract_structural_change_usd', contract_structural[0]),
                                      **quantiles('contract_active_gain_usd', contract_active[0]),
                                      **quantiles('rebate_usd', rebate[0]),
                                      **quantiles('monthly_minus_seasonal_payout_same_enrollees_usd', cadence_value),
                                      **quantiles('net_bill_change_usd', change[0]),
                                      **quantiles('net_receipts_usd', receipts[0]),
                                      **quantiles('procurement_cost_usd', cost),
                                      **quantiles('supplier_margin_usd', margin),
                                      **quantiles('adverse_selection_margin_erosion_usd', erosion)))
            for j, (axis, value) in enumerate(keys[1:], 1):
                equity_rows.append(dict(**common, stratum=axis, group=value, homes=homes[j],
                                        household_months=homes[j] * months.nunique(), enrolled_homes=enrolled[j],
                                        enrollment_share=enrolled[j] / homes[j],
                                        enrolled_structural_winners=winners[j], enrolled_structural_losers=losers[j],
                                        rebated_homes=recipients[j],
                                        **quantiles('structural_change_usd_per_home', structural[j] / homes[j]),
                                        **quantiles('active_gain_usd_per_home', active[j] / homes[j]),
                                        **quantiles('hedge_credit_usd_per_home', hedge[j] / homes[j]),
                                        **quantiles('contract_structural_change_usd_per_home', contract_structural[j] / homes[j]),
                                        **quantiles('contract_active_gain_usd_per_home', contract_active[j] / homes[j]),
                                        **quantiles('rebate_usd_per_home', rebate[j] / homes[j]),
                                        **quantiles('net_bill_change_usd_per_home', change[j] / homes[j]),
                                        **quantiles('net_bill_change_pct', 100 * change[j] / ref[j])))
    return contract_rows, equity_rows


def rate_panel(frame, k, period):
    subset = frame.loc[(frame.k == k) & (frame.period == period)]
    rates = subset.pivot(index='timestamp_utc', columns='cluster', values='rate_usd_kwh').sort_index()
    if list(rates.columns) != list(range(k)) or rates.isna().any().any():
        raise ValueError(f'Incomplete {period} tariff curves for K={k}.')
    return rates


def run_contracts(hourly_rates, assignments, flat_rate, device='cpu', draws=400):
    """Replay issued tariffs; return protection, equity and per-household/month tables."""
    homes, test_wh, test_flex, _ = read_inputs()
    dev_homes, dev_wh, dev_flex, dev_times = read_development()
    pd.testing.assert_index_equal(homes.index, dev_homes.index)
    test_times = HOURS[HOURS >= TEST]
    ctx = pd.read_parquet(DATA / 'processed/context.parquet').set_index('timestamp_utc')
    wx = pd.read_parquet(DATA / 'weather/day_ahead.parquet').set_index('timestamp_utc')
    da, rt = (ctx.loc[test_times, c].to_numpy() / 1000 for c in ('da_usd_mwh', 'rt_usd_mwh'))
    ks = sorted(hourly_rates.k.unique())
    assert ks == [1, 2, 4, 8] and flat_rate > 0
    contract_rows, equity_rows, monthly = [], [], []
    with threadpool_limits(limits=3), torch.inference_mode():
        for meter in cohort_meters(dev_times, test_times, ctx, wx, homes, dev_wh, dev_flex, test_wh, test_flex):
            for k in ks:
                val, rates = (rate_panel(hourly_rates, k, p) for p in ('validation', 'test'))
                pd.testing.assert_index_equal(rates.index, test_times, check_names=False)
                history = assignments.loc[meter.homes.index, f'validation_k{k}'].to_numpy(dtype='int64')
                labels = assignments.loc[meter.homes.index, f'k{k}'].to_numpy(dtype='int64')
                # Historical quotes are expressed as multipliers on their own flat
                # reference. Map those multipliers to the July offer before estimating
                # zero-response bills so the May/June price level cannot drive opt-in.
                prior = hourly_rates.loc[(hourly_rates.k == k) & (hourly_rates.period == 'validation')]
                quoted_flat = prior.pivot(index='timestamp_utc', columns='cluster', values='flat_usd_kwh').loc[val.index]
                assert (quoted_flat > 0).all().all()
                val = val / quoted_flat * flat_rate
                # The July offer's group rank (increasing mean flexible share) is
                # already known at enrollment. Estimate the bill on that rank's
                # historical price panel. Compare to replaying the customer's
                # actual historical rank before the six-month cluster refit.
                expected, choices = enrollment_choices(meter.dev_wh, dev_times, val, labels, flat_rate)
                reassigned = labels != history
                if reassigned.any():
                    _, historical_choices = enrollment_choices(meter.dev_wh, dev_times, val, history, flat_rate)
                else:
                    historical_choices = choices
                if meter.test_q is None:
                    subset = hourly_rates.loc[(hourly_rates.k == k) & (hourly_rates.period == 'test')]
                    purchases = subset.pivot(index='timestamp_utc', columns='cluster', values='purchase_kwh').loc[test_times]
                    q = purchases.iloc[:, 0].to_numpy()
                    np.testing.assert_array_equal(purchases.to_numpy(), np.broadcast_to(q[:, None], purchases.shape))
                else:
                    q = meter.test_q
                days, bills, flat_cost = daily_ledger(meter, rates, labels, flat_rate, da, rt, q, device)
                contracts, equity = summarize(meter, k, choices, historical_choices, reassigned,
                                              flat_cost, days, bills, draws)
                contract_rows.extend(contracts)
                equity_rows.extend(equity)
                monthly.append(household_months(meter, k, labels, days, bills, expected, choices))
    # The published primary-100 held-out exposure is an aggregate comparison
    # only. Attach it after all household classifications and settlements.
    exposure = pd.read_csv(ROOT / 'outputs/thermal/exposure.csv').set_index('hours_group')
    assert exposure.loc['coincident_peak', 'hours'] == 1
    assert exposure.loc['all_hours', 'hours'] == len(test_times)
    np.testing.assert_allclose(exposure.cooling_share, exposure.mean_cooling_kw / exposure.mean_demand_kw)
    equity = pd.DataFrame(equity_rows)
    equity['primary100_reference_peak_cooling_fraction'] = exposure.loc['coincident_peak', 'cooling_share']
    equity['primary100_reference_all_hours_cooling_fraction'] = exposure.loc['all_hours', 'cooling_share']
    result = pd.DataFrame(contract_rows), equity, pd.concat(monthly, ignore_index=True)
    check_contracts(*result)
    return result


def check_contracts(contracts, equity, monthly):
    """Verify actual bills, caps, decomposition, opt-in incidence and paired summaries."""
    for frame in (contracts, equity, monthly):
        assert not frame.isna().any().any()
        assert np.isfinite(frame.select_dtypes(include='number').to_numpy()).all()
    assert not monthly.duplicated(['cohort', 'k', 'household_id', 'month']).any()
    np.testing.assert_allclose(monthly.zero_shift_dynamic_usd - monthly.flat_usd, monthly.structural_change_usd, atol=1e-9)
    np.testing.assert_allclose(monthly.zero_shift_dynamic_usd - monthly.gross_usd, monthly.active_gain_usd, atol=1e-9)
    np.testing.assert_allclose(monthly.gross_usd - monthly.hedge_credit_usd, monthly.hedged_gross_usd, atol=1e-9)
    np.testing.assert_allclose(monthly.monthly_rebate_usd, np.maximum(0, monthly.gross_usd - 1.02 * monthly.flat_usd), atol=1e-9)
    assert (monthly.active_gain_usd >= -1e-8).all()
    assert contracts.block_days.eq(7).all() and equity.block_days.eq(7).all()
    season = monthly.groupby(['cohort', 'k', 'household_id'])[['gross_usd', 'flat_usd', 'seasonal_rebate_usd', 'monthly_rebate_usd']].sum()
    np.testing.assert_allclose(season.seasonal_rebate_usd, np.maximum(0, season.gross_usd - 1.02 * season.flat_usd), atol=1e-9)
    assert (season.seasonal_rebate_usd <= season.monthly_rebate_usd + 1e-8).all()
    assert (monthly.query("month != '2018-12'").seasonal_rebate_usd == 0).all()
    assert set(monthly.month) == {f'2018-{m:02d}' for m in range(7, 13)}
    assert set(contracts.k) == {1, 2, 4, 8} and set(contracts.contract) == set(CONTRACTS)
    assert set(contracts.cohort) == {'citywide', 'upgrade12'}
    assert set(contracts.enrollment) == {UNIVERSAL, OPT_IN}
    assert len(contracts) == 2 * 4 * len(CONTRACTS) * 2
    for frame in (contracts, equity):
        for name in frame.filter(regex='_ci95_lo$').columns:
            assert (frame[name] <= frame[name.removesuffix('_lo') + '_hi']).all()
    np.testing.assert_allclose(contracts.net_receipts_usd - contracts.procurement_cost_usd, contracts.supplier_margin_usd, atol=1e-7)
    assert (contracts.prior_group_decision_disagreements <= contracts.refit_reassigned_homes).all()
    assert (abs(contracts.enrolled_homes - contracts.prior_group_enrolled_homes) <=
            contracts.prior_group_decision_disagreements).all()
    assert contracts.loc[contracts.k == 1, 'refit_reassigned_homes'].eq(0).all()
    for (cohort, k), hh in monthly.groupby(['cohort', 'k']):
        assert len(hh) == (77124 if cohort == 'citywide' else 600)
        table = contracts.loc[(contracts.cohort == cohort) & (contracts.k == k)]
        assert np.ptp(table.loc[table.enrollment == UNIVERSAL, 'procurement_cost_usd']) < 1e-6
        for row in table.itertuples():
            enrolled = np.ones(len(hh), bool) if row.enrollment == UNIVERSAL else hh[f'opt_in_{row.contract}'].to_numpy()
            expected = hh[f'expected_pretest_change_usd_{row.contract}'].to_numpy()
            np.testing.assert_array_equal(hh[f'opt_in_{row.contract}'], expected <= 1e-10)
            assert enrolled.sum() == 6 * row.enrolled_homes
            reference = hh.flat_usd.to_numpy()
            bill = hh.hedged_gross_usd.to_numpy() if row.contract == 'borenstein_twopart_hedged' else hh.gross_usd.to_numpy()
            if row.contract in ('monthly_cap_2pct', 'seasonal_cap_2pct'):
                name = 'monthly_rebate_usd' if row.contract == 'monthly_cap_2pct' else 'seasonal_rebate_usd'
                bill = bill - hh[name].to_numpy()
            np.testing.assert_allclose(np.where(enrolled, bill, reference).sum(), row.net_receipts_usd, rtol=0, atol=1e-6)
            contract_structural = hh[f'contract_structural_change_usd_{row.contract}']
            contract_active = hh[f'contract_active_gain_usd_{row.contract}']
            np.testing.assert_allclose(contract_structural - contract_active, bill - reference, rtol=0, atol=1e-8)
            np.testing.assert_allclose(contract_structural.to_numpy()[enrolled].sum(), row.contract_structural_change_usd, atol=1e-6)
            np.testing.assert_allclose(contract_active.to_numpy()[enrolled].sum(), row.contract_active_gain_usd, atol=1e-6)
            universal_margin = table.loc[(table.contract == row.contract) & (table.enrollment == UNIVERSAL), 'supplier_margin_usd'].item()
            np.testing.assert_allclose(universal_margin - row.supplier_margin_usd, row.adverse_selection_margin_erosion_usd, atol=1e-6)
    for _, group in equity.groupby(['cohort', 'k', 'enrollment', 'contract', 'stratum']):
        row = group.iloc[0]
        summary = contracts.loc[(contracts.cohort == row.cohort) & (contracts.k == row.k) &
                                (contracts.enrollment == row.enrollment) & (contracts.contract == row.contract)].iloc[0]
        assert group.homes.sum() == summary.homes and group.enrolled_homes.sum() == summary.enrolled_homes
        np.testing.assert_allclose(group.net_bill_change_usd_per_home @ group.homes, summary.net_bill_change_usd, rtol=0, atol=1e-6)
