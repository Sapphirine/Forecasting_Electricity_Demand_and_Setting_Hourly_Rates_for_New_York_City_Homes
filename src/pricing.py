"""Retail tariffs, appliance response, and energy-only financial settlement.

Units are kWh, hourly kW and USD/kWh throughout this module.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, linprog


@dataclass(frozen=True)
class Behavior:
    window: int = 3
    inconvenience: float = 0.0025  # dollars per kWh per elapsed hour
    eligible_share: float = 0.75
    delay_only: bool = False

    def __post_init__(self):
        if not isinstance(self.window, (int, np.integer)) or self.window < 0:
            raise ValueError("Shifting window must be a nonnegative integer")
        if not (0 <= self.eligible_share <= 1 and 0 <= self.inconvenience < np.inf):
            raise ValueError("Check eligible share and inconvenience")


STANDARD = Behavior()
ALPHAS = (0.0, 0.75, 1.5)
BETAS = (0.0, 0.35, 0.70)
CANDIDATES = [(a, b) for a in ALPHAS for b in BETAS]


@lru_cache(maxsize=16)
def geometry(n, window, delay_only=False):
    if n <= 0 or window < 0:
        raise ValueError("Expected a nonempty day and a nonnegative window")
    hours = np.arange(n)
    distance = np.abs(hours[:, None] - hours)
    allowed = (distance > 0) & (distance <= window)
    if delay_only:
        allowed &= hours[None, :] > hours[:, None]
    # Split each receiving hour's additional capacity across eligible origins.
    divisor = np.maximum(allowed.sum(axis=0), 1)
    return distance, allowed, divisor


def schedule(baseline, eligible, rates, participants, headroom, behavior=STANDARD, *, details=False, reserve_both=False):
    """Solve a bounded transport LP with reserved per-origin receiving capacity.

    Inputs are households x successive hours of one civil day. Returns delivered
    loads and outbound kWh. Only eligible energy belonging to participants moves.
    For each destination, headroom divided equally among possible neighboring
    origins is the capacity of each incoming arc. Unused reservations expire.
    This conservative constraint makes the LP separable by origin. For
    deferral-only controls, reserve_both=True keeps the original arc caps
    instead of redistributing the receiving slots freed by the prohibition.
    """
    baseline, eligible, rates, headroom = (np.asarray(v, dtype=float)
                                            for v in (baseline, eligible, rates, headroom))
    participants = np.asarray(participants)
    if (baseline.shape != eligible.shape or baseline.ndim != 2 or
            rates.shape != (baseline.shape[1],) or not len(rates) or
            participants.shape != headroom.shape or headroom.shape != (len(baseline),)):
        raise ValueError("Expected [home, hour] arrays and one tariff, participation and capacity vector")
    if (not all(np.isfinite(x).all() for x in (baseline, eligible, rates, headroom, participants))
            or (headroom < 0).any() or (baseline < -1e-7).any() or (eligible < -1e-7).any()
            or ((participants != 0) & (participants != 1)).any()):
        raise ValueError("Invalid meter reading, headroom, tariff or participant")
    baseline = np.maximum(baseline, 0.)
    eligible = np.clip(eligible, 0., baseline)
    remaining = eligible * (behavior.eligible_share * participants[:, None])
    result = baseline.copy()
    outbound = np.zeros_like(result)
    early = benefit = 0.
    if np.ptp(rates) <= 1e-12 or not remaining.any():
        return (result, outbound, early, benefit) if details else (result, outbound)

    distance, allowed, divisor = geometry(len(rates), behavior.window, behavior.delay_only)
    if behavior.delay_only and reserve_both:
        divisor = geometry(len(rates), behavior.window, False)[2]
    improvement = rates[:, None] - rates - behavior.inconvenience * distance
    possible = allowed & (improvement > 1e-12)
    order = np.argsort(np.where(possible, -improvement, np.inf), axis=1, kind='stable')
    for origin, destinations in enumerate(order):
        for dest in destinations[:possible[origin].sum()]:
            moved = np.minimum(remaining[:, origin], headroom / divisor[dest])
            remaining[:, origin] -= moved
            result[:, origin] -= moved
            result[:, dest] += moved
            outbound[:, origin] += moved
            if details:
                amount = moved.sum()
                benefit += amount * improvement[origin, dest]
                if dest < origin:
                    early += amount
    return (result, outbound, early, benefit) if details else (result, outbound)


def verify_schedule_lp():
    """Independently check the closed-form solver against SciPy HiGHS."""
    baseline = np.array([[0.6, 1.0, 1.2, 0.7, 2.0, 0.5]])
    eligible = baseline * 0.35
    rates = np.array([0.1, 0.05, 0.13, 0.06, 0.04, 0.08])
    room = np.array([0.8])
    n = len(rates)
    distance, allowed, divisor = geometry(n, STANDARD.window)
    cost = rates[None, :] + STANDARD.inconvenience * distance
    arc_cap = np.where(allowed, room.item() / divisor, 0.0)
    np.fill_diagonal(arc_cap, np.inf)
    supply = eligible.ravel() * STANDARD.eligible_share
    lp = linprog(cost.ravel(), A_eq=np.repeat(np.eye(n), n, axis=1), b_eq=supply,
                 bounds=np.c_[np.zeros(n*n), arc_cap.ravel()], method='highs')
    assert lp.success, lp.message
    delivered, moved = schedule(baseline, eligible, rates, np.array([True]), room)
    reference = baseline.ravel() - supply + lp.x.reshape(n, n).sum(axis=0)
    np.testing.assert_allclose(delivered.ravel(), reference, atol=1e-9)
    np.testing.assert_allclose(delivered.sum(), baseline.sum(), atol=1e-10)
    assert (moved <= eligible + 1e-10).all()
    for prices, participates in ((np.repeat(0.10, n), True), (rates, False)):
        unchanged, shifted = schedule(baseline, eligible, prices, np.array([participates]), room)
        np.testing.assert_array_equal(unchanged, baseline)
        assert shifted.sum() == 0


def protected_bill(gross, reference, allowance):
    rebate = np.maximum(0.0, gross - (1 + allowance) * reference)
    return gross - rebate, rebate


def settlement(purchased, delivered, da, rt):
    """Signed real-time deviations include credits for surplus purchases."""
    return da * purchased + rt * (delivered - purchased)


def risk_signal(quantity):
    return np.clip(quantity / max(quantity.mean(), 1e-8) - 1.0, -1, 1)


def calibrate(offset, demand, target, lower, upper):
    """Match development baseline consumption-weighted flat-rate revenue."""
    objective = lambda base: np.average(np.clip(base + offset, lower, upper),
                                        weights=demand) - target
    offset, demand = np.asarray(offset, float), np.asarray(demand, float)
    if (demand.shape != offset.shape or offset.ndim != 1 or (demand < 0).any()
            or not np.isfinite(demand).all() or not np.isfinite(offset).all()
            or not lower <= target <= upper or not demand.sum() > 0):
        raise ValueError("Invalid calibration sample or target")
    root = brentq(objective, lower - max(offset), upper - min(offset))
    # A clipped tariff can have an interval of valid intercepts. Use its midpoint.
    active = offset[demand > 0]
    at_low = root + active <= lower + 1e-11
    at_high = root + active >= upper - 1e-11
    if at_low.any() and at_high.any() and (at_low | at_high).all():
        left, right = upper - active[at_high].min(), lower - active[at_low].max()
        if left < right and abs(objective((left + right) / 2)) <= 1e-13:
            return (left + right) / 2
    return root


def choose_tariffs(q, da, expected_rt, forecast_base, forecast_flex, participants,
                   headroom, config, lam, *, estimate=None, screen="absolute", behavior=STANDARD):
    """Choose both objectives before delivery. No test realizations enter here."""
    base_rate = config['flat']
    lower, upper = config['bounds']
    estimate = q if estimate is None else estimate
    risk = risk_signal(estimate)
    flat_cost = settlement(q, forecast_base.sum(axis=0), da, expected_rt).sum()
    flat_margin = base_rate * forecast_base.sum() - flat_cost
    floor = {"absolute": 0., "relative": flat_margin, "loss_limit": min(flat_margin, 0.),
             "none": -np.inf}[screen]
    best = {'optimized': None, 'no_peak': None}
    for alpha, beta in CANDIDATES:
        rates = np.clip(config['base'][(alpha, beta)] + alpha * (da - da.mean())
                        + beta * base_rate * risk, lower, upper)
        predicted, _ = schedule(forecast_base, forecast_flex, rates, participants, headroom, behavior)
        load = predicted.sum(axis=0)
        expected_cost = settlement(q, load, da, expected_rt).sum()
        gross = predicted @ rates
        reference = forecast_base.sum(axis=1) * base_rate
        # A daily 0%-increase rebate proxy upper-bounds the month's rebate
        # at the same allowance, holding the estimated daily loads fixed.
        net, _ = protected_bill(gross, reference, 0.0)
        if net.sum() - expected_cost < floor - 1e-8:
            continue
        peak = load.max()
        for policy, weight in (('optimized', lam), ('no_peak', 0.0)):
            score = expected_cost + weight * peak
            if best[policy] is None or score < best[policy][0] - 1e-9:
                best[policy] = (score, rates, alpha, beta, False)
    fallback = (np.nan, np.full(len(q), base_rate), 0., 0., True)
    return {k: (v if v is not None else fallback)[1:] for k, v in best.items()}
