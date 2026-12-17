"""Exact batched household response for evaluation of bounded, possibly grouped tariffs."""
from functools import lru_cache

import torch

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .pricing import STANDARD, geometry


@lru_cache(maxsize=32)
def _neighbor_indices(n, window, device, delay_only=False):
    _, _, divisor = geometry(n, window, delay_only)
    hours = torch.arange(n, device=device)
    width = min(window, n - 1)
    offsets = torch.cat((torch.arange(-width, 0, device=device),
                         torch.arange(1, width + 1, device=device)))
    if delay_only:
        offsets = offsets[offsets > 0]
    dest = hours[:, None] + offsets
    valid = (dest >= 0) & (dest < n)
    dest = dest.clamp(0, n - 1)
    incoming_origin = (hours[:, None] - offsets).clamp(0, n - 1)
    incoming_valid = (hours[:, None] - offsets == incoming_origin)
    return (dest, valid, incoming_origin, incoming_valid,
            torch.as_tensor(divisor, device=device, dtype=torch.float64),
            offsets.abs().to(torch.float64))


def reservation_plan(rates, window, inconvenience, delay_only=False):
    """For every arc get the capacity consumed by earlier choices, in headroom units."""
    n = rates.shape[-1]
    dest, valid, origin, incoming_valid, divisor, distance = _neighbor_indices(n, window, rates.device, delay_only)
    improvement = rates[:, :, None] - rates[:, dest] - inconvenience * distance
    good = valid & (improvement > 1e-12)
    if inconvenience < 0:
        good &= ((rates.amax(-1) - rates.amin(-1)) > 1e-12)[:, None, None]
    ordered = torch.argsort(torch.where(good, -improvement, torch.inf), dim=-1, stable=True)
    # Columns arrive in ascending destination order, preserving the CPU solver's tie rule.
    arc_share = torch.where(good, divisor[dest].reciprocal(), 0.)
    sorted_share = arc_share.gather(-1, ordered)
    prefix = sorted_share.cumsum(-1) - sorted_share
    before = prefix.gather(-1, torch.argsort(ordered, dim=-1))
    return before, arc_share, origin, incoming_valid


@torch.no_grad()
def exact_schedule(baseline, eligible, rates, participants, headroom, behavior=STANDARD, *, groups=None):
    """Return delivered and outbound kWh per home/hour, as in src.pricing.schedule.

    Rates may be [hour] or [group, hour]. Group indices select the tariff for
    each row of the household arrays. Use double-precision meter and tariff
    inputs for exact evaluation, especially when prices differ by nearly a tie.
    """
    base = baseline.to(torch.float64)
    if (base.ndim != 2 or eligible.shape != base.shape or participants.shape != (len(base),)
            or headroom.shape != (len(base),) or base.shape[1] == 0):
        raise ValueError("Invalid meter shape")
    if not (torch.isfinite(base).all() & torch.isfinite(eligible).all() & torch.isfinite(rates).all()
            & torch.isfinite(headroom).all() & (headroom >= 0).all() & (base >= -1e-7).all()
            & (eligible >= -1e-7).all() & ((participants == 0) | (participants == 1)).all()):
        raise ValueError("Invalid meter reading, headroom, tariff or participant")
    base = base.clamp_min(0)
    if rates.ndim not in (1, 2) or rates.shape[-1] != base.shape[1]:
        raise ValueError('Expected one price per hour in each tariff.')
    price = rates.to(device=base.device, dtype=torch.float64).reshape(-1, base.shape[1])
    remaining = torch.minimum(eligible.to(torch.float64).clamp_min(0), base) * (
        behavior.eligible_share * participants.to(torch.float64)[:, None])
    n = base.shape[1]
    if n <= 1 or behavior.window == 0:
        return base.clone(), torch.zeros_like(base)
    if len(price) > 1 and groups is None:
        raise ValueError('Multi-group prices require one group index per household.')
    before, share, origin, valid = reservation_plan(price, behavior.window, behavior.inconvenience, behavior.delay_only)
    if len(price) > 1:
        group = groups.to(device=base.device, dtype=torch.long)
        if group.shape != (len(base),) or not ((group >= 0) & (group < len(price)) & (group == groups)).all():
            raise ValueError("Invalid household group")
        before, share = before[group], share[group]
    room = headroom.to(torch.float64)[:, None, None]
    flow = torch.minimum((remaining[:, :, None] - room * before).clamp_min(0), room * share)
    outbound = flow.sum(-1)
    column = torch.arange(flow.shape[-1], device=base.device)
    inbound = (flow[:, origin, column] * valid).sum(-1)
    return base - outbound + inbound, outbound


def verify_schedule(base, flex, rates, participants, room, groups, device):
    """Validate one group's or several groups' physical schedules against the reference."""
    import numpy as np
    from .pricing import schedule

    rates = np.atleast_2d(rates)
    tensors = [torch.as_tensor(x, device=device) for x in (base, flex, rates, participants, room, groups)]
    delivered, moved = (t.cpu().numpy() for t in exact_schedule(*tensors[:5], groups=tensors[5]))
    largest_error = 0.
    for group, price in enumerate(rates):
        members = groups == group
        if members.any():
            ref = schedule(base[members], flex[members], price, participants[members], room[members])
            for actual, expected in zip((delivered[members], moved[members]), ref):
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.)
                largest_error = max(largest_error, np.abs(actual - expected).max())
    np.testing.assert_allclose(delivered.sum(1), base.sum(1), atol=1e-9, rtol=0.)
    assert np.all(moved >= 0)
    assert np.all(moved <= np.minimum(base, flex) * STANDARD.eligible_share * participants[:, None] + 1e-12)
    assert np.all(delivered <= base + room[:, None] + 1e-12)
    return largest_error


def check(device):
    """Check raw citywide held-out meters and 23/24/25-hour threshold/tie cases."""
    import numpy as np
    from .citywide import read_inputs
    from .citywide_inputs import CUTOFF, HOURS, TEST
    from .ingest import TZ
    from .simulate import load_scenarios

    rng = np.random.default_rng(239)
    worst = 0.
    for hours in (23, 24, 25):
        b = rng.uniform(0., 2., (48, hours))
        f = rng.uniform(0., 2., b.shape)
        p = np.arange(len(b)) % 4 != 0
        r = np.linspace(0., .5, len(b))
        rates = np.full((4, hours), .03)
        rates[1, 3::4] += .05                       # equal-priced adjacent destinations
        rates[2, 2::3] += STANDARD.inconvenience + 1e-12
        rates[3, 2::3] += STANDARD.inconvenience + 1.01e-12
        worst = max(worst, verify_schedule(b, f, rates, p, r, np.arange(len(b)) % 4, device))

    homes, b, f, _ = read_inputs()
    participants = load_scenarios(homes.index, np.zeros(len(homes), dtype=bool))['standard'][0]
    room = np.maximum(.05, 3 * homes.development_flexible_wh.to_numpy() / 1000 / (HOURS < CUTOFF).sum())
    times = HOURS[HOURS >= TEST].tz_convert(TZ)
    dates, start = np.unique(times.date, return_index=True)
    for day, (left, right) in enumerate(zip(start, [*start[1:], len(times)])):
        k = (1, 2, 4, 8)[day % 4]
        price = np.round(rng.uniform(.03, .22, size=(k, right - left)), 3)
        worst = max(worst, verify_schedule(b[:, left:right] / 1000., f[:, left:right] / 1000.,
                                           price, participants, room, homes.index.to_numpy() % k, device))
    print(f'Largest absolute {device}/NumPy error was {worst:.3g} kWh across {len(homes):,} homes, '
          f'{len(dates)} delivery days, and synthetic spring/fall DST cases.')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', required=True, action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    check(parser.parse_args().device)
