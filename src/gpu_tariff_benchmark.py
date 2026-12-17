"""Measure complete household responses to 105 posted rate vectors per civil day."""

from dataclasses import dataclass
from pathlib import Path
import platform
import math
import json
import time
import threading

import numpy as np
import pandas as pd
import psutil

from .citywide import read_inputs
from .citywide_inputs import CUTOFF, HOURS, TEST
from .ingest import ROOT, TZ
from .pricing import STANDARD, geometry, risk_signal, schedule, verify_schedule_lp
from .simulate import load_scenarios

SIZES = (100, 1000, 5000, 12854, 50000)
CANDIDATES = 105
TOL = 1e-7


@dataclass
class Plan:
    prices: np.ndarray
    indices: tuple


def compile_plan(prices, behavior=STANDARD):
    """Encode each origin's ordered arc reservations in exact integer capacity units.

    The flow after exhausting capacity t*room is min(eligible, t*room).
    Differences of this function are the individual flows of pricing.schedule.
    Share identical arc orderings across candidates, then expand all schedules.
    """
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or not prices.size or not np.isfinite(prices).all():
        raise ValueError("Expected finite tariff by hour array")
    n = prices.shape[1]
    dist, allowed, divisor = geometry(n, behavior.window, behavior.delay_only)
    denom = math.lcm(*(int(v) for v in divisor))
    if (1 + denom * n) * n > np.iinfo(np.int64).max:
        raise ValueError("Window too large for int64 reservation keys")
    gain = prices[:, :, None] - prices[:, None, :] - behavior.inconvenience * dist
    good = allowed & (gain > 1e-12)
    order = np.argsort(np.where(good, -gain, np.inf), axis=-1, kind="stable")
    caps = good * (denom // divisor)
    ends = np.take_along_axis(caps, order, axis=2).cumsum(axis=2)
    ends = np.take_along_axis(ends, np.argsort(order, axis=2), axis=2)
    starts = ends - caps
    starts[~good] = ends[~good] = 0
    stride = int(caps.sum(axis=2).max()) + 1
    hours = np.arange(n)
    all_hours = np.broadcast_to(hours, prices.shape)

    def address(origin, capacity):
        return np.where(capacity == 0, 0, origin * stride + capacity)

    # Each pattern includes the destination hour, its outbound total and its incoming arcs.
    fields = [all_hours, address(hours, caps.sum(axis=2))]
    width = min(behavior.window, n - 1)
    for delta in (*range(-width, 0), *range(1, width + 1)):
        origin = (hours + delta).clip(0, n - 1)
        valid = hours + delta == origin
        for boundary in (starts, ends):
            fields.append(address(origin, boundary[:, origin, hours] * valid))
    patterns, mapping = np.unique(
        np.stack(fields, axis=-1).reshape(-1, len(fields)), axis=0, return_inverse=True
    )
    keys, cols = np.unique(patterns[:, 1:], return_inverse=True)
    return Plan(
        prices,
        (
            keys // stride,
            (keys % stride) / denom,
            patterns[:, 0],
            cols.reshape(patterns[:, 1:].shape),
            mapping.reshape(prices.shape),
        ),
    )


def inputs():
    homes, base, flex, _ = read_inputs()
    idx = HOURS[HOURS >= TEST]
    q = pd.read_parquet(
        ROOT / "outputs/citywide/refitted_predictions.parquet"
    ).set_index("timestamp_utc")
    da = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    flat = json.loads((ROOT / "outputs/policy/parameters.json").read_text())[
        "flat_rate_usd_kwh"
    ]
    assert idx.isin(q.index).all()
    groups = pd.Series(np.arange(len(idx)), index=idx.tz_convert(TZ).date)
    days = []
    for date, ii in groups.groupby(level=0):
        sl = slice(ii.iloc[0], ii.iloc[-1] + 1)
        market = da.loc[idx[sl], "da_usd_mwh"].to_numpy() / 1000
        risk = risk_signal(q.loc[idx[sl], "ridge_weather"].to_numpy())
        rates = [
            np.clip(
                flat + a * (market - market.mean()) + b * flat * risk,
                0.35 * flat,
                2.25 * flat,
            )
            for a in np.linspace(0, 2, 15)
            for b in np.linspace(0, 1.5, 7)
        ]
        days.append((str(date), sl, compile_plan(np.stack(rates))))
    assert len(days) == 184 and sum(x[2].prices.shape[1] for x in days) == 4417
    active = load_scenarios(homes.index, np.zeros(len(homes), dtype=bool))["standard"][
        0
    ]
    room = np.maximum(
        0.05,
        3 * homes.development_flexible_wh.to_numpy() / 1000 / (HOURS < CUTOFF).sum(),
    )
    order = np.r_[
        np.flatnonzero(homes.prior_use == "primary100"),
        np.flatnonzero(homes.prior_use != "primary100"),
    ]
    return base, flex, active, room, order, days


def day_inputs(meters, members, sl):
    base, flex, active, room = meters
    b = np.ascontiguousarray(base[members, sl].T, dtype=np.float64) / 1000
    f = np.ascontiguousarray(flex[members, sl].T, dtype=np.float64) / 1000
    b = np.maximum(b, 0.0)
    remaining = np.clip(f, 0.0, b) * (STANDARD.eligible_share * active[members])
    return b, remaining, room[members]


def dense_schedule(base, remaining, room, plan, minimum):
    origin, fraction, hour, cols, mapping = plan
    # Negative roundoff must never enter the zero-capacity sentinel.
    if isinstance(base, np.ndarray):
        base = np.maximum(base, 0.0)
        remaining = np.clip(remaining, 0.0, base)
    else:
        base = base.clamp_min(0)
        remaining = minimum(remaining.clamp_min(0), base)
    used = minimum(remaining[origin], fraction[:, None] * room)
    outbound = used[cols[:, 0]]
    delivered = base[hour] - outbound
    for j in range(1, cols.shape[1], 2):
        delivered += used[cols[:, j + 1]] - used[cols[:, j]]
    # Materialize both household x tariff x hour outputs before the portfolio reduction.
    return delivered[mapping], outbound[mapping]


class MemorySample:
    def __enter__(self):
        self.stop = threading.Event()
        self.peak = 0

        def monitor():
            proc = psutil.Process()
            while not self.stop.is_set():
                self.peak = max(self.peak, proc.memory_info().rss)
                self.stop.wait(0.01)

        self.thread = threading.Thread(target=monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def to_gpu(arrays, events=None):
    import torch

    buffers = [torch.from_numpy(np.ascontiguousarray(a)).pin_memory() for a in arrays]
    if events:
        events[0].record()
    result = [b.to("cuda", non_blocking=True) for b in buffers]
    if events:
        events[1].record()
    return result


def process_size(data, n, use_cuda, chunk):
    import torch

    meters, order, days = data[:4], data[4], data[5]
    roster = np.resize(order, n)
    records = []
    cold = warm = transfer_events = kernel_events = 0.0
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with MemorySample() as memory:
        for day, (date, sl, plan) in enumerate(days):
            arrays = day_inputs(meters, roster, sl)
            st = time.perf_counter()
            if use_cuda:
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                tensors = to_gpu((*arrays, *plan.indices), events[:2])
                torch.cuda.synchronize()
                b, remaining, room, *indices = tensors
            else:
                b, remaining, room = arrays
                indices = plan.indices
            cold += time.perf_counter() - st
            st = time.perf_counter()
            if use_cuda:
                events[2].record()
            total = None
            witness = (day * 317 + 7) % n
            for lo in range(0, n, chunk):
                hi = min(lo + chunk, n)
                delivered, moved = dense_schedule(
                    b[:, lo:hi],
                    remaining[:, lo:hi],
                    room[lo:hi],
                    indices,
                    torch.minimum if use_cuda else np.minimum,
                )
                if use_cuda:
                    pair = torch.stack([delivered.sum(-1), moved.sum(-1)])
                else:
                    pair = np.stack([delivered.sum(-1), moved.sum(-1)])
                if total is None:
                    total = pair
                else:
                    total += pair
                if lo <= witness < hi:
                    sample = [
                        v[..., witness - lo].clone()
                        if use_cuda
                        else v[..., witness - lo].copy()
                        for v in (delivered, moved)
                    ]
                del delivered, moved
            if use_cuda:
                events[3].record()
                torch.cuda.synchronize()
                transfer_events += events[0].elapsed_time(events[1]) / 1000
                kernel_events += events[2].elapsed_time(events[3]) / 1000
            warm += time.perf_counter() - st
            if use_cuda:
                total = total.cpu().numpy()
                sample = [v.cpu().numpy() for v in sample]
            h = plan.prices.shape[1]
            peak = total[0].max(axis=1)
            best = np.flatnonzero(peak <= peak.min() + 1e-8)[0]
            records.append(
                pd.DataFrame(
                    dict(
                        homes=n,
                        date=date,
                        candidate=np.repeat(np.arange(CANDIDATES), h),
                        hour=np.tile(np.arange(h), CANDIDATES),
                        delivered_kwh=total[0].ravel(),
                        outbound_kwh=total[1].ravel(),
                        witness_row=roster[witness],
                        witness_kwh=sample[0].ravel(),
                        witness_outbound_kwh=sample[1].ravel(),
                        selected_candidate=best,
                    )
                )
            )
    wall = time.perf_counter() - start
    schedules = n * CANDIDATES * len(days)
    rows = n * CANDIDATES * sum(p.prices.shape[1] for _, _, p in days)
    stats = dict(
        workload="tariff_optimization",
        engine="cuda_tensor_engine" if use_cuda else "numpy_cpu",
        homes=n,
        query="daily_tariff_grid",
        rows=rows,
        schedules=schedules,
        days=len(days),
        candidates=CANDIDATES,
        cold_seconds=wall,
        warm_seconds=warm,
        cold_transfer_seconds=transfer_events,
        warm_kernel_seconds=kernel_events if use_cuda else warm,
        host_pinning_and_upload_seconds=cold if use_cuda else 0.0,
        h2d_event_seconds=transfer_events,
        household_batch=chunk,
        version=str(torch.__version__) if use_cuda else np.__version__,
        device=torch.cuda.get_device_name() if use_cuda else platform.machine(),
        rows_per_second=rows / warm,
        schedules_per_second=schedules / warm,
        peak_rss_mib=memory.peak / 2**20,
        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if use_cuda else 0.0,
    )
    return stats, pd.concat(records, ignore_index=True)


def run_tariffs(out, engines=("numpy_cpu", "cuda_tensor_engine"), chunk=1536):
    import torch

    data = inputs()
    out.mkdir(parents=True, exist_ok=True)
    for engine in engines:
        use_cuda = engine == "cuda_tensor_engine"
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to measure tariff GPU throughput.")
        first_day = data[5][0]
        arrays = day_inputs(data[:4], data[4][:16], first_day[1])
        plan = first_day[2].indices
        if use_cuda:
            b, f, r, *plan = to_gpu((*arrays, *plan))
            dense_schedule(b, f, r, plan, torch.minimum)
            torch.cuda.synchronize()
        else:
            dense_schedule(*arrays, plan, np.minimum)
        stats = []
        for n in SIZES:
            row, frame = process_size(data, n, use_cuda, chunk)
            stats.append(row)
            frame.to_parquet(
                out / f"tariff_{engine}_{n}.parquet", compression="zstd", index=False
            )
            print(
                f"{engine}: {n:,} homes, {row['schedules_per_second']:,.0f} schedules/s, {row['cold_seconds']:.2f}s wall",
                flush=True,
            )
        pd.DataFrame(stats).to_csv(out / f"tariff_{engine}.csv", index=False)


CHECK_ENGINES = ("numpy_cpu", "cuda_tensor_engine")
MEASURED = ("delivered_kwh", "outbound_kwh", "witness_kwh", "witness_outbound_kwh")


def _tariff_reference():
    """Recompute the common inputs once per invocation, without persistent caching."""
    verify_schedule_lp()
    base, flex, active, room, order, days = inputs()
    nrows = sum(plan.prices.size for _, _, plan in days)
    if (
        nrows != CANDIDATES * 4417
        or len(order) != 12854
        or len(np.unique(order)) != len(order)
    ):
        raise ValueError("Incomplete cohort or 184-day price grid")
    truth = np.empty((len(SIZES), nrows, len(MEASURED)), dtype=np.float64)
    scopes = []

    def sums_by_size(values):
        # Each roster is a prefix of the original ordering, cycled for 50,000 homes.
        city = values.sum(axis=-1)
        return np.stack(
            [
                (n // len(order)) * city + values[..., : n % len(order)].sum(axis=-1)
                for n in SIZES
            ]
        )

    offset = 0
    for day, (date, sl, plan) in enumerate(days):
        rates = plan.prices
        candidates, hours = rates.shape
        if candidates != CANDIDATES or hours not in (24, 25):
            raise ValueError(f"Invalid rate matrix for {date}")
        span = slice(offset, offset + rates.size)
        offset = span.stop
        b, remaining, cap = day_inputs((base, flex, active, room), order, sl)
        baseline = sums_by_size(b)
        inbound = np.zeros((len(SIZES), candidates, hours))
        moved = np.zeros_like(inbound)
        distance, allowed, divisor = geometry(hours, STANDARD.window)
        # Independent of compile_plan and dense_schedule. For a sorted destination list,
        # the cumulative discharge is sum_i min(eligible_i, headroom_i * total_fraction).
        for origin in range(hours):
            gain = (
                rates[:, origin, None]
                - rates
                - STANDARD.inconvenience * distance[origin]
            )
            possible = allowed[origin] & (gain > 1e-12)
            rank = np.argsort(np.where(possible, -gain, np.inf), axis=1, kind="stable")
            shares = np.take_along_axis(possible / divisor, rank, axis=1)
            boundaries = np.column_stack((np.zeros(candidates), shares.cumsum(axis=1)))
            fractions, inverse = np.unique(boundaries, return_inverse=True)
            used = sums_by_size(np.minimum(remaining[origin], fractions[:, None] * cap))
            arc_flow = np.diff(used[:, inverse.reshape(boundaries.shape)], axis=-1)
            inbound += np.take_along_axis(
                arc_flow, np.argsort(rank, axis=1)[None, ...], axis=2
            )
            moved[:, :, origin] = used[:, inverse.reshape(boundaries.shape)[:, -1]]
        delivered = baseline[:, None, :] + inbound - moved
        np.testing.assert_allclose(
            delivered.sum(axis=2),
            np.broadcast_to(baseline.sum(axis=1)[:, None], delivered.shape[:2]),
            atol=TOL,
            rtol=0,
        )
        truth[:, span, 0] = delivered.reshape(len(SIZES), -1)
        truth[:, span, 1] = moved.reshape(len(SIZES), -1)
        peak = delivered.max(axis=2)
        best = np.argmax(peak <= peak.min(axis=1, keepdims=True) + 1e-8, axis=1)
        witnesses = order[np.array([(day * 317 + 7) % n % len(order) for n in SIZES])]
        hourly = truth[:, span].reshape(len(SIZES), candidates, hours, len(MEASURED))
        home_base, home_flex = base[witnesses, sl] / 1000, flex[witnesses, sl] / 1000
        for candidate, prices in enumerate(rates):
            sent, outbound = schedule(
                home_base, home_flex, prices, active[witnesses], room[witnesses]
            )
            hourly[:, candidate, :, 2] = sent
            hourly[:, candidate, :, 3] = outbound
        witnesses.flags.writeable = best.flags.writeable = False
        scopes.append((date, span, hours, witnesses, best))

    truth.flags.writeable = False
    return truth, tuple(scopes)


def check_tariff_runs(paths):
    """Check every engine and ledger against one immutable reference in memory."""
    paths = tuple(Path(path).resolve() for path in paths)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Choose distinct benchmark directories")
    truth, scopes = _tariff_reference()
    return [_check_tariff_tables(path, truth, scopes) for path in paths]


def check_tariffs(out):
    """Rebuild all candidate responses and check a single hardware run."""
    return check_tariff_runs([out])[0]


def _check_tariff_tables(out, truth, scopes):
    nrows = truth.shape[1]
    stats = []
    max_reference = np.zeros(4)
    max_between = np.zeros(4)
    for i, n in enumerate(SIZES):
        cpu_values = None
        for engine in CHECK_ENGINES:
            frame = pd.read_parquet(out / f"tariff_{engine}_{n}.parquet")
            if len(frame) != nrows or not frame.homes.eq(n).all():
                raise ValueError(f"Incomplete tariff panel for {engine}/{n}")
            for col in (
                "homes",
                "candidate",
                "hour",
                "witness_row",
                "selected_candidate",
            ):
                if not pd.api.types.is_integer_dtype(frame[col].dtype):
                    raise ValueError(f"Expected integer key {col} for {engine}/{n}")
            if any(frame[col].dtype != np.dtype("float64") for col in MEASURED):
                raise ValueError(f"Missing double-precision schedule for {engine}/{n}")
            values = frame[list(MEASURED)].to_numpy()
            if not np.isfinite(values).all() or np.any(values < -TOL):
                raise ValueError(f"Invalid schedule quantities for {engine}/{n}")
            for date, span, hours, witnesses, best in scopes:
                section = frame.iloc[span]
                if (
                    not section.date.eq(date).all()
                    or not section.witness_row.eq(witnesses[i]).all()
                    or not section.selected_candidate.eq(best[i]).all()
                ):
                    raise ValueError(
                        f"Wrong witness, delivery day or minimum-peak candidate for {engine}/{n}/{date}"
                    )
                np.testing.assert_array_equal(
                    section.candidate, np.repeat(np.arange(CANDIDATES), hours)
                )
                np.testing.assert_array_equal(
                    section.hour, np.tile(np.arange(hours), CANDIDATES)
                )
            np.testing.assert_allclose(values, truth[i], atol=TOL, rtol=0)
            max_reference = np.maximum(
                max_reference, np.abs(values - truth[i]).max(axis=0)
            )
            if cpu_values is None:
                cpu_values = values
            else:
                np.testing.assert_allclose(values, cpu_values, atol=TOL, rtol=0)
                max_between = np.maximum(
                    max_between, np.abs(values - cpu_values).max(axis=0)
                )
    for engine in CHECK_ENGINES:
        frame = pd.read_csv(out / f"tariff_{engine}.csv")
        np.testing.assert_array_equal(np.sort(frame.homes), SIZES)
        if (
            not frame.engine.eq(engine).all()
            or not frame.workload.eq("tariff_optimization").all()
            or not frame["query"].eq("daily_tariff_grid").all()
            or not frame.candidates.eq(CANDIDATES).all()
            or not frame.days.eq(len(scopes)).all()
        ):
            raise ValueError(f"Wrong timing coverage for {engine}")
        np.testing.assert_array_equal(
            frame.schedules, frame.homes * CANDIDATES * len(scopes)
        )
        np.testing.assert_array_equal(frame.rows, frame.homes * nrows)
        positive = [
            "warm_seconds",
            "warm_kernel_seconds",
            "cold_seconds",
            "peak_rss_mib",
        ]
        if engine == "cuda_tensor_engine":
            positive += ["cold_transfer_seconds", "peak_vram_mib"]
        if (
            not np.isfinite(frame[positive]).all().all()
            or not (frame[positive] > 0).all().all()
        ):
            raise ValueError(f"Invalid measured resource or timing for {engine}")
        np.testing.assert_allclose(
            frame.schedules_per_second, frame.schedules / frame.warm_seconds, rtol=1e-11
        )
        np.testing.assert_allclose(
            frame.rows_per_second, frame.rows / frame.warm_seconds, rtol=1e-11
        )
        stats.append(frame)
    print(
        f"{out.name}: checked all {CANDIDATES * len(scopes):,} daily candidate tariffs across {len(SIZES)} roster sizes. "
        f"Max absolute portfolio/witness discrepancy between CPU and CUDA "
        f"{max_between[:2].max():.6g}/{max_between[2:].max():.6g} kWh. "
        f"Max absolute error against independent portfolio/canonical individual schedules "
        f"{max_reference[:2].max():.6g}/{max_reference[2:].max():.6g} kWh.",
        flush=True,
    )
    return pd.concat(stats, ignore_index=True)
