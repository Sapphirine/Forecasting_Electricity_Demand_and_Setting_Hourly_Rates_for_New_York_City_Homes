"""Use only prior delivery under each posted tariff for lags and weekly refits.

The untreated signal is a controlled benchmark. The feedback test deliberately
feeds the supplier's own deliveries back as a proxy for the next baseline.
The supplier cannot identify counterfactual appliance requests from its meter.
The evaluator can still simulate them and score energy and bill outcomes.
"""

import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import forecast as fc, pricing
from .balanced_tariff import candidates, choose, DEFER, LAMBDA
from .inference import paired
from .market_clock import TZ
from .nested_orders import DEST, SIZES
from .nested_retail import panel_inputs
from .order_controls import TARGET, inputs


class Supplier:
    def __init__(self, before, estimator, arm):
        self.arm = arm
        self.estimator = estimator
        self.data = before.copy()
        self.fit_end = None
        self.fits = 0
        self.test = before.index >= fc.TEST
        if before.loc[self.test, TARGET].notna().any():
            raise ValueError("Received post-intervention meters before replay")

    def receive(self, times, load):
        if self.data.loc[times, TARGET].notna().any() or not (times >= fc.TEST).all():
            raise ValueError("Cannot replace a past meter")
        self.data.loc[times, TARGET] = load

    def issue(self, times, fit_end, gate):
        # Every load and actual temperature feature is delayed at least 48
        # physical hours. Mask observations at equality as well as after it.
        if not (
            times.max() - pd.Timedelta(hours=47) < gate
            and fit_end < gate
            and times.min() > gate
            and (self.data.loc[times, "decision_utc"] == gate).all()
        ):
            raise ValueError("Mismatched issue clock")
        if fit_end != self.fit_end:
            if self.fit_end is not None and self.fit_end >= fit_end:
                raise ValueError("Refit dates must increase")
            history = self.data[self.data.index < fit_end]
            if history[TARGET].isna().any():
                raise ValueError("Missing historical meter")
            X = fc.features(history, TARGET, self.arm).dropna()
            self.estimator.fit(X, history.loc[X.index, TARGET])
            self.fit_end = fit_end
            self.fits += 1
        recent = self.data.loc[
            times.min() - pd.Timedelta(hours=168) : times.max()
        ].copy()
        unavailable = recent.interval_end_utc >= gate
        recent.loc[unavailable, [TARGET, "temp_c", "dewpoint_c"]] = np.nan
        design = fc.features(recent, TARGET, self.arm).loc[times]
        if not np.isfinite(design).all().all():
            raise ValueError("Late information reached the lag design")
        return self.estimator.predict(design).clip(0)


def rates(policy, q, da, hours, weekend, fit, active):
    if policy == "screen":
        # The two signals are identical within an arm. Evaluate the same
        # calibrated price grid for each permit-to-advance counterfactual.
        cfg, shares, room, spreads, _, _ = fit
        slots = hours + int(weekend) * 24
        b, w = (np.column_stack([shares[k][col] for k in slots]) * q for col in (0, 1))
        selected = pricing.choose_tariffs(
            q, da, da + spreads[hours], b, w, active, room, cfg, LAMBDA, estimate=q
        )["optimized"]
        return selected[0], pricing.STANDARD
    if policy == "balanced":
        options = candidates(q, q, da, hours, weekend, fit, active)
        return options[choose(options, LAMBDA)]["price"], DEFER
    raise ValueError("Unknown pricing rule")


def generate(n, folder):
    forecasts, market, ids, base, wet, fit, active = panel_inputs(n, folder)
    cfg, _, room, _, _, _ = fit
    frame = inputs()
    pd.testing.assert_index_equal(market.index, frame.index)
    before = frame.index < fc.TEST
    frame[TARGET] = np.nan
    frame.loc[before, TARGET] = base[:, before].sum(axis=0, dtype=np.int64) / 1000
    frame = frame.drop(columns=["da_usd_mwh", "rt_usd_mwh", "zone_load_mw"])
    settings = pd.read_csv(folder / "tuning.csv").query("selected").set_index("arm")
    records, invoices = [], []
    for family in ("screen", "balanced"):
        for key, arm in (("H", "no_weather"), ("W", "weather")):
            spec = settings.loc[arm]
            supplier = Supplier(frame, fc.model(spec.family, int(spec.parameter)), arm)
            for day, part in forecasts.groupby(
                forecasts.index.tz_convert(TZ).tz_localize(None).normalize()
            ):
                ix = part.index
                (gate,) = part.decision_utc.unique()
                (cutoff,) = part.fit_history_end_utc.unique()
                q = supplier.issue(ix, cutoff, gate)
                da = market.loc[ix, "da_usd_mwh"].to_numpy() / 1000
                post, response = rates(
                    family,
                    q,
                    da,
                    ix.tz_convert(TZ).hour.to_numpy(),
                    day.dayofweek >= 5,
                    fit,
                    active,
                )
                # The forecast and posted price vector are final before accessing delivery.
                take = market.index.get_indexer(ix)
                b, w = base[:, take] / 1000, wet[:, take] / 1000
                total = b.sum(axis=0)
                actual, moved = pricing.schedule(b, w, post, active, room, response)
                delivered = actual.sum(axis=0)
                supplier.receive(ix, delivered)
                rt = market.loc[ix, "rt_usd_mwh"].to_numpy() / 1000
                records.append(
                    pd.DataFrame(
                        dict(
                            family=family,
                            arm=key,
                            timestamp_utc=ix,
                            decision_utc=gate,
                            fit_end_utc=cutoff,
                            untreated_order=part[arm + "_kwh"].to_numpy(),
                            q_kwh=q,
                            rate=post,
                            actual_kwh=total,
                            delivered_kwh=delivered,
                            da_usd_mwh=1000 * da,
                            rt_usd_mwh=1000 * rt,
                            moved_kwh=moved.sum(axis=0),
                            cost_usd=da * q + rt * (delivered - q),
                            gross_usd=delivered * post,
                        )
                    )
                )
                invoices.append(
                    pd.DataFrame(
                        dict(
                            family=family,
                            arm=key,
                            date=day,
                            home=ids,
                            ref=cfg["flat"] * b.sum(axis=1),
                            gross=actual @ post,
                        )
                    )
                )
            if supplier.fits != 27:
                raise ValueError("Expected 27 Sunday refits")
            print(n, family, key, "weekly refits", supplier.fits, flush=True)
    x = pd.concat(invoices, ignore_index=True)
    bills = x.groupby(
        ["family", "arm", x.date.dt.strftime("%Y-%m").rename("month"), "home"]
    )[["ref", "gross"]].sum()
    bills["net"] = np.minimum(bills.gross, 1.02 * bills.ref)
    return pd.concat(records, ignore_index=True), bills.reset_index()


def tables(h, bills, n):
    if (
        len(h) != 4 * 4417
        or len(bills) != 4 * n * 6
        or h.duplicated(["family", "arm", "timestamp_utc"]).any()
        or bills.duplicated(["family", "arm", "home", "month"]).any()
    ):
        raise ValueError("Incomplete delivered history")
    np.testing.assert_allclose(
        h.cost_usd,
        (h.q_kwh * h.da_usd_mwh + (h.delivered_kwh - h.q_kwh) * h.rt_usd_mwh) / 1000,
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        bills.net, np.minimum(bills.gross, 1.02 * bills.ref), atol=1e-8, rtol=0
    )
    rows, daily = [], {}
    for (family, arm), frame in h.groupby(["family", "arm"]):
        day = frame.timestamp_utc.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
        first_two = day < "2018-07-03"
        np.testing.assert_allclose(
            frame.q_kwh[first_two], frame.untreated_order[first_two], atol=1e-7, rtol=0
        )
        if not (
            (frame.decision_utc > frame.fit_end_utc).all()
            and frame.fit_end_utc.nunique() == 27
            and len(day.unique()) == 184
        ):
            raise ValueError("Incorrect history window")
        g = frame.groupby(day)
        np.testing.assert_allclose(
            g.actual_kwh.sum(), g.delivered_kwh.sum(), atol=1e-6, rtol=0
        )
        invoice = bills[(bills.family == family) & (bills.arm == arm)]
        np.testing.assert_allclose(
            invoice.gross.sum(), frame.gross_usd.sum(), atol=1e-6, rtol=0
        )
        rows.append(
            dict(
                family=family,
                arm=arm,
                homes=n,
                mae_delivered_kwh=(frame.q_kwh - frame.delivered_kwh).abs().mean(),
                mae_baseline_kwh=(frame.q_kwh - frame.actual_kwh).abs().mean(),
                mean_order_change_kwh=(frame.q_kwh - frame.untreated_order)
                .abs()
                .mean(),
                avg_peak_cut_kw=(g.actual_kwh.max() - g.delivered_kwh.max()).mean(),
                cost_usd=frame.cost_usd.sum(),
                net_usd=invoice.net.sum(),
                margin_usd=invoice.net.sum() - frame.cost_usd.sum(),
            )
        )
        daily[family, arm] = g.cost_usd.sum()
    deltas = pd.DataFrame(
        {f + "_gain_usd": daily[f, "H"] - daily[f, "W"] for f in ("screen", "balanced")}
    )
    return pd.DataFrame(rows), paired(deltas, "feedback_" + str(n))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--homes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--write", action="store_true")
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for n in args.homes:
            folder = DEST / str(n)
            dest = folder / "feedback"
            if args.write:
                dest.mkdir(exist_ok=True)
            if args.write or args.refit:
                generated = generate(n, folder)
            data = []
            for i, name in enumerate(("hourly", "bills")):
                filename = dest / (name + ".parquet")
                if args.write:
                    generated[i].to_parquet(filename, compression="zstd", index=False)
                data.append(pd.read_parquet(filename))
                if args.refit or args.write:
                    pd.testing.assert_frame_equal(
                        generated[i], data[-1], atol=1e-7, rtol=0
                    )
            for name, frame in zip(
                ("summary", "intervals"), tables(*data, n), strict=True
            ):
                path = dest / (name + ".csv")
                if args.write:
                    frame.to_csv(path, index=False)
                pd.testing.assert_frame_equal(
                    frame, pd.read_csv(path), atol=1e-7, rtol=0
                )
                if name == "summary":
                    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
