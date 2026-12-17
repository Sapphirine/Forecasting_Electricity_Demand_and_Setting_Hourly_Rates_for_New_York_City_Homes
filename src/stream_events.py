"""Build deterministic arrival-ordered event journals from the historical experiment."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .pricing import schedule
from .simulate import STANDARD, TZ, fit_pricing, load_scenarios, read_inputs


def pack(values):
    return base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode("ascii")


def unpack(value):
    return np.frombuffer(base64.b64decode(value, validate=True), dtype="<f8")


def epoch(stamp):
    return int(stamp.timestamp())


def event(kind, key, time, body, arm="", rev=1, delay=0, tag=""):
    return dict(
        kind=kind,
        key=key,
        at=time,
        arrival=time + delay,
        body=body,
        arm=arm,
        rev=rev,
        id=f"{kind}/{arm}/{key}/{rev}",
        tag=tag,
    )


def generate(root):
    base, flex, ctx, pred, _, local = read_inputs(root)
    config, _, room, _, _, vulnerable = fit_pricing(base, flex, ctx, local)
    participants = load_scenarios(base.columns, vulnerable)["standard"][0]
    saved = pd.read_parquet(root / "outputs/policy/hourly.parquet").query(
        "policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']"
    )
    events = []
    for date, day in saved.groupby("date"):
        for arm, records in day.groupby("forecast"):
            g = records.set_index("timestamp_utc").sort_index()
            targets = list(map(epoch, g.index))
            f = pred.loc[g.index]
            purchase = epoch(f.decision_utc.iloc[0])
            post = epoch(g.tariff_posted_utc.iloc[0])
            cycle = epoch(f.cycle_utc.iloc[0]) if arm == "weather" else None
            available = (
                epoch(f.assumed_available_utc.iloc[0]) if arm == "weather" else None
            )
            plan = dict(
                hours=targets,
                q=f[arm + "_kwh"].tolist(),
                cycle=cycle,
                available=available,
            )
            events.append(event("purchase", date, purchase, plan, arm))
            da = ctx.loc[g.index, "da_usd_mwh"].to_numpy()
            rates = g.rate_usd_kwh.to_numpy()
            events.append(
                event(
                    "tariff",
                    date,
                    post,
                    dict(hours=targets, da=da.tolist(), rates=rates.tolist()),
                    arm,
                )
            )
            b = base.loc[g.index].to_numpy().T
            eligible = flex.loc[g.index].to_numpy().T
            delivered, _ = schedule(b, eligible, rates, participants, room, STANDARD)
            # Raw meter events carry both the simulated delivered readings and
            # the modeled untreated reference needed to calculate flat bills.
            for i, t in enumerate(targets):
                events.append(
                    event(
                        "meter",
                        t,
                        t + 3600,
                        dict(base=pack(b[:, i]), load=pack(delivered[:, i])),
                        arm,
                        delay=60,
                    )
                )
        for t, rt in ctx.loc[g.index, "rt_usd_mwh"].items():
            h = epoch(t)
            events.append(
                event("rt_price", h, h + 3600, dict(price=float(rt)), delay=120)
            )
    final = max(x["at"] for x in events)
    events.append(event("clock", "end", final + 3 * 3600, {}))
    return events, dict(
        ids=list(map(int, base.columns)),
        flat=config["flat"],
        arms=["no_weather", "weather"],
        start="2018-07",
        end="2018-12",
        lateness_seconds=7200,
    )


def inject(events):
    # Last physical hour in July. Preliminary versions arrive on time; final
    # revisions appear after the July bill has already been materialized.
    t = epoch(pd.Timestamp("2018-07-31 23:00", tz=TZ))
    edited = []
    for e in events:
        if e["key"] == t and e["kind"] == "rt_price":
            edited.append(
                {
                    **e,
                    "body": {"price": e["body"]["price"] + 50.0},
                    "tag": "provisional_rt",
                }
            )
            edited.append(
                event(
                    "rt_price",
                    t,
                    e["at"],
                    e["body"],
                    rev=2,
                    delay=50 * 3600,
                    tag="final_rt",
                )
            )
            edited.append(
                event(
                    "rt_price",
                    t,
                    e["at"],
                    {"price": e["body"]["price"] + 101.0},
                    rev=0,
                    delay=53 * 3600,
                    tag="obsolete_rt",
                )
            )
        elif e["key"] == t and e["kind"] == "meter" and e["arm"] == "weather":
            bad = unpack(e["body"]["load"]).copy()
            bad[0] += 3.0
            edited.append(
                {
                    **e,
                    "body": {**e["body"], "load": pack(bad)},
                    "tag": "provisional_meter",
                }
            )
            update = event(
                "meter",
                t,
                e["at"],
                e["body"],
                e["arm"],
                rev=2,
                delay=28 * 3600,
                tag="final_meter",
            )
            edited.extend(
                [
                    update,
                    {
                        **update,
                        "arrival": update["arrival"] + 900,
                        "tag": "redelivered_meter",
                    },
                ]
            )
        elif e["key"] == t - 7200 and e["kind"] == "meter" and e["arm"] == "no_weather":
            edited.append(
                {**e, "arrival": e["at"] + 5400, "tag": "reordered_inside_watermark"}
            )
        else:
            edited.append(e)
    return edited


def write_journal(path, events):
    order = sorted(
        events,
        key=lambda e: (
            e["arrival"],
            e["at"],
            e["kind"],
            e["arm"],
            str(e["key"]),
            e["rev"],
        ),
    )
    with path.open("xb") as stream:
        for e in order:
            stream.write(
                (json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n").encode()
            )
    return len(order)


def prepare(root, work):
    work.mkdir(parents=True, exist_ok=True)
    if any(
        (work / name).exists()
        for name in (
            "config.json",
            "clean.ndjson",
            "faults.ndjson",
            "clean.sqlite",
            "faults.sqlite",
        )
    ):
        raise FileExistsError(
            "Use a fresh journal folder. Resume a checkpoint with consume."
        )
    events, config = generate(root)
    (work / "config.json").write_text(json.dumps(config, sort_keys=True))
    write_journal(work / "clean.ndjson", events)
    write_journal(work / "faults.ndjson", inject(events))
