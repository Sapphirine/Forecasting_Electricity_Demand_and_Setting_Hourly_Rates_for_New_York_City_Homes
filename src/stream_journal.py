"""An append-only local NDJSON journal with indexed byte positions.

Fast recovery validates the two committed boundaries. A full offline audit
checks every consumed byte. The local producer and its files are trusted.
Event checks validate the modeled time domain, not sender identity.
"""

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .stream_events import unpack, epoch, TZ

SCHEMA = "NYC-hourly-Wh-2"
HOUR = 3600
MAX_LINE = 16 * 2**20


def fingerprint(path, config):
    return hashlib.sha256(
        json.dumps(
            [SCHEMA, path.name, config], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def digest(line):
    return hashlib.sha256(line).digest()


def read_record(reader, byte, length, expected):
    reader.seek(byte)
    data = reader.read(length)
    if digest(data) != expected or len(data) != length:
        raise ValueError("Journal prefix changed or truncated")
    return data


def validate_prefix(reader, db, *, full=False):
    saved, end = db.execute("SELECT next_offset,next_byte FROM checkpoint").fetchone()
    query = "SELECT pos,nbytes,sha FROM locations"
    rows = (
        db.execute(query + " ORDER BY offset")
        if full
        else db.execute(query + " WHERE offset IN (?,?)", (0, saved - 1))
    )
    position = count = 0
    for byte, n, sha in rows:
        if full and position != byte:
            raise ValueError("Gap in committed journal coverage")
        read_record(reader, byte, n, sha)
        position = byte + n
        count += 1
    if position != end or (full and count != saved):
        raise ValueError("Inconsistent checkpoint and byte index")
    return saved, end


@lru_cache(maxsize=16)
def limits(start, end):
    return epoch(pd.Timestamp(start + "-01", tz=TZ)), epoch(
        pd.Timestamp(end + "-01", tz=TZ) + pd.offsets.MonthBegin()
    )


@lru_cache(maxsize=32)
def day_hours(date):
    start = pd.Timestamp(date, tz=TZ)
    if start.strftime("%Y-%m-%d") != date:
        raise ValueError("Invalid plan date")
    stop = start + pd.DateOffset(days=1)
    prior = start.tz_localize(None) - pd.Timedelta(days=1)
    gates = [epoch((prior + pd.Timedelta(hours=h)).tz_localize(TZ)) for h in (4, 16)]
    return list(range(epoch(start), epoch(stop), HOUR)), gates


def validate(e, config):
    kind, arm, key, at, arrival, version = (
        e[k] for k in ("kind", "arm", "key", "at", "arrival", "rev")
    )
    low, high = limits(config["start"], config["end"])
    if (
        any(type(i) is not int for i in (at, arrival, version))
        or not 0 <= version < 2**31
        or at > arrival
        or at < low - 25 * HOUR
        or at > high + 3 * HOUR
        or arrival > high + 90 * 24 * HOUR
        or not isinstance(e["body"], dict)
        or not isinstance(e["tag"], str)
        or e["id"] != f"{kind}/{arm}/{key}/{version}"
    ):
        raise ValueError("Invalid event key or time")
    body = e["body"]
    if kind in ("purchase", "tariff", "meter"):
        if arm not in config["arms"]:
            raise ValueError("Unknown customer arm")
    elif arm != "":
        raise ValueError("Unexpected arm for shared event")
    if kind == "clock":
        if key != "end" or body or at != high + 3 * HOUR:
            raise ValueError("Only the final watermark is permitted")
    elif kind in ("meter", "rt_price"):
        if (
            type(key) is not int
            or not low <= key < high
            or key % HOUR
            or at != key + HOUR
        ):
            raise ValueError("Invalid delivery hour")
        if kind == "meter":
            base, load = unpack(body["base"]), unpack(body["load"])
            if (
                len(base) != len(config["ids"])
                or len(load) != len(base)
                or not np.isfinite(base).all()
                or not np.isfinite(load).all()
                or base.min() < 0
                or load.min() < 0
            ):
                raise ValueError("Invalid meter")
        elif type(body["price"]) not in (float, int) or not np.isfinite(float(body["price"])):
            raise ValueError("Invalid price")
    elif kind in ("purchase", "tariff"):
        hours, gates = day_hours(key)
        if (
            body["hours"] != hours
            or not low <= hours[0] < high
            or at != gates[int(kind == "tariff")]
        ):
            raise ValueError("Invalid civil decision clock")
        for label in ["q"] if kind == "purchase" else ["da", "rates"]:
            if any(type(value) not in (int,float) for value in body[label]):
                raise ValueError("Expected numeric plan values")
            x = np.asarray(body[label], dtype=float)
            if (
                x.shape != (len(hours),)
                or not np.isfinite(x).all()
                or (label != "da" and (x < 0).any())
            ):
                raise ValueError("Invalid hourly plan")
        if kind == "purchase":
            if arm == "weather":
                if not body["cycle"] + 6 * HOUR == body["available"] < at:
                    raise ValueError("Ineligible weather forecast")
            elif body["cycle"] is not None or body["available"] is not None:
                raise ValueError("Unexpected weather metadata")
    else:
        raise ValueError("Unknown event type")
