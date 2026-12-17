"""Perturb weather after the posting deadline and replay 16:00 forecast formation.

The control sees a drastically different 16:00–23:00 weather path, so it should
deliver a different load. Its 23:00 forecast and projected midnight state must
be exactly unchanged. Include the one 25-hour New York delivery day.
"""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from midnight import (
    BASE,
    DTYPE,
    TZ,
    actuator_coefficients,
    meter_panel,
    operational_market,
    realized_thermal_day,
)


@torch.no_grad()
def check(scenario):
    panel = meter_panel(scenario)
    p = actuator_coefficients(panel.thermal, torch.device("cpu"))
    old = pd.read_parquet(BASE / scenario / "posts.parquet")
    old = old[old.policy == "joint_ramp"].set_index("timestamp_utc")
    market = operational_market().loc[old.index]
    records = []
    for day in ["2018-07-01", "2018-11-04", "2018-12-24"]:
        sub = market[market.index.tz_convert(TZ).strftime("%Y-%m-%d") == day]
        idx = sub.index
        snapshot = np.flatnonzero(idx.tz_convert(TZ).hour == 16).item()
        assert len(idx) == snapshot + 8

        def pack(a):
            return torch.tensor(a.to_numpy(), dtype=DTYPE)

        f = pack(sub.forecast_temp_c)
        r = pack(old.loc[idx].rate)
        x = pack(sub.temp_c)
        changed = x.clone()
        changed[snapshot:] += 5
        state = (p.new_zeros(p.size(1)), p.new_zeros(p.size(1)))

        def step(temp):
            return realized_thermal_day(
                p, state, f, r, panel.sign, actual=temp, flat=False, snapshot=snapshot
            )

        original = step(x)
        perturbed = step(changed)
        for a, b in zip((*original[4], original[5]), (*perturbed[4], perturbed[5])):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        diff = float((original[1] - perturbed[1]).abs().sum())
        assert diff > 0
        records.append(
            dict(
                scenario=scenario,
                day=day,
                homes=p.size(1),
                hours=len(idx),
                forecast_difference_kw=0,
                projected_state_max_difference_c=0,
                changed_realized_hvac_abs_kwh=diff,
            )
        )
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    rows = check("cooling") + check("upgrade12")
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print("All six 16:00 deadline tests passed across both equipment cases.")
