"""Measure how well stratified samples recover the load curve of the 12,854 modeled dwellings."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .citywide import ROOT, read_inputs
from .citywide_inputs import INPUT, TEST
from .ingest import HOURS

OUT = ROOT / "outputs/housing_sampling"
SIZES = (100, 500, 1000)
SEED = 6893


def joint_bands(homes):
    # Use only attributes observed before the test. The fixed ID breaks ties in pre-July demand.
    sorted_homes = homes.sort_index()
    ranks = sorted_homes.groupby("county").development_baseline_wh.rank(method="first")
    bins = ranks.groupby(sorted_homes.county).transform(
        lambda s: pd.qcut(s, 5, labels=False)
    )
    return (bins + 1).astype(int).reindex(homes.index)


def strata_designs(homes):
    joint = homes.county + "/" + joint_bands(homes).astype(str)
    return {
        "uniform": [np.arange(len(homes))],
        "borough": list(homes.groupby("county", sort=True).indices.values()),
        "borough_and_preperiod_quintile": list(
            homes.groupby(joint, sort=True).indices.values()
        ),
    }


def sample_counts(strata, size, total):
    exact = np.array([len(s) for s in strata]) * size / total
    counts = np.floor(exact).astype(int)
    largest = np.argsort(-(exact - counts), kind="stable")
    counts[largest[: size - counts.sum()]] += 1
    if min(counts) == 0 or counts.sum() != size:
        raise ValueError("The sample must represent every stratum")
    return counts


def survey_rows(homes, draws):
    designs = strata_designs(homes)
    counts = {
        (name, n): sample_counts(strata, n, len(homes))
        for name, strata in designs.items()
        for n in SIZES
    }
    rng = np.random.default_rng(SEED)
    keys, rows, cols, values = [], [], [], []
    for replicate in range(draws):
        priorities = rng.random(len(homes))
        for name, strata in designs.items():
            ordered = [s[np.argsort(priorities[s])] for s in strata]
            for n in SIZES:
                for group, take in zip(ordered, counts[name, n]):
                    chosen = group[:take]
                    rows.extend([len(keys)] * take)
                    cols.extend(chosen)
                    values.extend([len(group) / (len(homes) * take)] * take)
                keys.append((replicate, name, n))
    weights = csr_matrix((values, (rows, cols)), shape=(len(keys), len(homes)))
    np.testing.assert_allclose(np.asarray(weights.sum(axis=1)), 1, rtol=0, atol=1e-12)
    return pd.DataFrame(keys, columns=["draw", "design", "homes"]), weights


def estimates(weights, profile_wh, device):
    """Matrix rows are design-weighted samples. The CPU implementation uses the sparse weights."""
    if device == "cpu":
        return weights @ profile_wh
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        data = torch.tensor(profile_wh, dtype=torch.float32, device=device)
        curves = []
        for i in range(0, weights.shape[0], 64):
            w = torch.tensor(
                weights[i : i + 64].toarray(), dtype=torch.float32, device=device
            )
            curves.append((w @ data).cpu().numpy())
        return np.concatenate(curves)


def score(curves, truth):
    return pd.DataFrame(
        {
            "hourly_mae_w_per_home": np.abs(curves - truth).mean(axis=1),
            "abs_period_peak_error_w_per_home": np.abs(
                curves.max(axis=1) - truth.max()
            ),
            "mean_bias_w_per_home": (curves - truth).mean(axis=1),
        }
    )


def representative(homes):
    """Create a stable roster entirely from pre-evaluation characteristics and IDs."""
    spec = json.loads((INPUT / "sampling_design.json").read_text())
    bands = joint_bands(homes)
    strata = strata_designs(homes)["borough_and_preperiod_quintile"]
    takes = sample_counts(strata, spec["size"], len(homes))

    def priority(pos):
        key = spec["rank_salt"] + str(homes.index[pos])
        return hashlib.sha256(key.encode()).digest()

    rows = []
    for group, take in zip(strata, takes):
        for pos in sorted(group, key=priority)[:take]:
            rows.append(
                dict(
                    household_id=homes.index[pos],
                    county=homes.county.iloc[pos],
                    preperiod_quintile=bands.iloc[pos],
                    population_in_stratum=len(group),
                    sample_in_stratum=take,
                    expansion_weight=len(group) / take,
                    mean_weight=len(group) / (take * len(homes)),
                )
            )
    roster = pd.DataFrame(rows)
    if roster.household_id.nunique() != spec["size"]:
        raise ValueError("Duplicate or missing household in the fixed cohort")
    np.testing.assert_allclose(roster.mean_weight.sum(), 1, atol=1e-12)
    return roster


def representative_profiles(homes, loads, roster):
    positions = homes.index.get_indexer(roster.household_id)
    curves = pd.DataFrame(
        {
            "timestamp_utc": HOURS[HOURS >= TEST],
            "population_w_per_home": loads.mean(axis=0),
            "representative_w_per_home": np.average(
                loads[positions], axis=0, weights=roster.mean_weight
            ),
            "original_100_w_per_home": loads[homes.prior_use.eq("primary100")].mean(
                axis=0
            ),
        }
    )
    return curves


def summarize(records):
    return (
        records.groupby(["design", "homes"], sort=False)
        .agg(
            mean_hourly_mae_w=("hourly_mae_w_per_home", "mean"),
            p90_hourly_mae_w=("hourly_mae_w_per_home", lambda x: x.quantile(0.90)),
            mean_abs_peak_error_w=("abs_period_peak_error_w_per_home", "mean"),
            p90_abs_peak_error_w=(
                "abs_period_peak_error_w_per_home",
                lambda x: x.quantile(0.90),
            ),
        )
        .reset_index()
    )


def audit(out, homes, loads):
    info = json.loads((out / "run.json").read_text())
    records = pd.read_csv(out / "draws.csv")
    if info["population"] != len(homes) or info["hours"] != loads.shape[1]:
        raise ValueError("Sampling receipt does not match study population or hours")
    draws = info["draws_per_design"]
    if (
        draws < 2
        or len(records) != draws * 3 * len(SIZES)
        or records.duplicated(["draw", "design", "homes"]).any()
    ):
        raise ValueError("Missing or repeated survey design and draw combinations")
    pd.testing.assert_frame_equal(summarize(records), pd.read_csv(out / "summary.csv"))
    keys, weights = survey_rows(homes, draws)
    pd.testing.assert_frame_equal(keys, records[list(keys)])
    use = keys.draw.isin([0, draws - 1]).to_numpy()
    first_last = score(weights[use] @ loads, loads.mean(axis=0))
    np.testing.assert_allclose(
        first_last, records.loc[use, list(first_last)], rtol=0, atol=0.01
    )
    roster = representative(homes)
    pd.testing.assert_frame_equal(roster, pd.read_csv(out / "representative_100.csv"))
    curves = representative_profiles(homes, loads, roster)
    pd.testing.assert_frame_equal(
        curves, pd.read_parquet(out / "representative_hourly.parquet")
    )
    for name, col in [
        ("representative_100", "representative_w_per_home"),
        ("original_100", "original_100_w_per_home"),
    ]:
        calculated = score(
            curves[[col]].to_numpy().T, curves.population_w_per_home.to_numpy()
        )
        np.testing.assert_allclose(
            calculated.iloc[0], [info[name][metric] for metric in calculated]
        )
    print(
        f"Reproduced fixed roster, weighted hourly estimates and CPU spot checks across {draws * 9} sampling portfolios."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("Use at least two draws")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    homes, loads, _, _ = read_inputs()
    if args.check:
        audit(args.output, homes, loads)
        return
    roster = representative(homes)
    hourly = representative_profiles(homes, loads, roster)
    truth = hourly.population_w_per_home.to_numpy()
    keys, weights = survey_rows(homes, args.draws)
    start = perf_counter()
    curves = estimates(weights, loads, args.device)
    elapsed = perf_counter() - start
    # Independently recompute every hour of the first and last draw of every design and size.
    check = keys.draw.isin([0, args.draws - 1]).to_numpy()
    parity = np.max(np.abs(curves[check] - weights[check] @ loads))
    if parity > 0.01:
        raise ValueError(
            f"Weighted means differ from CPU double precision by {parity} W/home"
        )
    records = pd.concat([keys, score(curves, truth)], axis=1)
    summary = summarize(records)
    primary = score(hourly[["original_100_w_per_home"]].to_numpy().T, truth)
    fixed = score(hourly[["representative_w_per_home"]].to_numpy().T, truth)
    args.output.mkdir(parents=True, exist_ok=True)
    roster.to_csv(args.output / "representative_100.csv", index=False)
    hourly.to_parquet(
        args.output / "representative_hourly.parquet", index=False, compression="zstd"
    )
    records.to_csv(args.output / "draws.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    info = dict(
        device=str(args.device),
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        torch_version=str(torch.__version__),
        seed=SEED,
        draws_per_design=args.draws,
        population=len(homes),
        hours=loads.shape[1],
        population_mean_w=truth.mean(),
        population_max_w=truth.max(),
        original_100=primary.iloc[0].to_dict(),
        representative_100=fixed.iloc[0].to_dict(),
        compute_seconds=elapsed,
        max_cpu_spotcheck_error_w=float(parity),
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
