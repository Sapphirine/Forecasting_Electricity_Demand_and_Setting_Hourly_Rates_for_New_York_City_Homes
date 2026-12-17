"""Pack compact EECS E6893 project inputs and baseline outputs for Colab Plus GPU experiments."""

import argparse
import gzip
import hashlib
import io
import sys
import json
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_TAR = ROOT / "build/colab_plus/e6893_colab_plus_bundle.tar.gz"
sys.path.insert(0, str(ROOT))
from scripts.release_manifest import (  # noqa: E402
    check_text,
    digest,
    inventory,
    local_file,
    permitted,
)

INCLUDE_PATHS = [
    "outputs/citywide_bilevel/validation.csv",
    "outputs/tariff_economics/portfolio_hourly.parquet",
    "outputs/citywide/refitted_predictions.parquet",
    "outputs/policy/parameters.json",
    "src",
    "data/processed/cohort.csv",
    "data/processed/context.parquet",
    "data/processed/households.parquet",
    "data/weather/day_ahead.parquet",
    "data/weather/day_ahead_jfk.parquet",
    "data/thermal",
    "data/multizone_nyiso",
    "data/forecast_upgrade/operator.parquet",
    "data/forecast_upgrade/airports.parquet",
    "data/multiyear/context.parquet",
    "data/electrification",
    "data/mfred",
    "data/losalamos",
    "data/losalamos_weather",
    "data/forecast_upgrade/context.parquet",
    "data/citywide",
    "data/evaluation/evidence_questions.csv",
    "data/evaluation/evidence_extension_test.csv",
    "data/evaluation/evidence_problem_studies.csv",
    "data/evaluation/evidence_followup_audit.csv",
    "data/evaluation/evidence_development.csv",
    "data/evaluation/evidence_live_development.csv",
    "data/evaluation/evidence_verifier_development.csv",
    "data/evaluation/evidence_live_test.csv",
    "data/evaluation/evidence_live_confirmation.csv",
    "outputs/forecast/predictions.parquet",
    "outputs/forecast/metrics.csv",
    "outputs/policy/summary.csv",
    "outputs/policy/hourly.parquet",
    "outputs/temporal/intervals.parquet",
    "outputs/temporal/metrics.csv",
    "outputs/hedging/frontier.csv",
    "outputs/mfred_refits/predictions.parquet",
    "outputs/mfred/predictions.parquet",
    "outputs/mfred/metrics.csv",
    "outputs/mfred_hierarchy/scaling_members.csv",
    "outputs/mfred_hierarchy/validation_base.parquet",
    "outputs/mfred_hierarchy/hierarchy_forecasts.parquet",
    "outputs/mfred_hierarchy/weather_predictions.parquet",
    "outputs/mfred/paired.csv",
    "outputs/mfred/selection.json",
    "outputs/losalamos_weather/metrics.csv",
    "outputs/purchase_contest/predictions.parquet",
    "outputs/purchase_contest/forecast_scores.csv",
    "outputs/purchase_contest/purchase_scores.csv",
    "outputs/residential_contest/predictions.parquet",
    "outputs/tariff_contest/choice.json",
    "outputs/tariff_contest/hourly.parquet",
    "outputs/citywide_tariff_contest/summary.csv",
    "outputs/domain_sensitivities/summary.csv",
    "outputs/dfl",
    "outputs/tsfm/losalamos_tsfm.csv",
    "outputs/tsfm/mfred_tsfm.csv",
    "outputs/tsfm/primary100_tsfm.csv",
    "outputs/tsfm/primary100_chronos2_predictions.parquet",
    "outputs/tsfm/primary100_chronos2.csv",
    "outputs/tsfm/zonej_tsfm.csv",
    "outputs/electrification",
    "outputs/thermal/exposure.csv",
    "outputs/evidence/cards.json",
    "outputs/evidence/housing/cards.json",
    "outputs/evidence/retrieval_summary.csv",
    "outputs/evidence/interactive/comparisons.csv",
    "requirements/chronos2.txt",
    "colab_plus/expF_gpu_system_scaling.py",
    "colab_plus/run_all_l4.py",
    "colab_plus/notebook_run.py",
    "colab_plus/EECS6893_Colab_Plus_GPU_Experiments.ipynb",
    "colab_plus/expA_chronos2_covariates.py",
    "colab_plus/expB_multizone_stgat.py",
    "colab_plus/expC_physical_2r2c_mpc.py",
    "colab_plus/expD_citywide_12854_bilevel.py",
    "colab_plus/expD_citywide_bilevel_stochastic.py",
    "colab_plus/expE_llm_reranker_verifier.py",
    "colab_plus/expE_bge_qwen7b_verifier.py",
]


MANIFEST = "bundle-sha256.txt"


def approved():
    """Expand the historical list only within the reviewed project inventory."""
    allowed = set(inventory("release-files"))
    selected = {}
    for scope in INCLUDE_PATHS:
        parts = {p for p in allowed if p.is_relative_to(scope) and p.suffix != ".onnx"}
        if not parts:
            raise ValueError(f"Missing approved Colab inputs for {scope}")
        for part in parts:
            selected[part.as_posix()] = local_file(part)
    for name in ("cards.json", "housing/cards.json"):
        for card in json.loads(selected["outputs/evidence/" + name].read_text()):
            for source in card["sources"]:
                path = permitted(source["path"])
                if path not in allowed:
                    raise ValueError(f"Missing approved evidence path {path}")
                file = local_file(path)
                if digest(file) != source["sha256"]:
                    raise ValueError(f"Stale current card {card['id']} for {path}")
                selected[path.as_posix()] = file
    return selected


def system_inputs(staging, partition_dir):
    from src.gpu_system_engines import reference, stage_city, subset_reference

    folder = (partition_dir or staging / "city").resolve()
    if partition_dir is None:
        stage_city(folder, annual=True)
    for month in range(1, 13):
        rel = f"month={month:02d}/part.parquet"
        yield "data/gpu_partitions/" + rel, local_file(rel, folder)
    for n in (100000, 250000):
        name = f"prefix_{n}.parquet"
        base = folder
        if not (folder / name).exists():
            base = staging
            subset_reference(reference("citywide12854").index, n).to_parquet(
                base / name
            )
        yield "data/gpu_partitions/" + name, local_file(name, base)


def record(name, size):
    info = tarfile.TarInfo(permitted(name).as_posix())
    info.size = size
    info.mode = 0o644
    return info


def write_bundle(path, files):
    """Make the bytes independent of modification times, users and root paths."""
    if MANIFEST in files or not files:
        raise ValueError("Expected only input files")
    expected = {}
    with (
        path.open("xb") as stream,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=6
        ) as gz,
        tarfile.open(fileobj=gz, mode="w|") as tf,
    ):
        for name, source in sorted(files.items()):
            if (
                not source.is_file()
                or source.is_symlink()
                or source.resolve() != source
            ):
                raise ValueError(f"Expected a local regular file for {name}")
            check_text(source)
            expected[name] = digest(source)
            with source.open("rb") as reader:
                tf.addfile(record(name, source.stat().st_size), reader)
        payload = "".join(f"{sha}  {n}\n" for n, sha in expected.items()).encode()
        tf.addfile(record(MANIFEST, len(payload)), io.BytesIO(payload))
    expected[MANIFEST] = hashlib.sha256(payload).hexdigest()
    return expected


def verify_bundle(path, expected):
    names = set()
    with tarfile.open(path, "r|gz") as tf:
        for info in tf:
            name = info.name
            if (
                not info.isfile()
                or name in names
                or name not in expected
                or info.uid
                or info.gid
                or info.mtime
            ):
                raise ValueError(f"Unexpected archive entry {name}")
            reader = tf.extractfile(info)
            if hashlib.file_digest(reader, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"Changed input {name}")
            names.add(name)
    if names != set(expected):
        raise ValueError("Missing experiment inputs")
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems",
        action="store_true",
        help="Include annual monthly Parquet inputs for experiment F",
    )
    parser.add_argument(
        "--partition-dir",
        type=Path,
        help="Reuse twelve staged month=*/part.parquet files",
    )
    parser.add_argument("--output", type=Path, default=OUT_TAR)
    args = parser.parse_args()
    target = args.output.absolute()
    if target.resolve() != target:
        parser.error("Output path uses a link or an unnormalized component")
    if target.exists() and target != OUT_TAR:
        parser.error("Choose an unused output filename")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp)
        files = approved()
        if args.systems or args.partition_dir:
            files.update(system_inputs(staging, args.partition_dir))
        packed = staging / target.name
        expected = write_bundle(packed, files)
        count = verify_bundle(packed, expected)
        packed.replace(target)
    print(
        f"Verified {count:,} experiment files in {target.name} ({target.stat().st_size / 2**20:.2f} MiB)."
    )
    print("Bundle SHA-256", digest(target))


if __name__ == "__main__":
    main()
