"""Time a fixed, balanced subset of existing Qwen gate questions on one local backend."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence import MODEL, MODEL_SHA, ROOT, LocalSelector, answer, build_cards
from .evidence_retrieval import Retriever


def benchmark(device):
    if device == "cpu":
        # Apply before the first import of the native library in this process.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import llama_cpp

    fixture = ROOT / "data/evaluation/evidence_followup_audit.csv"
    questions = pd.read_csv(fixture)
    positive = questions[questions.expected.ne("abstain")].head(4)
    negative = questions[questions.expected.eq("abstain")].head(4)
    batch = [row for pair in zip(positive.itertuples(index=False), negative.itertuples(index=False))
             for row in pair]
    frozen = pd.read_csv(ROOT / "outputs/evidence/questions.csv")
    reference = frozen.query("mode == 'hybrid_qwen_gate' and suite == 'followup'").set_index("question")

    engine = Retriever(build_cards(), mode="hybrid", floor=0)
    start = time.perf_counter()
    model = LocalSelector(MODEL, device, gate_only=True)
    loaded = time.perf_counter()
    answer("How many runs were performed on smartphones?", engine, model)
    warmup = time.perf_counter() - loaded
    records = []
    for trial in (1, 2):
        for item in batch:
            start_query = time.perf_counter()
            result = answer(item.question, engine, model)
            seconds = time.perf_counter() - start_query
            card = result["evidence"]["id"] if result["evidence"] else "abstain"
            records.append(dict(trial=trial, question=item.question, expected=item.expected, returned=card,
                                reference_id=reference.loc[item.question, "returned"], seconds=seconds))
    return dict(
        device=device, selector_device=model.device, llama_cpp_python=llama_cpp.__version__,
        python=sys.version.split()[0], architecture=platform.machine(), threads=4, n_ctx=1536,
        model=MODEL.name, model_sha256=MODEL_SHA, fixture=fixture.name,
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        verified_model_load_seconds=loaded-start, warmup_seconds=warmup,
        median_seconds=statistics.median(row["seconds"] for row in records),
        matching_reference=sum(row["returned"] == row["reference_id"] for row in records),
        correct=sum(row["returned"] == row["expected"] for row in records), records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("output", type=Path, help="Destination JSON for this backend's observations")
    args = parser.parse_args()
    result = benchmark(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(f"{args.device}: median {1000*result['median_seconds']:.1f} ms, "
          f"{result['matching_reference']}/{len(result['records'])} frozen CPU answer IDs reproduced")


if __name__ == "__main__":
    main()
