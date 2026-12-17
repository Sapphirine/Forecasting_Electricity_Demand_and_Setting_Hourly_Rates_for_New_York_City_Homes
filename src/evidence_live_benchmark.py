"""Measure warm service decisions for the authored live audit with optional Qwen."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence import LocalSelector, MODEL, MODEL_SHA, answer
from .evidence_interactive import EVIDENCE, InteractiveSearch, LIVE_TEST, CONFIRMATION, OUT
from .evidence_retrieval import Retriever


def benchmark(out, qwen_device):
    bench = json.loads((EVIDENCE / "cards.json").read_text())
    house = json.loads((EVIDENCE / "housing/cards.json").read_text())
    old = Retriever(bench)
    live = InteractiveSearch(bench, house)
    systems = {"benchmark_only": lambda question: answer(question, old),
               "all_deployed": live.ask}
    fixtures = {"live_test": LIVE_TEST, "confirmation": CONFIRMATION}
    metadata = dict(machine=platform.machine(), fixture_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in fixtures.items()},
                    timing="Warm sequential queries after a separate supported prompt; excludes HTTP and model loading.")
    if qwen_device:
        start = perf_counter()
        selector = LocalSelector(MODEL, qwen_device)
        metadata.update(qwen_device=selector.device, verified_qwen_load_seconds=perf_counter()-start,
                        qwen_sha256=MODEL_SHA)
        qwen = InteractiveSearch(bench, house, selector=selector)
        systems["all_deployed_qwen"] = qwen.ask
    questions = pd.concat([pd.read_csv(p).assign(suite=k) for k,p in fixtures.items()], ignore_index=True)
    rows = []
    for system, ask in systems.items():
        ask("How were the apartment meter registers cleaned before forecasting?")
        for row in questions.itertuples(index=False):
            start = perf_counter()
            result = ask(row.question)
            seconds = perf_counter() - start
            returned = result["evidence"]["id"] if result["evidence"] else "abstain"
            rows.append(dict(configuration=system, suite=row.suite, question=row.question, expected=row.expected,
                             returned=returned, correct=returned == row.expected, seconds=seconds))
            if system == "all_deployed_qwen":
                gate = result["candidates"][0]["id"] if returned != "abstain" else "abstain"
                rows.append(dict(configuration="all_deployed_qwen_gate", suite=row.suite, question=row.question, expected=row.expected,
                                 returned=gate, correct=gate == row.expected, seconds=seconds))
    frame = pd.DataFrame(rows)
    summaries = []
    for (system, suite), group in frame.groupby(["configuration", "suite"], sort=False):
        support = group.expected.ne("abstain")
        summaries.append(dict(configuration=system, suite=suite, supported=int(support.sum()), unsupported=int((~support).sum()),
                              correct_supported=int(group.correct[support].sum()),
                              correct_refusals=int(group.correct[~support].sum()), correct=int(group.correct.sum()),
                              median_ms=group.seconds.median()*1000, p95_ms=group.seconds.quantile(.95)*1000))
    metadata["systems"] = summaries
    print(pd.DataFrame(summaries).to_string(index=False))
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "requests.csv", index=False)
    (out / "measurement.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--output", type=Path, default=OUT / "expanded_timings")
    args = parser.parse_args()
    benchmark(args.output, args.qwen_device)
