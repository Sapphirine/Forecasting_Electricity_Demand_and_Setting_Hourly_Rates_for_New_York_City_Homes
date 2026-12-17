"""Replay the frozen 39-card Qwen audit independently of the published latency baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence import MODEL, MODEL_SHA, OUT, LocalSelector, answer
from .evidence_evaluation import EVALUATION, evaluate


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--output", type=Path, default=OUT / "qwen_verification")
    parser.add_argument("--summarize-saved", action="store_true", help="Reconcile an existing run against the reference without running Qwen")
    args = parser.parse_args()
    if args.output.resolve() == OUT.resolve():
        parser.error("Select an output folder distinct from the published baseline.")
    cards_path = OUT / "qwen_verification/benchmark_passages.json"
    cards = json.loads(cards_path.read_text())
    assert len(cards) == 39
    audit_suites = {name: EVALUATION[name] for name in ("original", "extension", "followup")}
    receipt = args.output / "verification.json"
    if args.summarize_saved:
        library_version = json.loads(receipt.read_text())["llama_cpp_version"]
    else:
        import llama_cpp
        library_version = llama_cpp.__version__
        selection = json.loads((OUT / "evaluation.json").read_text())["selected"]
        evaluate(cards, MODEL, True, args.device, answer, LocalSelector, args.output,
                 suite_paths=audit_suites, frozen_model_selection=selection)
    fields = ["mode", "suite", "question"]
    ref = pd.read_csv(OUT / "questions.csv").set_index(fields).sort_index()
    new = pd.read_csv(args.output / "questions.csv").set_index(fields).sort_index()
    pd.testing.assert_index_equal(ref.index, new.index)
    pd.testing.assert_series_equal(ref.expected, new.expected)
    if not new.correct.equals(new.returned.eq(new.expected).rename("correct")):
        raise ValueError("Saved Qwen correctness flags disagree with the question decisions")
    comparisons = []
    for (mode, suite), table in new.groupby(level=["mode", "suite"]):
        baseline = ref.loc[table.index]
        comparisons.append(dict(mode=mode, suite=suite, cases=len(table),
                                same_answer=int(table.returned.eq(baseline.returned).sum()),
                                same_candidates=int(table.candidates.eq(baseline.candidates).sum()),
                                correct=int(table.correct.sum()), reference_correct=int(baseline.correct.sum())))
    info = dict(catalog_size=len(cards), passages_sha256=digest(cards_path), model_sha256=MODEL_SHA,
                reference_questions_sha256=digest(OUT / "questions.csv"), llama_cpp_version=library_version,
                device=json.loads((args.output / "evaluation.json").read_text())["device"],
                fixture_hashes={suite: digest(path) for suite, path in audit_suites.items()}, suites=comparisons)
    receipt.write_text(json.dumps(info, indent=2) + "\n")
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
