"""Select retrieval on development labels, then score fixed methods on two evaluation suites."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence_retrieval import CONFIG, FLOORS, MODES, Retriever

ROOT = Path(__file__).resolve().parents[1]
OUT = CONFIG.parent
FIXTURES = ROOT / "data/evaluation"
DEV = FIXTURES / "evidence_development.csv"
EVALUATION = {
    "original": FIXTURES / "evidence_questions.csv",
    "extension": FIXTURES / "evidence_extension_test.csv",
    "followup": FIXTURES / "evidence_followup_audit.csv",
    "problem_studies": FIXTURES / "evidence_problem_studies.csv",
}


def read_fixture(path, cards):
    rows = pd.read_csv(path, keep_default_na=False)
    known = {card["id"] for card in cards} | {"abstain"}
    if rows.question.duplicated().any() or not set(rows.expected).issubset(known):
        raise ValueError(f"Duplicate question or missing evidence ID in {path}")
    return rows


def summarize(frame):
    relevant = frame.loc[frame.expected.ne("abstain")]
    unsupported = frame.loc[frame.expected.eq("abstain")]
    correct_answers = int(relevant.correct.sum())
    correct_stops = int(unsupported.correct.sum())
    actual_answers = int(frame.returned.ne("abstain").sum())
    return {
        "questions": len(frame), "answerable": len(relevant), "unsupported": len(unsupported),
        "correct_answerable": correct_answers, "correct_abstentions": correct_stops,
        "correct": correct_answers + correct_stops, "retrieval_hits": int(relevant.top4.sum()),
        "balanced_accuracy": (correct_answers / len(relevant) + correct_stops / len(unsupported)) / 2,
        "answered": actual_answers,
        "answer_precision": correct_answers / actual_answers if actual_answers else None,
        "median_ms": float(frame.seconds.median() * 1000),
        "p95_ms": float(frame.seconds.quantile(.95) * 1000),
    }


def calibrate(cards):
    OUT.mkdir(parents=True, exist_ok=True)
    dev = read_fixture(DEV, cards)
    engine = Retriever(cards, mode="hybrid", floor=0)
    candidates = {(mode, threshold): [] for mode in MODES for threshold in FLOORS[mode]}
    for row in dev.itertuples(index=False):
        scores = engine.scores(row.question)
        for mode in MODES:
            ranking = engine.ranked(scores, mode)
            card, confidence = ranking[0]
            top4 = any(c["id"] == row.expected for c, _ in ranking)
            for threshold in FLOORS[mode]:
                returned = card["id"] if confidence >= threshold else "abstain"
                candidates[mode, threshold].append(dict(expected=row.expected, returned=returned,
                                                        correct=returned==row.expected, top4=top4, seconds=0))
    rows = []
    for (mode, floor), predictions in candidates.items():
        metric = summarize(pd.DataFrame(predictions))
        rows.append(dict(mode=mode, floor=floor, balanced_accuracy=metric["balanced_accuracy"],
                         correct_answerable=metric["correct_answerable"],
                         correct_abstentions=metric["correct_abstentions"]))
    def priority(r):
        return (-round(r["balanced_accuracy"],12), -r["correct_answerable"], MODES.index(r["mode"]), r["floor"])
    best = min(rows, key=priority)
    config = {
        "selected": best,
        "per_method": {mode: min((r for r in rows if r["mode"]==mode), key=priority) for mode in MODES},
        "development_sha256": hashlib.sha256(DEV.read_bytes()).hexdigest(),
        "development_questions": len(dev),
        "catalog_size": len(cards), "top_k": 4, "rrf_constant": 60,
        "selection_rule": "Maximize the mean of correct answerable and correct unsupported proportions on development. Ties prefer more correct answers, then lexical, dense, hybrid, margin-adjusted hybrid, then lower floor.",
    }
    pd.DataFrame(rows).to_csv(OUT/"calibration.csv", index=False)
    CONFIG.write_text(json.dumps(config, indent=2)+"\n")
    return config


def evaluate(cards, model_path, use_model, device, answer, selector_factory, output_dir=OUT, *,
             suite_paths=None, frozen_model_selection=None):
    if frozen_model_selection is None:
        config = json.loads(CONFIG.read_text())
        if config["development_sha256"] != hashlib.sha256(DEV.read_bytes()).hexdigest() or config["catalog_size"] != len(cards):
            raise ValueError("Run evidence build to calibrate the current catalog and development fixture.")
    else:
        if not use_model:
            raise ValueError("Frozen four-card selection is only defined for the archived Qwen experiment")
        config = {"selected": frozen_model_selection}
    suites = {name: read_fixture(path, cards) for name, path in (suite_paths or EVALUATION).items()}
    all_questions = pd.concat([read_fixture(DEV, cards), *suites.values()])
    if all_questions.question.duplicated().any():
        raise ValueError("A question appears in more than one split.")
    if use_model:
        start = perf_counter()
        selector = selector_factory(model_path, device)
        load = perf_counter() - start
        modes = [("hybrid_qwen", Retriever(cards, mode="hybrid", floor=0), selector)]
    else:
        selector, load = None, None
        modes = [("legacy_tfidf", Retriever(cards[:12], mode="lexical", floor=.11), None),
                 ("expanded_tfidf_fixed", Retriever(cards, mode="lexical", floor=.11), None)]
        modes += [(mode, Retriever(cards, mode=mode, floor=config["per_method"][mode]["floor"]), None)
                  for mode in MODES]
    measurements, summaries = [], []
    for mode, engine, rerank in modes:
        for suite, queries in suites.items():
            rows = []
            for item in queries.itertuples(index=False):
                start = perf_counter()
                result = answer(item.question, engine, rerank)
                elapsed = perf_counter() - start
                ids = [entry["id"] for entry in result["candidates"]]
                actual = result["evidence"]["id"] if result["evidence"] else "abstain"
                rows.append(dict(mode=mode, suite=suite, question=item.question, expected=item.expected,
                                 returned=actual, correct=actual==item.expected, top4=item.expected in ids,
                                 candidates="|".join(ids), seconds=elapsed))
            measurements.extend(rows)
            summaries.append(dict(mode=mode, suite=suite, **summarize(pd.DataFrame(rows))))
    if use_model:
        # Both integrations execute the same prompt once. Only their use of a positive choice differs.
        gated = []
        for row in measurements:
            returned = row["returned"]
            if returned != "abstain":
                returned = row["candidates"].split("|")[0]
            gated.append({**row, "mode": "hybrid_qwen_gate", "returned": returned,
                          "correct": returned == row["expected"]})
        measurements.extend(gated)
        for suite, group in pd.DataFrame(gated).groupby("suite", sort=False):
            summaries.append(dict(mode="hybrid_qwen_gate", suite=suite, **summarize(group)))
    frame = pd.DataFrame(measurements)
    summary = dict(methods=summaries, selected=config["selected"], model=model_path.name if use_model else None,
                   device=selector.device if use_model else "cpu", verified_load_seconds=load,
                   threads=4 if use_model else None, top_k=4)
    output_dir.mkdir(parents=True, exist_ok=True)
    if use_model:
        frame.to_csv(output_dir/"questions.csv", index=False)
        (output_dir/"evaluation.json").write_text(json.dumps(summary,indent=2)+"\n")
    else:
        frame.to_csv(output_dir/"retrieval_predictions.csv", index=False)
        pd.DataFrame(summaries).to_csv(output_dir/"retrieval_summary.csv", index=False)
        frame[frame["mode"].eq(config["selected"]["mode"]) & frame.suite.ne("followup")].to_csv(output_dir/"questions_lexical.csv", index=False)
        (output_dir/"evaluation_lexical.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(pd.DataFrame(summaries).to_string(index=False))
