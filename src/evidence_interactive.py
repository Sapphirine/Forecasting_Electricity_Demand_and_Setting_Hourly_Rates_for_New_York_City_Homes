"""Select and evaluate local retrieval for the interactive evidence collections."""
import argparse
import hashlib
import json
import re
from threading import Lock

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .evidence import OUT as EVIDENCE, answer
from .evidence_evaluation import DEV, EVALUATION, FIXTURES, read_fixture
from .evidence_housing import SMOKE
from .evidence_retrieval import CONFIG, FLOORS, MODES, Retriever, SentenceEncoder, document_vectors
from .evidence_topics import StudyRetriever, source_ids

OUT = EVIDENCE / "interactive"
SCOPES = ("all", "benchmark", "housing")
LIVE_DEV = FIXTURES / "evidence_live_development.csv"
LIVE_TEST = FIXTURES / "evidence_live_test.csv"
CONFIRMATION = FIXTURES / "evidence_live_confirmation.csv"

# Measured meters and utility energy/account counts have no individual tariff bills.
# The primary simulated bill ledger and hypothetical wholesale purchases are available.
BILL = re.compile(r"\b(bill(?:s|ed)?|rebat(?:e|es|ed)|pa(?:y|ys|id)|ow(?:e|es|ed)|charg(?:e|es|ed)|invoices?|refunds?|spent|spend|electricity expense|bill balances?)\b", re.I)
MEASURED = re.compile(r"\b(mfred|manhattan|los alamos|con ed(?:ison)?|metered|measured|actual(?:ly)?|real(?:-world)?)\b", re.I)
RESIDENT = re.compile(r"\b(tenants?|renters?|occupants?|apartments?|residents?|customers?|homes?|households?|units?)\b", re.I)
TENANT = re.compile(r"\b(tenants?|renters?|occupants?)\b", re.I)
SUPPLY = re.compile(r"\b(supplier|procurement|wholesale|buyer|retailer|purchas(?:e|ed|es|ing))\b", re.I)
NAMED_METERS = re.compile(r"\b(mfred|los alamos|con ed(?:ison)?)\b", re.I)
MODELED = re.compile(r"\b(simulat(?:ed|ion)|model(?:ed|led)|resstock)\b", re.I)
LIMITATION = ("The measured housing datasets report electricity use. The project has no observed "
              "individual customer payments or tariff rebates for these residents.")


def unsupported_bill(question):
    if not BILL.search(question) or SUPPLY.search(question):
        return False
    if NAMED_METERS.search(question) and RESIDENT.search(question):
        return True
    if MODELED.search(question):
        return False
    return bool(TENANT.search(question) or (MEASURED.search(question) and RESIDENT.search(question)))


def scopes(benchmark, housing):
    if {c["id"] for c in benchmark} & {c["id"] for c in housing}:
        raise ValueError("Evidence IDs must be unique across collections")
    return {"all": benchmark + housing, "benchmark": benchmark, "housing": housing}


class InteractiveSearch:
    def __init__(self, benchmark, housing, mode=None, selector=None):
        self.collections = scopes(benchmark, housing)
        self.mode = mode
        self.selector = selector
        self.engines = {}
        self.initializing = Lock()
        self.encoder = self.matrix = None

    def ask(self, question, scope="all"):
        if not isinstance(scope, str) or scope not in self.collections:
            raise ValueError("Choose all, benchmark or housing evidence.")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
            raise ValueError("Enter a question of 1–500 characters.")
        cards = self.collections[scope]
        if not cards or (scope == "all" and not self.collections["housing"]):
            raise ValueError("Rebuild the housing evidence and interactive calibration.")
        if unsupported_bill(question):
            return dict(evidence=None, candidates=[], scope=scope, mode="Source coverage", reason=LIMITATION)
        if scope not in self.engines:
            with self.initializing:
                if scope not in self.engines:
                    self.engines[scope] = self._build(scope, cards)
        engine = self.engines[scope]
        label = engine.label
        if self.selector:
            action = "abstention" if self.selector.gate_only else "reranking"
            label += f" + Qwen {action} ({self.selector.device})"
        return dict(**answer(question, engine, self.selector), scope=scope, mode=label)


    def _build(self, scope, cards):
        use_study = False
        if self.selector:
            mode, floor = "hybrid", 0
        else:
            path = CONFIG if scope == "benchmark" else OUT / "settings.json"
            if not path.is_file():
                raise ValueError("Build the interactive settings with python -m src.evidence_interactive.")
            settings = json.loads(path.read_text())
            if scope != "benchmark":
                settings = settings["scopes"][scope]
                if settings["catalog_size"] != len(cards):
                    raise ValueError("Rebuild the interactive settings for this collection.")
            chosen = settings["per_method"][self.mode] if self.mode else settings["selected"]
            mode, floor = chosen["mode"], chosen["floor"]
            use_study = chosen.get("source_aware", False)
        model = StudyRetriever if use_study else Retriever
        if mode == "lexical":
            return model(cards, mode=mode, floor=floor)
        if self.encoder is None:
            encoder = SentenceEncoder()
            full = self.collections["all"]
            self.matrix = document_vectors(full, encoder, OUT / "documents.npz")
            self.row = {card["id"]: i for i, card in enumerate(full)}
            self.encoder = encoder
        matrix = self.matrix[[self.row[card["id"]] for card in cards]]
        return model(cards, mode=mode, floor=floor, encoder=self.encoder, vectors=matrix)


def rankings(cards, queries):
    engine = Retriever(cards, mode="hybrid", floor=0)
    records = []
    for row in queries.itertuples(index=False):
        scores = engine.scores(row.question)
        for source_aware in (False, True):
            eligible = source_ids(row.question) if source_aware else None
            for mode in MODES:
                ranking = engine.ranked(scores, mode, eligible)
                card, score = ranking[0]
                records.append(dict(suite=row.suite, question=row.question, expected=row.expected, mode=mode,
                                    source_aware=source_aware, first=card["id"], score=score,
                                    coverage_refusal=unsupported_bill(row.question)))
    return pd.DataFrame(records)


def calibrate(ranks):
    methods = {}
    for (mode, source_aware), part in ranks.groupby(["mode", "source_aware"]):
        supported = part.expected.ne("abstain").to_numpy()
        trials = []
        for floor in FLOORS[mode]:
            accepted = (part.score >= floor) & ~part.coverage_refusal
            correct = np.where(accepted, part["first"], "abstain") == part.expected
            good = int(correct[supported].sum())
            declined = int(correct[~supported].sum())
            balanced = (good / sum(supported) + declined / sum(~supported)) / 2
            trials.append(dict(mode=mode, source_aware=bool(source_aware), floor=floor, balanced_accuracy=float(balanced),
                               correct_answerable=good, correct_abstentions=declined))
        winner = min(trials, key=priority)
        methods[mode] = min([methods[mode], winner], key=priority) if mode in methods else winner
    return dict(selected=min(methods.values(), key=priority), per_method=methods,
                development_questions=ranks.question.nunique())


def priority(row):
    return (-round(row["balanced_accuracy"], 12), -row["correct_answerable"], row["source_aware"], MODES.index(row["mode"]), row["floor"])


def evaluate_candidate(name, ranks, spec, use_coverage):
    part = ranks.loc[ranks["mode"].eq(spec["mode"]) & ranks.source_aware.eq(spec.get("source_aware", False))].copy()
    accepts = part.score.ge(spec["floor"])
    if use_coverage:
        accepts &= ~part.coverage_refusal
    part["returned"] = np.where(accepts, part["first"], "abstain")
    part["correct"] = part.returned.eq(part.expected)
    part["configuration"] = name
    return part[["configuration", "suite", "question", "expected", "first", "score", "returned", "correct"]]


def diagnostics(check):
    benchmark = json.loads((EVIDENCE / "cards.json").read_text())
    houses = json.loads((EVIDENCE / "housing/cards.json").read_text())
    collections = scopes(benchmark, houses)
    full = collections["all"]
    if not check:
        OUT.mkdir(parents=True, exist_ok=True)
    document_vectors(full, SentenceEncoder(), OUT / "documents.npz", "check" if check else "write")
    original = read_fixture(DEV, full).assign(suite="benchmark_dev")
    extra = read_fixture(LIVE_DEV, full).assign(suite="housing_dev")
    locked = read_fixture(LIVE_TEST, full).assign(suite="live_test")
    confirm = read_fixture(CONFIRMATION, full).assign(suite="confirmation")
    known = [read_fixture(path, full).assign(suite=key) for key, path in EVALUATION.items()]
    smoke = pd.DataFrame(SMOKE, columns=["question", "expected"]).assign(suite="housing_smoke")
    queries = pd.concat([original, extra, locked, confirm, smoke, *known], ignore_index=True)
    if queries.question.str.casefold().duplicated().any():
        raise ValueError("A question appears more than once across live/frozen splits")
    original_spec = json.loads(CONFIG.read_text())["selected"]
    selection = {}
    tests = []
    for scope in SCOPES:
        dataset = queries
        if scope == "housing":
            dataset = queries.loc[queries.suite.isin(["housing_dev", "housing_smoke", "live_test", "confirmation"])].copy()
            # An explicit housing filter contains no evidence for questions about simulated retail bills.
            housing_ids = {card["id"] for card in houses}
            dataset.loc[~dataset.expected.isin(housing_ids), "expected"] = "abstain"
        ranks = rankings(collections[scope], dataset)
        dev = ranks.suite.isin(["housing_dev", "benchmark_dev"])
        test = ranks[~dev]
        tests.append(evaluate_candidate(f"{scope}_original_floor", test, original_spec, False))
        if scope == "benchmark":
            continue
        plain = calibrate(ranks[dev & ~ranks.source_aware])
        tests.append(evaluate_candidate(f"{scope}_calibrated_without_routing", test, plain["selected"], True))
        routed = calibrate(ranks[dev & ranks.source_aware])
        tests.append(evaluate_candidate(f"{scope}_calibrated_with_routing", test, routed["selected"], True))
        spec = calibrate(ranks[dev])
        spec["source_strategy_development"] = {"unrestricted": plain["selected"], "source_aware": routed["selected"]}
        spec["catalog_size"] = len(collections[scope])
        selection[scope] = spec
        tests.append(evaluate_candidate(f"{scope}_calibrated_no_coverage", test, spec["selected"], False))
        tests.append(evaluate_candidate(f"{scope}_deployed", test, spec["selected"], True))
    questions = pd.concat(tests, ignore_index=True)
    summaries = []
    for (name, suite), frame in questions.groupby(["configuration", "suite"], sort=False):
        positive = frame.expected != "abstain"
        summaries.append(dict(configuration=name, suite=suite, questions=len(frame),
                              supported=int(positive.sum()), correct_supported=int(frame.correct[positive].sum()),
                              unsupported=int((~positive).sum()), correct_refusals=int(frame.correct[~positive].sum()),
                              total_correct=int(frame.correct.sum())))
    summary = pd.DataFrame(summaries)
    settings = dict(scopes=selection, coverage="Decline observed customer bills or rebates for measured housing.",
                    selection="Fit on development only. Maximize mean of correct supported and unsupported rates, "
                              "then prefer more correct supported IDs, unrestricted retrieval, simpler ranking method and lower threshold.",
                    development_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (DEV, LIVE_DEV)})
    if check:
        assert settings == json.loads((OUT / "settings.json").read_text())
        pd.testing.assert_frame_equal(questions, pd.read_csv(OUT / "questions.csv"), atol=1e-6, rtol=1e-6)
        pd.testing.assert_frame_equal(summary, pd.read_csv(OUT / "comparisons.csv"))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        questions.to_csv(OUT / "questions.csv", index=False)
        summary.to_csv(OUT / "comparisons.csv", index=False)
    print(summary.to_string(index=False))
    print({scope: config["selected"] for scope, config in selection.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Repeat selection and compare recorded decisions")
    args = parser.parse_args()
    diagnostics(args.check)
