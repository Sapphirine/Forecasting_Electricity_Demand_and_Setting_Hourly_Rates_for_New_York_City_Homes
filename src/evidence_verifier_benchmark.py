"""Evaluate a BGE cross-encoder with a selective Qwen2.5-7B verifier, or replay its saved decisions offline."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .evidence_evaluation import EVALUATION, FIXTURES, read_fixture

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs/evidence"
OUTPUT = EVIDENCE / "gpu_verifier"
BGE = "BAAI/bge-reranker-v2-m3"
BGE_REV = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
BGE_SHA = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
QWEN = "Qwen/Qwen2.5-7B-Instruct"
QWEN_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
REVISIONS = {QWEN: QWEN_REV, "Qwen/Qwen2.5-14B-Instruct": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"}
SHARDS = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
        "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
        "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
        "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        "model-00001-of-00008.safetensors": "b477be7572f0ab3ae3cbba38d508cc33e70600b2045669c4ad848051c3432094",
        "model-00002-of-00008.safetensors": "eb356aacae443e30f52712b1e98fadf206976365e2f5ee886321b0bb38c7cea8",
        "model-00003-of-00008.safetensors": "cee9dbdf738ce61adb21c70ad5c5585747caaab6457c9ffc3bfa20d73127c2c6",
        "model-00004-of-00008.safetensors": "b1201a6edcac8ef96a37040524fe37a5a84e446513ed40491e764a37302385fa",
        "model-00005-of-00008.safetensors": "fbbda3cdee31895d0c57d617449af5579d219df34f3d63f7a23acbfe7fb0a647",
        "model-00006-of-00008.safetensors": "f7ac652aa101717c97cfeccf5109985cca5b04529b57d3f4d2ec7a802266296b",
        "model-00007-of-00008.safetensors": "e9115e615b575acb6e8b3a06524b32cbf7f680f07517125e4334f62c3f4acb0d",
        "model-00008-of-00008.safetensors": "a77f603d8368749c19d3ac9cf2a300e476edcc794ea41af8e473ee12935eadb8"
    }
}
GGUF_REPO = "bartowski/Qwen2.5-7B-Instruct-GGUF"
GGUF_REV = "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031"
GGUF_FILE = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
GGUF_SHA = "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"
LEGACY_DEV_PATH = FIXTURES / "evidence_live_development.csv"
DEV_PATH = FIXTURES / "evidence_verifier_development.csv"
ALL_SUITES = {
    "live_test": FIXTURES / "evidence_live_test.csv",
    "confirmation": FIXTURES / "evidence_live_confirmation.csv",
}
# The gap criteria were fixed in the earlier experiment and are never tuned on held-out questions.
BAND, MARGIN = 1.75, 1.25
MODES = (
    ("bge_reranker_v2_m3", "bge_pred", "bge_ms"),
    ("bge_plus_Qwen2.5-7B-Instruct", "qwen7b_pred", "qwen7b_ms"),
    ("bge_selective_gate_Qwen2.5-7B-Instruct", "bge_qwen7b_gate_pred", "gate_ms"),
)
SYSTEM = (
    "You verify evidence for an electricity research project. Select the single passage that directly "
    "answers the question, allowing paraphrases. Match the population, period, measure and comparison. "
    "If the passages do not establish the requested fact, answer N. Reply with only A, B, C, D or N."
)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def card_text(card):
    return f"{card['title']} {card['answer']} Sources: " + ", ".join(
        s["path"] for s in card["sources"]
    )


def inputs(snapshot=None, development=DEV_PATH):
    if snapshot is None:
        benchmark, housing = [
            json.loads((EVIDENCE / f).read_text())
            for f in ("cards.json", "housing/cards.json")
        ]
    else:
        frozen = json.loads(snapshot.read_text())
        benchmark, housing = frozen["benchmark"], frozen["housing"]
    cards = {c["id"]: c for c in benchmark + housing}
    assert len(cards) == len(benchmark) + len(housing)
    pools = {"benchmark": [c["id"] for c in benchmark], "all": list(cards)}
    # Match the deployed all-study search space on every evaluation and development prompt.
    sets = [(name, path, "all") for name, path in EVALUATION.items()]
    sets += [(name, path, "all") for name, path in ALL_SUITES.items()]
    sets += [("development", development, "all")]
    frames = [
        read_fixture(path, [cards[i] for i in pools[scope]]).assign(
            scope=scope, suite=name
        )
        for name, path, scope in sets
    ]
    queries = pd.concat(frames, ignore_index=True)
    assert not queries.question.str.casefold().duplicated().any()
    passage_hash = hashlib.sha256(
        json.dumps(
            [(i, card_text(c)) for i, c in cards.items()], ensure_ascii=False
        ).encode()
    ).hexdigest()
    return (
        cards,
        pools,
        queries,
        dict(
            passage_sha256=passage_hash,
            fixture_sha256={n: sha_file(p) for n, p, _ in sets},
        ),
    )


def messages(question, candidates, cards):
    passages = "\n\n".join(
        f"{label}. {card_text(cards[i])}" for label, i in zip("ABCD", candidates)
    )
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"{passages}\n\nQuestion: {question}\nAnswer (A/B/C/D/N):",
        },
    ]


def parse_choice(reply, candidates):
    choice = reply.strip().upper().rstrip(".")
    return candidates["ABCD".index(choice)] if choice in list("ABCD") else "abstain"


def rerank(queries, cards, pools, local_path, batch):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_path = local_path or Path(
        snapshot_download(
            BGE,
            revision=BGE_REV,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer*.json",
                "special_tokens_map.json",
                "sentencepiece.bpe.model",
            ],
        )
    )
    assert sha_file(model_path / "model.safetensors") == BGE_SHA
    tok = AutoTokenizer.from_pretrained(model_path)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            model_path, dtype=torch.bfloat16
        )
        .eval()
        .to("cuda")
    )
    records = []
    with torch.inference_mode():
        for r in queries.itertuples(index=False):
            start = time.perf_counter()
            ids = pools[r.scope]
            scores = []
            for offset in range(0, len(ids), batch):
                docs = [card_text(cards[i]) for i in ids[offset : offset + batch]]
                inp = tok(
                    [r.question] * len(docs),
                    docs,
                    truncation=True,
                    padding=True,
                    max_length=384,
                    return_tensors="pt",
                ).to("cuda")
                scores.extend(model(**inp).logits[:, 0].float().cpu().tolist())
            top = np.argsort(-np.asarray(scores), kind="stable")[:4]
            records.append(
                dict(
                    suite=r.suite,
                    scope=r.scope,
                    question=r.question,
                    expected=r.expected,
                    candidates="|".join(ids[i] for i in top),
                    bge_top_logit=scores[top[0]],
                    bge_margin12=scores[top[0]] - scores[top[1]],
                    bge_ms=(time.perf_counter() - start) * 1000,
                )
            )
    return pd.DataFrame(records)


def calibrate(dev):
    possible = []
    supported = dev.expected.ne("abstain")
    for floor in np.arange(-4, 5.01, 0.5):
        hits = dev.candidates.str.split("|", regex=False).str[0].eq(dev.expected)
        correct = np.where(dev.bge_top_logit >= floor, hits, ~supported)
        balanced = (correct[supported].mean() + correct[~supported].mean()) / 2
        possible.append((-balanced, -correct[supported].sum(), float(floor)))
    return min(possible)[2]


def gate_settings(dev):
    assert dev.suite.eq("development").all()
    top = dev.candidates.str.split("|", regex=False).str[0].to_numpy()
    verified = [parse_choice(r.raw_qwen_reply, r.candidates.split("|")) for r in dev.itertuples()]
    supported = dev.expected.ne("abstain").to_numpy()
    expected = dev.expected.to_numpy()
    score = dev.bge_top_logit.to_numpy()
    gap = dev.bge_margin12.to_numpy()
    choices = []
    for floor in np.arange(-4, 5.01, 0.5):
        baseline = np.where(score >= floor, top, "abstain")
        for band in (0., .75, 1.75, 3.):
            for margin in (0., .5, 1.25, 2.5):
                use = (abs(score - floor) <= band) | ((score >= floor) & (gap < margin))
                correct = np.where(use, verified, baseline) == expected
                choices.append((-(correct[supported].mean() + correct[~supported].mean()),
                                use.sum(), floor, band, margin))
    return min(choices)[2:]


def decisions(frame, floor, band=BAND, margin=MARGIN, bge_floor=None):
    top = frame.candidates.str.split("|", regex=False).str[0]
    bge_floor = floor if bge_floor is None else bge_floor
    frame["bge_pred"] = np.where(frame.bge_top_logit >= bge_floor, top, "abstain")
    gate_baseline = np.where(frame.bge_top_logit >= floor, top, "abstain")
    frame["used_qwen"] = ((frame.bge_top_logit - floor).abs() <= band) | (
        (frame.bge_top_logit >= floor) & (frame.bge_margin12 < margin)
    )
    frame["qwen7b_pred"] = [
        parse_choice(reply, ids.split("|"))
        for reply, ids in zip(frame.raw_qwen_reply, frame.candidates)
    ]
    frame["bge_qwen7b_gate_pred"] = np.where(
        frame.used_qwen, frame.qwen7b_pred, gate_baseline
    )
    frame["qwen7b_ms"] = frame.bge_ms + frame.verification_ms
    frame["gate_ms"] = np.where(frame.used_qwen, frame.qwen7b_ms, frame.bge_ms)
    return frame


def qwen_backend(backend, local_path, repository):
    if backend == "gguf":
        import llama_cpp
        from huggingface_hub import hf_hub_download

        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError(
                "The GGUF backend requires a CUDA-enabled llama-cpp-python build."
            )
        path = local_path or Path(
            hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REV)
        )
        assert sha_file(path) == GGUF_SHA
        model = llama_cpp.Llama(
            model_path=str(path),
            n_gpu_layers=-1,
            n_ctx=2048,
            n_batch=512,
            seed=6893,
            verbose=False,
        )
        grammar = llama_cpp.LlamaGrammar.from_string("root ::= [ABCDN]", verbose=False)

        def verify(prompt):
            msg = model.create_chat_completion(
                messages=prompt, temperature=0, max_tokens=2, grammar=grammar
            )
            return msg["choices"][0]["message"]["content"].strip()

        return verify, dict(
            backend=backend,
            repository=GGUF_REPO,
            revision=GGUF_REV,
            file=GGUF_FILE,
            sha256=GGUF_SHA,
            precision="Q4_K_M",
            llama_cpp_version=llama_cpp.__version__,
        )
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(repository, revision=REVISIONS[repository],
                                  allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    hashes = {p.name: sha_file(p) for p in path.glob("*.safetensors")}
    assert hashes == SHARDS[repository]
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "cuda"}
        )
        .eval()
        .to("cuda")
    )
    label_ids = [tok.encode(c, add_special_tokens=False) for c in "ABCDN"]
    assert all(len(seq) == 1 for seq in label_ids)
    ids = torch.tensor([seq[0] for seq in label_ids], device="cuda")

    def verify(prompt):
        text = tok.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )
        tokens = tok(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logp = model(**tokens, logits_to_keep=1).logits[0, -1].float().log_softmax(0)[ids]
        return "ABCDN"[logp.argmax().item()], logp.tolist()

    return verify, dict(
        backend=backend, repository=repository, revision=REVISIONS[repository], shard_sha256=hashes, precision="bfloat16"
    )


def summarize(preds, repository=QWEN):
    rows = []
    for suite, sub in preds.groupby("suite", sort=False):
        pos = sub.expected.ne("abstain")
        for name, col, lat in MODES:
            ok = sub[col].eq(sub.expected)
            rows.append(
                dict(
                    mode=name.replace("Qwen2.5-7B-Instruct", repository.split("/")[-1]),
                    suite=suite,
                    questions=len(sub),
                    answerable=int(pos.sum()),
                    unsupported=int((~pos).sum()),
                    correct_answerable=int(ok[pos].sum()),
                    correct_abstentions=int(ok[~pos].sum()),
                    correct=int(ok.sum()),
                    balanced_accuracy=(ok[pos].mean() + ok[~pos].mean()) / 2,
                    median_ms=sub[lat].median(),
                    p95_ms=sub[lat].quantile(0.95),
                )
            )
    return pd.DataFrame(rows)


def run(args):
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The benchmark requires a CUDA GPU with BF16 support. Replay saved decisions with --check."
        )
    cards, pools, queries, provenance = inputs()
    assert queries.suite.eq("development").sum() == 52
    assert queries.suite.ne("development").sum() == 185
    if args.smoke:
        small = queries[queries.suite.ne("development")]
        sample = small.groupby(
            [small.suite, small.expected.eq("abstain")], sort=False
        ).head(1)
        queries = pd.concat([queries[queries.suite.eq("development")], sample])
    ranked = rerank(queries, cards, pools, args.bge_dir, args.batch_size)
    gc.collect()
    torch.cuda.empty_cache()
    dev = ranked[ranked.suite.eq("development")].reset_index(drop=True)
    test = ranked[ranked.suite.ne("development")].copy()
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    backend = (
        args.qwen_backend
        if args.qwen_backend != "auto"
        else ("transformers" if vram >= 20 else "gguf")
    )
    if backend == "gguf" and args.qwen_model != QWEN:
        raise ValueError("14B requires the transformers backend")
    verify, model = qwen_backend(backend, args.gguf, args.qwen_model)

    def score(frame):
        rows = []
        for row in frame.itertuples(index=False):
            start = time.perf_counter()
            result = verify(messages(row.question, row.candidates.split("|"), cards))
            record = dict(verification_ms=(time.perf_counter() - start) * 1000)
            if backend == "transformers":
                reply, logp = result
                record.update({f"logp_{label}": value for label, value in zip("ABCDN", logp)})
            else:
                reply = result
            rows.append(dict(raw_qwen_reply=reply, **record))
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    dev = score(dev)
    floor, band, margin = gate_settings(dev)
    bge_floor = calibrate(dev)
    preds = decisions(score(test), floor, band, margin, bge_floor)
    receipt = dict(
        **provenance,
        smoke=args.smoke,
        device_name=torch.cuda.get_device_name(),
        vram_gib=vram,
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        bge=dict(
            repository=BGE, revision=BGE_REV, sha256=BGE_SHA, precision="bfloat16"
        ),
        qwen=model,
        floor=floor,
        bge_floor=bge_floor,
        floor_band=band,
        accepted_margin=margin,
        catalogs={k: len(v) for k, v in pools.items()},
        system_prompt=SYSTEM,
        development_questions=len(dev),
        held_out_questions=len(preds),
        gated_calls=int(preds.used_qwen.sum()),
        batch_size=args.batch_size,
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "catalog_inputs.json"
    snapshot.write_text(
        json.dumps(
            dict(
                benchmark=[cards[i] for i in pools["benchmark"]],
                housing=[cards[i] for i in pools["all"] if i not in pools["benchmark"]],
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    receipt["catalog_sha256"] = sha_file(snapshot)
    dev.to_csv(out / "development.csv", index=False)
    artifact = preds
    if args.qwen_model != QWEN:
        artifact = preds.rename(columns=lambda col: col.replace("qwen7b", "qwen14b"))
    artifact.to_csv(out / "llm_verifier_predictions.csv", index=False)
    summarize(preds, args.qwen_model).to_csv(out / "llm_verifier_summary.csv", index=False)
    (out / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if not args.smoke:
        check(out)


# The GPU used earlier journal, policy, pricing and data guide snapshots.
# Keep the release and the preserved historical snapshot independently verifiable.
REVISED_INPUTS = {
    "outputs/stream/evidence.json",
    "outputs/policy/parameters.json",
    "docs/pricing.md",
    "data/README.md",
}


def check_revisions(frozen, live, out):
    if set(frozen) != set(live):
        raise ValueError("Changed GPU evaluation question pool")
    for key, prior in frozen.items():
        current = live[key]
        if prior == current:
            continue
        if key not in {"crash", "flex", "lineage", "timeline", "fallback", "clock"}:
            raise ValueError(f"Unrecorded historical card change: {key}")
        projected = dict(prior)
        projected["sources"] = []
        for src in prior["sources"]:
            rel = src["path"]
            if rel in REVISED_INPUTS:
                src = dict(src, sha256=sha_file(ROOT / rel))
            projected["sources"].append(src)
        if key == "lineage":
            old = json.loads((out / "prior/stream/evidence.json").read_text())
            new = json.loads((ROOT / "outputs/stream/evidence.json").read_text())
            projected["answer"] = prior["answer"].replace(
                str(old["sparql_queries"]) + " SPARQL", str(new["sparql_queries"]) + " SPARQL"
            )
        if projected != current:
            raise ValueError(f"Unexplained change in card {key}")


def check(out, snapshot_only=False):
    snapshot = out / "catalog_inputs.json"
    receipt = json.loads((out / "run.json").read_text())
    development = LEGACY_DEV_PATH if receipt["development_questions"] == 26 else DEV_PATH
    cards, pools, queries, provenance = inputs(snapshot, development)
    if not snapshot_only:
        live, live_pools, _, _ = inputs(development=development)
        if pools != live_pools:
            raise ValueError("Different evidence scopes in frozen GPU evaluation")
        check_revisions(cards, live, out)
    assert sha_file(snapshot) == receipt["catalog_sha256"]
    assert not receipt["smoke"] and receipt["device_name"] and receipt["vram_gib"] > 0
    assert receipt["bge"] == dict(
        repository=BGE, revision=BGE_REV, sha256=BGE_SHA, precision="bfloat16"
    )
    model = receipt["qwen"]
    if model["backend"] == "gguf":
        assert (model["repository"], model["revision"], model["sha256"]) == (
            GGUF_REPO,
            GGUF_REV,
            GGUF_SHA,
        )
    else:
        assert model["backend"] == "transformers"
        assert model["revision"] == REVISIONS[model["repository"]]
        assert model["shard_sha256"] == SHARDS[model["repository"]]
    assert all(receipt[k] == v for k, v in provenance.items())
    assert receipt["catalogs"] == {k: len(v) for k, v in pools.items()}
    assert receipt["system_prompt"] == SYSTEM
    digests = {}
    for card in cards.values():
        for src in card["sources"]:
            assert len(src["sha256"]) == 64 and src["path"]
            if snapshot_only:
                continue
            path = src["path"]
            if path not in digests:
                archived = out / "prior" / path.removeprefix("outputs/") if path in REVISED_INPUTS else None
                if archived and path.endswith(".md"):
                    archived = archived.with_suffix(".md.snapshot")
                source = archived if archived and archived.exists() else ROOT / path
                digests[path] = sha_file(source)
            assert digests[path] == src["sha256"], (
                f"Source changed since catalog build: {path}"
            )
    dev = pd.read_csv(out / "development.csv", keep_default_na=False)
    test = pd.read_csv(out / "llm_verifier_predictions.csv", keep_default_na=False)
    if model["repository"] == "Qwen/Qwen2.5-14B-Instruct":
        assert "qwen14b_pred" in test
        test = test.rename(columns=lambda col: col.replace("qwen14b", "qwen7b"))
    for group, mask in [
        (dev, queries.suite.eq("development")),
        (test, queries.suite.ne("development")),
    ]:
        cols = ["suite", "question", "expected", "scope"]
        pd.testing.assert_frame_equal(
            group[cols], queries.loc[mask, cols].reset_index(drop=True)
        )
        for r in group.itertuples():
            ids = r.candidates.split("|")
            assert len(set(ids)) == 4 and set(ids) <= set(pools[r.scope])
            assert (
                np.isfinite([r.bge_top_logit, r.bge_margin12, r.bge_ms]).all()
                and r.bge_margin12 >= 0
                and r.bge_ms > 0
            )
    assert set(test.raw_qwen_reply) <= set("ABCDN") and (test.verification_ms > 0).all()
    assert (
        len(dev) == receipt["development_questions"]
        and len(test) == receipt["held_out_questions"]
    )
    if "raw_qwen_reply" in dev:
        settings = gate_settings(dev)
        if model["backend"] == "transformers":
            for frame in (dev, test):
                logp = frame[[f"logp_{label}" for label in "ABCDN"]].to_numpy()
                assert np.isfinite(logp).all() and (logp <= 0).all()
                np.testing.assert_array_equal(np.array(list("ABCDN"))[logp.argmax(1)], frame.raw_qwen_reply)
    else:
        settings = (calibrate(dev), BAND, MARGIN)
    assert settings == (receipt["floor"], receipt["floor_band"], receipt["accepted_margin"])
    bge_floor = receipt.get("bge_floor", settings[0])
    if "bge_floor" in receipt:
        assert bge_floor == calibrate(dev)
    rebuilt = decisions(test.copy(), *settings, bge_floor=bge_floor)
    pd.testing.assert_frame_equal(test, rebuilt)
    assert receipt["gated_calls"] == test.used_qwen.sum()
    summary = summarize(rebuilt, model["repository"] if model["backend"] == "transformers" else QWEN)
    pd.testing.assert_frame_equal(
        summary, pd.read_csv(out / "llm_verifier_summary.csv"), atol=1e-8, rtol=1e-10
    )
    print(
        summary.groupby("mode")[
            ["correct", "questions", "correct_abstentions", "unsupported"]
        ]
        .sum()
        .to_string()
    )
    print(
        f"Verified {len(cards)} cards, {len(test)} held-out queries and {receipt['gated_calls']} selective calls."
    )


def main(default_output=OUTPUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--snapshot-only",
        action="store_true",
        help="Verify the pinned inference inputs without requiring byte-identical regenerated scientific sources",
    )
    parser.add_argument(
        "--device", choices=["cuda"], default="cuda", help="Device for fresh inference"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one supported and one unsupported prompt per suite in a separate folder",
    )
    parser.add_argument(
        "--bge-dir", type=Path, help="Use local checksum-verified BGE model files"
    )
    parser.add_argument(
        "--gguf", type=Path, help="Use a local checksum-verified Qwen Q4_K_M"
    )
    parser.add_argument(
        "--qwen-backend", choices=["auto", "gguf", "transformers"], default="auto"
    )
    parser.add_argument("--qwen-model", choices=list(REVISIONS), default=QWEN)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.output is None:
        args.output = default_output if args.qwen_model == QWEN else default_output / "qwen14b"
    if args.smoke:
        args.output = args.output / "smoke"
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.check:
        check(args.output, args.snapshot_only)
    else:
        run(args)


if __name__ == "__main__":
    main()
