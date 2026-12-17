"""Frozen sentence encoder, lexical baseline and reciprocal rank fusion for grounded QA."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
ENCODER = ROOT / "data/evaluation/encoder"
CONFIG = ROOT / "outputs/evidence/retrieval_settings.json"
MODES = ("lexical", "dense", "hybrid", "hybrid_margin")
# Prespecified candidate floors use the same resolution for every score scale.
FLOORS = {mode: [i / 40 for i in range(29)] for mode in MODES}


class SentenceEncoder:
    def __init__(self):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        for filename, meta in json.loads((ENCODER / "sources.json").read_text()).items():
            with (ENCODER / filename).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError(f"Unexpected sentence encoder checksum for {filename}")
        self.tokenizer = Tokenizer.from_file(str(ENCODER / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(ENCODER / "model_quint8_avx2.onnx"),
                                            options, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        # A single physical query has the same numerics at evaluation and serving.
        vectors = []
        for text in texts:
            item = self.tokenizer.encode(text)
            inputs = {
                "input_ids": np.asarray([item.ids], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids], dtype=np.int64),
            }
            hidden = self.session.run(None, inputs)[0][0]
            vec = hidden[np.asarray(item.attention_mask, dtype=bool)].mean(axis=0)
            vectors.append(vec / max(np.linalg.norm(vec), 1e-12))
        return np.stack(vectors)


def document_text(cards):
    return [f"{card['title']} {card['answer']}" for card in cards]


def document_key(cards):
    key = hashlib.sha256((ENCODER / "sources.json").read_bytes())
    key.update(json.dumps(document_text(cards), ensure_ascii=False).encode())
    return key.hexdigest()


def document_vectors(cards, encoder, path, operation="load"):
    """Preserve single-document quantization while sharing a verified matrix."""
    key = document_key(cards)
    if operation == "write":
        vectors = encoder.encode(document_text(cards))
        np.savez_compressed(path, key=key, matrix=vectors,
                            digest=hashlib.sha256(vectors.tobytes()).hexdigest())
        return vectors
    if not path.is_file():
        if operation == "check":
            raise FileNotFoundError(path)
        return encoder.encode(document_text(cards))
    with np.load(path, allow_pickle=False) as store:
        if store["key"].item() != key:
            if operation == "check":
                raise ValueError("Rebuild the document matrix for the current catalog")
            return encoder.encode(document_text(cards))
        vectors = store["matrix"]
        if (vectors.shape != (len(cards), 384) or not np.isfinite(vectors).all()
                or hashlib.sha256(vectors.tobytes()).hexdigest() != store["digest"].item()):
            raise ValueError("Invalid document matrix")
        if operation == "check":
            np.testing.assert_allclose(vectors, encoder.encode(document_text(cards)), atol=1e-6)
    return vectors


def descending(values):
    return np.argsort(-values, kind="stable")


class Retriever:
    def __init__(self, cards, *, mode=None, floor=None, use_encoder=True, encoder=None, vectors=None):
        self.cards = cards
        if mode is None:
            selected = json.loads(CONFIG.read_text())["selected"]
            mode, floor = selected["mode"], selected["floor"]
        self.mode, self.floor = mode, float(floor)
        lexical_docs = [f"{c['title']} {c['title']} {c['answer']}" for c in cards]
        self.word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.words = self.word.fit_transform(lexical_docs)
        self.chars = self.char.fit_transform(lexical_docs)
        self.encoder = (encoder or SentenceEncoder()) if use_encoder and mode != "lexical" else None
        if self.encoder:
            self.vectors = vectors if vectors is not None else self.encoder.encode(document_text(cards))

    def scores(self, question, mode="hybrid"):
        if mode == "dense":
            return None, self.vectors @ self.encoder.encode([question])[0]
        word = (self.words @ self.word.transform([question]).T).toarray().ravel()
        char = (self.chars @ self.char.transform([question]).T).toarray().ravel()
        lexical = 0.65 * word + 0.35 * char
        dense = self.vectors @ self.encoder.encode([question])[0] if self.encoder and mode != "lexical" else None
        return lexical, dense

    def ranked(self, scores, mode, eligible=None):
        lexical, dense = scores
        if mode == "lexical":
            order, confidence = descending(lexical), lexical
        elif mode == "dense":
            order, confidence = descending(dense), dense
        elif mode in {"hybrid", "hybrid_margin"}:
            # The fixed RRF constant follows Cormack et al.; rank alone cannot indicate relevance.
            r_lex = np.argsort(descending(lexical)) + 1
            r_dense = np.argsort(descending(dense)) + 1
            order = descending(1 / (60 + r_lex) + 1 / (60 + r_dense))
            confidence = 0.35 * lexical + 0.65 * dense
        else:
            raise ValueError(f"Unknown retrieval mode {mode}")
        if eligible is not None:
            # Keep four passages for the optional Qwen selector; only prioritize matching studies.
            preferred = np.asarray([self.cards[i]["id"] in eligible for i in order])
            order = np.concatenate([order[preferred], order[~preferred]])
        if mode == "hybrid_margin" and len(order) > 1:
            # Compute confidence against every rival, including cards from other studies.
            leader, rivals = order[0], order[1:]
            margin = (0.35 * (lexical[leader] - lexical[rivals].max()) +
                      0.65 * (dense[leader] - dense[rivals].max()))
            confidence[leader] += margin
        return [(self.cards[i], float(confidence[i])) for i in order[:4]]

    def rank(self, question):
        return self.ranked(self.scores(question, self.mode), self.mode)

    @property
    def label(self):
        return {"lexical":"Local TF-IDF retrieval", "dense":"Local MiniLM retrieval",
                "hybrid":"Local hybrid TF-IDF + MiniLM retrieval",
                "hybrid_margin":"Local hybrid TF-IDF + MiniLM retrieval with rank-margin abstention"}[self.mode]
