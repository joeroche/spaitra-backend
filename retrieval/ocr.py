import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from retrieval.protocol import Matrix

TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_ocr(lines: list[dict[str, object]], min_conf: float = 0.3) -> str:
    parts = []
    for line in lines:
        conf = float(line.get("confidence", 0.0))  # type: ignore[arg-type]
        raw = str(line.get("text", "")).strip()
        if conf >= min_conf and raw:
            parts.append(raw.lower())
    return " ".join(parts)


def char_ngrams(text: str, low: int = 3, high: int = 5) -> Counter[str]:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) < low:
        return Counter()
    counts: Counter[str] = Counter()
    padded = f" {compact} "
    for n in range(low, high + 1):
        for i in range(len(padded) - n + 1):
            gram = padded[i : i + n]
            if gram.strip():
                counts[gram] += 1
    return counts


def word_tokens(text: str, min_len: int = 2) -> Counter[str]:
    return Counter(t for t in TOKEN_RE.findall(text) if len(t) >= min_len)


def digit_tokens(text: str, min_len: int = 3) -> set[str]:
    return {
        t
        for t in TOKEN_RE.findall(text)
        if len(t) >= min_len and any(c.isdigit() for c in t)
    }


@dataclass(frozen=True)
class OcrIndex:
    vocab_char: dict[str, int]
    idf_char: Matrix
    char_vecs: Matrix
    vocab_word: dict[str, int]
    idf_word: Matrix
    word_vecs: Matrix
    digits: list[set[str]]
    lengths: list[int]

    @classmethod
    def fit(cls, texts: list[str]) -> "OcrIndex":
        char_counts = [char_ngrams(t) for t in texts]
        word_counts = [word_tokens(t) for t in texts]
        digits = [digit_tokens(t) for t in texts]
        lengths = [len(re.sub(r"\s+", "", t)) for t in texts]
        vocab_c, idf_c, vecs_c = _tfidf(char_counts)
        vocab_w, idf_w, vecs_w = _tfidf(word_counts)
        return cls(vocab_c, idf_c, vecs_c, vocab_w, idf_w, vecs_w, digits, lengths)

    def similarity(
        self,
        query_texts: list[str],
        char_weight: float = 0.65,
        word_weight: float = 0.35,
        digit_bonus: float = 0.15,
    ) -> Matrix:
        q_c = _transform(
            [char_ngrams(t) for t in query_texts], self.vocab_char, self.idf_char
        )
        q_w = _transform(
            [word_tokens(t) for t in query_texts], self.vocab_word, self.idf_word
        )
        scores = char_weight * (q_c @ self.char_vecs.T) + word_weight * (
            q_w @ self.word_vecs.T
        )
        if digit_bonus > 0:
            for i, qt in enumerate(query_texts):
                qd = digit_tokens(qt)
                if not qd:
                    continue
                for j, gd in enumerate(self.digits):
                    if gd:
                        overlap = len(qd & gd) / max(len(qd | gd), 1)
                        scores[i, j] += digit_bonus * overlap
        return np.asarray(scores, dtype=float)


def _tfidf(docs: list[Counter[str]]) -> tuple[dict[str, int], Matrix, Matrix]:
    df: Counter[str] = Counter()
    for d in docs:
        for key in d:
            df[key] += 1
    vocab = {k: idx for idx, k in enumerate(sorted(df))}
    n = max(len(docs), 1)
    if not vocab:
        return vocab, np.zeros(0, dtype=float), np.zeros((len(docs), 0), dtype=float)
    idf = np.array(
        [math.log((n + 1) / (df[k] + 1)) + 1.0 for k in sorted(df)], dtype=float
    )
    return vocab, idf, _transform(docs, vocab, idf)


def _transform(docs: list[Counter[str]], vocab: dict[str, int], idf: Matrix) -> Matrix:
    if not vocab:
        return np.zeros((len(docs), 0), dtype=float)
    mat = np.zeros((len(docs), len(vocab)), dtype=float)
    for row, counts in enumerate(docs):
        for key, value in counts.items():
            idx = vocab.get(key)
            if idx is not None:
                mat[row, idx] = (1.0 + math.log(value)) * idf[idx]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 1e-12)


def pairwise_ocr_scores(
    texts: list[str],
    char_weight: float = 0.65,
    word_weight: float = 0.35,
    digit_bonus: float = 0.15,
) -> Matrix:
    index = OcrIndex.fit(texts)
    return index.similarity(
        texts, char_weight=char_weight, word_weight=word_weight, digit_bonus=digit_bonus
    )
