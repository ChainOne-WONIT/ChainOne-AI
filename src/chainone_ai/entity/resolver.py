"""BM25 로 후보를 좁히고, 한국어 임베딩 유사도로 재정렬하는 하이브리드 매칭."""

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

_SUFFIX = re.compile(r"\(주\)|㈜|주식회사|\(유\)|유한회사|co\.?,?\s*ltd\.?|inc\.?|corp\.?", re.I)


def normalize_name(name: str) -> str:
    name = _SUFFIX.sub("", name)
    return re.sub(r"[\s\W_]+", "", name).lower()


def char_ngrams(text: str, n: int = 2) -> list[str]:
    text = normalize_name(text)
    return [text[i : i + n] for i in range(max(len(text) - n + 1, 1))]


@dataclass
class Match:
    corp_code: str
    corp_name: str
    score: float


class EntityResolver:
    def __init__(
        self,
        corp_codes: list[str],
        corp_names: list[str],
        embedding_model: str | None = None,
        bm25_top_k: int = 20,
        bm25_weight: float = 0.4,
        embedding_weight: float = 0.6,
    ):
        self.codes, self.names = corp_codes, corp_names
        pairs = zip(corp_codes, corp_names, strict=True)
        self._exact = {normalize_name(n): (c, n) for c, n in pairs}
        self.bm25 = BM25Okapi([char_ngrams(n) for n in corp_names])
        self.top_k, self.w_bm25, self.w_emb = bm25_top_k, bm25_weight, embedding_weight
        self.encoder = None
        if embedding_model:  # pip install -e ".[nlp]" 필요
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(embedding_model)

    def resolve(self, raw_name: str) -> Match | None:
        if not raw_name:
            return None
        if hit := self._exact.get(normalize_name(raw_name)):
            return Match(hit[0], hit[1], 1.0)

        scores = self.bm25.get_scores(char_ngrams(raw_name))
        top = np.argsort(scores)[::-1][: self.top_k]
        if scores[top[0]] <= 0:
            return None
        bm25_norm = scores[top] / scores[top[0]]

        if self.encoder is None:
            final = bm25_norm
        else:
            vecs = self.encoder.encode(
                [raw_name] + [self.names[i] for i in top], normalize_embeddings=True
            )
            final = self.w_bm25 * bm25_norm + self.w_emb * (vecs[1:] @ vecs[0])

        best = int(np.argmax(final))
        i = top[best]
        return Match(self.codes[i], self.names[i], float(final[best]))
