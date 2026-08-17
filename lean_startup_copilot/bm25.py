from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "as", "is", "was", "are", "were", "be", "been", "being",
    "it", "this", "that", "with", "from", "by", "not", "no", "do", "does",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()                  # B1: lowercase how?
    parts = _TOKEN_RE.findall(text)      # splits letters/digits; "build-measure" → 2+ tokens
    return [t for t in parts if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = 0
        self.avgdl = 0.0
        self.doc_len: list[int] = []
        # term -> {chunk_id: tf}
        self.postings: dict[str, dict[int, int]] = {}
        # term -> number of chunks containing term
        self.df: dict[str, int] = {}

    def build(self, chunks: list[str]) -> None:
        self.N = len(chunks)
        self.doc_len = []
        self.postings = defaultdict(dict)
        df_counter: Counter[str] = Counter()

        for doc_id, text in enumerate(chunks):
            terms = tokenize(text)
            self.doc_len.append(len(terms))
            tf = Counter(terms)
            for term, freq in tf.items():
                self.postings[term][doc_id] = freq
                df_counter[term] += 1

        self.df = dict(df_counter)
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.postings = dict(self.postings)

    def idf(self, term: str) -> float:
        # BM25 IDF; n = df(term)
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score_chunk(self, query_terms: list[str], doc_id: int) -> float:
        score = 0.0
        dl = self.doc_len[doc_id]
        for term in query_terms:
            # Q: if term not in this chunk, skip — how do you get tf?
            tf = self.postings.get(term, {}).get(doc_id, 0)
            if tf == 0:
                continue
            idf = self.idf(term)
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    def search(self, query: str, k: int = 5) -> list[int]:
        query_terms = tokenize(query)
        scores = [self.score_chunk(query_terms, i) for i in range(self.N)]
        ranked = sorted(range(self.N), key=lambda i: scores[i], reverse=True)
        return ranked[:k]

    def save(self, path: str | Path = "artifacts/bm25.json") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "k1": self.k1,
            "b": self.b,
            "N": self.N,
            "avgdl": self.avgdl,
            "doc_len": self.doc_len,
            "postings": self.postings,
            "df": self.df,
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = "artifacts/bm25.json") -> "BM25Index":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(k1=data["k1"], b=data["b"])
        obj.N = data["N"]
        obj.avgdl = data["avgdl"]
        obj.doc_len = data["doc_len"]
        # JSON keys become strings — convert posting doc ids back to int
        obj.postings = {
            term: {int(doc_id): tf for doc_id, tf in posting.items()}
            for term, posting in data["postings"].items()
        }
        obj.df = data["df"]
        return obj


if __name__ == "__main__":
    chunks = [
        "Build an MVP to test the value hypothesis.",
        "IMVU launched a product that barely worked.",
        "Vanity metrics look good but don't drive learning.",
    ]
    index = BM25Index()
    index.build(chunks)
    ids = index.search("What happened with IMVU?", k=2)
    print("top ids:", ids)
    for i in ids:
        print(i, chunks[i])