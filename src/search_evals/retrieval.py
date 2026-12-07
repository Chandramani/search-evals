import json
import math
import os
import re
import sqlite3
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import dump


class Retriever(Protocol):
    def search(self, query: dict, k: int) -> list[dict]: ...


class SQLiteBM25:
    def __init__(self, dataset, path, title_weight=1.0):
        if title_weight <= 0 or not math.isfinite(title_weight):
            raise ValueError("title_weight must be finite and positive")
        self.title_weight = title_weight
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT)")
        previous = self.db.execute("SELECT fingerprint FROM metadata").fetchone()
        if not previous or previous[0] != dataset.fingerprint:
            with self.db:
                self.db.execute("DROP TABLE IF EXISTS documents")
                self.db.execute(
                    "CREATE VIRTUAL TABLE documents USING fts5("
                    "docid UNINDEXED, title, text, tokenize='porter unicode61')"
                )
                self.db.executemany(
                    "INSERT INTO documents VALUES (?, ?, ?)",
                    [
                        (key, value.get("title", ""), value["text"])
                        for key, value in dataset.corpus.items()
                    ],
                )
                self.db.execute("DELETE FROM metadata")
                self.db.execute("INSERT INTO metadata VALUES (?)", (dataset.fingerprint,))

    def search(self, query, k):
        tokens = list(dict.fromkeys(re.findall(r"\w+", query["text"], flags=re.UNICODE)))[:100]
        if not tokens:
            return []
        expression = " OR ".join('"' + token + '"' for token in tokens)
        rows = self.db.execute(
            "SELECT docid, bm25(documents, 0, ?, 1) AS distance FROM documents "
            "WHERE documents MATCH ? ORDER BY distance, docid LIMIT ?",
            (self.title_weight, expression, k),
        )
        return [{"doc_id": row[0], "score": -row[1]} for row in rows]

    def close(self):
        self.db.close()


class TFIDF:
    def __init__(self, dataset):
        self.ids = list(dataset.corpus)
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(
            [
                dataset.corpus[key].get("title", "") + " " + dataset.corpus[key]["text"]
                for key in self.ids
            ]
        )

    def search(self, query, k):
        scores = (self.matrix @ self.vectorizer.transform([query["text"]]).T).toarray().ravel()
        indices = sorted(np.flatnonzero(scores > 0), key=lambda i: (-scores[i], self.ids[i]))[:k]
        return [{"doc_id": self.ids[i], "score": float(scores[i])} for i in indices]


class DenseRetriever:
    """Cosine similarity over cached embeddings; no vector database needed at this scale.

    `cache` is an `embeddings.EmbeddingCache`. The corpus and the split's queries
    are loaded (or embedded once) at construction, so searching makes no API calls.
    """

    def __init__(self, dataset, cache):
        self.cache = cache
        self.ids, self.matrix = cache.corpus(dataset)
        vectors = cache.queries(dataset)
        self.by_text = {dataset.queries[q]["text"]: v for q, v in vectors.items()}

    def search(self, query, k):
        vector = self.by_text.get(query["text"])
        if vector is None:  # a query outside the dataset: embed it now
            vector = self.cache.embedder.embed([query["text"]])[0]
        scores = self.matrix @ vector
        k = min(k, len(self.ids))
        # Keep everything tied with the k-th score, so ties are broken by doc ID, not by chance.
        kth = np.partition(-scores, k - 1)[k - 1]
        top = np.flatnonzero(-scores <= kth)
        order = sorted(top, key=lambda i: (-float(scores[i]), self.ids[i]))[:k]
        return [{"doc_id": self.ids[i], "score": float(scores[i])} for i in order]


class RRF:
    def __init__(self, retrievers, depth=100, constant=60):
        self.retrievers, self.depth, self.constant = retrievers, depth, constant

    def search(self, query, k):
        scores = {}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, max(k, self.depth)), 1):
                doc = hit["doc_id"]
                scores[doc] = scores.get(doc, 0) + 1 / (self.constant + rank)
        return [
            {"doc_id": doc, "score": score}
            for doc, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        ]


class HTTPRetriever:
    """Generic POST adapter; credentials are read from an env var, never persisted."""

    def __init__(self, url, token_env=None, timeout=30):
        if not url.startswith(("https://", "http://localhost:", "http://127.0.0.1:")):
            raise ValueError("Use HTTPS or a local HTTP endpoint")
        # Checked once here: a missing variable would otherwise fail every query as "KeyError".
        if token_env and not os.environ.get(token_env):
            raise ValueError(f"Environment variable {token_env} is not set or is empty")
        self.url, self.token_env, self.timeout = url, token_env, timeout

    def search(self, query, k):
        headers = {"Content-Type": "application/json"}
        if self.token_env:
            headers["Authorization"] = "Bearer " + os.environ[self.token_env]
        request = urllib.request.Request(
            self.url,
            method="POST",
            headers=headers,
            data=json.dumps(
                {
                    "query": query["text"],
                    "context": query.get("context", {}),
                    "filters": query.get("filters", {}),
                    "k": k,
                }
            ).encode(),
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)["results"]


def validate_hits(hits, dataset, k):
    if not isinstance(hits, list) or len(hits) > k:
        raise ValueError("Results must be a list with at most k hits")
    seen = set()
    previous = float("inf")
    for hit in hits:
        doc, score = hit["doc_id"], hit["score"]
        if doc not in dataset.corpus or doc in seen:
            raise ValueError(f"Unknown or duplicate document ID: {doc}")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("Score must be numeric")
        if not math.isfinite(score) or score > previous:
            raise ValueError("Scores must be finite and ordered descending")
        previous = score
        seen.add(doc)


def execute(dataset, retriever, name, config, k=100):
    if k < 1:
        raise ValueError("k must be positive")
    results, latency, errors = {}, {}, {}
    for qid, query in dataset.queries.items():
        start = time.perf_counter()
        try:
            hits = retriever.search(query, k)
            validate_hits(hits, dataset, k)
            results[qid] = hits
        except Exception as exc:
            results[qid] = []
            # Do not persist response bodies, URLs or auth details from service errors.
            errors[qid] = type(exc).__name__
        latency[qid] = (time.perf_counter() - start) * 1000
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "dataset": dataset.fingerprint,
        "split": dataset.split,
        "config": config,
        "k": k,
        "results": results,
        "latency_ms": latency,
        "errors": errors,
    }


def save_run(path, run):
    dump(path, run)


def trim_run(run, depth=10):
    """A copy that keeps only the top `depth` results per query, for checking in.

    Metrics need the full depth (MAP@100, Recall@50), so compute them before
    trimming; `stored_depth` records that the file is a trimmed copy.
    """
    return {**run, "stored_depth": depth,
            "results": {q: hits[:depth] for q, hits in run["results"].items()}}


def load_run(path, dataset):
    return validate_run(json.loads(Path(path).read_text()), dataset)


def validate_run(run, dataset):
    if run["schema_version"] != 1 or run["dataset"] != dataset.fingerprint:
        raise ValueError("Run schema or dataset fingerprint mismatch")
    if run["split"] != dataset.split or run["k"] < 1:
        raise ValueError("Run split or depth mismatch")
    expected = set(dataset.queries)
    if set(run["results"]) != expected or set(run["latency_ms"]) != expected:
        raise ValueError("Run must contain every query exactly once, including empty results")
    if not set(run["errors"]).issubset(expected):
        raise ValueError("Unknown error query")
    for hits in run["results"].values():
        validate_hits(hits, dataset, run["k"])
    for value in run["latency_ms"].values():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid latency")
    return run
