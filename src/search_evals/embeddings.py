"""OpenAI embeddings for dense retrieval, computed once and kept on disk.

The corpus is embedded once per (dataset fingerprint, model) and saved as a
.npy matrix with a JSON sidecar. Later runs load it and make no API calls for
the corpus. Query vectors are cached the same way, by query ID, so a rerun on
the same dataset and model costs nothing.
"""

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ENDPOINT = "https://api.openai.com/v1/embeddings"
# USD per million input tokens, checked 2026-11-30. Used only to print an estimate.
PRICES = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}
MAX_INPUTS = 2048  # inputs per request
MAX_REQUEST_TOKENS = 250_000  # below the per-request token limit, with margin
MAX_INPUT_CHARS = 24_000  # about 6k tokens, under the 8,191-token input limit


def estimate_tokens(text):
    """Deliberately high (3 chars per token) so batches stay under the limit."""
    return len(text) // 3 + 1


class OpenAIEmbedder:
    """POSTs to OpenAI's embeddings endpoint with the standard library."""

    def __init__(self, model="text-embedding-3-small", key_env="OPENAI_API_KEY",
                 url=ENDPOINT, timeout=60, retries=5):
        # The key is checked when something needs embedding, not here: runs served
        # entirely from stored embeddings need no key and make no API calls.
        self.model, self.key_env, self.url = model, key_env, url
        self.timeout, self.retries = timeout, retries
        self.tokens = 0  # billed tokens, from the API's usage field

    @property
    def name(self):
        return self.model

    def batches(self, texts):
        batch, size = [], 0
        for text in texts:
            cost = estimate_tokens(text)
            if batch and (len(batch) == MAX_INPUTS or size + cost > MAX_REQUEST_TOKENS):
                yield batch
                batch, size = [], 0
            batch.append(text)
            size += cost
        if batch:
            yield batch

    def embed(self, texts):
        """L2-normalised float32 rows, one per text, in order."""
        if not os.environ.get(self.key_env):
            raise ValueError(
                f"Environment variable {self.key_env} is not set or is empty, and these "
                "embeddings aren't stored yet"
            )
        texts = [(t or " ")[:MAX_INPUT_CHARS] for t in texts]
        rows = []
        for batch in self.batches(texts):
            rows.extend(self._request(batch))
        matrix = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def _request(self, batch):
        body = json.dumps({"model": self.model, "input": batch,
                           "encoding_format": "float"}).encode()
        headers = {"Content-Type": "application/json",
                   "Authorization": "Bearer " + os.environ[self.key_env]}
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(self.url, data=body, headers=headers,
                                             method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    reply = json.load(response)
                break
            except urllib.error.HTTPError as error:
                retry = error.code == 429 or error.code >= 500
                if not retry or attempt == self.retries:
                    # The status only: response bodies and headers can echo request details.
                    raise RuntimeError(f"Embeddings request failed with HTTP {error.code}") from None
                time.sleep(min(2**attempt, 30))
        data = sorted(reply["data"], key=lambda item: item["index"])
        if len(data) != len(batch):
            raise RuntimeError("Embeddings response has the wrong number of vectors")
        self.tokens += reply.get("usage", {}).get("total_tokens", 0)
        return [item["embedding"] for item in data]


def cost(tokens, model):
    price = PRICES.get(model)
    return None if price is None else tokens * price / 1_000_000


class EmbeddingCache:
    """Load-or-build store for corpus and query vectors under one directory."""

    def __init__(self, directory, embedder, refresh=False):
        self.directory, self.embedder, self.refresh = Path(directory), embedder, refresh

    def _paths(self, stem):
        return self.directory / f"{stem}.npy", self.directory / f"{stem}.json"

    def _load(self, stem, expected):
        matrix_path, meta_path = self._paths(stem)
        if self.refresh or not matrix_path.exists() or not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text())
        if any(meta.get(key) != value for key, value in expected.items()):
            return None
        matrix = np.load(matrix_path)
        if matrix.shape[0] != len(meta["ids"]):
            return None
        return meta, matrix

    def _save(self, stem, meta, matrix):
        self.directory.mkdir(parents=True, exist_ok=True)
        matrix_path, meta_path = self._paths(stem)
        # Write to temporary names, then rename, so an interrupted build is never loaded.
        temp_matrix = matrix_path.with_name(matrix_path.stem + ".partial.npy")
        temp_meta = meta_path.with_suffix(".json.partial")
        np.save(temp_matrix, matrix)
        temp_meta.write_text(json.dumps(meta, indent=2) + "\n")
        os.replace(temp_matrix, matrix_path)
        os.replace(temp_meta, meta_path)

    def corpus(self, dataset):
        """(doc_ids, matrix) for the whole corpus, from disk if it matches."""
        ids = list(dataset.corpus)
        stem = f"{self.embedder.name}-{dataset.fingerprint[:12]}"
        expected = {"model": self.embedder.name, "fingerprint": dataset.fingerprint, "ids": ids}
        cached = self._load(stem, expected)
        if cached:
            return ids, cached[1]
        before = getattr(self.embedder, "tokens", 0)
        texts = [(doc.get("title", "") + "\n" + doc["text"]).strip() for doc in dataset.corpus.values()]
        matrix = self.embedder.embed(texts)
        self._save(stem, {**expected, "dimension": int(matrix.shape[1]),
                          "tokens": getattr(self.embedder, "tokens", 0) - before,
                          "created_at": datetime.now(timezone.utc).isoformat()}, matrix)
        return ids, matrix

    def queries(self, dataset):
        """{query_id: vector} for the split's queries; only missing ones are embedded."""
        stem = f"{self.embedder.name}-{dataset.fingerprint[:12]}-queries-{dataset.split}"
        matrix_path, meta_path = self._paths(stem)
        known = {}
        if not self.refresh and matrix_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("model") == self.embedder.name:
                matrix = np.load(matrix_path)
                texts = meta.get("texts", {})
                known = {q: matrix[i] for i, q in enumerate(meta["ids"])
                         if q in dataset.queries and texts.get(q) == dataset.queries[q]["text"]}
        missing = [q for q in dataset.queries if q not in known]
        if missing:
            vectors = self.embedder.embed([dataset.queries[q]["text"] for q in missing])
            known.update(zip(missing, vectors, strict=True))
            ids = list(dataset.queries)
            self._save(stem, {"model": self.embedder.name, "fingerprint": dataset.fingerprint,
                              "ids": ids, "texts": {q: dataset.queries[q]["text"] for q in ids},
                              "created_at": datetime.now(timezone.utc).isoformat()},
                       np.stack([known[q] for q in ids]))
        return known
