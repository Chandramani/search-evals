import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import numpy as np
import pytest

from search_evals import embeddings
from search_evals.data import Dataset
from search_evals.embeddings import EmbeddingCache, OpenAIEmbedder
from search_evals.retrieval import RRF, DenseRetriever, SQLiteBM25, execute, validate_hits

WORDS = ["alpha", "beta", "gamma", "medicine", "space"]


class FakeEmbedder:
    """Bag-of-words vectors over WORDS; counts how many texts it was asked to embed."""

    name = "fake-model"

    def __init__(self):
        self.calls, self.tokens = [], 0

    def embed(self, texts):
        self.calls.append(list(texts))
        self.tokens += sum(len(t.split()) for t in texts)
        rows = np.array([[t.lower().count(w) for w in WORDS] for t in texts], dtype=np.float32)
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.where(norms == 0, 1, norms)


@pytest.fixture
def data():
    corpus = {
        "1": {"title": "Alpha", "text": "alpha medicine"},
        "2": {"title": "Beta", "text": "beta space"},
        "3": {"title": "Gamma", "text": "gamma"},
    }
    queries = {"q": {"text": "alpha medicine"}, "r": {"text": "space"}}
    return Dataset(corpus, queries, {"q": {"1": 1}, "r": {"2": 1}}, "fingerprint-a", "test")


def test_dense_ranking_and_valid_hits(data, tmp_path):
    retriever = DenseRetriever(data, EmbeddingCache(tmp_path, FakeEmbedder()))
    hits = retriever.search(data.queries["q"], 3)
    assert hits[0]["doc_id"] == "1"
    validate_hits(hits, data, 3)
    assert [h["doc_id"] for h in retriever.search(data.queries["r"], 1)] == ["2"]


def test_ties_broken_by_doc_id(data, tmp_path):
    data.corpus = {"b": {"text": "alpha"}, "a": {"text": "alpha"}, "c": {"text": "beta"}}
    data.qrels = {"q": {"a": 1}}
    data.queries = {"q": {"text": "alpha"}}
    retriever = DenseRetriever(data, EmbeddingCache(tmp_path, FakeEmbedder()))
    assert [h["doc_id"] for h in retriever.search({"text": "alpha"}, 1)] == ["a"]
    assert [h["doc_id"] for h in retriever.search({"text": "alpha"}, 2)] == ["a", "b"]


def test_embeddings_computed_once_and_reused(data, tmp_path):
    first = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, first))
    assert len(first.calls) == 2  # corpus, then queries
    second = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, second))
    assert second.calls == []  # both loaded from disk
    refreshed = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, refreshed, refresh=True))
    assert len(refreshed.calls) == 2


def test_rebuilds_only_when_corpus_text_or_model_changes(data, tmp_path):
    DenseRetriever(data, EmbeddingCache(tmp_path, FakeEmbedder()))
    # New labels change the dataset fingerprint but not the text: nothing is re-embedded.
    data.fingerprint, data.qrels = "fingerprint-b", {"q": {"2": 3}}
    relabelled = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, relabelled))
    assert relabelled.calls == []
    # Changed document text re-embeds the corpus; query vectors are kept.
    data.corpus["3"] = {"title": "Gamma", "text": "gamma rays"}
    edited = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, edited))
    assert edited.calls == [[f"{d['title']}\n{d['text']}" for d in data.corpus.values()]]
    other = FakeEmbedder()
    other.name = "other-model"
    DenseRetriever(data, EmbeddingCache(tmp_path, other))
    assert len(other.calls) == 2


def test_query_vectors_shared_across_datasets(data, tmp_path):
    DenseRetriever(data, EmbeddingCache(tmp_path, FakeEmbedder()))
    first = dict(data.queries)
    data.queries = {"z": {"text": "beta"}}
    DenseRetriever(data, EmbeddingCache(tmp_path, FakeEmbedder()))
    data.queries = first  # the first dataset's queries weren't dropped
    again = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, again))
    assert again.calls == []


def test_only_new_queries_are_embedded(data, tmp_path):
    DenseRetriever(data, EmbeddingCache(tmp_path, FakeEmbedder()))
    data.queries["s"] = {"text": "gamma"}
    later = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, later))
    assert later.calls == [["gamma"]]


def test_interrupted_build_leaves_nothing_to_load(data, tmp_path):
    class Broken(FakeEmbedder):
        def embed(self, texts):
            raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        DenseRetriever(data, EmbeddingCache(tmp_path, Broken()))
    assert not list(tmp_path.glob("*.npy"))
    working = FakeEmbedder()
    DenseRetriever(data, EmbeddingCache(tmp_path, working))
    assert len(working.calls) == 2


def test_hybrid_fuses_bm25_and_dense(data, tmp_path):
    bm25 = SQLiteBM25(data, tmp_path / "index.sqlite")
    try:
        dense = DenseRetriever(data, EmbeddingCache(tmp_path / "embeddings", FakeEmbedder()))
        run = execute(data, RRF([bm25, dense]), "hybrid", {})
        assert not run["errors"]
        assert run["results"]["q"][0]["doc_id"] == "1"
    finally:
        bm25.close()


def test_openai_embedder_batches_retries_and_counts_tokens(monkeypatch):
    monkeypatch.setenv("OPENAI_TEST_KEY", "secret")
    monkeypatch.setattr(embeddings, "MAX_INPUTS", 2)
    monkeypatch.setattr(embeddings.time, "sleep", lambda seconds: None)
    received, failures = [], [1]  # fail the first request once with 429

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if failures:
                failures.pop()
                self.send_response(429)
                self.end_headers()
                return
            received.append((body, self.headers["Authorization"]))
            reply = {
                "data": [{"index": i, "embedding": [float(len(t)), 1.0]}
                         for i, t in reversed(list(enumerate(body["input"])))],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        embedder = OpenAIEmbedder(key_env="OPENAI_TEST_KEY",
                                  url=f"http://127.0.0.1:{server.server_port}/v1/embeddings")
        matrix = embedder.embed(["a", "bbb", "cc"])
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert [len(body["input"]) for body, _ in received] == [2, 1]  # batched by MAX_INPUTS
    assert received[0][0]["model"] == "text-embedding-3-small"
    assert received[0][1] == "Bearer secret"
    assert embedder.tokens == 10
    assert matrix.shape == (3, 2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1)
    assert matrix[1, 0] > matrix[0, 0]  # rows kept in input order despite reversed replies


def test_key_needed_only_when_embedding(data, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_TEST_KEY", raising=False)
    embedder = OpenAIEmbedder(key_env="OPENAI_TEST_KEY")
    with pytest.raises(ValueError, match="OPENAI_TEST_KEY is not set"):
        embedder.embed(["alpha"])
    # Stored embeddings (written by another embedder under the same model name) need no key.
    stored = FakeEmbedder()
    stored.name = embedder.name
    DenseRetriever(data, EmbeddingCache(tmp_path, stored))
    retriever = DenseRetriever(data, EmbeddingCache(tmp_path, embedder))
    assert retriever.search(data.queries["q"], 1)[0]["doc_id"] == "1"
    assert embedder.tokens == 0
