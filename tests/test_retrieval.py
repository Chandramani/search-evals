import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from search_evals.data import Dataset
from search_evals.evaluation import compare
from search_evals.report import pool, write_report
from search_evals.retrieval import (
    RRF,
    TFIDF,
    HTTPRetriever,
    SQLiteBM25,
    execute,
    load_run,
    save_run,
)


@pytest.fixture
def data(tmp_path):
    corpus = {
        "1": {"title": "Alpha evidence", "text": "alpha medicine science"},
        "2": {"title": "Beta evidence", "text": "beta astronomy space"},
    }
    queries = {"q": {"text": "alpha", "context": {"role": "reader"}, "filters": {}}}
    return Dataset(corpus, queries, {"q": {"1": 1}}, "fixture", "test")


def test_real_sqlite_index_roundtrip_and_fusion(data, tmp_path):
    db = SQLiteBM25(data, tmp_path / "index.sqlite")
    try:
        tfidf = TFIDF(data)
        fusion = RRF([db, tfidf])
        for retriever in (db, tfidf, fusion):
            result = execute(data, retriever, "local", {})
            assert result["results"]["q"][0]["doc_id"] == "1"
            save_run(tmp_path / "run.json", result)
            assert load_run(tmp_path / "run.json", data) == result
        assert db.search({"text": '" OR + ( ) *'}, 10) == []
    finally:
        db.close()


def test_index_rebuild_when_snapshot_changes(data, tmp_path):
    path = tmp_path / "index.sqlite"
    first = SQLiteBM25(data, path)
    first.close()
    data.corpus = {"3": {"title": "New", "text": "novel astronomy"}}
    data.fingerprint = "new"
    second = SQLiteBM25(data, path)
    try:
        assert second.search({"text": "alpha"}, 10) == []
        assert second.search({"text": "novel"}, 10)[0]["doc_id"] == "3"
    finally:
        second.close()


def test_http_adapter_transmits_context(data):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"results":[{"doc_id":"1","score":1}]}')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = HTTPRetriever(f"http://127.0.0.1:{server.server_port}/search")
        result = execute(data, adapter, "api", {"config_id": "v1"})
        assert not result["errors"]
        assert received[0]["context"] == {"role": "reader"}
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_report_escapes_content_and_pool_is_blind(data, tmp_path):
    class Search:
        def search(self, query, k):
            return [{"doc_id": "1", "score": 1}]

    result = execute(data, Search(), "<script>bad</script>", {})
    data.queries["q"]["text"] = "<script>bad</script>"
    write_report(tmp_path, data, [result, result], compare(data, result, result, samples=10))
    text = (tmp_path / "report.html").read_text()
    assert "<script>bad</script>" not in text
    assert "&lt;script&gt;" in text
    pool(data, [result], tmp_path / "pool.jsonl")
    row = json.loads((tmp_path / "pool.jsonl").read_text())
    assert row["grade"] is None
    assert "score" not in row and "rank" not in row
