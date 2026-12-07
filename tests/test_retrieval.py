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


def test_missing_token_env_fails_at_startup(monkeypatch):
    monkeypatch.delenv("SEARCH_EVALS_TEST_TOKEN", raising=False)
    with pytest.raises(ValueError, match="SEARCH_EVALS_TEST_TOKEN is not set"):
        HTTPRetriever("http://127.0.0.1:9/search", token_env="SEARCH_EVALS_TEST_TOKEN")
    monkeypatch.setenv("SEARCH_EVALS_TEST_TOKEN", "secret")
    HTTPRetriever("http://127.0.0.1:9/search", token_env="SEARCH_EVALS_TEST_TOKEN")


def test_report_rounds_numbers(data, tmp_path):
    class Search:
        def search(self, query, k):
            return [{"doc_id": "2", "score": 2}, {"doc_id": "1", "score": 1}]

    result = execute(data, Search(), "run", {})
    write_report(tmp_path, data, [result, result], compare(data, result, result, samples=10))
    text = (tmp_path / "report.html").read_text()
    assert "<td>0.6309</td>" in text  # nDCG@10 with the relevant document at rank 2
    assert "0.63092975" not in text


def test_tfidf_run_builds_no_index(tmp_path, monkeypatch):
    from search_evals import cli

    data_dir = tmp_path / "data"
    (data_dir / "qrels").mkdir(parents=True)
    (data_dir / "corpus.jsonl").write_text(
        '{"_id": "1", "title": "Alpha", "text": "alpha medicine"}\n'
        '{"_id": "2", "title": "Beta", "text": "beta astronomy"}\n'
    )
    (data_dir / "queries.jsonl").write_text('{"_id": "q", "text": "alpha"}\n')
    (data_dir / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq\t1\t1\n")
    output = tmp_path / "runs" / "tfidf.json"
    monkeypatch.setattr(
        "sys.argv",
        ["search-evals", "run", "--data", str(data_dir), "--backend", "tfidf",
         "--name", "tfidf", "--output", str(output)],
    )
    cli.main()
    assert output.exists()
    assert not (output.parent / "index.sqlite").exists()
