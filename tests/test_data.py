import json

import pytest

from search_evals.data import Dataset


def test_beir_loading_split_and_fingerprint(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(json.dumps({"_id": "d", "text": "evidence"}) + "\n")
    (tmp_path / "queries.jsonl").write_text(
        "\n".join(json.dumps({"_id": q, "text": q}) for q in ("train", "test"))
    )
    (tmp_path / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\ntest\td\t1\n")
    dataset = Dataset.load(tmp_path)
    assert list(dataset.queries) == ["test"]
    assert dataset.fingerprint == Dataset.load(tmp_path).fingerprint
    (tmp_path / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\ntest\tunknown\t1\n")
    with pytest.raises(ValueError, match="Invalid judgment"):
        Dataset.load(tmp_path)


def test_review_import_new_snapshot_and_provenance(tmp_path):
    from search_evals.judgments import import_judgments

    source = tmp_path / "source"
    (source / "qrels").mkdir(parents=True)
    (source / "corpus.jsonl").write_text('{"_id":"d","text":"evidence"}\n')
    (source / "queries.jsonl").write_text('{"_id":"q","text":"query"}\n')
    (source / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq\td\t1\n")
    review = tmp_path / "review.jsonl"
    review.write_text(
        json.dumps(
            {
                "query_id": "q",
                "doc_id": "d",
                "grade": 3,
                "reviewer": "human",
                "rationale": "Direct evidence",
            }
        )
        + "\n"
    )
    output = tmp_path / "new"
    assert import_judgments(source, "test", review, output) == 1
    assert Dataset.load(output).qrels["q"]["d"] == 3
    assert Dataset.load(source).qrels["q"]["d"] == 1
    assert Dataset.load(output).fingerprint != Dataset.load(source).fingerprint
    with pytest.raises(ValueError, match="new directory"):
        import_judgments(source, "test", review, output)
    review.write_text('{"query_id":"q","doc_id":"d","grade":true}\n')
    with pytest.raises(ValueError, match="integers"):
        import_judgments(source, "test", review, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
