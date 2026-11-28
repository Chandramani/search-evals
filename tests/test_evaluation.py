import math

import pytest

from search_evals.data import Dataset
from search_evals.evaluation import compare, evaluate, gate
from search_evals.retrieval import execute, load_run, save_run


@pytest.fixture
def dataset():
    return Dataset(
        {
            "a": {"title": "Alpha", "text": "alpha"},
            "b": {"title": "Beta", "text": "beta"},
            "c": {"title": "Gamma", "text": "gamma"},
        },
        {"q1": {"text": "alpha", "tags": ["known"]}, "q2": {"text": "beta"}},
        {"q1": {"a": 1, "b": 0}, "q2": {"b": 1}},
        "fixture",
        "test",
    )


def run(dataset, results):
    return {
        "schema_version": 1,
        "dataset": dataset.fingerprint,
        "split": "test",
        "k": 100,
        "name": "test",
        "config": {},
        "results": results,
        "latency_ms": {q: 1.0 for q in dataset.queries},
        "errors": {},
    }


def test_metrics_against_hand_calculated_ranking(dataset):
    result = evaluate(
        dataset,
        run(dataset, {"q1": [{"doc_id": "c", "score": 2}, {"doc_id": "a", "score": 1}], "q2": []}),
    )
    metrics = result["aggregate"]
    assert metrics["nDCG@10"] == pytest.approx((1 / math.log2(3)) / 2)
    assert metrics["RR@10"] == 0.25
    assert metrics["Success@3"] == 0.5
    assert metrics["R@50"] == 0.5
    assert metrics["P@5"] == pytest.approx(0.1)
    assert metrics["P@10"] == pytest.approx(0.05)
    assert metrics["MAP@100"] == pytest.approx(0.25)
    assert result["slices"]["known"]["RR@10"] == 0.5


def test_missing_results_rejected(dataset, tmp_path):
    invalid = run(dataset, {"q1": []})
    save_run(tmp_path / "run.json", invalid)
    with pytest.raises(ValueError, match="every query"):
        load_run(tmp_path / "run.json", dataset)


def test_fingerprint_rejected(dataset, tmp_path):
    invalid = run(dataset, {"q1": [], "q2": []})
    invalid["dataset"] = "different"
    save_run(tmp_path / "run.json", invalid)
    with pytest.raises(ValueError, match="fingerprint"):
        load_run(tmp_path / "run.json", dataset)


def test_duplicate_and_unknown_hits_rejected(dataset, tmp_path):
    for hits in ([{"doc_id": "a", "score": 1}] * 2, [{"doc_id": "absent", "score": 1}]):
        invalid = run(dataset, {"q1": hits, "q2": []})
        save_run(tmp_path / "run.json", invalid)
        with pytest.raises(ValueError):
            load_run(tmp_path / "run.json", dataset)


def test_bootstrap_and_regression_gate(dataset):
    good = run(dataset, {"q1": [{"doc_id": "a", "score": 1}], "q2": [{"doc_id": "b", "score": 1}]})
    bad = run(dataset, {"q1": [], "q2": []})
    result = compare(dataset, good, bad, samples=100)
    assert result["delta_ndcg10"] == -1
    assert result["bootstrap"]["ci95"] == [-1, -1]
    assert not gate(result)["passed"]
    assert gate(compare(dataset, good, good, samples=100))["passed"]


def test_service_failures_count_as_empty_not_dropped(dataset):
    class Broken:
        def search(self, query, k):
            raise TimeoutError("do not persist secret")

    result = execute(dataset, Broken(), "broken", {})
    assert evaluate(dataset, result)["aggregate"]["error_rate"] == 1
    assert result["errors"] == {"q1": "TimeoutError", "q2": "TimeoutError"}
    assert "secret" not in str(result)


def test_no_positive_queries_excluded_explicitly(dataset):
    dataset.qrels["q2"] = {"b": 0}
    result = evaluate(dataset, run(dataset, {"q1": [{"doc_id": "a", "score": 1}], "q2": []}))
    assert result["positive_queries"] == 1
    assert result["no_positive_queries"] == ["q2"]
    assert result["aggregate"]["nDCG@10"] == 1


def test_generic_query_assertions_are_hard_gate(dataset):
    dataset.queries["q1"]["assertions"] = {"forbidden_doc_ids": ["a"]}
    result = run(dataset, {"q1": [{"doc_id": "a", "score": 1}], "q2": []})
    metrics = evaluate(dataset, result)
    assert metrics["aggregate"]["assertion_failure_rate"] == 0.5
    assert not gate(compare(dataset, result, result, samples=10))["passed"]


def test_equal_scores_preserve_explicit_run_order(dataset):
    result = run(
        dataset, {"q1": [{"doc_id": "c", "score": 1}, {"doc_id": "a", "score": 1}], "q2": []}
    )
    assert evaluate(dataset, result)["aggregate"]["RR@10"] == 0.25


def test_map_multiple_relevant_documents_and_cutoff(dataset):
    dataset.qrels["q1"] = {"a": 1, "b": 1}
    result = run(
        dataset,
        {
            "q1": [
                {"doc_id": "a", "score": 3},
                {"doc_id": "c", "score": 2},
                {"doc_id": "b", "score": 1},
            ],
            "q2": [],
        },
    )
    metrics = evaluate(dataset, result)
    assert metrics["per_query"]["q1"]["AP@100"] == pytest.approx((1 + 2 / 3) / 2)
    assert metrics["aggregate"]["MAP@100"] == pytest.approx((1 + 2 / 3) / 4)
    assert metrics["slices"]["known"]["P@5"] == pytest.approx(2 / 5)
    result["k"] = 50
    with pytest.raises(ValueError, match="MAP@100"):
        evaluate(dataset, result)
