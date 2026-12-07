"""The command line end to end on a tiny dataset: outputs and documented exit codes."""

import json

import pytest

from search_evals import cli
from search_evals.data import Dataset
from search_evals.evaluation import compare, evaluate, gate
from search_evals.retrieval import execute, save_run
from search_evals.sweep import split_queries, sweep_title_weight

DOCS = {
    "1": ("Alpha guide", "alpha onboarding steps"),
    "2": ("Beta pricing", "beta plans and prices"),
    "3": ("Gamma security", "gamma encryption overview"),
    "4": ("Delta roadmap", "delta plans for next year"),
    "5": ("Notes", "alpha beta gamma delta mentioned in passing"),
}
QUERIES = {
    "q1": ("alpha guide", ["known"]), "q2": ("beta pricing", ["known"]),
    "q3": ("gamma security", ["topic"]), "q4": ("delta roadmap", ["topic"]),
}


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "data"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text("".join(
        json.dumps({"_id": d, "title": t, "text": x}) + "\n" for d, (t, x) in DOCS.items()))
    (root / "queries.jsonl").write_text("".join(
        json.dumps({"_id": q, "text": t, "tags": tags}) + "\n" for q, (t, tags) in QUERIES.items()))
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n" + "".join(f"q{i}\t{i}\t2\n" for i in range(1, 5)))
    return root


def main(monkeypatch, *argv):
    """Run the CLI; return its exit code (0 when it returns normally)."""
    monkeypatch.setattr("sys.argv", ["search-evals", *map(str, argv)])
    try:
        cli.main()
    except SystemExit as exit:
        return exit.code
    return 0


class Reversed:
    """A deliberately bad system: ranks the right document last."""

    def __init__(self, dataset):
        self.dataset = dataset

    def search(self, query, k):
        ids = sorted(self.dataset.corpus, reverse=True)
        return [{"doc_id": d, "score": float(len(ids) - i)} for i, d in enumerate(ids)][:k]


def test_validate_run_evaluate_compare(data, tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs"
    assert main(monkeypatch, "validate", "--data", data) == 0
    assert '"documents": 5' in capsys.readouterr().out
    assert main(monkeypatch, "run", "--data", data, "--name", "bm25",
                "--output", runs / "bm25.json") == 0
    assert main(monkeypatch, "evaluate", "--data", data, "--run", runs / "bm25.json",
                "--output", runs / "bm25.metrics.json") == 0
    metrics = json.loads((runs / "bm25.metrics.json").read_text())["aggregate"]
    assert {"Bpref", "nDCG'@10", "MAP@100"} <= set(metrics)
    assert main(monkeypatch, "compare", "--data", data, "--baseline", runs / "bm25.json",
                "--candidate", runs / "bm25.json", "--output", runs / "self") == 0
    comparison = json.loads((runs / "self" / "comparison.json").read_text())
    assert comparison["metrics"]["Success@3"]["delta"] == 0
    assert "Change (95% interval)" in (runs / "self" / "report.html").read_text()


def test_gate_exit_codes(data, tmp_path, monkeypatch):
    dataset = Dataset.load(data)
    runs = tmp_path / "runs"
    assert main(monkeypatch, "run", "--data", data, "--name", "bm25",
                "--output", runs / "bm25.json") == 0
    save_run(runs / "bad.json", execute(dataset, Reversed(dataset), "bad", {}))
    common = ["--data", data, "--baseline", runs / "bm25.json"]
    assert main(monkeypatch, "gate", *common, "--candidate", runs / "bm25.json",
                "--output", runs / "pass") == 0
    assert main(monkeypatch, "gate", *common, "--candidate", runs / "bad.json",
                "--output", runs / "fail") == 2
    assert not json.loads((runs / "fail" / "gate.json").read_text())["passed"]


def test_invalid_input_exits_1(tmp_path, monkeypatch, capsys):
    assert main(monkeypatch, "validate", "--data", tmp_path / "missing") == 1
    assert "search-evals:" in capsys.readouterr().err
    assert main(monkeypatch, "validate", "--data", tmp_path, "--split", "../x") == 1


def comparison_for(dataset, baseline, candidate):
    return compare(dataset, baseline, candidate, samples=200)


def test_slice_gate_catches_a_loss_hidden_in_one_tag(data):
    dataset = Dataset.load(data)

    class KnownOnlyBroken:
        """Perfect on 'topic' queries, wrong on 'known' ones."""

        def search(self, query, k):
            right = {v[0]: q for q, v in QUERIES.items()}[query["text"]]
            doc = right[1] if QUERIES[right][1] == ["topic"] else "5"
            return [{"doc_id": doc, "score": 1.0}]

    class Perfect:
        def search(self, query, k):
            right = {v[0]: q for q, v in QUERIES.items()}[query["text"]]
            return [{"doc_id": right[1], "score": 1.0}]

    base = execute(dataset, Perfect(), "perfect", {})
    cand = execute(dataset, KnownOnlyBroken(), "broken", {})
    result = comparison_for(dataset, base, cand)
    lenient = gate(result, max_drop=1.0)  # the overall drop is tolerated...
    assert lenient["passed"]
    strict = gate(result, max_drop=1.0, slice_metric="Success@3", max_slice_drop=0.1)
    assert not strict["passed"]  # ...but the 'known' tag lost everything
    assert any("'known'" in r for r in strict["reasons"])
    assert strict["slice_deltas"]["topic"] == 0
    with pytest.raises(ValueError, match="Unknown slice metric"):
        gate(result, slice_metric="Nope@3")


def test_require_significant_uses_the_interval(data):
    dataset = Dataset.load(data)

    class OneWrong:
        def search(self, query, k):
            right = {v[0]: q for q, v in QUERIES.items()}[query["text"]]
            return [{"doc_id": "5" if right == "q4" else right[1], "score": 1.0}]

    class Perfect:
        def search(self, query, k):
            right = {v[0]: q for q, v in QUERIES.items()}[query["text"]]
            return [{"doc_id": right[1], "score": 1.0}]

    result = comparison_for(dataset, execute(dataset, Perfect(), "p", {}),
                            execute(dataset, OneWrong(), "o", {}))
    assert result["delta_ndcg10"] == pytest.approx(-0.25)
    assert not gate(result, max_drop=0.01)["passed"]  # point estimate is a regression
    low, high = result["bootstrap"]["ci95"]
    assert high > -0.01  # the interval reaches zero with 4 queries
    assert gate(result, max_drop=0.01, require_significant=True)["passed"]


def test_judged_only_metrics_ignore_unjudged(data):
    dataset = Dataset.load(data)

    class UnjudgedFirst:
        def search(self, query, k):
            right = {v[0]: q for q, v in QUERIES.items()}[query["text"]]
            return [{"doc_id": "5", "score": 2.0}, {"doc_id": right[1], "score": 1.0}]

    aggregate = evaluate(dataset, execute(dataset, UnjudgedFirst(), "u", {}))["aggregate"]
    assert aggregate["nDCG@10"] < 1.0
    assert aggregate["nDCG'@10"] == pytest.approx(1.0)
    assert aggregate["Bpref"] == pytest.approx(1.0)


def test_split_queries_is_deterministic_and_disjoint(data):
    dataset = Dataset.load(data)
    tune, held = split_queries(dataset, holdout=0.5, seed=1)
    again, _ = split_queries(dataset, holdout=0.5, seed=1)
    assert set(tune.queries) == set(again.queries)
    assert not set(tune.queries) & set(held.queries)
    assert set(tune.queries) | set(held.queries) == set(dataset.queries)
    assert set(tune.qrels) <= set(tune.queries)


def test_sweep_tunes_on_one_half_and_reports_the_other(data, tmp_path, monkeypatch):
    dataset = Dataset.load(data)
    result = sweep_title_weight(dataset, tmp_path / "index.sqlite", [1, 3], holdout=0.5, seed=1)
    assert set(result["tuning_scores"]) == {"1", "3"}
    assert result["chosen"] in (1, 3)
    split = result["split"]
    assert split["tune_queries"] + split["held_out_queries"] == 4
    assert set(result["held_out"]) >= {"default", "chosen", "delta", "ci95"}
    assert main(monkeypatch, "sweep", "--data", data, "--values", 1, 2,
                "--output", tmp_path / "sweep" / "result.json") == 0
    assert json.loads((tmp_path / "sweep" / "result.json").read_text())["metric"] == "nDCG@10"


def test_trim_run_keeps_top_results_and_still_validates(data):
    from search_evals.retrieval import trim_run, validate_run

    dataset = Dataset.load(data)
    run = execute(dataset, Reversed(dataset), "r", {})
    trimmed = trim_run(run, 2)
    assert trimmed["stored_depth"] == 2 and trimmed["k"] == run["k"]
    assert all(len(hits) <= 2 for hits in trimmed["results"].values())
    assert trimmed["results"]["q1"] == run["results"]["q1"][:2]
    validate_run(trimmed, dataset)
    assert len(run["results"]["q1"]) == 5  # the original is untouched
