import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from search_evals.data import Dataset, jsonl
from search_evals.index_import import import_index, pick
from search_evals.judge import ClaudeJudge, agreement, judge_pool, label_sample
from search_evals.judgments import import_judgments
from search_evals.report import pool
from search_evals.retrieval import SQLiteBM25, execute

ROOT = Path(__file__).resolve().parents[1]


def hit(doc_id, name, text="", clicks=(), **extra):
    source = {
        "document_id": doc_id,
        "name": name,
        "content": [{"para": text, "page_number": "1"}] if text else [],
        "content_type": "application/pdf",
        "content_category": "Guides",
        "folder_name": "Enablement",
        "custom_attribute": {"tags": [{"name": "onboarding"}]},
        "owner": {"name": "Pat Example", "email": "pat@example.com"},
        "tenant_id": "tenant-1",
        "users": ["u1"],
        "document_analytics": {"views": 9},
        "clicks": [{"name": [phrase], "count": count} for phrase, count in clicks],
        **extra,
    }
    return {"_index": "document", "_id": f"x-{doc_id}", "_source": source}


@pytest.fixture
def export(tmp_path):
    hits = [
        hit("d1", "Pricing guide", "How pricing works. Contact sam@example.org for help.",
            clicks=[("pricing", 3), ("Pricing  Guide", 1)]),
        hit("d2", "Security overview", "Encryption at rest and in transit.",
            clicks=[("security", 1)]),
        hit("d3", "Product demo video"),  # no text: searchable by title only
    ]
    path = tmp_path / "export.json"
    path.write_text(json.dumps({"took": 1, "hits": {"total": {"value": 3}, "hits": hits}}))
    return path


def test_pick_flattens_lists():
    value = {"a": [{"b": "x"}, {"b": "y"}], "c": {"d": "z"}}
    assert pick(value, "a[].b") == ["x", "y"]
    assert pick(value, "c.d") == ["z"]
    assert pick(value, "missing.path") == []


def test_import_keeps_search_fields_and_drops_personal_ones(export, tmp_path):
    output = import_index(export, tmp_path / "cms")
    corpus = {d["_id"]: d for d in jsonl(output / "corpus.jsonl")}
    assert set(corpus) == {"d1", "d2", "d3"}
    d1 = corpus["d1"]
    assert d1["title"] == "Pricing guide"
    assert "[email]" in d1["text"] and "sam@example.org" not in d1["text"]
    assert d1["category"] == "Guides" and d1["tags"] == ["onboarding"]
    raw = (output / "corpus.jsonl").read_text()
    for private in ("Pat Example", "pat@example.com", "tenant-1", "views", "owner"):
        assert private not in raw
    assert corpus["d3"]["text"] == ""
    queries = {q["text"]: q for q in jsonl(output / "queries.jsonl")}
    assert set(queries) == {"pricing", "pricing guide", "security"}  # normalised phrases
    dataset = Dataset.load(output, "test")
    assert dataset.qrels[queries["pricing"]["_id"]] == {"d1": 2}
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["click_pairs"] == 3 and provenance["documents_with_text"] == 2


def test_import_accepts_a_bare_hits_list_and_a_mapping(tmp_path):
    hits = [{"_source": {"uid": "a", "heading": "Alpha", "body": "alpha text",
                         "searches": [{"q": "alpha", "n": 2}]}}]
    path = tmp_path / "hits.json"
    path.write_text(json.dumps(hits))
    mapping = {"id": "uid", "title": "heading", "text": ["body"], "keep": {},
               "clicks": {"field": "searches", "phrase": "q", "count": "n"}}
    dataset = Dataset.load(import_index(path, tmp_path / "out", mapping), "test")
    assert list(dataset.corpus) == ["a"]
    assert list(dataset.qrels.values()) == [{"a": 2}]


def test_import_refuses_existing_output(export, tmp_path):
    (tmp_path / "cms").mkdir()
    with pytest.raises(ValueError, match="new directory"):
        import_index(export, tmp_path / "cms")


class FakeClient:
    """Stands in for anthropic.Anthropic(): grades a candidate 3 if its title is in the query."""

    def __init__(self):
        self.requests = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **request):
        self.requests.append(request)
        text = request["messages"][0]["content"]
        query = text.split("<search_phrase>")[1].split("</search_phrase>")[0]
        titles = [part.split("</title>")[0] for part in text.split("<title>")[1:]]
        grades = [{"candidate": i, "grade": 3 if t.lower().startswith(query) else 0,
                   "rationale": "title match" if t.lower().startswith(query) else "unrelated"}
                  for i, t in enumerate(titles, 1)]
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=json.dumps({"grades": grades}))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        )


@pytest.fixture
def pooled(export, tmp_path):
    output = import_index(export, tmp_path / "cms")
    dataset = Dataset.load(output, "test")
    bm25 = SQLiteBM25(dataset, tmp_path / "index.sqlite")
    try:
        run = execute(dataset, bm25, "bm25", {})
    finally:
        bm25.close()

    class Everything:  # a second system that returns every document
        def search(self, query, k):
            return [{"doc_id": d, "score": 1.0 / (i + 1)} for i, d in enumerate(dataset.corpus)]

    pool(dataset, [run, execute(dataset, Everything(), "all", {})], tmp_path / "pool.jsonl")
    return output, tmp_path / "pool.jsonl"


def test_judge_grades_resumes_and_imports(pooled, tmp_path):
    dataset_dir, pool_path = pooled
    client = FakeClient()
    judge = ClaudeJudge(client=client)
    out = tmp_path / "judged.jsonl"
    assert judge_pool(pool_path, out, judge, limit=1) == 1
    assert judge_pool(pool_path, out, judge) == 2  # the other two queries only
    assert judge_pool(pool_path, out, judge) == 0  # nothing left: no calls
    assert judge.calls == 3 and judge.input_tokens == 300
    assert client.requests[0]["model"] == "claude-haiku-5-5"
    assert client.requests[0]["output_config"]["format"]["type"] == "json_schema"
    rows = list(jsonl(out))
    assert all(r["reviewer"] == "llm:claude-haiku-5-5" and r["rationale"] for r in rows)
    assert "text" not in rows[0]
    count = import_judgments(dataset_dir, "test", out, tmp_path / "cms-judged")
    assert count == len(rows)
    assert Dataset.load(tmp_path / "cms-judged", "test").fingerprint != Dataset.load(
        dataset_dir, "test").fingerprint


def test_judge_needs_key_without_a_client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ClaudeJudge()


def test_label_sample_is_blind_and_balanced(pooled, tmp_path):
    _, pool_path = pooled
    judged = tmp_path / "judged.jsonl"
    judge_pool(pool_path, judged, ClaudeJudge(client=FakeClient()))
    sample = tmp_path / "to-label.jsonl"
    count = label_sample(pool_path, sample, judged, size=4)
    rows = list(jsonl(sample))
    assert count == len(rows) == 4
    assert all(r["grade"] is None and r["reviewer"] == "" for r in rows)
    grades = {(r["query_id"], r["doc_id"]): r["grade"] for r in jsonl(judged)}
    picked = [grades[(r["query_id"], r["doc_id"])] for r in rows]
    assert 0 in picked and 3 in picked  # both judge grades represented


def test_agreement_matches_hand_calculation():
    keys = [("q", str(i)) for i in range(4)]
    human = [{"query_id": q, "doc_id": d, "grade": g} for (q, d), g in zip(keys, [3, 2, 0, 1], strict=True)]
    model = [{"query_id": q, "doc_id": d, "grade": g} for (q, d), g in zip(keys, [3, 0, 0, 1], strict=True)]
    result = agreement(human, model)
    assert result["pairs"] == 4
    assert result["exact"] == 0.75
    assert result["binary"] == 0.75
    # observed 0.75; expected 0.5*0.25 + 0.5*0.75 = 0.5; kappa = 0.25 / 0.5
    assert result["kappa"] == pytest.approx(0.5)


def test_no_private_names_in_the_repo():
    banned = ["gtm" + "buddy", "gtm " + "buddy", "gtm_" + "content_type", "bob-" + "documents"]
    for folder in ("src", "tests", "docs", "examples", "benchmarks"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".md", ".json", ".txt", ".jsonl"):
                text = path.read_text(errors="ignore").lower()
                assert not any(word in text for word in banned), path
    assert not any(word in (ROOT / "README.md").read_text().lower() for word in banned)


MASKING = [
    {"pattern": r"https?://\S*example\.com\S*", "replacement": "https://acme.example", "category": "company"},
    {"pattern": r"\bpricing\b", "replacement": "Plans", "category": "product"},
    {"pattern": r"(?<![\w])Pat\s+Example(?![\w])", "replacement": "Person 1", "category": "person"},
]


def test_anonymise_metadata_only_masked_and_renumbered(export, tmp_path):
    from search_evals.anonymise import anonymise, leftovers

    source = import_index(export, tmp_path / "cms")
    judged = tmp_path / "judged.jsonl"
    dataset = Dataset.load(source, "test")
    pricing = next(q for q, v in dataset.queries.items() if v["text"] == "pricing")
    judged.write_text(json.dumps({"query_id": pricing, "doc_id": "d1", "grade": 3}) + "\n"
                      + json.dumps({"query_id": pricing, "doc_id": "d2", "grade": 0}) + "\n")
    out = tmp_path / "public"
    result = anonymise(source, out, MASKING, keep=["category", "tags"],
                       text_fields=["category", "tags"], labels={"judged": judged},
                       id_map=tmp_path / "idmap.json")
    corpus = [json.loads(line) for line in (out / "corpus.jsonl").read_text().splitlines()]
    assert [d["_id"] for d in corpus] == ["d1", "d2", "d3"]
    assert {k for d in corpus for k in d} <= {"_id", "title", "text", "category", "tags"}
    assert corpus[0]["title"] == "Plans guide"  # masked
    assert corpus[0]["text"] == "Guides · onboarding"  # built from metadata, body text dropped
    assert "How pricing works" not in (out / "corpus.jsonl").read_text()
    queries = {q["text"] for q in jsonl(out / "queries.jsonl")}
    assert queries == {"Plans", "Plans guide", "security"}  # same placeholder in queries
    clicks = Dataset.load(out, "clicks")
    graded = Dataset.load(out, "judged")
    plans = next(q for q, v in clicks.queries.items() if v["text"] == "Plans")
    assert clicks.qrels[plans] == {"d1": 2}
    assert graded.qrels[plans] == {"d1": 3, "d2": 0}  # judge grades replace click labels
    assert result["replacements"]["product"] >= 3
    idmap = json.loads((tmp_path / "idmap.json").read_text())
    assert idmap["documents"]["d1"] == "d1" and pricing in idmap["queries"]
    assert leftovers(out, names=["Pat Example", "sam@example.org"]) == []


def test_anonymise_merges_queries_that_mask_to_the_same_text(export, tmp_path):
    from search_evals.anonymise import anonymise

    source = import_index(export, tmp_path / "cms")
    rules = [{"pattern": r"\b(pricing|security)\b", "replacement": "topic", "category": "x"}]
    result = anonymise(source, tmp_path / "public", rules, keep=[], text_fields=[])
    assert result["queries_merged_by_masking"] == 1
    merged = Dataset.load(tmp_path / "public", "clicks")
    topic = next(q for q, v in merged.queries.items() if v["text"] == "topic")
    assert merged.qrels[topic] == {"d1": 2, "d2": 2}


def test_leftovers_flags_names_and_risky_patterns(tmp_path):
    from search_evals.anonymise import leftovers

    (tmp_path / "corpus.jsonl").write_text(
        '{"title": "Call Jordan Lee at jordan@corp.test"}\n{"title": "Plan: $40 per seat"}\n')
    found = {what.split(":")[0] for _, _, what in leftovers(tmp_path, names=["Jordan Lee"])}
    assert found == {"email", "money", "name"}


def test_named_splits_load_and_bad_names_are_refused(export, tmp_path):
    source = import_index(export, tmp_path / "cms")
    (source / "qrels" / "clicks.tsv").write_text((source / "qrels" / "test.tsv").read_text())
    assert Dataset.load(source, "clicks").split == "clicks"
    with pytest.raises(ValueError, match="Split must be"):
        Dataset.load(source, "../escape")
