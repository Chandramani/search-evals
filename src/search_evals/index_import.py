"""Turn a search-index export (Elasticsearch/OpenSearch hits) into a BEIR dataset.

A CMS index usually holds more than search needs: owners, emails, user and team
IDs, analytics. The converter keeps only the fields named in a mapping, masks
email addresses in text, and turns logged search clicks into queries and
click labels. Keep exports and converted datasets out of version control.

Mapping roles (paths are dotted; `[]` flattens a list):

    id        document ID
    title     document title
    text      list of paths joined into the searchable text
    keep      {output field: path} for extra metadata worth keeping
    clicks    {"field", "phrase", "count"}: per-document list of search phrases
              and how often each led to a click on this document
"""

import hashlib
import json
import re
from pathlib import Path

from .data import Dataset, digest, dump

DEFAULT_MAPPING = {
    "id": "document_id",
    "title": "name",
    "text": ["description", "metadata.content", "content[].para"],
    "keep": {
        "content_type": "content_type",
        "category": "content_category",
        "folder": "folder_name",
        "tags": "custom_attribute.tags[].name",
    },
    "clicks": {"field": "clicks", "phrase": "name", "count": "count"},
}
CLICK_GRADE = 2  # "useful" on the 0-3 rubric: someone chose it for this search
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def pick(value, path):
    """All values at a dotted path, flattening lists marked with []."""
    values = [value]
    for part in path.split("."):
        flatten = part.endswith("[]")
        key = part[:-2] if flatten else part
        found = []
        for item in values:
            child = item.get(key) if isinstance(item, dict) else None
            if child is None:
                continue
            if flatten and isinstance(child, list):
                found.extend(child)
            else:
                found.append(child)
        values = found
    return [v for v in values if v not in (None, "", [], {})]


def text_of(values):
    parts = []
    for value in values:
        if isinstance(value, list):
            parts.extend(str(v) for v in value if v not in (None, ""))
        elif not isinstance(value, dict):
            parts.append(str(value))
    return EMAIL.sub("[email]", "\n".join(p.strip() for p in parts if str(p).strip()))


def normalise(phrase):
    return re.sub(r"\s+", " ", phrase).strip().lower()


def load_hits(path):
    export = json.loads(Path(path).read_text())
    if isinstance(export, dict) and "hits" in export:
        export = export["hits"]["hits"] if isinstance(export["hits"], dict) else export["hits"]
    if not isinstance(export, list):
        raise ValueError("Expected a list of hits or an Elasticsearch response with hits.hits")
    return [hit.get("_source", hit) for hit in export]


def import_index(export_path, output, mapping=None):
    """Write corpus.jsonl, queries.jsonl, qrels/test.tsv and provenance.json."""
    mapping = {**DEFAULT_MAPPING, **(mapping or {})}
    output = Path(output)
    if output.exists():
        raise ValueError(f"Output dataset must be a new directory: {output}")
    sources = load_hits(export_path)
    corpus, clicks = {}, {}
    for source in sources:
        ids = pick(source, mapping["id"])
        if not ids:
            continue
        doc_id = str(ids[0])
        if doc_id in corpus:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        title = text_of(pick(source, mapping["title"])[:1])
        doc = {"_id": doc_id, "title": title,
               "text": text_of(v for path in mapping["text"] for v in pick(source, path))}
        for field, path in mapping.get("keep", {}).items():
            values = pick(source, path)
            if values:
                doc[field] = values if "[]" in path else values[0]
        corpus[doc_id] = doc
        rule = mapping.get("clicks") or {}
        for click in pick(source, rule["field"]) if rule else []:
            for entry in click if isinstance(click, list) else [click]:
                phrase = entry.get(rule["phrase"]) if isinstance(entry, dict) else None
                phrase = normalise(" ".join(phrase) if isinstance(phrase, list) else phrase or "")
                if phrase:
                    count = entry.get(rule.get("count", "count"), 1) or 1
                    clicks.setdefault(phrase, {}).setdefault(doc_id, 0)
                    clicks[phrase][doc_id] += count
    if not corpus:
        raise ValueError("No documents with an ID were found")
    if not clicks:
        raise ValueError("No search clicks were found; supply queries and judgments separately")
    queries = {}
    for phrase in sorted(clicks):
        qid = "q-" + hashlib.sha1(phrase.encode()).hexdigest()[:10]
        queries[qid] = {"_id": qid, "text": phrase, "tags": ["click"]}
    output.mkdir(parents=True)
    (output / "qrels").mkdir()
    write_jsonl(output / "corpus.jsonl", corpus.values())
    write_jsonl(output / "queries.jsonl", queries.values())
    by_phrase = {q["text"]: qid for qid, q in queries.items()}
    with (output / "qrels" / "test.tsv").open("w") as file:
        file.write("query-id\tcorpus-id\tscore\n")
        for phrase in sorted(clicks):
            for doc_id in sorted(clicks[phrase]):
                file.write(f"{by_phrase[phrase]}\t{doc_id}\t{CLICK_GRADE}\n")
    dump(output / "provenance.json", {
        "source_sha256": digest(export_path),
        "documents": len(corpus),
        "documents_with_text": sum(bool(d["text"]) for d in corpus.values()),
        "queries": len(queries),
        "click_pairs": sum(len(docs) for docs in clicks.values()),
        "labels": f"clicked documents, grade {CLICK_GRADE}",
        "kept_fields": ["_id", "title", "text", *mapping.get("keep", {})],
        "note": "All other source fields were dropped. Email addresses in text are masked.",
    })
    Dataset.load(output, "test")
    return output


def write_jsonl(path, rows):
    with Path(path).open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
