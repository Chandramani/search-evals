"""Make a publishable copy of a private dataset: metadata only, names replaced.

Starts from a dataset built by `import-index` (or any BEIR dataset) and writes a
new one that keeps only the fields you list, builds each document's searchable
text from those fields (the original body text is dropped), replaces names with
placeholders, and gives documents and queries new IDs. The same name always
gets the same placeholder, so queries still match titles after masking.

The masking list and the old-to-new ID map hold the real names and IDs: keep
them out of version control. Nothing here decides what's safe to publish; read
the output before you do.

Masking list: JSON list of {"pattern", "replacement", "category"}. Patterns
are case-insensitive regular expressions, applied in order; put longer or more
specific ones (URLs, domains) first.
"""

import hashlib
import re
from collections import Counter
from pathlib import Path

from .data import Dataset, dump, jsonl
from .index_import import write_jsonl


class Masker:
    def __init__(self, rules):
        self.rules = [(re.compile(r["pattern"], re.IGNORECASE), r["replacement"],
                       r.get("category", "other")) for r in rules]
        self.counts = Counter()

    def __call__(self, text):
        if not isinstance(text, str):
            return text
        for pattern, replacement, category in self.rules:
            text, n = pattern.subn(replacement, text)
            self.counts[category] += n
        return re.sub(r"[ \t]+", " ", text).strip()

    def value(self, value):
        if isinstance(value, list):
            return [self(v) for v in value]
        return self(value)


def query_id(text):
    return "q-" + hashlib.sha1(text.encode()).hexdigest()[:10]


def anonymise(source, output, masking, keep, text_fields, labels=None, id_map=None,
              source_split="test", prefix="d"):
    """Write a masked, metadata-only copy of `source` to `output`.

    keep: corpus fields to publish besides _id and title (e.g. category, tags).
    text_fields: kept fields joined into each document's `text`.
    labels: {split name: path to a JSONL of {"query_id", "doc_id", "grade"}} in
        the source's IDs. Each becomes qrels/<name>.tsv: the source labels,
        overridden by these grades where they cover a pair.
    Writes the source labels as qrels/clicks.tsv. Returns provenance counts.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    dataset = Dataset.load(source, source_split)
    mask = Masker(masking)

    width = len(str(len(dataset.corpus)))
    doc_ids = {old: f"{prefix}{i:0{width}d}" for i, old in enumerate(dataset.corpus, 1)}
    corpus = []
    for old, doc in dataset.corpus.items():
        row = {"_id": doc_ids[old], "title": mask(doc.get("title", ""))}
        for field in keep:
            if doc.get(field) not in (None, "", []):
                row[field] = mask.value(doc[field])
        parts = []
        for field in text_fields:
            value = row.get(field)
            parts.append(", ".join(value) if isinstance(value, list) else value)
        row["text"] = " · ".join(p for p in parts if p)
        corpus.append(row)

    # Masking can make two phrases identical; they become one query with merged labels.
    query_ids, queries = {}, {}
    for old, query in dataset.queries.items():
        text = mask(query["text"])
        new = query_id(text)
        query_ids[old] = new
        queries.setdefault(new, {"_id": new, "text": text,
                                 **{k: v for k, v in query.items() if k in ("tags",)}})

    def remap(pairs):
        merged = {}
        for qid, doc, grade in pairs:
            if qid in query_ids and doc in doc_ids:
                key = (query_ids[qid], doc_ids[doc])
                merged[key] = max(merged.get(key, grade), grade)
        return merged

    base = remap((q, d, g) for q, docs in dataset.qrels.items() for d, g in docs.items())
    splits = {"clicks": base}
    for name, path in (labels or {}).items():
        graded = {}
        for row in jsonl(path):
            if row.get("grade") is not None and row["query_id"] in query_ids and row["doc_id"] in doc_ids:
                key = (query_ids[row["query_id"]], doc_ids[row["doc_id"]])
                graded[key] = int(row["grade"])  # a reviewed grade replaces the click label
        splits[name] = {**base, **graded}

    output.mkdir(parents=True, exist_ok=True)
    (output / "qrels").mkdir(exist_ok=True)
    write_jsonl(output / "corpus.jsonl", corpus)
    labelled = {q for split in splits.values() for q, _ in split}
    write_jsonl(output / "queries.jsonl", [q for q in queries.values() if q["_id"] in labelled])
    for name, pairs in splits.items():
        with (output / "qrels" / f"{name}.tsv").open("w") as file:
            file.write("query-id\tcorpus-id\tscore\n")
            for (qid, doc), grade in sorted(pairs.items()):
                file.write(f"{qid}\t{doc}\t{grade}\n")
    provenance = {
        "documents": len(corpus),
        "queries": len(labelled),
        "queries_merged_by_masking": len(dataset.queries) - len(queries),
        "fields": ["_id", "title", "text", *keep],
        "text": f"built from {', '.join(text_fields)}; original body text not included",
        "replacements": dict(sorted(mask.counts.items())),
        "label_sets": {name: len(pairs) for name, pairs in splits.items()},
    }
    dump(output / "provenance.json", provenance)
    if id_map:
        dump(id_map, {"documents": doc_ids, "queries": query_ids})
    for name in splits:
        Dataset.load(output, name)
    return provenance


def leftovers(directory, names=(), patterns=None):
    """Lines of the published files that still match a real name or a risky pattern.

    names: real names that must not appear (from the masking list's source).
    Returns [(file, line number, what matched)] for a person to review.
    """
    patterns = patterns or {
        "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
        "url": r"https?://|www\.",
        "money": r"[$€£]\s?\d",
    }
    checks = [(label, re.compile(p, re.IGNORECASE)) for label, p in patterns.items()]
    checks += [("name", re.compile(r"\b" + re.escape(n) + r"\b", re.IGNORECASE))
               for n in names if len(n) > 2]
    found = []
    for path in sorted(Path(directory).rglob("*")):
        if path.suffix not in (".jsonl", ".tsv", ".json", ".md") or not path.is_file():
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for label, check in checks:
                match = check.search(line)
                if match:
                    found.append((str(path), number, f"{label}: {match.group(0)}"))
    return found
