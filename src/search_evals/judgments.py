"""Import reviewed pools as a new, versioned BEIR dataset."""

import csv
import shutil
import tempfile
from pathlib import Path

from .data import Dataset, dump, jsonl


def import_judgments(source, split, reviewed, output):
    source, output = Path(source), Path(output)
    dataset = Dataset.load(source, split)
    if output.exists():
        raise ValueError("Output dataset must be a new directory")
    judgments = {q: dict(docs) for q, docs in dataset.qrels.items()}
    seen, records = set(), []
    for row in jsonl(reviewed):
        grade = row.get("grade")
        if grade is None:
            continue
        qid, docid = row["query_id"], row["doc_id"]
        if qid not in dataset.queries or docid not in dataset.corpus:
            raise ValueError("Judgment references an unknown query or document")
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError("Grades must be integers from 0 to 3")
        if not row.get("reviewer", "").strip() or not row.get("rationale", "").strip():
            raise ValueError("Reviewed labels require reviewer and rationale")
        if (qid, docid) in seen:
            raise ValueError("Duplicate reviewed query/document pair")
        seen.add((qid, docid))
        judgments.setdefault(qid, {})[docid] = grade
        records.append(row)
    if not records:
        raise ValueError("No reviewed labels to import")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        shutil.copytree(source, staged)
        with (staged / "qrels" / f"{split}.tsv").open("w") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(["query-id", "corpus-id", "score"])
            for qid, docs in sorted(judgments.items()):
                for docid, grade in sorted(docs.items()):
                    writer.writerow([qid, docid, grade])
        dump(
            staged / "review-provenance.json",
            {
                "parent_fingerprint": dataset.fingerprint,
                "split": split,
                "rubric": "0 irrelevant; 1 related; 2 useful; 3 directly satisfies need",
                "records": records,
            },
        )
        Dataset.load(staged, split)
        shutil.move(str(staged), output)
    return len(records)
