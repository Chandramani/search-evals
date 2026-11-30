import csv
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# Published by BEIR; MD5 identifies the upstream artifact, not a security guarantee.
UPSTREAM_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_scifact(destination):
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        archive = Path(temp) / "scifact.zip"
        with urllib.request.urlopen(SOURCE, timeout=120) as source, archive.open("wb") as target:
            shutil.copyfileobj(source, target)
        if hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest() != UPSTREAM_MD5:
            raise ValueError("Upstream dataset checksum changed; refusing download")
        extracted = Path(temp) / "unpacked"
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                target = (extracted / item.filename).resolve()
                if not target.is_relative_to(extracted.resolve()):
                    raise ValueError("Unsafe archive path")
                if item.file_size > 100_000_000:
                    raise ValueError("Archive member too large")
            z.extractall(extracted)
        dataset = Dataset.load(extracted / "scifact", "test")
        dump(
            extracted / "scifact" / "provenance.json",
            {
                "source": SOURCE,
                "upstream_md5": UPSTREAM_MD5,
                "sha256": digest(archive),
                "documents": len(dataset.corpus),
                "test_queries": len(dataset.queries),
                "attribution": "SciFact (Wadden et al., 2020), BEIR (Thakur et al., 2021)",
                "license_url": "https://huggingface.co/datasets/BeIR/scifact",
            },
        )
        shutil.move(str(extracted / "scifact"), destination)
    return destination


def jsonl(path):
    with Path(path).open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def keyed(rows):
    result = {}
    for row in rows:
        key = str(row["_id"])
        if key in result:
            raise ValueError(f"Duplicate ID: {key}")
        result[key] = row
    return result


@dataclass
class Dataset:
    corpus: dict
    queries: dict
    qrels: dict
    fingerprint: str
    split: str

    @classmethod
    def load(cls, directory, split="test"):
        directory = Path(directory)
        # Any qrels/<split>.tsv: train/dev/test, or label sets such as "clicks" and "judged".
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", split):
            raise ValueError("Split must be lowercase letters, digits, '-' or '_'")
        paths = [
            directory / "corpus.jsonl",
            directory / "queries.jsonl",
            directory / "qrels" / f"{split}.tsv",
        ]
        corpus = keyed(jsonl(paths[0]))
        all_queries = keyed(jsonl(paths[1]))
        qrels = {}
        with paths[2].open() as file:
            for row in csv.DictReader(file, delimiter="\t"):
                qid, docid, score = row["query-id"], row["corpus-id"], int(row["score"])
                if qid not in all_queries or docid not in corpus or score < 0:
                    raise ValueError(f"Invalid judgment: {row}")
                if docid in qrels.get(qid, {}):
                    raise ValueError(f"Duplicate judgment: {qid}/{docid}")
                qrels.setdefault(qid, {})[docid] = score
        if not qrels or not corpus:
            raise ValueError("Empty corpus or judgments")
        queries = {q: all_queries[q] for q in sorted(qrels)}
        fingerprint = hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()
        return cls(corpus, queries, qrels, fingerprint, split)
