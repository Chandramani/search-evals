"""An LLM relevance judge for pooled candidates, and a check of how far to trust it.

`judge_pool` fills the `grade`, `reviewer` and `rationale` fields of a pool
written by `search-evals pool`, one model call per query. The output file is
also the cache: rows already graded are skipped, so an interrupted run resumes.
The result imports with `search-evals import-judgments` like human labels.

A model judge is only worth using after measuring it against human labels:
`agreement` compares its grades with a small hand-labelled sample.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

from .data import jsonl

MODEL = "claude-haiku-5-5"
# USD per million tokens (input, output) for prompts up to 100K tokens; checked 2026-11-30.
PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
EXCERPT_CHARS = 2000
RUBRIC = """You judge search results for an employee searching their company's content library \
(guides, decks, product documents, videos, articles).

Grade each candidate for the search phrase on this scale:
3 directly satisfies the need: the document the searcher was most likely looking for, or one \
that fully answers it. A short phrase that clearly names this document's title counts.
2 useful: relevant and worth opening for this search.
1 related: same general topic, but unlikely to help with this search.
0 irrelevant.

Judge from the title and excerpt only. Search phrases are often short or partial titles. \
Give a one-sentence rationale for each grade."""


def schema():
    item = {
        "type": "object",
        "properties": {
            "candidate": {"type": "integer"},
            "grade": {"type": "integer", "enum": [0, 1, 2, 3]},
            "rationale": {"type": "string"},
        },
        "required": ["candidate", "grade", "rationale"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"grades": {"type": "array", "items": item}},
        "required": ["grades"],
        "additionalProperties": False,
    }


def prompt(query, candidates):
    blocks = []
    for number, row in enumerate(candidates, 1):
        excerpt = (row.get("text") or "")[:EXCERPT_CHARS] or "(no text: title only)"
        blocks.append(f"<candidate number=\"{number}\">\n<title>{row.get('title', '')}</title>\n"
                      f"<excerpt>{excerpt}</excerpt>\n</candidate>")
    return (f"<search_phrase>{query}</search_phrase>\n\n" + "\n\n".join(blocks)
            + f"\n\nGrade all {len(candidates)} candidates.")


class ClaudeJudge:
    """Grades one query's candidates per call, with structured output."""

    def __init__(self, model=MODEL, effort="low", client=None):
        self.model, self.effort = model, effort
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise ValueError("Environment variable ANTHROPIC_API_KEY is not set or is empty")
            try:
                import anthropic
            except ImportError:
                raise ValueError("The judge needs: pip install 'search-evals[judge]'") from None
            client = anthropic.Anthropic()
        self.client = client
        self.calls, self.input_tokens, self.output_tokens = 0, 0, 0

    @property
    def reviewer(self):
        return f"llm:{self.model}"

    def __call__(self, query, candidates):
        """[(grade, rationale)] in candidate order."""
        response = self.client.messages.create(
            model=self.model, max_tokens=8000, system=RUBRIC,
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": prompt(query, candidates)}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": schema()}},
        )
        self.calls += 1
        usage = getattr(response, "usage", None)
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0
        if response.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"The judge stopped: {response.stop_reason}")
        reply = json.loads(next(b.text for b in response.content if b.type == "text"))
        by_number = {g["candidate"]: g for g in reply["grades"]}
        if sorted(by_number) != list(range(1, len(candidates) + 1)):
            raise RuntimeError("The judge didn't grade every candidate exactly once")
        return [(by_number[n]["grade"], by_number[n]["rationale"].strip())
                for n in range(1, len(candidates) + 1)]

    def cost(self):
        price = PRICES.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000


def judge_pool(pool_path, output_path, judge, limit=None):
    """Grade every ungraded pool row; returns the number of queries judged this run.

    Output rows drop the document text (it stays in the pool file) so the
    judgments file is small. The file is rewritten after each query.
    """
    output_path = Path(output_path)
    done = {}
    if output_path.exists():
        done = {(r["query_id"], r["doc_id"]): r for r in jsonl(output_path)
                if r.get("grade") is not None}
    by_query = defaultdict(list)
    for row in jsonl(pool_path):
        by_query[row["query_id"]].append(row)
    judged = 0
    for qid, rows in by_query.items():
        todo = [r for r in rows if (qid, r["doc_id"]) not in done]
        if not todo:
            continue
        if limit is not None and judged >= limit:
            break
        for row, (grade, rationale) in zip(todo, judge(rows[0]["query"], todo), strict=True):
            done[(qid, row["doc_id"])] = {
                "query_id": qid, "query": row["query"], "doc_id": row["doc_id"],
                "title": row.get("title", ""), "grade": grade,
                "reviewer": judge.reviewer, "rationale": rationale,
            }
        judged += 1
        _write(output_path, done.values())
    return judged


def _write(path, rows):
    temporary = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(temporary, path)


def label_sample(pool_path, output_path, judged_path=None, size=40, seed=42):
    """A blind sample of pool pairs for a person to grade, to check the judge.

    Pairs are spread across queries (at most one per query until every query is
    used). If judge grades exist, the sample is balanced across them, so it isn't
    mostly easy irrelevant documents. The file never shows the judge's grade,
    click labels or which system retrieved a document.
    """
    import random

    rng = random.Random(seed)
    pool = list(jsonl(pool_path))
    grades = {}
    if judged_path and Path(judged_path).exists():
        grades = {(r["query_id"], r["doc_id"]): r["grade"] for r in jsonl(judged_path)
                  if r.get("grade") is not None}
    strata = defaultdict(list)
    for row in pool:
        strata[grades.get((row["query_id"], row["doc_id"]), "ungraded")].append(row)
    for rows in strata.values():
        rng.shuffle(rows)
    chosen, used_queries = [], set()
    keys = sorted(strata, key=str)
    while len(chosen) < size and any(strata.values()):
        for key in keys:  # round-robin over judge grades
            rows = strata[key]
            pick = next((r for r in rows if r["query_id"] not in used_queries), None)
            pick = pick or (rows[0] if rows else None)
            if pick is None:
                continue
            rows.remove(pick)
            used_queries.add(pick["query_id"])
            chosen.append(pick)
            if len(chosen) == size:
                break
    rng.shuffle(chosen)
    rows = [{"query_id": r["query_id"], "query": r["query"], "doc_id": r["doc_id"],
             "title": r.get("title", ""), "excerpt": (r.get("text") or "")[:EXCERPT_CHARS],
             "grade": None, "reviewer": "", "rationale": ""} for r in chosen]
    _write(Path(output_path), rows)
    return len(rows)


def agreement(labels, judged, threshold=2):
    """Judge vs human grades on the pairs both graded.

    Returns counts, exact agreement, binary agreement (grade >= threshold) and
    Cohen's kappa for the binary decision.
    """
    human = {(r["query_id"], r["doc_id"]): r["grade"] for r in labels if r.get("grade") is not None}
    model = {(r["query_id"], r["doc_id"]): r["grade"] for r in judged if r.get("grade") is not None}
    pairs = [(human[k], model[k]) for k in human if k in model]
    if not pairs:
        return {"pairs": 0}
    n = len(pairs)
    exact = sum(h == m for h, m in pairs) / n
    hb = [h >= threshold for h, _ in pairs]
    mb = [m >= threshold for _, m in pairs]
    observed = sum(a == b for a, b in zip(hb, mb, strict=True)) / n
    p_h, p_m = sum(hb) / n, sum(mb) / n
    expected = p_h * p_m + (1 - p_h) * (1 - p_m)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"pairs": n, "exact": exact, "binary": observed, "kappa": kappa,
            "human_relevant": p_h, "judge_relevant": p_m}


def clicked_relevant_rate(judged, dataset, threshold=2):
    """Share of clicked (labelled) pairs that the judge also graded relevant."""
    grades = [r["grade"] for r in judged
              if r.get("grade") is not None and r["doc_id"] in dataset.qrels.get(r["query_id"], {})]
    return {"clicked_pairs_judged": len(grades),
            "judged_relevant": sum(g >= threshold for g in grades) / len(grades) if grades else None}
