"""Tune one setting on part of the queries and test the winner on the rest.

Picking the best of several settings on the same queries you report on
overstates the gain. `sweep` splits the queries into a tuning half and a
held-out half (deterministically, by query ID), scores every value on the
tuning half, picks the best, and then compares it with the default value on
the held-out half only, with the usual paired bootstrap interval.
"""

import hashlib
from dataclasses import replace

from .evaluation import compare, evaluate
from .retrieval import RRF, SQLiteBM25, execute


def split_queries(dataset, holdout=0.5, seed=42):
    """(tune, held_out) datasets; each query lands in one by a hash of its ID."""
    def bucket(qid):
        digest = hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    held = {q for q in dataset.queries if bucket(q) < holdout}

    def subset(keep):
        return replace(dataset, queries={q: v for q, v in dataset.queries.items() if q in keep},
                       qrels={q: v for q, v in dataset.qrels.items() if q in keep})

    tune = set(dataset.queries) - held
    if not tune or not held:
        raise ValueError("Too few queries to split into tuning and held-out sets")
    return subset(tune), subset(held)


def sweep_title_weight(dataset, index_path, values, metric="nDCG@10", backend="bm25",
                       dense=None, default=1.0, holdout=0.5, seed=42, k=100):
    """Try each BM25 title weight; returns tuning scores, the choice and a held-out comparison.

    backend "hybrid" fuses each BM25 variant with `dense` (a DenseRetriever).
    """
    if backend == "hybrid" and dense is None:
        raise ValueError("A hybrid sweep needs a dense retriever")
    if default not in values:
        values = [default, *values]
    tune, held = split_queries(dataset, holdout, seed)

    def system(weight):
        bm25 = SQLiteBM25(dataset, index_path, weight)
        return bm25, (RRF([bm25, dense]) if backend == "hybrid" else bm25)

    def run(data, weight):
        bm25, retriever = system(weight)
        try:
            return execute(data, retriever, f"{backend}-title-{weight:g}",
                           {"backend": backend, "title_weight": weight}, k)
        finally:
            bm25.close()

    scores = {}
    for weight in values:
        aggregate = evaluate(tune, run(tune, weight))["aggregate"]
        if metric not in aggregate:
            raise ValueError(f"Unknown metric: {metric}")
        scores[weight] = aggregate[metric]
    best = max(values, key=lambda w: (scores[w], -abs(w - default)))  # ties: closest to default
    comparison = compare(held, run(held, default), run(held, best))
    chosen = comparison["metrics"].get("AP@100" if metric == "MAP@100" else metric, {})
    return {
        "backend": backend,
        "metric": metric,
        "split": {"tune_queries": len(tune.queries), "held_out_queries": len(held.queries),
                  "holdout": holdout, "seed": seed},
        "tuning_scores": {f"{w:g}": scores[w] for w in values},
        "chosen": best,
        "default": default,
        "held_out": {
            "default": chosen.get("baseline"),
            "chosen": chosen.get("candidate"),
            "delta": chosen.get("delta"),
            "ci95": chosen.get("ci95"),
            "delta_ndcg10": comparison["delta_ndcg10"],
            "ndcg10_ci95": comparison["bootstrap"]["ci95"],
        },
    }
