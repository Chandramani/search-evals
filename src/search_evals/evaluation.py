from collections import defaultdict

import ir_measures
import numpy as np
from ir_measures import AP, RR, Judged, P, R, Success, nDCG

from .retrieval import validate_run

MEASURES = [nDCG @ 10, RR @ 10, Success @ 3, R @ 50, Judged @ 10, P @ 5, P @ 10, AP @ 100]


def evaluate(dataset, run):
    validate_run(run, dataset)
    if run["k"] < 100:
        raise ValueError("Evaluation requires retrieval depth >= 100 for MAP@100")
    qrels = [
        ir_measures.Qrel(q, doc, rel)
        for q, docs in dataset.qrels.items()
        for doc, rel in docs.items()
    ]
    # Unique rank-derived scores preserve the adapter's tie ordering across metric providers.
    scores = [
        ir_measures.ScoredDoc(q, hit["doc_id"], float(len(hits) - i))
        for q, hits in run["results"].items()
        for i, hit in enumerate(hits)
    ]
    per_query = {q: {} for q in dataset.queries}
    for item in ir_measures.iter_calc(MEASURES, qrels, scores):
        per_query[item.query_id][str(item.measure)] = item.value
    names = [str(m) for m in MEASURES]
    for q in per_query:
        for name in names:
            per_query[q].setdefault(name, 0.0)
    # Undefined ranking quality for no-positive queries is reported separately.
    positive = [q for q, docs in dataset.qrels.items() if any(r > 0 for r in docs.values())]
    no_positive = [q for q in dataset.queries if q not in positive]
    aggregate = {
        name: float(np.mean([per_query[q][name] for q in positive])) if positive else None
        for name in names
    }
    # AP is per-query; its macro-average is conventionally named MAP.
    aggregate["MAP@100"] = aggregate.pop("AP@100")
    violations = {}
    for qid, query in dataset.queries.items():
        assertions = query.get("assertions", {})
        ids = [h["doc_id"] for h in run["results"][qid]]
        reasons = []
        forbidden = set(assertions.get("forbidden_doc_ids", []))
        if forbidden.intersection(ids):
            reasons.append("forbidden document returned")
        if "allowed_doc_ids" in assertions and not set(ids).issubset(assertions["allowed_doc_ids"]):
            reasons.append("document outside allowed set")
        expected = set(assertions.get("must_find_doc_ids", []))
        cutoff = assertions.get("within_k", 3)
        if not expected.issubset(ids[:cutoff]):
            reasons.append("required document missing from top results")
        if reasons:
            violations[qid] = reasons
    latency = list(run["latency_ms"].values())
    aggregate.update(
        {
            "p50_ms": float(np.percentile(latency, 50)),
            "p95_ms": float(np.percentile(latency, 95)),
            "error_rate": len(run["errors"]) / len(dataset.queries),
            "assertion_failure_rate": len(violations) / len(dataset.queries),
            "empty_rate": sum(not hits for hits in run["results"].values()) / len(dataset.queries),
        }
    )
    slices = defaultdict(list)
    for q in positive:
        for label in dataset.queries[q].get("tags", ["all"]):
            slices[label].append(q)
    slice_metrics = {
        label: {
            "queries": len(ids),
            **{
                ("MAP@100" if name == "AP@100" else name): float(
                    np.mean([per_query[q][name] for q in ids])
                )
                for name in names
            },
        }
        for label, ids in slices.items()
    }
    return {
        "name": run["name"],
        "dataset": dataset.fingerprint,
        "split": dataset.split,
        "queries": len(dataset.queries),
        "positive_queries": len(positive),
        "no_positive_queries": no_positive,
        "assertion_failures": violations,
        "aggregate": aggregate,
        "slices": slice_metrics,
        "per_query": per_query,
    }


def compare(dataset, baseline, candidate, seed=42, samples=2000):
    if baseline["dataset"] != candidate["dataset"] or baseline["k"] != candidate["k"]:
        raise ValueError("Compare identical datasets and retrieval depths")
    a, b = evaluate(dataset, baseline), evaluate(dataset, candidate)
    rows = []
    grouped = defaultdict(list)
    for qid in dataset.queries:
        if qid in a["no_positive_queries"]:
            continue
        delta = b["per_query"][qid]["nDCG@10"] - a["per_query"][qid]["nDCG@10"]
        rows.append(
            {
                "query_id": qid,
                "query": dataset.queries[qid]["text"],
                "delta": delta,
                "baseline": a["per_query"][qid],
                "candidate": b["per_query"][qid],
            }
        )
        grouped[dataset.queries[qid].get("group_id", qid)].append(delta)
    rng = np.random.default_rng(seed)
    groups = list(grouped.values())
    estimates = []
    if groups:
        for _ in range(samples):
            chosen = rng.integers(0, len(groups), len(groups))
            estimates.append(np.mean([v for i in chosen for v in groups[i]]))
    interval = [float(v) for v in np.percentile(estimates, [2.5, 97.5])] if estimates else None
    return {
        "baseline": a,
        "candidate": b,
        "delta_ndcg10": float(np.mean([r["delta"] for r in rows])) if rows else None,
        "bootstrap": {"seed": seed, "samples": samples, "groups": len(groups), "ci95": interval},
        "queries": sorted(rows, key=lambda row: (row["delta"], row["query_id"])),
    }


def gate(comparison, max_drop=0.01, max_error_rate=0.0, min_judged=0.0):
    reasons = []
    candidate = comparison["candidate"]["aggregate"]
    if comparison["delta_ndcg10"] is None:
        reasons.append("No positively judged queries")
    elif comparison["delta_ndcg10"] < -max_drop:
        reasons.append("nDCG@10 regression exceeds tolerance")
    if candidate["assertion_failure_rate"] > 0:
        reasons.append("Query assertions failed")
    if candidate["error_rate"] > max_error_rate:
        reasons.append("Error rate exceeds limit")
    if candidate["Judged@10"] is None or candidate["Judged@10"] < min_judged:
        reasons.append("Judgment coverage below minimum")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "policy": {
            "max_ndcg_drop_absolute": max_drop,
            "max_error_rate": max_error_rate,
            "min_judged10": min_judged,
        },
    }
