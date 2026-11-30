import argparse
import json
import platform
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path

from .data import Dataset, download_scifact, dump
from .evaluation import compare, evaluate, gate
from .judgments import import_judgments
from .report import pool, write_report
from .retrieval import (
    RRF,
    TFIDF,
    DenseRetriever,
    HTTPRetriever,
    SQLiteBM25,
    execute,
    load_run,
    save_run,
)


def dense(dataset, cache_dir, model, refresh=False):
    """A DenseRetriever over cached OpenAI embeddings, its embedder and run config."""
    from .embeddings import EmbeddingCache, OpenAIEmbedder

    embedder = OpenAIEmbedder(model)
    retriever = DenseRetriever(dataset, EmbeddingCache(cache_dir, embedder, refresh))
    config = {"embedder": "openai", "model": model, "dimension": int(retriever.matrix.shape[1]),
              "dataset": dataset.fingerprint}
    return retriever, embedder, config


def report_tokens(embedder):
    from .embeddings import cost

    usd = cost(embedder.tokens, embedder.model)
    estimate = f" (about ${usd:.4f})" if usd is not None else ""
    print(f"Embedding tokens this run: {embedder.tokens:,}{estimate}")


def demo(args):
    data = Path(args.data)
    if not data.exists():
        download_scifact(data)
    dataset = Dataset.load(data, args.split)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bm25 = SQLiteBM25(dataset, output / "index.sqlite")
    try:
        tfidf = TFIDF(dataset)
        systems = [
            ("bm25", bm25, {"tokenizer": "porter unicode61", "title_weight": 1}),
            ("tfidf", tfidf, {"stop_words": "english", "sublinear_tf": True}),
            (
                "rrf",
                RRF([bm25, tfidf]),
                {"systems": ["bm25", "tfidf"], "constant": 60, "depth": 100},
            ),
        ]
        runs = []
        for name, retriever, config in systems:
            run = execute(dataset, retriever, name, config)
            save_run(output / f"{name}.json", run)
            metrics = evaluate(dataset, run)
            dump(output / f"{name}.metrics.json", metrics)
            print(name, json.dumps(metrics["aggregate"]))
            runs.append(run)
        comparison = compare(dataset, runs[0], runs[2])
        write_report(output, dataset, [runs[0], runs[2]], comparison)
        if args.semantic:
            semantic(args, dataset, output, bm25, runs[0])
        dump(
            output / "environment.json",
            {
                "python": platform.python_version(),
                "sqlite": sqlite3.sqlite_version,
                **{p: version(p) for p in ("search-evals", "ir-measures", "scikit-learn", "numpy")},
            },
        )
        print(f"Report: {output / 'report.html'}")
    finally:
        bm25.close()


def semantic(args, dataset, output, bm25, baseline):
    """Dense and BM25 + dense runs, and a BM25 vs hybrid comparison in output/semantic."""
    retriever, embedder, config = dense(
        dataset, output / "embeddings", args.embed_model, args.refresh_embeddings
    )
    hybrid_config = {"systems": ["bm25", "dense"], "constant": 60, "depth": 100, **config}
    runs = {}
    for name, system, system_config in (
        ("dense", retriever, config),
        ("hybrid", RRF([bm25, retriever]), hybrid_config),
    ):
        run = execute(dataset, system, name, system_config)
        save_run(output / f"{name}.json", run)
        metrics = evaluate(dataset, run)
        dump(output / f"{name}.metrics.json", metrics)
        print(name, json.dumps(metrics["aggregate"]))
        runs[name] = run
    comparison = compare(dataset, baseline, runs["hybrid"])
    write_report(output / "semantic", dataset, [baseline, runs["hybrid"]], comparison)
    print(f"Semantic report: {output / 'semantic' / 'report.html'}")
    report_tokens(embedder)


def dispatch(args):
    if args.command == "download":
        print(download_scifact(args.output))
        return
    if args.command == "demo":
        demo(args)
        return
    if args.command == "import-index":
        from .index_import import import_index

        mapping = json.loads(Path(args.mapping).read_text()) if args.mapping else None
        output = import_index(args.input, args.output, mapping)
        print(Path(output / "provenance.json").read_text())
        return
    if args.command == "judge":
        from .judge import ClaudeJudge, judge_pool

        judge = ClaudeJudge(args.model)
        try:
            count = judge_pool(args.pool, args.output, judge, args.limit)
        finally:
            usd = judge.cost()
            estimate = f", about ${usd:.4f}" if usd is not None else ""
            print(f"Judge calls: {judge.calls}; tokens in {judge.input_tokens:,}, "
                  f"out {judge.output_tokens:,}{estimate}")
        print(f"Judged {count} queries this run: {args.output}")
        return
    if args.command == "anonymise":
        from .anonymise import anonymise, leftovers

        masking = json.loads(Path(args.masking).read_text())
        labels = dict(item.split("=", 1) for item in args.labels or [])
        result = anonymise(args.data, args.output, masking, args.keep, args.text_fields,
                           labels, args.id_map, args.split)
        print(json.dumps(result, indent=2))
        names = json.loads(Path(args.names).read_text()) if args.names else []
        found = leftovers(args.output, names)
        print(f"{len(found)} lines need review (emails, URLs, money or listed names)")
        if args.review:
            Path(args.review).write_text("".join(f"{f}:{n}: {what}\n" for f, n, what in found))
            print(f"Review list: {args.review}")
        return
    if args.command == "label-sample":
        from .judge import label_sample

        count = label_sample(args.pool, args.output, args.judged, args.size, args.seed)
        print(f"Wrote {count} pairs to grade (0-3) in {args.output}")
        return
    if args.command == "judge-agreement":
        from .data import jsonl
        from .judge import agreement, clicked_relevant_rate

        judged = list(jsonl(args.judged))
        result = {"hand_labels": agreement(list(jsonl(args.labels)), judged)}
        if args.data:
            result["clicks"] = clicked_relevant_rate(judged, Dataset.load(args.data, args.split))
        print(json.dumps(result, indent=2))
        return
    dataset = Dataset.load(args.data, args.split)
    if args.command == "import-judgments":
        count = import_judgments(args.data, args.split, args.reviewed, args.output)
        print(f"Imported {count} judgments into {args.output}; rerun search on the new fingerprint")
    elif args.command == "validate":
        print(
            json.dumps(
                {
                    "documents": len(dataset.corpus),
                    "queries": len(dataset.queries),
                    "fingerprint": dataset.fingerprint,
                }
            )
        )
    elif args.command == "run":
        # TF-IDF alone doesn't use the SQLite index, so don't build one for it.
        bm25, embedder, dense_config = None, None, {}
        if args.backend in ("bm25", "rrf", "hybrid"):
            bm25 = SQLiteBM25(
                dataset, Path(args.output).parent / "index.sqlite", args.title_weight
            )
        try:
            if args.backend == "bm25":
                retriever = bm25
            elif args.backend == "tfidf":
                retriever = TFIDF(dataset)
            elif args.backend == "rrf":
                retriever = RRF([bm25, TFIDF(dataset)])
            else:
                retriever, embedder, dense_config = dense(
                    dataset, Path(args.output).parent / "embeddings", args.embed_model,
                    args.refresh_embeddings,
                )
                if args.backend == "hybrid":
                    retriever = RRF([bm25, retriever])
            config = {
                "backend": args.backend,
                "title_weight": args.title_weight,
                "tfidf_stop_words": "english",
                "tfidf_sublinear_tf": True,
                "rrf_constant": 60,
                "rrf_depth": 100,
                **dense_config,
            }
            save_run(args.output, execute(dataset, retriever, args.name, config, args.k))
        finally:
            if bm25:
                bm25.close()
        print(f"Run saved: {args.output}")
        if embedder:
            report_tokens(embedder)
    elif args.command == "http":
        run = execute(
            dataset,
            HTTPRetriever(args.url, args.token_env),
            args.name,
            {"adapter": "http", "config_id": args.config_id},
            args.k,
        )
        save_run(args.output, run)
        print(f"Saved {len(run['results'])} queries; {len(run['errors'])} errors")
        if run["errors"]:
            raise SystemExit(2)
    elif args.command == "evaluate":
        result = evaluate(dataset, load_run(args.run, dataset))
        dump(args.output, result)
        print(json.dumps(result["aggregate"], indent=2))
    elif args.command in ("compare", "gate"):
        baseline, candidate = load_run(args.baseline, dataset), load_run(args.candidate, dataset)
        result = compare(dataset, baseline, candidate)
        write_report(args.output, dataset, [baseline, candidate], result)
        if args.command == "gate":
            if not 0 <= args.max_drop <= 1 or not 0 <= args.min_judged <= 1:
                raise ValueError("Gate thresholds must be between 0 and 1")
            decision = gate(result, args.max_drop, min_judged=args.min_judged,
                            require_significant=args.require_significant,
                            slice_metric=args.slice_metric, max_slice_drop=args.max_slice_drop)
            dump(Path(args.output) / "gate.json", decision)
            print(json.dumps(decision, indent=2))
            if not decision["passed"]:
                raise SystemExit(2)
        else:
            print(
                json.dumps(
                    {"delta_ndcg10": result["delta_ndcg10"], "bootstrap": result["bootstrap"]},
                    indent=2,
                )
            )
    elif args.command == "sweep":
        from .sweep import sweep_title_weight

        output = Path(args.output)
        retriever = None
        if args.backend == "hybrid":
            retriever, embedder, _ = dense(dataset, output.parent / "embeddings", args.embed_model)
        result = sweep_title_weight(
            dataset, output.parent / "index.sqlite", args.values, args.metric, args.backend,
            retriever, holdout=args.holdout, seed=args.seed,
        )
        dump(output, result)
        print(json.dumps(result, indent=2))
    elif args.command == "pool":
        pool(dataset, [load_run(p, dataset) for p in args.runs], args.output, args.depth)
        print(f"Judgment pool: {args.output}")


def add_embedding_options(parser):
    parser.add_argument(
        "--embed-model", default="text-embedding-3-small",
        choices=["text-embedding-3-small", "text-embedding-3-large"],
    )
    parser.add_argument(
        "--refresh-embeddings", action="store_true",
        help="re-embed even if matching embeddings are stored",
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate search with public relevance judgments")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download")
    download.add_argument("--output", default="data/scifact")
    demo_parser = sub.add_parser("demo")
    demo_parser.add_argument("--data", default="data/scifact")
    demo_parser.add_argument("--split", default="test")
    demo_parser.add_argument("--output", default="runs/scifact")
    demo_parser.add_argument(
        "--semantic", action="store_true",
        help="also run OpenAI dense and BM25 + dense retrieval (needs OPENAI_API_KEY)",
    )
    add_embedding_options(demo_parser)
    index_parser = sub.add_parser(
        "import-index", help="convert a search-index export with click logs to a dataset"
    )
    index_parser.add_argument("--input", required=True)
    index_parser.add_argument("--mapping", help="JSON field mapping; generic defaults if omitted")
    index_parser.add_argument("--output", required=True)
    judge_parser = sub.add_parser("judge", help="grade a judgment pool with an LLM")
    judge_parser.add_argument("--pool", required=True)
    judge_parser.add_argument("--output", required=True)
    judge_parser.add_argument("--model", default="claude-haiku-5-5")
    judge_parser.add_argument("--limit", type=int, help="judge at most this many queries")
    anon_parser = sub.add_parser(
        "anonymise", help="publishable copy of a dataset: metadata only, names replaced"
    )
    anon_parser.add_argument("--data", required=True)
    anon_parser.add_argument("--split", default="test", help="source labels (become clicks)")
    anon_parser.add_argument("--output", required=True)
    anon_parser.add_argument("--masking", required=True, help="JSON list of pattern rules")
    anon_parser.add_argument("--keep", nargs="+", default=["category", "content_type", "folder", "tags"])
    anon_parser.add_argument("--text-fields", nargs="+", default=["category", "content_type", "folder", "tags"])
    anon_parser.add_argument("--labels", nargs="*", help="NAME=judged.jsonl label sets to add")
    anon_parser.add_argument("--id-map", help="where to write the old-to-new ID map (keep private)")
    anon_parser.add_argument("--names", help="JSON list of real names to scan the output for")
    anon_parser.add_argument("--review", help="write lines needing review to this file")
    sample_parser = sub.add_parser(
        "label-sample", help="a blind sample of pool pairs for hand labelling"
    )
    sample_parser.add_argument("--pool", required=True)
    sample_parser.add_argument("--output", required=True)
    sample_parser.add_argument("--judged", help="judge output, to balance across its grades")
    sample_parser.add_argument("--size", type=int, default=40)
    sample_parser.add_argument("--seed", type=int, default=42)
    agreement_parser = sub.add_parser(
        "judge-agreement", help="compare LLM grades with hand labels"
    )
    agreement_parser.add_argument("--labels", required=True)
    agreement_parser.add_argument("--judged", required=True)
    agreement_parser.add_argument("--data", help="dataset whose qrels are click labels")
    agreement_parser.add_argument("--split", default="test")
    for name in (
        "validate",
        "run",
        "http",
        "evaluate",
        "compare",
        "gate",
        "pool",
        "import-judgments",
        "sweep",
    ):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--split", default="test")
        if name == "import-judgments":
            p.add_argument("--reviewed", required=True)
            p.add_argument("--output", required=True)
        elif name == "run":
            p.add_argument(
                "--backend", choices=["bm25", "tfidf", "rrf", "dense", "hybrid"], default="bm25"
            )
            add_embedding_options(p)
            p.add_argument("--title-weight", type=float, default=1)
            p.add_argument("--name", required=True)
            p.add_argument("--k", type=int, default=100)
            p.add_argument("--output", required=True)
        elif name == "http":
            p.add_argument("--url", required=True)
            p.add_argument("--name", required=True)
            p.add_argument("--config-id", required=True)
            p.add_argument("--token-env")
            p.add_argument("--k", type=int, default=100)
            p.add_argument("--output", required=True)
        elif name == "evaluate":
            p.add_argument("--run", required=True)
            p.add_argument("--output", required=True)
        elif name in ("compare", "gate"):
            p.add_argument("--baseline", required=True)
            p.add_argument("--candidate", required=True)
            p.add_argument("--output", required=True)
            if name == "gate":
                p.add_argument("--max-drop", type=float, default=0.01)
                p.add_argument("--min-judged", type=float, default=0)
                p.add_argument(
                    "--require-significant", action="store_true",
                    help="fail on nDCG@10 only if the whole 95%% interval is below -max-drop",
                )
                p.add_argument(
                    "--slice-metric", help="also gate this metric within each query tag"
                )
                p.add_argument(
                    "--max-slice-drop", type=float, help="allowed drop per tag (default: max-drop)"
                )
        elif name == "sweep":
            p.add_argument("--backend", choices=["bm25", "hybrid"], default="bm25")
            p.add_argument("--values", type=float, nargs="+", default=[1, 2, 3, 5, 8],
                           help="BM25 title weights to try")
            p.add_argument("--metric", default="nDCG@10")
            p.add_argument("--holdout", type=float, default=0.5)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--output", required=True)
            add_embedding_options(p)
        elif name == "pool":
            p.add_argument("--runs", nargs="+", required=True)
            p.add_argument("--depth", type=int, default=10)
            p.add_argument("--output", required=True)
    try:
        dispatch(parser.parse_args())
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"search-evals: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
