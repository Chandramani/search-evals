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
from .retrieval import RRF, TFIDF, HTTPRetriever, SQLiteBM25, execute, load_run, save_run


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


def dispatch(args):
    if args.command == "download":
        print(download_scifact(args.output))
        return
    if args.command == "demo":
        demo(args)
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
        bm25 = None
        if args.backend in ("bm25", "rrf"):
            bm25 = SQLiteBM25(
                dataset, Path(args.output).parent / "index.sqlite", args.title_weight
            )
        try:
            if args.backend == "bm25":
                retriever = bm25
            elif args.backend == "tfidf":
                retriever = TFIDF(dataset)
            else:
                retriever = RRF([bm25, TFIDF(dataset)])
            config = {
                "backend": args.backend,
                "title_weight": args.title_weight,
                "tfidf_stop_words": "english",
                "tfidf_sublinear_tf": True,
                "rrf_constant": 60,
                "rrf_depth": 100,
            }
            save_run(args.output, execute(dataset, retriever, args.name, config, args.k))
        finally:
            if bm25:
                bm25.close()
        print(f"Run saved: {args.output}")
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
            decision = gate(result, args.max_drop, min_judged=args.min_judged)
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
    elif args.command == "pool":
        pool(dataset, [load_run(p, dataset) for p in args.runs], args.output, args.depth)
        print(f"Judgment pool: {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate search with public relevance judgments")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download")
    download.add_argument("--output", default="data/scifact")
    demo_parser = sub.add_parser("demo")
    demo_parser.add_argument("--data", default="data/scifact")
    demo_parser.add_argument("--split", default="test")
    demo_parser.add_argument("--output", default="runs/scifact")
    for name in (
        "validate",
        "run",
        "http",
        "evaluate",
        "compare",
        "gate",
        "pool",
        "import-judgments",
    ):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--split", default="test")
        if name == "import-judgments":
            p.add_argument("--reviewed", required=True)
            p.add_argument("--output", required=True)
        elif name == "run":
            p.add_argument("--backend", choices=["bm25", "tfidf", "rrf"], default="bm25")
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
        elif name == "pool":
            p.add_argument("--runs", nargs="+", required=True)
            p.add_argument("--depth", type=int, default=10)
            p.add_argument("--output", required=True)
    try:
        dispatch(parser.parse_args())
    except (ValueError, OSError, KeyError) as exc:
        print(f"search-evals: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
