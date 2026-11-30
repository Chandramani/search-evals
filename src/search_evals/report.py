import html
import json
from pathlib import Path

from .data import dump


def write_report(directory, dataset, runs, comparison):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dump(directory / "comparison.json", comparison)
    a, b = comparison["baseline"], comparison["candidate"]

    def esc(x):
        return html.escape(str(x))

    def num(x):
        """4 decimal places, as in the README; None (undefined) shown as a dash."""
        if x is None:
            return "–"
        if isinstance(x, list):
            return "[" + ", ".join(num(v) for v in x) + "]"
        return f"{x:.4f}" if isinstance(x, float) else esc(x)

    intervals = comparison.get("metrics", {})

    def change(name):
        row = intervals.get("AP@100" if name == "MAP@100" else name)
        if not row:
            return ""
        return f"{row['delta']:+.4f} {num(row['ci95'])}"

    metrics = "".join(
        f"<tr><td>{esc(name)}</td><td>{num(a['aggregate'][name])}</td>"
        f"<td>{num(b['aggregate'][name])}</td><td>{change(name)}</td></tr>"
        for name in a["aggregate"]
    )
    details = []
    for row in comparison["queries"]:
        qid = row["query_id"]
        columns = []
        for run in runs:
            hits = []
            for hit in run["results"][qid][:10]:
                doc = dataset.corpus[hit["doc_id"]]
                grade = dataset.qrels[qid].get(hit["doc_id"], "unjudged")
                hits.append(
                    f"<li><strong>{esc(doc.get('title', hit['doc_id']))}</strong>"
                    f"<small>ID {esc(hit['doc_id'])} · grade {grade}</small>"
                    f"<p>{esc(doc['text'][:350])}…</p></li>"
                )
            columns.append(
                f"<section><h3>{esc(run['name'])}</h3><ol>{''.join(hits)}</ol></section>"
            )
        details.append(
            f"<details><summary>Δ {row['delta']:+.4f} · {esc(row['query'])}</summary>"
            f"<div class=columns>{''.join(columns)}</div></details>"
        )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Search evaluation comparison</title><style>
body{{font:16px/1.6 system-ui;background:#f4f6fa;color:#15243b;max-width:1200px;margin:40px auto;padding:24px}}
h1{{font-size:36px}}table{{border-collapse:collapse;width:100%;background:white}}
td,th{{padding:12px;text-align:left;border-bottom:1px solid #dce2ec}}
details{{background:white;padding:18px;margin:12px 0;border-radius:10px}}summary{{cursor:pointer}}
.columns{{display:grid;grid-template-columns:1fr 1fr;gap:28px}}small{{display:block;color:#56667e}}
li{{padding:8px}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{.columns{{grid-template-columns:1fr}}}}
</style><h1>Search evaluation</h1><p>{esc(a["name"])} → {esc(b["name"])}</p>
<p>{a["queries"]} queries · split {esc(dataset.split)} · Δ nDCG@10 {num(comparison["delta_ndcg10"])}
<br>Paired cluster-bootstrap 95% interval: {num(comparison["bootstrap"]["ci95"])}</p>
<p>Unjudged results are not proven irrelevant. Recall is relative to known judgments.
SciFact labels are sparse; low Judged@10 is expected. This is retrieval evaluation, not fact verification.
Latency is local sequential wall time, excluding index construction; it is not a load test.</p>
<table><tr><th>Measure</th><th>Baseline</th><th>Candidate</th><th>Change (95% interval)</th></tr>{metrics}</table>
<h2>Query analysis</h2><p>Sorted from largest regression to largest improvement. Expand to inspect results.</p>
{"".join(details)}<footer><p>Dataset fingerprint <code>{dataset.fingerprint}</code></p></footer></html>"""
    (directory / "report.html").write_text(page)


def pool(dataset, runs, output, depth=10):
    """Blind stable order; no system names, scores or ranks in the judgment export."""
    rows = []
    for qid, query in dataset.queries.items():
        ids = sorted({h["doc_id"] for run in runs for h in run["results"][qid][:depth]})
        for docid in ids:
            doc = dataset.corpus[docid]
            rows.append(
                {
                    "query_id": qid,
                    "query": query["text"],
                    "context": query.get("context", {}),
                    "doc_id": docid,
                    "title": doc.get("title", ""),
                    "text": doc["text"],
                    "grade": None,
                    "reviewer": "",
                    "rationale": "",
                }
            )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
