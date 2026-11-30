# Executed SciFact benchmark

These files are output from `search-evals demo` on all 5,183 documents and 300 BEIR test queries, using fixed default configurations. The corpus was downloaded from BEIR, not synthesized. Source checksums and counts are in `dataset-provenance.json`.

- `*.json`: top-100 ranked IDs, scores, configurations, timestamps, per-query errors and timings.
- `*.metrics.json`: full aggregate and per-query metric output.
- `comparison.json`: BM25 versus fusion, including the seeded bootstrap interval and per-query deltas. Query text is omitted from this checked-in copy.
- `dense.json`, `hybrid.json` and their metrics: the optional OpenAI `text-embedding-3-small` runs from `search-evals demo --semantic`. `dense-comparison.json` and `hybrid-comparison.json` compare each with BM25, in the same form as `comparison.json`. The embeddings themselves are not checked in.
- `environment.json`: versions used for this run.

These artifacts contain IDs, scores and measurements only. Dataset documents and query text are downloaded separately. Dataset attribution: SciFact (Wadden et al., 2020), distributed through BEIR (Thakur et al., 2021). The [dataset card](https://huggingface.co/datasets/BeIR/scifact) lists CC BY-SA 4.0; source data is not relicensed under this repository's MIT code license.

To regenerate the report from these exact results after downloading the matching dataset:

```sh
search-evals download
search-evals compare --data data/scifact \
  --baseline benchmarks/scifact/bm25.json --candidate benchmarks/scifact/rrf.json \
  --output runs/reproduced
```

Open `runs/reproduced/report.html`. Latency values are machine-dependent; query rankings and relevance metrics should reproduce with the recorded software versions. No claim is made that this experiment establishes quality for other domains. The fusion candidate is worse than BM25 and fails the documented regression gate.
