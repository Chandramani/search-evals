# search-evals

**Did your search change improve results—or just change them?**

A Python toolkit for reproducible retrieval evaluation: run search against public relevance judgments, compare configurations, inspect failed queries, and reject regressions. Works with local indexes, saved runs, or a generic search HTTP endpoint.

The included end-to-end experiment uses **real SciFact documents, queries and relevance judgments** from BEIR. No generated relevance labels, LLM API keys, Elasticsearch cluster or hosted service are required.

## Run the complete benchmark

Requires Python 3.11+ with SQLite FTS5 (included in common Python distributions).

```sh
git clone https://github.com/Chandramani/search-evals.git
cd search-evals
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
search-evals demo
```

The demo downloads the checksum-verified dataset, indexes all **5,183 documents**, evaluates **300 BEIR test queries**, and saves:

```text
runs/scifact/
  index.sqlite          # persistent FTS5 index; no external datastore
  bm25.json             # ranked results, configuration, errors and per-query latency
  tfidf.json
  rrf.json
  *.metrics.json        # aggregate, per-query and optional category metrics
  comparison.json       # BM25 versus rank fusion, including bootstrap interval
  environment.json      # actual Python, SQLite and dependency versions
  report.html           # expandable side-by-side results, biggest regressions first
```

Open `runs/scifact/report.html` in a browser. After the first download, the benchmark runs offline. Use `--split train` while developing configurations; keep `--split test` for a final comparison.

## Actual results

The checked-in [benchmark artifacts](benchmarks/scifact/README.md) were produced by executing this code against the complete public test split with fixed defaults, not by copying a leaderboard.

| System | nDCG@10 | MRR@10 | Success@3 | Recall@50 | Precision@5 | Precision@10 | MAP@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.6862 | 0.6497 | 0.7233 | 0.9052 | 0.1607 | 0.0907 | 0.6425 |
| Word TF-IDF cosine | 0.6280 | 0.5885 | 0.6833 | 0.8796 | 0.1587 | 0.0860 | 0.5817 |
| BM25 + TF-IDF reciprocal rank fusion | 0.6672 | 0.6282 | 0.7033 | 0.8986 | 0.1573 | 0.0897 | 0.6234 |
| OpenAI `text-embedding-3-small` dense (optional) | 0.7245 | 0.6905 | 0.7433 | 0.9383 | 0.1793 | 0.0973 | 0.6825 |
| BM25 + dense reciprocal rank fusion (optional) | **0.7502** | **0.7222** | **0.7967** | **0.9493** | 0.1793 | 0.0973 | **0.7109** |

**Fusion was worse than BM25:** nDCG@10 changed by −0.0190, with a paired bootstrap 95% interval of [−0.0378, −0.0012] over these queries. The default 0.01 absolute-regression gate rejects that candidate. There were zero query errors in all three runs.

**Semantic retrieval helped, and fusing it with BM25 helped most.** Dense retrieval alone improved nDCG@10 over BM25 by +0.0383, 95% interval [+0.0056, +0.0707] (83 queries better, 55 worse). BM25 + dense fusion improved it by +0.0640, [+0.0409, +0.0874] (88 better, 22 worse), and passes the regression gate. Fusing two lexical methods hurt; fusing lexical with semantic, which make different mistakes, helped. Both semantic rows are optional and need an OpenAI key; see [Semantic retrieval](#semantic-retrieval-optional).

**Unjudged documents may explain the first fusion's loss.** SciFact judges only about 9% of top-10 results, and plain nDCG counts every unjudged document as irrelevant. Two measures that skip unjudged documents instead, Bpref and judged-only nDCG@10 (nDCG'@10), tell a different story for BM25 + TF-IDF fusion: nDCG'@10 changes by −0.0024 [−0.0141, +0.0085] and Bpref by −0.0021 [−0.0144, +0.0094], so no clear loss. Fusion seems to surface more unjudged documents, not worse ones. Dense and hybrid gains hold either way (hybrid nDCG'@10 +0.0535 [+0.0275, +0.0817]).

| System | nDCG@10 | nDCG'@10 | Bpref | Judged@10 |
|---|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.6862 | 0.9265 | 0.9253 | 9.1% |
| Word TF-IDF cosine | 0.6280 | 0.8929 | 0.8916 | 8.6% |
| BM25 + TF-IDF fusion | 0.6672 | 0.9242 | 0.9232 | 9.0% |
| Dense | 0.7245 | 0.9700 | 0.9700 | 9.7% |
| BM25 + dense fusion | 0.7502 | 0.9800 | 0.9800 | 9.7% |

Judged-only scores run high because most SciFact queries have one or two relevant documents, so a short judged list is easy to order. Use them to check whether a difference survives sparse labels, not as absolute quality.

TF-IDF and the first fusion are lexical, **not semantic search**. SQLite BM25 uses its own tokenizer and defaults; these numbers are not a reproduction of BEIR's Elasticsearch baseline.

SciFact is scientific evidence retrieval, not verification of whether a claim is true. Its judgments are sparse: BM25 Judged@10 is about 9.1%. Unjudged documents are scored as nonrelevant by conventional metrics, but are **not proven irrelevant**. Recall is relative to known relevant documents. Results on this one benchmark do not establish performance in another domain.

## Second benchmark: anonymised CMS search

[benchmarks/cms](benchmarks/cms/README.md) is a content-management search dataset derived from a real tenant's index: 892 documents (titles and metadata only, names replaced), 424 real search phrases, and two label sets, `clicks` (what people opened) and `judged` (LLM-graded, provisional until checked against human labels). Its searches are short and often partial titles, unlike SciFact's claims.

| System | `clicks` nDCG@10 | `clicks` Success@3 | `judged` nDCG@10 | `judged` P@5 |
|---|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.624 | 0.670 | 0.617 | 0.699 |
| Dense (`text-embedding-3-small`) | 0.580 | 0.637 | 0.687 | 0.767 |
| BM25 + dense fusion | 0.665 | 0.700 | 0.726 | 0.810 |

Dense alone trails BM25 on clicks, where exact title words matter, but leads on graded relevance. Fusing the two wins on both: +0.041 nDCG@10 [+0.019, +0.063] on clicks and +0.109 [+0.091, +0.128] on judged labels. Full tables, a title-weight sweep, label caveats and how it was anonymised are in its README.

```sh
search-evals run --data benchmarks/cms --split clicks --backend bm25 --name bm25 --output runs/cms/bm25.json
```

## Semantic retrieval (optional)

Dense retrieval uses OpenAI embeddings (`text-embedding-3-small` by default, or `--embed-model text-embedding-3-large`). It adds no dependency: the API is called with the standard library, and similarity search is one numpy matrix product. No vector database is needed at this scale.

```sh
export OPENAI_API_KEY='your-key'
search-evals demo --semantic          # adds dense.json, hybrid.json and runs/scifact/semantic/report.html
search-evals run --data data/scifact --backend hybrid --name hybrid --output runs/train/hybrid.json
```

**Embeddings are computed once and stored.** The corpus is embedded once per dataset fingerprint and model, and saved under `<output folder>/embeddings/` as a `.npy` matrix with a JSON sidecar (doc IDs, model, dimension, fingerprint, tokens billed). Query vectors are stored the same way, by query text. Later runs load them, make no API calls and need no key; they are re-embedded only when the dataset or model changes, or with `--refresh-embeddings`. An interrupted build is never loaded. Stored embeddings are not committed: they're large, and derived from the dataset's text.

**Cost**, measured on SciFact (5,183 documents, 300 test queries): the first run embedded 1,666,390 tokens, about **$0.03** with `text-embedding-3-small` at $0.02 per million tokens, in about a minute. A rerun embedded 0 tokens and cost nothing. `text-embedding-3-large` ($0.13 per million) would cost about $0.22 for the same corpus. Each run prints the tokens it embedded and the estimated cost. Prices checked November 2026; check OpenAI's pricing before relying on them.

Two caveats. SciFact's labels are sparse, so a method that surfaces different, unjudged documents can be under-scored; dense and hybrid raised Judged@10 slightly (9.1% → 9.7%), so that didn't hide a loss here. And one benchmark doesn't establish how embeddings do on your content.

## Run a controlled ranking experiment

```sh
search-evals run --data data/scifact --split train \
  --backend bm25 --name baseline --output runs/train/base.json

search-evals run --data data/scifact --split train \
  --backend bm25 --title-weight 3 --name title-weight-3 --output runs/train/candidate.json

search-evals compare --data data/scifact --split train \
  --baseline runs/train/base.json --candidate runs/train/candidate.json \
  --output runs/train/comparison
```

`run` supports `bm25`, `tfidf`, `rrf`, and, with an OpenAI key, `dense` and `hybrid` (BM25 + dense fusion). `--title-weight` affects the BM25 component; it has no effect on TF-IDF. RRF uses the top 100 candidates from each component and a rank constant of 60. Equal scores retain deterministic document-ID order. The evaluation preserves the recorded result order when scoring ties.

To tune a setting without overfitting the queries you report on, `sweep` splits the queries in half by a hash of their ID, scores each value on one half, and compares the winner with the default on the other half only:

```sh
search-evals sweep --data data/scifact --split train --backend bm25 \
  --values 1 2 3 5 8 --metric nDCG@10 --output runs/sweep/title-weight.json
```

It sweeps BM25's title weight, alone or inside BM25 + dense fusion (`--backend hybrid`).

To enforce a release policy:

```sh
search-evals gate --data data/scifact \
  --baseline runs/scifact/bm25.json --candidate runs/scifact/rrf.json \
  --max-drop 0.01 --min-judged 0 --output runs/gate
```

Exit codes: `0` success/pass, `1` invalid input, `2` failed gate or HTTP run with query errors. The example deliberately exits `2`: fusion regresses. Self-comparing BM25 should pass. Gate policies check mean nDCG regression, query errors, optional judgment coverage, and supplied query assertions. Two options go further: `--slice-metric Success@3 --max-slice-drop 0.05` also fails if that metric falls by more than the limit within any query tag, since an overall gain can hide a loss on one kind of search; and `--require-significant` fails on nDCG@10 only when the whole 95% bootstrap interval is below `-max-drop`, rather than the point estimate. Without that flag, gates are not statistical significance decisions. A zero coverage threshold is suitable for this sparse benchmark, not a universal production policy.

## Evaluate your own search service

Use a dataset in the BEIR layout:

```text
my-dataset/
  corpus.jsonl
  queries.jsonl
  qrels/test.tsv
```

Corpus and queries are JSONL; judgments are TSV:

```json
{"_id":"doc-1","title":"Example guide","text":"The searchable document text."}
```

```json
{"_id":"q-1","text":"example guide","tags":["known-document"],"group_id":"intent-1","context":{"role":"reader"},"filters":{"type":"guide"}}
```

```tsv
query-id	corpus-id	score
q-1	doc-1	3
```

The sample above illustrates the schema, not a benchmark. Supply actual documents and human judgments for real evaluation. Only queries with judgments in the selected split are evaluated. Scores are nonnegative integers, and grade 1 or higher is relevant for binary metrics. Set your rubric consistently; don't compare different rubrics as if they were the same dataset.

```sh
search-evals validate --data my-dataset
export SEARCH_TOKEN='your-token'
search-evals http --data my-dataset \
  --url https://your-search.example/search --token-env SEARCH_TOKEN \
  --name candidate --config-id ranking-v2 --output runs/candidate.json
search-evals evaluate --data my-dataset \
  --run runs/candidate.json --output runs/candidate.metrics.json
```

The HTTP adapter sends:

```json
{"query":"example guide","k":100,"context":{"role":"reader"},"filters":{"type":"guide"}}
```

It expects:

```json
{"results":[{"doc_id":"doc-1","score":0.92}]}
```

Return unique corpus IDs in descending score order, at most `k` results. Scores must be finite. Empty results are valid. Unknown IDs, duplicates, malformed results, service errors and timeouts become empty-result query failures; they remain in the denominator. Bearer credentials are read from the named environment variable and are not saved. Use immutable configuration IDs and comparable index snapshots. HTTPS is required except for local HTTP endpoints. Custom authentication, async/concurrent load tests, and backend-specific response formats require your own adapter.

A Python retriever only needs `search(query: dict, k: int) -> list[dict]`; see [the adapter example](examples/custom_retriever.py). Saved runs can be scored and compared independently of a live engine. Their dataset fingerprint and query coverage are validated before use.

## Review and expand judgments

```sh
search-evals pool --data data/scifact \
  --runs runs/scifact/bm25.json runs/scifact/tfidf.json \
  --depth 10 --output runs/review.jsonl
```

This exports deduplicated candidates in stable document-ID order, without system names, scores or ranks. Reviewers fill `grade`, `reviewer`, and `rationale`. Grade meanings: **0** irrelevant, **1** related, **2** useful, **3** directly satisfies the need. Unreviewed rows have `grade: null` and are skipped.

```sh
search-evals import-judgments --data data/scifact \
  --reviewed runs/review.jsonl --output data/scifact-reviewed-v1
```

Import preserves existing labels except explicitly reviewed pairs, records review provenance, and writes a **new dataset directory**. Duplicate pairs and invalid labels are rejected. The new fingerprint requires new search runs. Adding labels to the public test set creates a custom benchmark: report it separately from the original SciFact results. An optional LLM judge can pre-grade a pool; see the CMS guide. No review web application is included.

## Context, categories and hard expectations

Optional query fields are passed through without assuming a product or vendor:

- `tags`: report per-category quality alongside the overall mean.
- `group_id`: group paraphrases or related cases when bootstrapping. Defaults to query ID.
- `context` and `filters`: sent to the HTTP adapter.
- `assertions`: deterministic result checks. For example:

```json
{"forbidden_doc_ids":["restricted-asset"],"must_find_doc_ids":["expected-asset"],"within_k":3}
```

You can also supply `allowed_doc_ids` to restrict the entire returned set. Assertions fail the gate independently of relevance. They test only the returned IDs and the expectations you supplied; the toolkit does not discover permissions or enforce access in a search engine. Built-in lexical baselines do not implement contextual filtering. SciFact contains no tenant, persona or access-control labels, so the public benchmark does not measure those capabilities.

## Evaluation design

- Metrics come from `ir-measures`, backed by `pytrec_eval`: nDCG@10, RR@10, Success@3, R@50, Judged@10, P@5, P@10, AP@100, Bpref and judged-only nDCG@10 (reported as `nDCG'@10`). The last two ignore unjudged documents instead of counting them as irrelevant. Per-query outputs use `AP@100`; aggregate and category outputs use `MAP@100`.
- All selected queries count, including no-result and failed searches. Queries with no positive judgments are explicitly excluded from relevance averages and listed separately; operational and assertion metrics still include them.
- Comparisons use the same corpus/query/qrels fingerprint and retrieval depth. Depth must be at least 100 for MAP@100. Precision uses the fixed cutoff as its denominator, including when fewer results are returned; AP@100 uses the total known relevant count as its denominator.
- The report includes 2,000 paired cluster-bootstrap resamples with seed 42, shared by every metric, so `comparison.json` has a change and 95% interval for each metric (`metrics`), and the HTML report shows them. For unrelated benchmark cases each query is a cluster. These intervals describe this query sample, not future production traffic.
- Latency measures sequential query wall time, excluding index construction and TF-IDF fitting. It is descriptive local timing, not a concurrent service benchmark.
- Corpus, query metadata, and qrels changes alter the fingerprint. The download records the upstream checksum, SHA-256 and attribution. Run configurations and dependency versions are saved.

For content-management search, see the [metric selection guide](docs/cms-search.md). It also covers [evaluating your own CMS export](docs/cms-search.md#evaluating-your-own-cms-export): converting a search-index export with click logs into a dataset, grading pooled results with an LLM judge, and checking that judge against a blind hand-labelled sample. Keep such exports and everything derived from them out of version control.

## Development and automation

```sh
pip install -e '.[dev]'
ruff check .
pytest -q
```

Tests cover hand-calculated rankings, missing queries, snapshot mismatch, duplicate results, errors, ties, bootstrap comparisons, assertions, judgment imports, a real SQLite index and a local HTTP server. They use tiny fixtures and do not require downloading the benchmark.

`requirements-lock.txt` records the tested environment (Python 3.13); the normal package constraints support other supported Python versions. GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint and tests on Python 3.11 and 3.13, then runs the real benchmark and uploads its artifacts. The dataset is cached under its upstream checksum, so it is downloaded once rather than on every run.

## Data, attribution and license

Code: [MIT](LICENSE). The downloaded dataset is **not covered by the code license** and is not vendored into this repository. BEIR's [SciFact dataset card](https://huggingface.co/datasets/BeIR/scifact) lists **CC BY-SA 4.0**. Review upstream terms before redistributing corpus material or derived reports. The checked-in benchmark run files contain IDs, scores and measurements, not article text or query text.

Please credit [SciFact — Wadden et al., 2020](https://aclanthology.org/2020.emnlp-main.609/) and [BEIR — Thakur et al., 2021](https://arxiv.org/abs/2104.08663). Download source and checksum: [BEIR datasets](https://github.com/beir-cellar/beir/wiki/Datasets-available). Metric definitions: [ir-measures](https://ir-measur.es/en/latest/measures.html).
