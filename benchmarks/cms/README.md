# Anonymised CMS search benchmark

An anonymised content-management search dataset derived from a real tenant's search index: **titles and metadata only**, with company, product, customer, competitor and people names replaced by placeholders. It complements SciFact with the kind of search a CMS actually serves: short, often partial-title searches by employees looking for a known document.

| | |
|---|---|
| Documents | 892 (guides, decks, PDFs, videos, articles, images) |
| Queries | 424 real search phrases from search logs |
| Label sets | `clicks`: 584 clicked query–document pairs (grade 2) · `judged`: 8,907 pairs (LLM-graded 0–3, plus clicks where not graded) |
| Fields | `_id`, `title`, `text`, `category`, `content_type`, `folder`, `tags` |

## What was removed and replaced

- **Removed:** all body text (document content, descriptions, embedded snippets), owners, authors, users, teams, account identifiers, analytics, engagement and rating data, and every other source field.
- **Replaced IDs:** documents are `d001`–`d892`; query IDs are hashes of the masked phrase.
- **Replaced names:** in titles, folders, categories, tags and queries, consistently, so queries still match titles:
  - the company and its domain → `Acme`, `acme.example`
  - its products → `Acme Core`, `Acme Assistant`
  - customers → `Customer A`, `Customer B`, …
  - competitors → `Competitor A`, …
  - other software vendors named in titles → `Vendor A`, …
  - people → `Person 1`, …

  Counts are in [provenance.json](provenance.json).
- **`text`:** each document's metadata on one line (category · content type · folder · tags). So search runs on titles and metadata, as a CMS's title search does.

Widely used platforms named in titles (for example email, CRM and identity integrations) are left as they are.

## Labels and their limits

- **`clicks`:** the documents people opened after each search. Good for known-item metrics (Success@3, MRR@10). A click shows attention, not that the result was the best one, and most queries have a single clicked document.
- **`judged`:** Claude Haiku 5.5 graded the top 10 results of BM25, dense and hybrid retrieval for every query, on a 0–3 rubric (0 irrelevant, 1 related, 2 useful, 3 directly satisfies the search). A judge grade replaces the click label for the same pair.
  - The judge saw each document's **full text**, which isn't published.
  - Its pool came from full-text runs, so systems run on this title-only corpus have about half their top 10 judged (see Judged@10).
  - It agreed with a second model (GPT-5.5) on 85% of a blind 40-pair sample (relevant or not; Cohen's kappa 0.70). It has **not yet been checked against human labels**, so treat `judged` results as provisional.

## Results

Run on this published corpus (titles and metadata). Dense uses OpenAI `text-embedding-3-small`; hybrid is BM25 + dense reciprocal rank fusion.

**`clicks` labels**

| System | nDCG@10 | Success@3 | MRR@10 | P@5 | Recall@50 |
|---|---:|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.624 | 0.670 | 0.586 | 0.178 | 0.880 |
| Word TF-IDF | 0.561 | 0.601 | 0.534 | 0.160 | 0.793 |
| BM25 + TF-IDF fusion | 0.604 | 0.663 | 0.571 | 0.175 | 0.862 |
| Dense | 0.580 | 0.637 | 0.538 | 0.164 | 0.886 |
| **BM25 + dense fusion** | **0.665** | **0.700** | **0.625** | **0.187** | **0.930** |

**`judged` labels**

| System | nDCG@10 | Success@3 | MRR@10 | P@5 | Judged@10 |
|---|---:|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.518 | 0.873 | 0.845 | 0.496 | 54% |
| Word TF-IDF | 0.469 | 0.821 | 0.784 | 0.463 | 52% |
| BM25 + TF-IDF fusion | 0.508 | 0.866 | 0.825 | 0.499 | 54% |
| Dense | 0.543 | 0.892 | 0.838 | 0.525 | 48% |
| **BM25 + dense fusion** | **0.590** | **0.929** | **0.897** | **0.575** | 50% |

BM25 + dense fusion beats BM25 on both label sets and passes the default regression gate:
- `clicks`: nDCG@10 +0.041, paired bootstrap 95% interval [+0.019, +0.063]; 100 queries better, 61 worse.
- `judged`: +0.072, [+0.057, +0.088]; 267 better, 83 worse.

Files: `results/<labels>/<system>.json` (ranked IDs and scores), `.metrics.json`, `hybrid-comparison.json` and `hybrid-gate.json`.

## Reproduce

```sh
search-evals run --data benchmarks/cms --split clicks --backend bm25 --name bm25 --output runs/cms/bm25.json
search-evals evaluate --data benchmarks/cms --split clicks --run runs/cms/bm25.json --output runs/cms/bm25.metrics.json
```

Use `--split judged` for the graded labels, and `--backend dense|hybrid` with `OPENAI_API_KEY` set (embedding this corpus costs about $0.0004).

## Licence

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code in this repository is MIT.
