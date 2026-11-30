# Anonymised CMS search benchmark

An anonymised content-management search dataset derived from a real tenant's search index: **titles and metadata only**, with company, product, customer, competitor and people names replaced by placeholders. It complements SciFact with the kind of search a CMS actually serves: short, often partial-title searches by employees looking for a known document.

| | |
|---|---|
| Documents | 892 (guides, decks, PDFs, videos, articles, images) |
| Queries | 424 real search phrases from search logs |
| Label sets | `clicks`: 584 clicked query–document pairs (grade 2) · `judged`: 13,524 pairs (LLM-graded 0–3, plus clicks where not graded) |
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
- **`judged`:** Claude Haiku 5.5 graded every query's top 10 results from all seven systems below, on a 0–3 rubric (0 irrelevant, 1 related, 2 useful, 3 directly satisfies the search). That's two pools: one from full-text runs, and one from these title-and-metadata runs. A judge grade replaces the click label for the same pair. Every system here has 92–100% of its top 10 judged.
  - The judge saw each document's **full text**, which isn't published.
  - It agreed with a second model (GPT-5.5) on 85% of a blind 40-pair sample (relevant or not; Cohen's kappa 0.70). It has **not yet been checked against human labels**, so treat `judged` results as provisional.

## Results

Run on this published corpus (titles and metadata). Dense uses OpenAI `text-embedding-3-small`; hybrid is BM25 + dense reciprocal rank fusion. nDCG'@10 and Bpref ignore unjudged documents.

**`clicks` labels**

| System | nDCG@10 | nDCG'@10 | Success@3 | MRR@10 | P@5 | Recall@50 |
|---|---:|---:|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.624 | 0.887 | 0.670 | 0.586 | 0.178 | 0.880 |
| Word TF-IDF | 0.561 | 0.811 | 0.601 | 0.534 | 0.160 | 0.793 |
| BM25 + TF-IDF fusion | 0.604 | 0.893 | 0.663 | 0.571 | 0.175 | 0.862 |
| Dense | 0.580 | 0.930 | 0.637 | 0.538 | 0.164 | 0.886 |
| BM25 + dense fusion | 0.665 | 0.954 | 0.700 | 0.625 | 0.187 | 0.930 |
| BM25, title weight 13 | 0.641 | 0.886 | 0.691 | 0.600 | 0.184 | 0.870 |
| **BM25 (title weight 13) + dense** | **0.672** | 0.953 | **0.705** | **0.631** | 0.186 | 0.927 |

**`judged` labels**

| System | nDCG@10 | Bpref | Success@3 | MRR@10 | P@5 | Judged@10 |
|---|---:|---:|---:|---:|---:|---:|
| SQLite FTS5 BM25 | 0.617 | 0.422 | 0.922 | 0.900 | 0.699 | 95% |
| Word TF-IDF | 0.578 | 0.391 | 0.889 | 0.869 | 0.671 | 92% |
| BM25 + TF-IDF fusion | 0.618 | 0.433 | 0.913 | 0.897 | 0.705 | 95% |
| Dense | 0.687 | 0.546 | 0.962 | 0.930 | 0.767 | 100% |
| BM25 + dense fusion | 0.726 | 0.574 | 0.979 | 0.958 | 0.810 | 100% |
| BM25, title weight 13 | 0.632 | 0.435 | 0.929 | 0.908 | 0.708 | 95% |
| **BM25 (title weight 13) + dense** | **0.735** | **0.581** | **0.983** | **0.964** | **0.817** | 100% |

**BM25 + dense fusion beats BM25 on both label sets** and passes the default regression gate (paired bootstrap 95% intervals):
- `clicks`: nDCG@10 +0.041 [+0.019, +0.063]; judged-only nDCG'@10 +0.067 [+0.045, +0.091]; 100 queries better, 61 worse.
- `judged`: nDCG@10 +0.109 [+0.091, +0.128]; P@5 +0.111 [+0.089, +0.136]; 310 better, 92 worse.

With the top 10 almost fully judged, the `judged` gain is larger than when only about half was judged (+0.072 then). Dense alone trails BM25 on clicks, where exact title words matter, but leads it on graded relevance.

**Title weight.** `search-evals sweep` tuned BM25's title weight on half the `clicks` queries and tested the winner on the other half (226 queries). Weight 13 was best on the tuning half (1, 2, 3, 5, 8, 13, 21, 34, 55 and 100 were tried). On the held-out half, against the default weight of 1:
- BM25: nDCG@10 +0.018 [−0.001, +0.037].
- Hybrid: +0.009 [−0.003, +0.022].

A small gain that isn't clearly beyond noise. The weight-13 rows above are scored on all queries, including the tuning half, so use the held-out figures for the size of the effect.

Files: `results/<labels>/<system>.json` (top 10 per query; metrics were computed on the full top 100 before trimming), `.metrics.json`, and `*-comparison.json` and `*-gate.json` for each candidate against BM25.

## Reproduce

```sh
search-evals run --data benchmarks/cms --split clicks --backend bm25 --name bm25 --output runs/cms/bm25.json
search-evals evaluate --data benchmarks/cms --split clicks --run runs/cms/bm25.json --output runs/cms/bm25.metrics.json
```

Use `--split judged` for the graded labels, and `--backend dense|hybrid` with `OPENAI_API_KEY` set (embedding this corpus costs about $0.0004).

## Licence

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code in this repository is MIT.
