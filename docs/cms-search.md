# Choosing metrics for content-management search

A content management system serves several search intents. Choose metrics for those intents and report each category separately; a single average can hide an exact-document regression.

| Intent | Primary measures | What a good result means |
|---|---|---|
| Find a remembered document | Success@3 and MRR@10 | The expected document is immediately accessible |
| Discover useful content on a topic | Precision@5 and nDCG@10 | Several useful results, with the most useful first |
| Build a collection or research a topic | Recall@50 and MAP@100 | Multiple relevant assets are found and placed early |
| Search within a role, language, date or content type | The same relevance metrics, sliced by context, plus constraint assertions | Useful results for that context without violating hard constraints |

## Recommended default scorecard

Use **Precision@5 and nDCG@10** for general CMS discovery, **Success@3 and MRR@10** for known-document queries, and **Recall@50** to diagnose candidate retrieval. Precision@10 describes a larger results page. MAP@100 is a useful secondary diagnostic when many relevant documents exist, but is less aligned with users who only inspect a few results.

Precision counts relevant hits but does not distinguish their order within the cutoff, or distinguish useful from exceptionally useful content after binarizing labels. nDCG supplies that ranking and graded-relevance view. A perfect result set for one target-document query can contain only one relevant asset: P@5 is then at most 0.2. Do not interpret that as a bad known-document experience; inspect rank and success instead.

For a graded 0–3 rubric, this toolkit counts grades 1–3 as relevant for precision, recall, AP and reciprocal rank. If grade 1 means merely related and you want only grades 2–3 to count as useful, explicitly adopt `rel=2` measures in `MEASURES` and update your baseline, labels and reporting. Never silently change the relevance threshold between experiments. nDCG uses the full grades.

## Correctness checks alongside relevance

- Permission and tenant isolation violations: hard failures, using authoritative allowed/forbidden document sets.
- Required filters: hard failures when the constraint is explicit.
- Current or approved versions: label or assert according to the query's need. An archive or historical query may correctly retrieve an older version.
- Duplicate/version rate: a useful additional diagnostic, not currently computed by the toolkit. Evaluate asset IDs rather than treating chunks of the same asset as independent documents.
- Query errors, response time and result availability: track separately. An empty result may be correct when there is no relevant accessible content.

Assertions only validate the result IDs against the supplied expectations. This library does not inspect an application's permission system, infer freshness or automatically discover filter violations.

## Labels and behavioral validation

Pool candidates from several configurations and judge them against the query's intent and user context. Aim for good judgment coverage at the top five or ten positions. SciFact's sparse judgments are useful for a reproducible public retrieval experiment, but its precision numbers are not an absolute CMS quality target.

Use real users to validate whether offline gains make finding and using content easier. Task completion and time to the desired asset are useful product outcomes. Click-through rate, downloads and query reformulation are supporting signals, not direct relevance labels: position, previews and user behavior affect them. Online instrumentation and experiments are not included here.

References: [Stanford: ranked retrieval evaluation](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html), [ir-measures definitions](https://ir-measur.es/en/latest/measures.html). The proposed scorecard is an application-specific recommendation, not a universal standard.

## Evaluating your own CMS export

A search-index export often has two things a public benchmark lacks: your real documents, and logged searches with the documents people clicked. The toolkit can turn that into a dataset, add model-graded labels and check how far those labels can be trusted.

**Keep it private.** Exports usually contain owner names, emails, user and team IDs and analytics. Keep the export, the converted dataset and everything derived from it (runs, pools, judgments, reports, embeddings) in the ignored `data/` and `runs/` folders, never in version control. The converter keeps only the fields you map and masks email addresses in text, but document text is still your content.

```sh
# 1. Convert: Elasticsearch/OpenSearch hits (a response or a bare list) -> BEIR layout.
search-evals import-index --input export.json --mapping data/my-mapping.json --output data/cms

# 2. Run systems and pool their top results (dense and hybrid need OPENAI_API_KEY).
search-evals run --data data/cms --backend bm25 --name bm25 --output runs/cms/bm25.json
search-evals run --data data/cms --backend hybrid --name hybrid --output runs/cms/hybrid.json
search-evals pool --data data/cms --runs runs/cms/bm25.json runs/cms/hybrid.json \
  --depth 10 --output runs/cms/pool.jsonl

# 3. Grade the pool with an LLM (pip install 'search-evals[judge]', needs ANTHROPIC_API_KEY).
search-evals judge --pool runs/cms/pool.jsonl --output runs/cms/judged.jsonl

# 4. Check the judge against people before using it.
search-evals label-sample --pool runs/cms/pool.jsonl --judged runs/cms/judged.jsonl \
  --output runs/cms/to-label.jsonl
#    Fill in grade (0-3), reviewer and rationale for each row, then:
search-evals judge-agreement --labels runs/cms/to-label.jsonl \
  --judged runs/cms/judged.jsonl --data data/cms

# 5. If agreement is good enough, import the grades as a new dataset version.
search-evals import-judgments --data data/cms --reviewed runs/cms/judged.jsonl \
  --output data/cms-judged-v1
```

**Mapping.** A JSON file maps your index's fields to roles; omitted roles use generic defaults. Paths are dotted, and `[]` flattens a list:

```json
{"id": "document_id", "title": "name",
 "text": ["description", "metadata.content", "content[].para"],
 "keep": {"content_type": "content_type", "category": "content_category", "tags": "custom_attribute.tags[].name"},
 "clicks": {"field": "clicks", "phrase": "name", "count": "count"}}
```

**Labels and their limits.**

- **Clicks** become queries (one per distinct normalised search phrase) and labels (clicked documents, grade 2). They suit known-item metrics such as Success@3 and MRR@10. A click shows what someone opened, not what was best, and phrases that copy part of a title favour title matching.
- **The judge** (Claude Haiku 5.5 by default) grades each query's pooled candidates in one call, from the title and a 2,000-character excerpt, on the 0–3 rubric above. Its output file is also its cache, so reruns only grade what's new. On import, its grade replaces a click label for the same pair.
- **The hand-labelled sample** is what tells you whether the judge's grades mean anything. `label-sample` draws about 40 pairs spread across queries and balanced across the judge's grades. It's blind: no judge grades, click labels or system names. A model must not fill it in. Use the judge's labels only if binary agreement (grade 2 or more) with people is at least 80%, and report Cohen's kappa next to it.

**Publishing a copy.** `search-evals anonymise` writes a metadata-only copy: it keeps the fields you list, builds `text` from them, drops body text, replaces names using a private masking list (pattern, replacement, category), renumbers documents and queries, and turns judge grades into a `judged` label set alongside `clicks`. It then scans the output for emails, URLs, money amounts and any names you list. Keep the masking list and ID map private, and read the output yourself before publishing. [benchmarks/cms](../benchmarks/cms/README.md) was made this way.

**Cost**, for an export of about 900 documents and 400 search phrases: embedding the corpus once is about $0.05, and judging about 6,000 pooled pairs is about $0.50. Reruns are free, because embeddings and judgments are stored.
