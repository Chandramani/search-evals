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
