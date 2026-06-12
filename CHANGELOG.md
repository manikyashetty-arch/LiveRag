# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-06-11

### Added
- **Visual retrieval modality** (`liverag/visual_store.py`; `rag.ingest_images()` /
  `rag.visual_query()`; `pip install liverag[visual]`). Retrieves the page **image**
  via ColPali (multi-vector late interaction) or a CLIP fallback — answering
  chart/layout/scanned-page queries that text RAG is structurally blind to. On a
  controlled probe it lands **0.69 R@1 vs 0.19** for a *perfect-OCR* text baseline.
  See `benchmarks/RESULTS.md` §6 (and the ColPali ↔ transformers version-pin note).
- **Iterative multi-hop retrieval** (self-ask / IRCoT — Trivedi 2022 / Press 2022;
  **default-on**, `LIVERAG_ENABLE_MULTIHOP`, `LIVERAG_MULTIHOP_MAX_HOPS=3`). The
  planner decomposes a question into an ordered sub-goal checklist and fills up to
  3 uncovered hops by retrieving on the *bridge fact* (not the original query), so
  it finds later-hop docs that share no terms with the question. Closed the MuSiQue
  gap (0.418 → 0.464, tied with PageIndex); LiveRAG is now #1 on aggregate F1/EM/
  recall + most consistent in the head-to-head. `benchmarks/RESULTS.md` §8.
- **Regex-free entity extraction** (`LIVERAG_EXTRACTOR`): **GLiNER** trained
  zero-shot NER (`liverag[extract]`; default when installed; beats the regex
  baseline on full-pipeline F1 by +0.016 and catches lowercase/biomedical entities;
  biomedical checkpoint via `LIVERAG_GLINER_MODEL`) and **PhraseRank** embedding-
  salience (dependency-free default). Both zero per-chunk LLM cost. `RESULTS.md` §9.

### Changed
- Default entity extraction is now **regex-free** (PhraseRank / GLiNER), replacing
  the capitalization-regex fallback. `LIVERAG_EXTRACTOR=regex` restores the old path.
- Dev/eval entrypoints moved to `scripts/`; benchmark run artifacts
  (`benchmarks/results/*.json`) are no longer tracked.

### Measured but NOT shipped (honest negative result)
- **Verify-and-Revise** self-correction tier was designed, built, and measured on
  a paired holdout — it *reduced* accuracy (−0.04 avg F1; the weak self-judge
  rates wrong "fixes" as more confident). It ships **off** (`LIVERAG_ENABLE_REVISE`).
  The result and the reusable paired-holdout harness are published in `RESULTS.md` §7.

## [0.5.0] - 2026-06-11

### Added
- **Reasoning experience memory** (`liverag/reasoning_memory.py`, opt-in via
  `LIVERAG_REASONING_MEMORY=1`) — the research-backed way to make the synthesis
  model reason better *over time without weight updates*. It distills a
  generalized, reusable *lesson* from each high-faithfulness answer (never the
  raw answer — replaying raw answers goes stale and propagates errors) and
  injects the most relevant lessons into the synthesis prompt for recurring
  query types. Grounded in Reflexion / ExpeL / Agent-Workflow-Memory.
  - **Write-gated on faithfulness + grounding** — the dominant failure mode of
    experience memory is storing unverified experience, so nothing is stored
    unless the answer cleared the quality gate. Reuses LiveRAG's existing
    self-eval and trust layer as the gate.
  - **Holdout-measurable** — a deterministic per-query control group
    (`LIVERAG_REASONING_HOLDOUT_PCT`) skips injection so the memory's lift can
    be measured, not assumed.
  - Bounded (LRU), persisted atomically, invalidated when source documents
    change, and fully reversible (zero behavior/cost when disabled).
- Two real benchmark harnesses added earlier this cycle are now part of the
  suite: `benchmarks/financebench.py` (financial-domain QA) and
  `benchmarks/embedder_recall.py` (LLM-free embedder A/B).

### Fixed
- **Answer-cache question-type aliasing**: the semantic cache could serve a
  cached "when was X founded" answer to "who founded X" (embeddings ~0.95
  apart). The literal-slot guard now treats the interrogative (who/when/where/
  what/which/why/how) as a required-matching slot, so question types can't
  alias.
- Reasoning-memory guidance is now threaded explicitly into the deep tier's
  user-facing answer (a prior wiring approach injected it only into an internal
  retrieval pass), applied exactly once and never on a corrective retry.
- `eval_learning.py` / demo scripts no longer crash on the `cached` tier or on
  string-valued `demoted` entries.

### Security
- Removed a real OpenAI API key that the original author had hardcoded in the
  demo scripts (`demo_improvement.py`, `demo_demotion.py`); they now read
  `OPENAI_API_KEY` from the environment. **Any key previously committed must be
  revoked.**

### Maintenance (production-readiness pass)
- Parallel, adversarially-verified audit → removed dead code/unused imports,
  fixed CI to install `httpx` (server tests), scoped pytest to `tests/`, moved
  demo/utility scripts to `examples/`, and corrected stale docs (abstain
  default `flag`, supported versions, install extras). Full unit/integration
  suite passing (196 tests as of v0.6.0).

## [0.4.0] - 2026-06-11

Validated and tuned on **three real, published multi-hop QA datasets**
(HotpotQA distractor, 2WikiMultihopQA, MuSiQue) with end-to-end LLM answer
scoring — every change below is measurement-driven, and several earlier
assumptions were corrected by the data.

### Added
- **Real multi-dataset benchmark harness** (`benchmarks/real_qa_bench.py`):
  EM / token-F1 / supporting-doc recall / cost-per-query across HotpotQA,
  2WikiMultihopQA, and MuSiQue, with a full-vs-hybrid A/B and a cross-dataset
  consistency spread. Plus `benchmarks/multihop_recall.py` and
  `benchmarks/hard_bridge_recall.py` for isolated retrieval-recall A/Bs.
- **Adaptive answer distillation**: verbose factoid answers are distilled to a
  minimal span via one cheap call, gated so simple factoids and genuine
  "explain" questions are untouched (`LIVERAG_DISTILL_ANSWERS`).
- **Concise, question-matched synthesis**: answers are now spans for factoid
  questions and prose only when asked to explain — the single biggest EM/F1
  lever.
- **Adaptive retrieval breadth**: the number of passages retrieved/synthesized
  scales with query difficulty (`AdaptiveExecutionController.plan_top_k`),
  keyed to the query not the dataset. Lifted 2Wiki F1 0.41→0.55, recall
  0.73→0.94, and tightened cross-dataset F1 spread 0.28→0.21.

### Changed
- **Entity extraction defaults to the free regex path** (was an LLM call per
  ingested chunk). Cut ingest from ~46 s to ~0.3 s and ~17 LLM calls/query to
  ~2 — indexing is now LLM-free and cheap. Opt in with `LIVERAG_LLM_EXTRACTION=1`.
- **The graph deep tier is escalation-gated by default** (`LIVERAG_DEEP_ROUTING`
  off). Ablation showed that once breadth is adaptive, routing multi-hop
  directly to the deep tier is roughly neutral and can slightly hurt easy
  multi-hop; gating it to low-confidence escalation recovers those cases while
  keeping deep as a recovery path for genuine bridges (its decisive win:
  hard-bridge recall@3 0%→100%).
- **LLM synthesis runs by default when an LLM is present** (`LIVERAG_LLM_SKIP`
  off) — grounding is not answer correctness, so the cost-skip is now opt-in.
- **Abstention defaults to "flag"** (keep the answer, expose the low-confidence
  signal) instead of "withhold" — withholding auto-zeroed answerable questions.

### Security
- Moved a real API key out of the git-tracked `.env.example` into `.env`.

### Benchmarks (gpt-4o-mini, n=40/dataset, default config)
- HotpotQA EM 0.50 / F1 0.68 ; 2Wiki EM 0.48 / F1 0.52 ; MuSiQue EM 0.33 /
  F1 0.44 ; average EM 0.43 / F1 0.55 / support-recall 0.90 ; ~$0.0005/query.

## [0.3.0] - 2026-06-10

This release attacks the two things that decide whether people keep a RAG:
**accuracy on hard queries** and **cost/latency on easy ones** — and removes
the static heuristics that capped both.

### Added
- **Entity knowledge graph + Personalized PageRank deep tier**
  (`liverag.knowledge_graph.EntityGraph`). Multi-hop queries are answered by a
  PageRank walk over an entity graph (co-occurrence + extracted-relationship
  edges) instead of the old hand-tuned "top-5 co-occurring, cap 8" heuristic.
  The walk reaches entities that are *graph-close* but never share a chunk —
  true multi-hop. Chunks are ranked by the PPR mass of the entities they
  contain; raw passages (never synthesized answers) are the evidence.
- **The three tiers are now one system**: the PageRank restart distribution is
  seeded by the query entities AND the promoted/hot EUU entities, so what the
  instant tier has *learned* to be important steers the deep walk.
- **Cost-aware adaptive execution controller**
  (`liverag.policy.AdaptiveExecutionController`). Per query it estimates
  difficulty and (a) sizes the retrieval candidate pool to it (easy → small →
  fast) and (b) skips LLM synthesis — and the LLM self-eval — entirely when the
  cheap extractive answer is already well-grounded. An easy, well-grounded
  query now makes **zero LLM calls** end to end. The skip threshold is
  *learned* from how much the LLM actually lifts grounding, not hardcoded.
- `get_status()` now reports `knowledge_graph` size and `adaptive_cost` stats
  (LLM calls saved/spent, skip rate, learned threshold).

- **Graph-aware reranking with adaptive fusion** — the deep tier ranks evidence
  by a fusion of cross-encoder relevance and graph proximity, with the graph's
  weight scaled by how unconfident lexical retrieval is (`1 - max_ce`). This is
  what lets it win genuine multi-hop bridges (an answer doc sharing no terms
  with the query, reachable only via an entity link) without displacing
  confident lexical matches on easy queries. Measured on a controlled hard
  2-hop bridge set: gold-doc recall@3 **0% (hybrid) → 100% (graph-deep)**; on an
  easy multi-hop set where hybrid already scores 100%, graph-deep stays within
  ~3-5%. (`LIVERAG_DEEP_GRAPH_WEIGHT`, default 0.4.) Retrieval-recall
  harnesses: `benchmarks/multihop_recall.py`, `benchmarks/hard_bridge_recall.py`.

### Changed
- **Routing is entity-aware from ingestion, not just query history** — the
  router sees entities the moment they are ingested, so multi-hop deep routing
  works on day one. A query naming 2+ known entities is treated as multi-hop
  structurally (keyword-free), with the brittle regex demoted to a secondary,
  inflection-tolerant prior (`connect` now also fires on "connected").
- Candidate-pool width is no longer a fixed constant; it is sized per query by
  the cost controller (`LIVERAG_RERANK_POOL` is now a cold-start default).

### Known limitations
- Multi-hop accuracy is bounded by entity-extraction quality: in LLM-free
  (extractive) mode the regex extractor misses single-token proper nouns, so
  the graph can't bridge through them. With an LLM extractor this lifts.
- The graph deep-tier gains are measured as **retrieval recall** on a controlled
  bridge set and an embedded multi-hop set — not yet end-to-end answer EM/F1 on
  a public corpus (extractive EM/F1 is dominated by answer formatting, so it
  can't isolate retrieval; an LLM A/B on a real corpus is the next measurement).

## [0.2.0] - 2026-06-10

### Added
- **Learning persistence** — learning-loop state survives restarts via
  `load_state()`/`save_state()`; documents, chunks, and entity stats are
  restored on startup.
- **Deterministic holdout control group + measured lift** — a fixed slice of
  promotion-eligible entities is never promoted; promoted-vs-control latency
  and relevance deltas are reported via `evolve()['learning_lift']` and the
  learning logs as a falsifiable measure of causal lift.
- **Popularity-poisoning defense** — promotion now requires a minimum number of
  *distinct* query phrasings, so spamming one query cannot force-promote an
  entity.
- **Quality-gated promotion + auto-demotion** — entities below the promotion
  quality bar are flagged instead of cached; promoted EUUs whose
  post-promotion quality degrades are automatically demoted out of the
  instant tier.
- **Live document update/delete with EUU invalidation** — re-ingesting an
  existing `doc_id` tombstones stale chunks in every index and rebuilds
  affected EUUs; new `delete_document()` removes a document and invalidates
  dependent EUUs.
- **Embedding cache** — persisted embeddings avoid re-encoding unchanged chunks
  across restarts.
- **BM25 inverted index** — keyword retrieval no longer scans all documents per
  query.
- **Sentence-aware chunking** — chunk boundaries respect sentence boundaries.
- **Answerable-aware self-evaluation + real abstention** — self-eval reports
  whether the context could answer at all; honest "not in the corpus" answers
  are not penalized, and `LIVERAG_ABSTAIN_MODE=withhold` (new default)
  replaces weak answers entirely instead of prefixing a warning.
- **Semantic answer cache** — verified, high-trust answers are served O(1) on
  repeat questions; invalidated by both entity and source chunk when documents
  change (`liverag.answer_cache.AnswerCache`).
- **Contextual chunk headers** — chunks are indexed with a short document
  context prefix (Anthropic-style contextual retrieval), improving
  cross-document disambiguation.
- **Document parsing** (`liverag[parse]`) for `.txt/.md/.html/.pdf/.docx`, and
  an **MCP server** (`liverag mcp`, `liverag[mcp]`) exposing the three tiers as
  agent tools.
- Server hardening: optional API-key auth (`LIVERAG_API_KEY`, constant-time
  compare), CORS allowlist (`LIVERAG_CORS_ORIGINS`), request payload limits
  (`LIVERAG_MAX_QUERY_CHARS`, `LIVERAG_MAX_INGEST_BYTES`), an unauthenticated
  `/healthz` liveness probe, `DELETE /documents/{id}`, and `/lift`.

### Security
- **Refuse insecure bind** — `liverag serve` will not bind a non-loopback host
  with no `LIVERAG_API_KEY` set unless `LIVERAG_ALLOW_INSECURE=1` is given,
  preventing accidental unauthenticated exposure of state-changing endpoints.
- **Salted holdout assignment** — the control-group bucket is salted with a
  per-install secret (persisted with learning state), so an attacker who
  controls ingested entity names cannot predict or steer arm assignment.
- **Prompt-injection delimiting** — retrieved documents are explicitly marked
  as untrusted data in synthesis prompts.
- **Semantic-cache aliasing guard** — semantic cache hits require matching
  literal slots (years/amounts/quarters) and a higher similarity threshold
  (`LIVERAG_ANSWER_CACHE_SIM`, default 0.95), so `"…revenue in 2021?"` cannot be answered from a cached
  `"…revenue in 2022?"`.
- Non-ASCII API-key headers can no longer trigger a 500 (treated as auth
  failure).

### Changed
- **Calibration is actually wired** — promotion-threshold calibration now runs
  on real outcomes via `accuracy_after` backfill on promotion history.
- **Reranking** — cross-encoder scores are sigmoid-normalized, and the
  first-stage candidate pool is wider and configurable
  (`LIVERAG_RERANK_POOL`, default 30).
- **Honest metrics** — reported latency is end-to-end (including self-eval and
  retries), and token usage/cost reporting uses exact counts where available.
- **Atomic persistence** — state files are written via temp-file + rename, so a
  crash mid-save cannot corrupt the store.
- Server endpoints are synchronous `def` handlers executed in the FastAPI
  threadpool, so blocking retrieval/LLM work no longer stalls the event loop.

### Fixed
- XSS issues in the built-in web UI (untrusted content is now escaped).
- **Cross-module data-integrity bugs found in adversarial review**: EUU per-fact
  provenance is now correctly aligned with source chunks (was zipped against a
  set-ordered list); a context sentence shared by two documents survives
  deletion of either one (was dropped when its first-seen document was
  removed); a partial ingest failure rolls back cleanly instead of desyncing
  the chunk/index/extractor state or wedging retries as duplicates; a corrupt
  corpus file resets to a genuinely empty state instead of a half-loaded one;
  learning-state and EUU files are written atomically.
- **Concurrency**: a fast O(1) cache hit is no longer blocked behind a query
  that is sleeping through LLM rate-limit backoff (cache lookup happens outside
  the main lock; demand recording defers when the lock is busy). Status/KPI/cost
  reporting snapshots shared state under the lock instead of iterating it live.
- **Learning hygiene**: ~0 ms cache hits count as demand but no longer pollute
  per-entity latency/quality stats or the holdout lift measurement; cache hits
  advance the auto-evolve counter so repeat-heavy workloads still re-evolve.

## [0.1.0] - 2026-03-31

### Added
- Initial release: three-tier adaptive RAG (instant EUU lookup / hybrid
  BM25 + vector + cross-encoder / multi-hop deep reasoning), learning loop
  with entity promotion/demotion, query router, optional LLM synthesis with
  extractive fallback, FastAPI server with built-in UI, and CLI
  (`serve` / `query` / `ingest` / `status` / `evolve` / `bench`).

[Unreleased]: https://github.com/manikya7022/liverag_src/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/manikya7022/liverag_src/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/manikya7022/liverag_src/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/manikya7022/liverag_src/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/manikya7022/liverag_src/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/manikya7022/liverag_src/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/manikya7022/liverag_src/releases/tag/v0.1.0
