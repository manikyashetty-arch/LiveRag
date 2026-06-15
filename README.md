# LiveRAG

**The RAG that learns its own cache.**

LiveRAG is an adaptive context engine. It watches your real query traffic and promotes
frequently-asked-about entities into precomputed, instantly-servable understanding —
while everything else stays on a standard hybrid retrieval path. It is not another RAG
framework you assemble from parts; it is a self-tuning engine with one job: serve the
queries you actually get, faster and more reliably over time.

- **Day 1** — behaves like solid hybrid RAG: BM25 + semantic vectors, fused and cross-encoder reranked.
- **Day 30** — hot entities have been promoted into Entity Understanding Units (EUUs) served in O(1).
- **Every day** — a deterministic holdout control group measures whether the learning
  actually helped, so "self-improving" is a number you can check, not a slogan.

Zero required dependencies. The LLM is optional everywhere — without an API key,
LiveRAG falls back to extractive synthesis and **regex-free** entity extraction
(embedding-salience by default, trained NER optional), and every feature still
works. It also adds a **visual retrieval modality** — querying the page *image*
directly, the one axis text-only RAG is structurally blind to.

---

## Quick Start

```bash
pip install -e .            # zero required dependencies
```

```python
from liverag import LiveRAG

rag = LiveRAG(storage_dir="./liverag_data")
rag.ingest("Acme Corp builds reusable rockets. Founded in 2019 by Dana Reyes.", doc_id="acme")
print(rag.query("Who builds reusable rockets?").answer)
```

Want better retrieval and synthesis? Install the extras:

```bash
pip install -e '.[ml]'      # sentence-transformers embeddings + cross-encoder reranking
pip install -e '.[llm]'     # LLM synthesis via any OpenAI-compatible API
pip install -e '.[serve]'   # FastAPI server + built-in web UI
pip install -e '.[parse]'   # PDF/DOCX/HTML document parsing
pip install -e '.[extract]' # GLiNER trained-NER entity extraction (best, regex-free)
pip install -e '.[visual]'  # ColPali/CLIP page-image retrieval (pins transformers<5, Python<=3.12)
pip install -e '.[mcp]'     # expose the tiers as MCP tools (liverag mcp)
pip install -e '.[all]'     # ml+llm+serve+parse+mcp (NOT extract/visual — install those explicitly)
```

### Docker

```bash
docker compose up
# server on http://localhost:8000 — built-in UI at /, API at /query, /ingest, ...
```

State persists in `./liverag_data` on the host. Pass `OPENAI_API_KEY` and any
`LIVERAG_*` variables through your shell or a `.env` file (see `.env.example`).

---

## How It Works

### Three tiers

```
                         ┌─────────────────────────────────────┐
                         │              LiveRAG                 │
                         └──────────────┬──────────────────────┘
                                        │ query()
                                        ▼
                         ┌─────────────────────────┐
                         │       Query Router       │
                         │  (learning-aware routing)│
                         └──────┬─────────┬─────────┘
                                │         │
              ┌─────────────────┼─────────┼──────────────┐
              ▼                 ▼         ▼              ▼
   ┌─────────────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
   │   Tier 1        │  │  Tier 2  │  │  Tier 3  │  │ Fallback │
   │   INSTANT       │  │ STANDARD │  │   DEEP   │  │ standard │
   │   EUU lookup    │  │  Hybrid  │  │  Multi-  │  │  (if     │
   │   O(1)          │  │  BM25 +  │  │   hop    │  │ instant  │
   │                 │  │  Vector  │  │ reasoning│  │  empty)  │
   └────────┬────────┘  └────┬─────┘  └────┬─────┘  └──────────┘
            │                │             │
            ▼                ▼             ▼
   ┌─────────────────────────────────────────────┐
   │           LLM Synthesis (optional)          │
   │        falls back to extractive answers     │
   └──────────────────────┬──────────────────────┘
                          ▼
   ┌─────────────────────────────────────────────┐
   │              Trust Layer                    │
   │  grounding + citations → flag weak answers   │
   └──────────────────────┬──────────────────────┘
                          ▼
   ┌─────────────────────────────────────────────┐
   │              Learning Loop                  │
   │  track queries → score entities → promote / │
   │  demote / flag — with a deterministic       │
   │  HOLDOUT control group measuring real lift  │
   └─────────────────────────────────────────────┘
```

- **Tier 1 — Instant.** Pre-synthesized EUUs for promoted entities, looked up in O(1)
  and answered directly from verified structured context.
- **Tier 2 — Standard.** Reciprocal Rank Fusion of BM25 (inverted index) and semantic
  embeddings (`all-MiniLM-L6-v2`, TF-IDF fallback), then sigmoid-normalized
  cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) over a configurable candidate
  pool (`LIVERAG_RERANK_POOL`, default 30). Chunking is sentence-aware.
  **Iterative multi-hop retrieval (default-on)** — interleaved retrieve-and-reason
  in the lineage of **IRCoT** (Trivedi et al., 2022) and **Self-Ask** (Press et
  al., 2022): the planner decomposes a question into an ordered sub-goal checklist
  and fills up to 3 uncovered hops — each follow-up retrieves on the *bridge fact*,
  not the original query, so it finds the later-hop document that shares no terms
  with the question. This is the lever that closed the MuSiQue gap (see Benchmarks);
  the "DONE-when-sufficient" planner keeps single-hop queries at one cheap call.
  Toggle with `LIVERAG_ENABLE_MULTIHOP` / `LIVERAG_MULTIHOP_MAX_HOPS`.
- **Tier 3 — Deep (escalation-gated).** When hybrid confidence is low, a
  **Personalized PageRank walk over an entity knowledge graph** (co-occurrence +
  extracted-relationship edges) seeded by the query entities *and* the hot EUU
  entities reaches entities that are graph-close but never share a chunk; chunks
  are ranked by PageRank mass, fused with a lexical pass, reranked, and
  synthesized. It fires only on hard cases, so it recovers them without dragging
  down the easy ones.
- **Visual modality (optional, a different axis).** `rag.ingest_images()` /
  `rag.visual_query()` retrieve the page **image** directly via ColPali
  (multi-vector late interaction) or a CLIP fallback — answering chart/layout/
  scanned-page questions that *no* text-RAG (OCR→chunk→embed) can, because the
  signal never survives OCR. Install `liverag[visual]`; numbers under
  **Benchmarks → Visual modality** below.

### What's in an EUU (and why it isn't a response cache)

An Entity Understanding Unit is **not** a cached answer string. It is a
structured, provenance-tracked record per entity, from which a query-ready
summary is *derived* (not the other way round):

| Field | Contents | Provenance |
|---|---|---|
| `facts` | verified atomic facts — `{fact, source_chunk, confidence}` | per-fact source chunk |
| `causal_chains` | `{cause, effect, source_chunks}` | source chunk set |
| `cross_doc_bridges` | `{related_entity, relationship, doc_ids}` — i.e. **(entity, relation, entity) triples** found across documents | source doc ids |
| `summary` | a synthesized, queryable view **built from the fields above** (LLM if available, else extractive) | derived |
| `source_chunks` | every chunk the entity appears in | — |
| `query_count`, `accuracy_score` | usage + running quality for promotion/demotion | — |

Two consequences the structure buys you:

- **No drift.** Because facts/triples carry their source chunk/doc ids, an EUU is
  **rebuilt from current content** (`_rebuild_euu`) the moment a source chunk is
  tombstoned or a document changes — the summary can never silently diverge from
  what the corpus now says. A string cache can't do this; it only knows the old
  answer text.
- **Generalizes across phrasings.** Any phrasing about the entity is answered
  from the structured facts, not a memorized Q→A pair.

**Conflicting facts.** `facts` is *append-only* with `{source_chunk, confidence,
added_at}`. Because EUUs are rebuilt from *live* content, stale claims drop out
with their tombstoned chunk — but when **two live chunks disagree** ("…5% of all
breast cancers" vs "…15% of hereditary breast cancers"), **both are kept with
their provenance and timestamps**; there is no automatic last-write-wins. The
synthesizer (and the citing answer) sees both with sources, so a contradiction is
surfaced, not silently resolved. Recency (`added_at`) and `confidence` are
tracked precisely so a conflict-resolution policy *can* be layered on — that
policy is deliberately not hardcoded yet.

**The loop: EUU triples ARE the deep-tier graph.** The relationships the
extractor emits do double duty — they populate `cross_doc_bridges` in EUUs *and*
become **edges in the Tier-3 entity graph** (`knowledge_graph.build_from_extractor`
adds an edge per relationship, plus co-occurrence edges). The Tier-3 Personalized
PageRank walk then traverses exactly those edges, **seeded by the hot-EUU
entities** — so what the system has learned is worth precomputing also steers the
deep multi-hop retrieval. That closes the loop: usage promotes entities → their
accumulated relationships are graph edges → the walk reaches further on the
queries that matter. *Honest scope:* with the default regex-free extractors the
relation label is `co_occurs` (sentence co-occurrence); **typed/causal relations
(`causes`, `leads_to`, …) require LLM extraction** (`LIVERAG_LLM_EXTRACTION=1`),
and ontology-grounded relations are future work — so today this is a
co-occurrence/relation graph, not a richly-typed semantic KG.

> Honest scope (canonicalization): promotion keys on the entity *surface* the
> extractor emits. PhraseRank merges near-duplicate surfaces by embedding
> similarity, but full ontology-level canonicalization (`TP53` / `p53` / `tumor
> protein p53` → one node) needs an external KB (UMLS/HGNC) and is **not yet
> wired in** — a first-class issue for biomedical corpora, tracked on the
> roadmap. The `gliner-biomed` checkpoint improves *typing*, not cross-surface
> resolution.

### Fast and cheap by construction

Cost comes from three places, and LiveRAG keeps all three low:

- **Indexing is LLM-free *and* regex-free by default.** Entity extraction at
  ingest uses **PhraseRank** — embedding-salience over the already-loaded
  encoder, no per-chunk LLM call and no capitalization regex — so it sees
  lowercase/single-token entities the old regex missed, at ~instant cost.
  Install `liverag[extract]` to use **GLiNER** (trained zero-shot NER) instead,
  the higher-accuracy default when present (and a biomedical checkpoint via
  `LIVERAG_GLINER_MODEL`). `LIVERAG_EXTRACTOR=regex|phraserank|gliner` forces a
  backend; `LIVERAG_LLM_EXTRACTION=1` uses the LLM (per-chunk cost).
  PhraseRank filters candidates with a function-word stoplist + a salience-ranked
  degree cap, but it has no specificity (IDF) floor, so in dense scientific prose
  it can still surface generic salient tokens — the main reason **GLiNER (typed
  NER) is the recommended default** where the dependency is acceptable; an
  incremental-IDF down-weight for the PhraseRank fallback is on the roadmap.
- **Retrieval breadth adapts to the query.** A cost-aware controller sizes the
  candidate pool and the number of passages to the query's estimated difficulty
  — easy factoids stay narrow and cheap, hard multi-hop questions pull more
  evidence. This is keyed to the query, never to a dataset, so behavior is
  consistent across corpora.
- **Repeats are O(1).** Verified answers are served from the semantic cache
  without re-running retrieval or the LLM.

For cost-sensitive deployments, `LIVERAG_LLM_SKIP=1` additionally skips LLM
synthesis when a cheap extractive answer is already well-grounded (the skip
threshold is *learned*, not hardcoded). It is **off by default** because
grounding ≠ answer correctness — accuracy comes first.

On the multi-hop QA benchmarks below, end-to-end cost is **~$0.0006/query**
with `gpt-4o-mini` (the multihop planner adds ≤3 small calls only when a question
needs more hops) — still well under PageIndex's per-query LLM tree-navigation.

### The learning loop

Every query updates per-entity stats (frequency with exponential decay, latency,
self-eval relevance, corrections). `rag.evolve()` — also triggered automatically every
`LIVERAG_AUTO_EVOLVE_EVERY` queries (default 20) — then:

1. **Promotes** entities whose score crosses the (adaptive) threshold into EUUs, **but only if**:
   - they have been asked about in **enough distinct phrasings** — the
     *popularity-poisoning defense*: spamming one query cannot force-promote a
     poisoned entity into the trusted fast path;
   - their blended quality (corrections + self-eval relevance) passes the
     **promotion quality gate** — known-bad entities are flagged for review, never cached;
   - they are not in the **holdout control group** (below).
2. **Demotes** EUUs that go cold, and **auto-demotes** EUUs whose post-promotion
   quality drops below threshold — a bad EUU never keeps serving the fast path while
   waiting for a human to read a flag.
3. **Flags** repeatedly-corrected entities for human review.

The learning log is written as human-readable Markdown to `{storage_dir}/logs/`.

### Measured causal lift (the falsifiable number)

A deterministic slice of promotion-eligible entities (default 10%) is held out as a
control group and never promoted. LiveRAG compares post-promotion latency and
relevance of promoted entities against the holdout:

```python
lift = rag.evolve()["learning_lift"]
# {'promoted': {...}, 'control': {...},
#  'lift': {'latency_reduction_pct': ..., 'relevance_delta': ...}, ...}
```

If the learning loop is not helping, this number says so. The same report appears in
the learning logs.

### Trust layer

Every answer is validated for grounding and citations. By default
(`LIVERAG_ABSTAIN_MODE=flag`) a weak answer is kept but marked low-confidence in
`trust_validation` so the caller/UI can surface it; set `warn` to prefix a visible
warning, or `withhold` to replace it with a refusal when a wrong answer is worse than
none. Tune the cutoff with `LIVERAG_ABSTAIN_THRESHOLD` (default 0.30). An honest "the
corpus does not contain this" is scored as a *good* answer, so the loop never learns
to prefer hallucination over abstention.

### Reasoning memory: learning to reason better over time (opt-in)

The retrieval stack reliably finds the right evidence; the remaining lever on answer
quality is the model's *reasoning* over it. With `LIVERAG_REASONING_MEMORY=1`, LiveRAG
accumulates a **distilled, generalized lesson** from each high-faithfulness answer
(e.g. "for 'when was X founded' questions, the year is stated in the entity's overview
sentence" — never the specific answer value), and injects the most relevant lessons
into the synthesis prompt for **recurring query types**. This improves reasoning over
time with **no weight updates** (grounded in Reflexion / ExpeL / Agent-Workflow-Memory).

Two design choices follow the evidence directly:
- **Write-gated on faithfulness + grounding.** The documented failure mode of
  experience memory is storing *unverified* experience, which propagates errors and
  can *degrade* performance. Nothing is stored unless the answer cleared LiveRAG's
  self-eval/trust gate.
- **Holdout-measurable.** A deterministic per-query control group
  (`LIVERAG_REASONING_HOLDOUT_PCT`) is skipped for injection, so the memory's lift is
  *measured*, not assumed — the same falsifiability discipline as the promotion loop.

It is bounded (LRU), persisted, invalidated when source documents change, and fully
reversible — off by default with zero behavior or cost change.

### Live documents and persistence

- **Update**: re-`ingest()` with an existing `doc_id` — stale chunks are tombstoned
  in every index and affected EUUs are invalidated and rebuilt from current content.
- **Delete**: `rag.delete_document(doc_id)` tombstones the document's chunks and
  invalidates the EUUs that depended on them.
- **Persistence**: documents, chunks, learning state, and the **embedding cache**
  survive restarts; state files are written atomically (temp file + rename), so a
  crash mid-save never corrupts the store.

---

## CLI

```bash
liverag serve [--host 127.0.0.1] [--port 8000]   # API server + web UI
liverag query "Who founded Acme Corp?"           # one-off query from the terminal
liverag ingest notes.txt docs/*.txt              # ingest text files
liverag status                                   # system status as JSON
liverag evolve                                   # trigger a learning cycle
liverag bench [--quick]                          # HotpotQA benchmark
```

All commands respect `LIVERAG_STORAGE_DIR` (default `./liverag_data`).

## Server

```bash
liverag serve            # binds 127.0.0.1:8000 by default — not exposed externally
```

Endpoints: `POST /query` (supports streaming), `POST /ingest`, `POST /evolve`,
`GET /status`, `GET /kpi`, `GET /cost`, `GET /healthz` (liveness, unauthenticated),
`GET /` (built-in web UI).

Security knobs:

| Variable | Default | Effect |
|---|---|---|
| `LIVERAG_API_KEY` | *(unset — auth off)* | When set, all endpoints except `/` and `/healthz` require it via `X-API-Key` or `Authorization: Bearer` (constant-time compare). |
| `LIVERAG_CORS_ORIGINS` | *(unset — same-origin)* | Comma-separated allowlist for cross-origin browser access. |
| `LIVERAG_MAX_QUERY_CHARS` | `8000` | Maximum query length. |
| `LIVERAG_MAX_INGEST_BYTES` | `10485760` (10 MiB) | Maximum ingest payload. |

To expose the server beyond localhost, set an API key and bind explicitly:
`LIVERAG_API_KEY=... liverag serve --host 0.0.0.0`.

---

## Configuration

### LLM (optional)

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(unset — LLM disabled)* | Enables LLM-powered extraction, synthesis, and self-eval. |
| `LIVERAG_LLM_MODEL` | `gpt-4o-mini` | Any model name your endpoint serves. |
| `LIVERAG_LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible API: Groq, Together, local Ollama, vLLM, ... |
| `LIVERAG_COST_INPUT_PER_MTOK` | `0.15` | $/M input tokens, for the cost report. |
| `LIVERAG_COST_OUTPUT_PER_MTOK` | `0.60` | $/M output tokens, for the cost report. |

Without a key, entity extraction stays regex-free (PhraseRank embedding salience,
or GLiNER if `[extract]` is installed) and answers are extractive. Everything
works — just less fluently. Keys can also live in a `.env` file (disable loading
with `PYTHON_DOTENV_DISABLED=1`).

```bash
# Groq
export OPENAI_API_KEY=gsk_... LIVERAG_LLM_MODEL=llama-3.1-70b-versatile \
       LIVERAG_LLM_BASE_URL=https://api.groq.com/openai/v1

# Local Ollama
export OPENAI_API_KEY=ollama LIVERAG_LLM_MODEL=llama3.1 \
       LIVERAG_LLM_BASE_URL=http://localhost:11434/v1
```

### Learning

| Variable | Default | Description |
|---|---|---|
| `LIVERAG_AUTO_EVOLVE_EVERY` | `20` | Run an evolution cycle every N queries (0 = manual `evolve()` only). |
| `LIVERAG_ABSTAIN_MODE` | `flag` | `flag` keeps the answer and exposes a low-confidence signal; `warn` prefixes a warning; `withhold` replaces it with a refusal. |
| `LIVERAG_ABSTAIN_THRESHOLD` | `0.30` | Trust confidence below this triggers abstention. |
| `LIVERAG_RERANK_POOL` | `30` | First-stage candidates per retriever before cross-encoder reranking (cold-start default; sized adaptively per query). |
| `LIVERAG_EMBED_MODEL` | `all-MiniLM-L6-v2` | Embedding model; query/passage instruction prefixing is automatic (BGE/E5/Nomic). |
| `LIVERAG_EXTRACTOR` | *(auto)* | Regex-free entity extractor: `gliner` (best, needs `[extract]`), `phraserank` (default, embedding-salience, no dep), or `regex` (legacy). Auto-picks GLiNER when installed, else PhraseRank. |
| `LIVERAG_GLINER_MODEL` | `urchade/gliner_small-v2.1` | GLiNER checkpoint; set `Ihor/gliner-biomed-base-v1.0` for biomedical. |
| `LIVERAG_LLM_EXTRACTION` | `0` | `1` uses the LLM for entity extraction at ingest (higher quality, per-chunk cost). |
| `LIVERAG_ENABLE_MULTIHOP` | `1` | Iterative multi-hop (self-ask/IRCoT) retrieval on the standard tier. `LIVERAG_MULTIHOP_MAX_HOPS` (default 3) caps follow-up hops. |
| `LIVERAG_REASONING_MEMORY` | `0` | `1` enables the reasoning experience memory (lessons from past high-faithfulness answers, injected for recurring query types). |
| `LIVERAG_REASONING_HOLDOUT_PCT` | `10` | Fraction of queries held out from reasoning-memory injection to measure its lift. |
| `LIVERAG_STORAGE_DIR` | `./liverag_data` | Where CLI/server persist state. |

---

## How LiveRAG Compares

| | Precompute strategy | Cold-corpus cost | Hot-query latency | Adapts to traffic | Verifies its own learning |
|---|---|---|---|---|---|
| **GraphRAG** | Everything, up front | High (full graph build) | Good | No | No |
| **LazyGraphRAG-style** | Nothing | None | Pays full retrieval every time | No | No |
| **CAG** (cache-augmented) | Whole corpus in context window | Bound by context window | Good (small corpora only) | No | No |
| **LiveRAG** | **What traffic earns** | None up front | O(1) for promoted entities | Yes (promote/demote loop) | Yes (holdout control group) |

GraphRAG pays the precompute bill for entities nobody asks about. Lazy approaches pay
full retrieval cost on every repeat of a hot query. CAG stops scaling when the corpus
outgrows the context window. LiveRAG precomputes exactly the slice of the corpus that
real traffic proves is worth it — and measures whether that bet paid off.

## Benchmarks

End-to-end answer accuracy on **three real, published multi-hop QA datasets**,
under the standard per-question distractor protocol (each question answered
against its own gold + distractor paragraphs), with `gpt-4o-mini`. We test
multiple datasets on purpose: a system that's only good on one isn't ready.

**Head-to-head vs other architectures** — same questions, same shared synthesis,
only the retrieval/reasoning differs (`benchmarks/arch_compare.py --n 40 --k 8`,
`gpt-4o-mini`). This is the apples-to-apples comparison:

| Architecture | Avg F1 | EM | recall | hotpotqa | 2wiki | musique |
|---|---|---|---|---|---|---|
| naive (dense) | 0.495 | 0.375 | 0.859 | 0.593 | 0.543 | 0.350 |
| hybrid (BM25+vec+RRF+CE) | 0.508 | 0.400 | 0.856 | 0.609 | 0.513 | 0.403 |
| HippoRAG-style (graph PPR) | 0.494 | 0.383 | 0.856 | 0.626 | 0.489 | 0.366 |
| GraphRAG-local-style | 0.506 | 0.400 | 0.856 | 0.626 | 0.516 | 0.377 |
| RAPTOR-style | 0.502 | 0.400 | 0.841 | 0.565 | **0.547** | 0.394 |
| PageIndex-style | 0.514 | 0.417 | 0.719 | **0.660** | 0.417 | 0.466 |
| **LiveRAG (3-hop multihop)** | **0.540** | **0.425** | **0.915** | 0.619 | 0.536 | **0.464** |

> *At n=40/dataset, run-to-run noise is ≈±0.03 F1; differences smaller than that
> are directional, not definitive. Bootstrap CIs at n≈200 are on the roadmap.*

**LiveRAG ranks #1 on average F1, EM, and recall, and is the most consistent —
the only architecture with no weak dataset** (its worst cell, MuSiQue 0.464,
beats every rival's worst). Adaptive 3-hop multihop closed MuSiQue from a clear
−0.065 deficit to **dead-even with PageIndex (0.464 vs 0.466)**.

**Honest caveats (we report these straight):**
- The **robust, repeatable wins are recall and cross-dataset consistency**.
- **Per-dataset #1 is not clean.** PageIndex leads HotpotQA (0.660) and RAPTOR
  leads 2Wiki (0.547); those gaps to LiveRAG are within run-to-run noise (±0.03
  at n=40). LiveRAG's retrieval is already the best of the field (recall 0.915) —
  the remaining HotpotQA/2Wiki gap is **reader-bound** (one-shot synthesis at the
  `gpt-4o-mini` tier caps everyone), not retrieval-bound. A stronger reader lifts
  LiveRAG most (FinanceBench mini→4o = +15 pts).
- We also **publish what we rejected**: a self-correction tier was built and
  measured — it *reduced* accuracy (−0.04 F1), so it ships OFF. See
  [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) §7–§9 for the full matrix,
  the regex-free-extractor A/B, and the paired-holdout methodology.

End-to-end cost stays **~$0.0006/query** with `gpt-4o-mini` (the multihop planner
adds ≤3 small calls only when needed) — well under PageIndex's per-query LLM
tree-navigation. Reproduce LiveRAG's own numbers: `python benchmarks/real_qa_bench.py --n 40`.

### Hard multi-hop bridges — where the retrieval tier is cleanly #1

The table above is **reader-bound**: on standard QA the synthesis model caps the
score, so every architecture lands within noise. To isolate *retrieval*, we built a
**complete** (all 12 questions, not a sample), **leak-free** 2-hop bridge benchmark —
the answer document shares **no terms with the query** and is reachable only by
crossing an entity link, amid identical-form distractors
(`python benchmarks/bridge_headtohead.py`):

| Architecture | R@2 | R@3 | R@5 | LLM / query |
|---|---|---|---|---|
| **LiveRAG (graph-deep)** | **0.75** | **0.92** | **1.00** | **0** |
| PageIndex-style (LLM tree-nav) | 0.50 | 0.83 | 0.83 | ~1 |
| RAPTOR-style (summary tree) | 0.00 | 0.17 | 0.25 | 0 |
| naive / hybrid / HippoRAG / GraphRAG-local | 0.00 | 0–0.08 | 0.08 | 0 |

On a genuine bridge, every similarity/standard RAG collapses to **chance** (~0.08 ≈
1/12). **LiveRAG's graph-deep tier is #1 at every budget — with zero LLM calls**
(PPR entity walk + *adaptive* graph/lexical fusion that leans on the graph exactly
when nothing matches the query lexically). The only partial competitor, PageIndex
tree-navigation, spends an LLM call per query and still trails.

*Honest scope:* a **synthetic, controlled retrieval probe** that isolates the
multi-hop-bridge mechanism — not the reader-F1 leaderboard above (where LiveRAG is
*co-best*, not cleanly #1). It is hardened against four shortcuts (most importantly an
indexed-`doc_id` leak that would let plain similarity "solve" the bridge for free) so
nothing can win without actually crossing it — and LiveRAG's *own* iterative-multihop
tier is **not** the right tool here (the graph-deep tier is). Full method + leak audit:
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) §2.

### Visual modality — the axis text-RAG can't reach

A controlled probe (`benchmarks/visual_rag_bench.py`): chart pages with
**identical printed text** that differ only *visually*; each query asks about the
visual property. The text baseline is given the **perfect printed text** (a
strictly-better-than-OCR upper bound), so it is at chance by construction.

| System | R@1 | R@3 | MRR |
|---|---|---|---|
| Text-RAG (perfect-OCR upper bound) | 0.19 | 0.44 | 0.38 |
| Visual-RAG (CLIP) | **0.69** | **1.00** | 0.83 |
| Visual-RAG (ColPali) | **0.69** | **1.00** | 0.84 |

~3.6× the perfect-text upper bound on R@1 — a *categorical* capability gap, not a
better point on the text curve. *The probe uses **synthetic** charts to isolate
the pure-visual axis; real-document generalization (and where ColPali's edge over
CLIP actually shows) is measured on **ViDoRe** — on the roadmap.* Full write-up
and the ColPali version-pin caveat: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) §6.

## Why not just X?

**LlamaIndex / LangChain?** Those are frameworks: boxes of parts you assemble and tune
yourself. LiveRAG is a self-tuning engine — routing, promotion thresholds, and the
cache population are learned from your traffic, not configured by hand. (You can still
embed LiveRAG inside either.)

**GPTCache or a response cache?** String caches replay old answers; they go stale, can't
generalize across phrasings, and cache whatever was asked — including garbage. LiveRAG
promotes *entities* with verified, quality-gated understanding: a promoted EUU answers
*any* phrasing about that entity from structured facts, is invalidated when its source
documents change, and is auto-demoted if its quality drops.

**A bigger context window?** Works until your corpus doesn't fit, and you pay for every
token on every call. LiveRAG sends only what the query needs.

---

## When another architecture is the better fit

LiveRAG's advantage is **specific** — local multi-hop entity bridges at low query
cost, plus recall and cross-dataset consistency. It is not the best tool for every
job, and the honest guidance is:

- **Global / corpus-level sensemaking** ("what are the main themes across these
  1,000 documents?") → **GraphRAG** (community summaries) or **RAPTOR** (multi-level
  summary tree). LiveRAG retrieves *local* facts; it does not summarize a whole corpus.
- **Long, structured single documents** (10-Ks, contracts, manuals) where the
  table-of-contents *is* the retrieval signal → **PageIndex** (reasoning over the
  document tree). It was the runner-up even on our own bridge probe.
- **Simple, high-volume, low-latency production** on mostly single-hop queries →
  plain **hybrid (BM25 + vector + rerank)**. On standard QA it is within noise of
  everything fancier (LiveRAG included), with a fraction of the moving parts.
- **Exact-match retrieval** (codes, IDs, rare tokens, code search) → lexical / BM25,
  where dense embeddings drift.

LiveRAG is heavier to operate than these (per-chunk entity extraction, an entity
graph, a learning loop). Reach for it when multi-hop linkage, freshness/live-document
consolidation, or traffic-adaptive precompute are what you actually need — not as a
drop-in "best RAG" for every workload.

---

## Security

- **Prompt injection via documents**: retrieved text is delimited as untrusted DATA in
  every synthesis prompt; instruction-looking content in documents is reported on,
  never obeyed.
- **Popularity poisoning**: promotion requires distinct query phrasings, a quality
  gate, and survives the holdout comparison — spamming one query cannot install a
  poisoned fast-path answer.
- **Server**: optional API-key auth, localhost bind by default, bounded payloads,
  same-origin CORS by default.

See [SECURITY.md](SECURITY.md) for the threat model and how to report vulnerabilities.

## Testing

```bash
pip install -e '.[ml,serve,dev]'   # dev extra carries pytest + httpx
pytest -q                  # unit/integration tests (196, scoped to tests/)
python scripts/test_liverag.py   # full end-to-end lifecycle: ingest → query → evolve → routing
python scripts/eval_learning.py  # learning-quality evaluation (before/after evolution)
```

No API key required — tests exercise the extractive fallback path. CI also verifies
the zero-dependency install (`pip install .` with no extras) can ingest and answer.

## Roadmap

- **Ontology-level entity canonicalization** (UMLS / HGNC / DOID) so surface
  variants (`TP53` / `p53` / `tumor protein p53`) consolidate into one EUU —
  first-class for biomedical corpora.
- **Specificity (IDF) floor for the PhraseRank fallback** so generic salient
  tokens in dense scientific text don't get promoted.
- **Larger-n evaluation with bootstrap confidence intervals** — current n=40 per
  dataset leaves several per-cell differences within ±0.03 noise; n≈200 + a
  `scipy.stats.bootstrap` CI would confirm or honestly qualify each claim.
- **Real-document visual benchmark (ViDoRe)** — the current visual probe is a
  controlled synthetic; ViDoRe is where ColPali's edge over CLIP shows.
- Pluggable vector backends (FAISS, Qdrant, pgvector)
- Multi-tenant storage namespaces
- EUU export/import for fleet-wide sharing of learned understanding
- Online (per-query) threshold calibration

## License

MIT — see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
