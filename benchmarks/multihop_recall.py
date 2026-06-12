"""
Multi-hop retrieval-recall A/B: does the entity-graph deep tier retrieve the
gold supporting documents better than plain hybrid retrieval?

This isolates exactly what the v0.3 architecture changed. It measures
RETRIEVAL (did the gold supporting docs get surfaced as sources?), not answer
EM/F1 — because in extractive mode EM/F1 is dominated by answer formatting
(long sentence vs short span), not retrieval quality, so it can't see this.

Same corpus, same code, same models; only the retrieval strategy differs:
  A) hybrid     — Tier-2 BM25+vector+rerank only
  B) graph-deep — Tier-3 Personalized-PageRank walk over the entity graph

Offline (no LLM, no network). Run:  python benchmarks/multihop_recall.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import shutil

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.pop("OPENAI_API_KEY", None)  # force extractive — measure retrieval only
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from liverag import LiveRAG  # noqa: E402
from benchmarks.hotpotqa_bench import EMBEDDED_QUESTIONS  # noqa: E402


def _doc_ids_in_order(rag, sources) -> list:
    """Source doc_ids in retrieval order, de-duplicated, tombstones skipped."""
    out, seen = [], set()
    for cid in sources:
        if cid < len(rag.chunks) and rag.chunks[cid].text:
            d = rag.chunks[cid].doc_id
            if d not in seen:
                seen.add(d)
                out.append(d)
    return out


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def run(budgets=(1, 2, 3, 5, 8)):
    multihop = [q for q in EMBEDDED_QUESTIONS if q["type"] in ("bridge", "comparison")]

    # One corpus from every multi-hop question's supporting docs → each query
    # must find its 2 gold docs among ~40 cross-question distractors. To expose
    # the multi-hop case, recall is measured at a TIGHT budget@k: when the
    # second-hop doc doesn't lexically match the query, hybrid ranking buries
    # it, while the graph walk reaches it through the shared entity.
    storage = tempfile.mkdtemp(prefix="liverag_recall_")
    try:
        rag = LiveRAG(storage_dir=storage, chunk_size=120, chunk_overlap=20)
        gold = {}
        for q in multihop:
            ids = set()
            for i, doc in enumerate(q["supporting_docs"]):
                doc_id = f"{q['id']}__{i}"
                rag.ingest(doc["text"], doc_id=doc_id)
                ids.add(doc_id)
            gold[q["id"]] = ids

        # Cache each method's ordered retrieved doc list once per question.
        hy_docs, gd_docs = {}, {}
        for q in multihop:
            _t, entities, _r = rag.query_router.route(q["question"])
            hy = rag._standard_retrieval(q["question"], top_k=max(budgets))
            gd = rag._deep_reasoning(q["question"], entities)
            hy_docs[q["id"]] = _doc_ids_in_order(rag, hy.sources)
            gd_docs[q["id"]] = _doc_ids_in_order(rag, gd.sources)

        print(f"\nMulti-hop gold-doc recall@k  ({len(multihop)} questions, "
              f"~{2*len(multihop)} docs)\n")
        print(f"{'budget k':>9} | {'hybrid':>8} | {'graph-deep':>10} | {'lift':>7}")
        print("-" * 46)
        for k in budgets:
            hy_r, gd_r = [], []
            for q in multihop:
                g = gold[q["id"]]
                hy_r.append(len(g & set(hy_docs[q["id"]][:k])) / len(g))
                gd_r.append(len(g & set(gd_docs[q["id"]][:k])) / len(g))
            hm, gm = _mean(hy_r), _mean(gd_r)
            lift = f"{(gm - hm) / hm * 100:+.0f}%" if hm else "n/a"
            print(f"{k:>9} | {hm:>8.3f} | {gm:>10.3f} | {lift:>7}")

        # Per-type at the tightest meaningful budget (k=2 = #gold docs).
        print("\nFull-recall rate at k=2 (both gold docs retrieved):")
        for qtype in ("bridge", "comparison"):
            qs = [q for q in multihop if q["type"] == qtype]
            hy_full = _mean([1.0 if gold[q["id"]] <= set(hy_docs[q["id"]][:2]) else 0.0 for q in qs])
            gd_full = _mean([1.0 if gold[q["id"]] <= set(gd_docs[q["id"]][:2]) else 0.0 for q in qs])
            print(f"  {qtype:11} hybrid={hy_full:.2f}  graph-deep={gd_full:.2f}  (n={len(qs)})")
    finally:
        shutil.rmtree(storage, ignore_errors=True)


if __name__ == "__main__":
    run()
