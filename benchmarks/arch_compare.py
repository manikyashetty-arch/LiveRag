"""
Controlled multi-architecture comparison for LiveRAG.

Runs several RAG *retrieval architectures* head-to-head on the SAME corpus,
SAME model, SAME questions, and SAME concise synthesis — so any difference is
attributable to the retrieval mechanism, not prompt/model/format.

IMPORTANT HONESTY NOTE: the GraphRAG / RAPTOR / PageIndex entries here are
faithful reimplementations of each architecture's CORE RETRIEVAL MECHANISM,
not the official tuned packages, and they run in the per-question distractor
setting (10-20 paragraphs/question). They are intended as a controlled,
apples-to-apples mechanism comparison — NOT as a claim about the official
systems' headline numbers (which use different corpora/protocols/models).

Each baseline implements a tiny interface:

    class Baseline:
        name: str
        def index(self, rag, contexts) -> None        # optional: build structures
        def retrieve(self, rag, query, k) -> list[int] # return chunk ids, best-first

`rag` is a constructed LiveRAG with the question's corpus already ingested, so a
baseline may use rag.vector_store, rag.bm25, rag.reranker, rag.entity_extractor,
rag.knowledge_graph, rag.chunks, rag._llm_call, and an embed_fn.

Usage: python benchmarks/arch_compare.py --n 25
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys
import tempfile
import shutil
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except Exception:
    pass

from benchmarks.real_qa_bench import (  # noqa: E402
    LOADERS, exact_match, token_f1, answer_contains_gold, _safe_id, _memoize_models,
)


def embed_fn_for(rag):
    """Query/passage embedder matching the rag's vector store (or None)."""
    if rag.vector_store.backend == "sbert":
        return lambda texts: rag.vector_store._encode(texts, is_query=False)
    return None


# ─── REFERENCE BASELINES (LiveRAG-internal; faithful + cheap) ────────────────

class NaiveDense:
    name = "naive (dense top-k)"

    def index(self, rag, contexts):
        pass

    def retrieve(self, rag, query, k):
        return [i for i, _ in rag.vector_store.search(query, top_k=k)
                if i < len(rag.chunks) and rag.chunks[i].text]


class HybridRerank:
    name = "hybrid (BM25+vector+RRF+cross-encoder)"

    def index(self, rag, contexts):
        pass

    def retrieve(self, rag, query, k):
        pool = max(30, k * 2)
        scores = {}
        for rank, (idx, _) in enumerate(rag.bm25.search(query, top_k=pool)):
            scores[idx] = scores.get(idx, 0) + 1.0 / (60 + rank + 1)
        for rank, (idx, _) in enumerate(rag.vector_store.search(query, top_k=pool)):
            scores[idx] = scores.get(idx, 0) + 1.0 / (60 + rank + 1)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:pool]
        cands = [(i, rag.chunks[i].text, s) for i, s in ranked
                 if i < len(rag.chunks) and rag.chunks[i].text]
        if not cands:
            return []
        return [i for i, _ in rag.reranker.rerank(query, cands, top_k=k)]


class HippoStyle:
    """HippoRAG-style: Personalized PageRank over the entity graph seeded by
    query entities (this is also LiveRAG's deep-tier retrieval mechanism)."""
    name = "HippoRAG-style (entity-graph PPR)"

    def index(self, rag, contexts):
        rag.knowledge_graph.build_from_extractor(rag.entity_extractor)

    def retrieve(self, rag, query, k):
        known = set(rag.entity_extractor.entity_doc_map.keys())
        ents = rag.query_router._extract_query_entities(query, known)
        seeds = {e: 1.0 for e in ents}
        ppr = rag.knowledge_graph.personalized_pagerank(seeds) if seeds else {}
        graph_ids = [cid for cid, _ in rag.knowledge_graph.rank_chunks(
            ppr, rag.entity_extractor, top_k=k * 3)]
        # Fuse with dense to stay competitive when entities are sparse, then rerank.
        dense_ids = [i for i, _ in rag.vector_store.search(query, top_k=k * 2)]
        ids, seen = [], set()
        for i in graph_ids + dense_ids:
            if i not in seen and i < len(rag.chunks) and rag.chunks[i].text:
                seen.add(i); ids.append(i)
        cands = [(i, rag.chunks[i].text, 0.0) for i in ids]
        if not cands:
            return []
        return [i for i, _ in rag.reranker.rerank(query, cands, top_k=k)]


class LiveRAGMultiHop:
    """LiveRAG's iterative multi-hop retrieval (self-ask / IRCoT): gather hop-1
    evidence, ask the LLM for the missing bridge fact, retrieve for it, and
    guarantee the later hop a slot — all within the SAME k-chunk budget as the
    other baselines (so this tests smarter SELECTION, not a bigger context)."""
    name = "LiveRAG (iterative multi-hop)"

    def index(self, rag, contexts):
        pass

    def retrieve(self, rag, query, k):
        rag._enable_multihop = True
        # The method allocates a fixed budget == top_k (hop-0 fills it; follow-up
        # chunks displace only the weakest hop-0 chunks), so this gets the SAME
        # k-chunk context as every other baseline — a fair selection test.
        res = rag._iterative_multihop_retrieval(query, top_k=k)
        return res.sources[:k]


# Advanced baselines (own modules) are registered if importable.
def _load_optional_baselines():
    out = []
    for mod, cls in (("baseline_graphrag", "GraphRAGLocal"),
                     ("baseline_raptor", "Raptor"),
                     ("baseline_pageindex", "PageIndexNav")):
        try:
            m = __import__(f"benchmarks.{mod}", fromlist=[cls])
            out.append(getattr(m, cls)())
        except Exception as exc:  # noqa: BLE001
            print(f"  (skipping {mod}: {exc})")
    return out


def build_baselines():
    return [NaiveDense(), HybridRerank(), HippoStyle(),
            LiveRAGMultiHop()] + _load_optional_baselines()


# ─── RUNNER ──────────────────────────────────────────────────────────────────

def _eval_question(ex, baseline_names, k):
    from liverag import LiveRAG
    baselines = {b.name: b for b in build_baselines() if b.name in baseline_names}
    storage = tempfile.mkdtemp(prefix="liverag_arch_")
    try:
        rag = LiveRAG(storage_dir=storage, chunk_size=180, chunk_overlap=30)
        rag.auto_evolve_every_n_queries = 0
        rag.answer_cache = None
        rag.reasoning_memory = None
        title_by_doc = {}
        for j, (title, text) in enumerate(ex["contexts"]):
            if not text.strip():
                continue
            did = _safe_id(title, j)
            title_by_doc[did] = title
            rag.ingest(text, doc_id=did)

        gold = ex["gold_titles"]
        per = {}
        for name, b in baselines.items():
            try:
                b.index(rag, ex["contexts"])
                ids = b.retrieve(rag, ex["question"], k) or []
                ctx = [rag.chunks[i].text for i in ids if i < len(rag.chunks) and rag.chunks[i].text]
                ans = rag._synthesize_answer(ex["question"], ctx) if ctx else ""
                got = {title_by_doc.get(rag.chunks[i].doc_id) for i in ids if i < len(rag.chunks)}
                per[name] = {
                    "em": exact_match(ans, ex["answer"]),
                    "f1": token_f1(ans, ex["answer"]),
                    "contains": answer_contains_gold(ans, ex["answer"]),
                    "recall": (len(gold & got) / len(gold)) if gold else None,
                }
            except Exception as exc:  # noqa: BLE001
                per[name] = {"error": str(exc)[:120]}
        per["_cost"] = rag._llm_usage["estimated_cost_usd"]
        return per
    finally:
        shutil.rmtree(storage, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wiki", "musique"])
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    _memoize_models()
    names = [b.name for b in build_baselines()]
    print(f"\nArchitecture comparison | architectures: {names}\n"
          f"n={args.n}/dataset, k={args.k}, model={os.environ.get('LIVERAG_LLM_MODEL','gpt-4o-mini')}\n")

    agg = {}  # dataset -> name -> list of metric dicts
    for ds in args.datasets:
        examples = LOADERS[ds](args.n, args.seed)
        print(f"  running {ds} ({len(examples)} q) …", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda ex: _eval_question(ex, names, args.k), examples))
        agg[ds] = results

    def mean(ds, name, metric):
        vals = [r[name][metric] for r in agg[ds]
                if name in r and metric in r[name] and r[name][metric] is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print("\n" + "=" * 92)
    print(f"{'architecture':42} {'EM':>6} {'F1':>6} {'contains':>9} {'recall':>7}  (avg over datasets)")
    print("-" * 92)
    summary = {}
    for name in names:
        em = sum(mean(ds, name, "em") for ds in args.datasets) / len(args.datasets)
        f1 = sum(mean(ds, name, "f1") for ds in args.datasets) / len(args.datasets)
        co = sum(mean(ds, name, "contains") for ds in args.datasets) / len(args.datasets)
        rc = sum(mean(ds, name, "recall") for ds in args.datasets) / len(args.datasets)
        summary[name] = {"EM": round(em, 3), "F1": round(f1, 3),
                         "contains": round(co, 3), "recall": round(rc, 3)}
        print(f"{name:42} {em:>6.3f} {f1:>6.3f} {co:>9.3f} {rc:>7.3f}")

    print("\nPer-dataset F1:")
    print(f"{'architecture':42} " + " ".join(f"{d:>9}" for d in args.datasets))
    for name in names:
        print(f"{name:42} " + " ".join(f"{mean(d, name, 'f1'):>9.3f}" for d in args.datasets))

    out = os.path.join(os.path.dirname(__file__), "results", "arch_compare.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"n": args.n, "seed": args.seed, "k": args.k,
                   "model": os.environ.get("LIVERAG_LLM_MODEL", "gpt-4o-mini"),
                   "summary": summary,
                   "per_dataset_f1": {d: {n: round(mean(d, n, "f1"), 3) for n in names}
                                      for d in args.datasets}}, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
