"""
Retrieval-PRECISION diagnostic — is answer accuracy limited by where the gold
evidence RANKS in the synthesis context, or by synthesis itself?

support_recall (in real_qa_bench) only asks "was a gold-doc chunk retrieved at
all?". It says nothing about ORDER. This script measures, per question:
  - gold_rank : 1-based rank of the FIRST gold-doc chunk in the reranked context
  - prec@1/3/5: fraction of the top-k synthesis passages that are from gold docs
  - correct  : lenient correctness (exact-match OR gold-substring)

Then it segments by correctness. The decisive question:

  Among questions where the gold WAS retrieved (recall ok) but the answer is
  WRONG — is the gold chunk BURIED (high rank, many distractors above it)?

  * If wrong answers have markedly worse gold_rank than right answers, precision
    /ordering is a real lever (better rerank, distractor pruning, fewer/cleaner
    passages will help).
  * If wrong answers already have the gold chunk at rank 1-3, the bottleneck is
    synthesis/reasoning, NOT precision — and a precision intervention can't help.

This is the honest gate BEFORE building any precision change.

Usage:
    python benchmarks/retrieval_precision_diag.py --n 30
    python benchmarks/retrieval_precision_diag.py --datasets 2wiki musique --n 40
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("LIVERAG_BENCH_CPU", "1")  # thread-safe shared models
import statistics
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from real_qa_bench import (  # noqa: E402
    LOADERS, _memoize_models, _safe_id, exact_match, answer_contains_gold,
)


def _gold_chunk_ids(rag, sources, title_by_doc, gold_titles):
    """Which retrieved chunk ids belong to a gold-supporting document."""
    out = []
    for cid in sources:
        if cid < len(rag.chunks) and rag.chunks[cid].text:
            if title_by_doc.get(rag.chunks[cid].doc_id) in gold_titles:
                out.append(cid)
    return out


def _diag_one(ex):
    from liverag import LiveRAG
    storage = tempfile.mkdtemp(prefix="liverag_prec_")
    try:
        rag = LiveRAG(storage_dir=storage, chunk_size=180, chunk_overlap=30)
        rag.auto_evolve_every_n_queries = 0
        rag.answer_cache = None
        title_by_doc = {}
        for j, (title, text) in enumerate(ex["contexts"]):
            if not text.strip():
                continue
            doc_id = _safe_id(title, j)
            title_by_doc[doc_id] = title
            rag.ingest(text, doc_id=doc_id)
        result = rag.query(ex["question"])
        sources = list(result.sources)
        gold_titles = ex["gold_titles"]

        # Rank (1-based) of the first gold-doc chunk in the reranked context.
        gold_rank = None
        for rank, cid in enumerate(sources, start=1):
            if cid < len(rag.chunks) and \
                    title_by_doc.get(rag.chunks[cid].doc_id) in gold_titles:
                gold_rank = rank
                break

        # Multi-hop coverage: for EACH gold title (hop), the best rank at which
        # any of its chunks appears. The "worst hop" rank is how deep you must
        # read to have covered ALL hops — the real precision signal for multi-hop.
        hop_best_rank = {t: None for t in gold_titles}
        for rank, cid in enumerate(sources, start=1):
            if cid < len(rag.chunks):
                t = title_by_doc.get(rag.chunks[cid].doc_id)
                if t in hop_best_rank and hop_best_rank[t] is None:
                    hop_best_rank[t] = rank
        covered = [r for r in hop_best_rank.values() if r is not None]
        all_hops_covered = len(covered) == len(gold_titles) and len(gold_titles) > 0
        worst_hop_rank = max(covered) if (all_hops_covered and covered) else None
        all_hops_top3 = all_hops_covered and all(r <= 3 for r in covered)
        all_hops_top5 = all_hops_covered and all(r <= 5 for r in covered)

        def prec_at(k):
            top = sources[:k]
            if not top:
                return 0.0
            g = sum(1 for cid in top if cid < len(rag.chunks)
                    and title_by_doc.get(rag.chunks[cid].doc_id) in gold_titles)
            return g / len(top)

        correct = bool(answer_contains_gold(result.answer, ex["answer"])
                       or exact_match(result.answer, ex["answer"]))
        recall_ok = gold_rank is not None
        return {
            "correct": correct,
            "recall_ok": recall_ok,
            "gold_rank": gold_rank,
            "prec1": prec_at(1), "prec3": prec_at(3), "prec5": prec_at(5),
            "n_sources": len(sources),
            "tier": result.tier_used,
            "n_hops": len(gold_titles),
            "all_hops_covered": all_hops_covered,
            "worst_hop_rank": worst_hop_rank,
            "all_hops_top3": all_hops_top3,
            "all_hops_top5": all_hops_top5,
        }
    finally:
        shutil.rmtree(storage, ignore_errors=True)


def _summarize(name, rows):
    n = len(rows)
    rec_ok = [r for r in rows if r["recall_ok"]]
    # The decisive segments: among recall-ok, right vs wrong.
    right = [r for r in rec_ok if r["correct"]]
    wrong = [r for r in rec_ok if not r["correct"]]

    def mean(xs):
        return statistics.mean(xs) if xs else float("nan")

    def rank_stats(group):
        ranks = [r["gold_rank"] for r in group]
        return {
            "n": len(group),
            "mean_gold_rank": mean(ranks),
            "median_gold_rank": (statistics.median(ranks) if ranks else float("nan")),
            "pct_rank1": (sum(1 for x in ranks if x == 1) / len(ranks) if ranks else float("nan")),
            "pct_rank_le3": (sum(1 for x in ranks if x <= 3) / len(ranks) if ranks else float("nan")),
            "pct_buried_gt5": (sum(1 for x in ranks if x > 5) / len(ranks) if ranks else float("nan")),
        }

    rs_right, rs_wrong = rank_stats(right), rank_stats(wrong)
    print(f"\n── {name}  (n={n}, recall_ok={len(rec_ok)}, "
          f"acc_overall={mean([1.0 if r['correct'] else 0.0 for r in rows]):.3f}) ──")
    print(f"  prec@1={mean([r['prec1'] for r in rows]):.3f}  "
          f"prec@3={mean([r['prec3'] for r in rows]):.3f}  "
          f"prec@5={mean([r['prec5'] for r in rows]):.3f}  "
          f"avg_n_sources={mean([r['n_sources'] for r in rows]):.1f}")
    print(f"  RIGHT (recall ok, n={rs_right['n']}): "
          f"mean_gold_rank={rs_right['mean_gold_rank']:.2f} "
          f"median={rs_right['median_gold_rank']:.1f} "
          f"rank1={rs_right['pct_rank1']:.2f} "
          f"≤3={rs_right['pct_rank_le3']:.2f} "
          f">5={rs_right['pct_buried_gt5']:.2f}")
    print(f"  WRONG (recall ok, n={rs_wrong['n']}): "
          f"mean_gold_rank={rs_wrong['mean_gold_rank']:.2f} "
          f"median={rs_wrong['median_gold_rank']:.1f} "
          f"rank1={rs_wrong['pct_rank1']:.2f} "
          f"≤3={rs_wrong['pct_rank_le3']:.2f} "
          f">5={rs_wrong['pct_buried_gt5']:.2f}")

    # Multi-hop: is the WORST hop (last-covered) buried on wrong answers?
    def hop_stats(group):
        mh = [r for r in group if r["n_hops"] >= 2]
        if not mh:
            return None
        worst = [r["worst_hop_rank"] for r in mh if r["worst_hop_rank"] is not None]
        return {
            "n": len(mh),
            "all_hops_covered": mean([1.0 if r["all_hops_covered"] else 0.0 for r in mh]),
            "all_hops_top3": mean([1.0 if r["all_hops_top3"] else 0.0 for r in mh]),
            "all_hops_top5": mean([1.0 if r["all_hops_top5"] else 0.0 for r in mh]),
            "mean_worst_hop_rank": mean(worst) if worst else float("nan"),
        }
    hr, hw = hop_stats(right), hop_stats(wrong)
    if hw:
        print(f"  [multi-hop] WRONG (n={hw['n']}): all_hops_covered={hw['all_hops_covered']:.2f} "
              f"all_hops≤3={hw['all_hops_top3']:.2f} all_hops≤5={hw['all_hops_top5']:.2f} "
              f"mean_worst_hop_rank={hw['mean_worst_hop_rank']:.2f}")
    if hr:
        print(f"  [multi-hop] RIGHT (n={hr['n']}): all_hops_covered={hr['all_hops_covered']:.2f} "
              f"all_hops≤3={hr['all_hops_top3']:.2f} all_hops≤5={hr['all_hops_top5']:.2f} "
              f"mean_worst_hop_rank={hr['mean_worst_hop_rank']:.2f}")
    return rs_right, rs_wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wiki", "musique"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor
    _memoize_models()
    llm = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    print(f"\nRetrieval-precision diagnostic | LLM={'on' if llm else 'OFF'} | "
          f"n={args.n}/dataset seed={args.seed}")

    all_wrong, all_right = [], []
    for name in args.datasets:
        if name not in LOADERS:
            print(f"  skip {name}")
            continue
        examples = LOADERS[name](args.n, args.seed)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_diag_one, examples))
        rs_right, rs_wrong = _summarize(name, rows)
        all_right.append(rs_right)
        all_wrong.append(rs_wrong)

    print("\n" + "=" * 72)
    print("VERDICT — does precision/ordering limit accuracy?")
    print("  Compare mean_gold_rank for WRONG vs RIGHT (both recall-ok).")
    print("  WRONG >> RIGHT  → gold is buried on failures → precision IS the lever.")
    print("  WRONG ≈ RIGHT   → gold is already near the top on failures →")
    print("                    bottleneck is synthesis, not precision.")


if __name__ == "__main__":
    main()
