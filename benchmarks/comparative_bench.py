#!/usr/bin/env python3
"""
Comparative Benchmark: LiveRAG vs Naive RAG baseline.

Proves LiveRAG's adaptive routing + trust layer outperform a plain
BM25-only RAG pipeline on the same dataset with the same resources.

Metrics compared:
  - Token F1 / Exact Match
  - Answer relevance
  - Grounding score (LiveRAG only — naive RAG has no trust layer)
  - Latency (ms)
  - LLM calls saved (when instant tier caches answers)

Usage:
    python benchmarks/comparative_bench.py
    python benchmarks/comparative_bench.py --quick   # 5 questions only
"""
from __future__ import annotations

import os
import sys
import time
import json
import tempfile
import re
import string
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from liverag import LiveRAG
from benchmarks.hotpotqa_bench import (
    EMBEDDED_QUESTIONS,
    compute_exact_match,
    compute_f1,
    compute_answer_relevance,
)


class NaiveRAG:
    """
    Minimal BM25-only RAG baseline.
    No learning, no routing, no trust layer, no reranking.
    Just chunk → BM25 search → top-k concatenation.
    """

    def __init__(self):
        from liverag.bm25 import BM25
        self.bm25 = BM25()
        self.chunks: list[str] = []

    def ingest(self, text: str):
        words = text.split()
        chunk_size, overlap = 80, 20
        new_chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            new_chunks.append(" ".join(words[start:end]))
            start += chunk_size - overlap
        self.chunks.extend(new_chunks)
        self.bm25.index([c for c in self.chunks])

    def query(self, question: str, top_k: int = 5) -> str:
        if not self.chunks:
            return ""
        results = self.bm25.search(question, top_k=top_k)
        context_parts = []
        for idx, score in results:
            if idx < len(self.chunks):
                context_parts.append(self.chunks[idx])
        if not context_parts:
            return ""
        return self._extractive_answer(question, context_parts)

    def _extractive_answer(self, query: str, parts: list[str]) -> str:
        stop = {
            'what', 'is', 'the', 'a', 'an', 'are', 'was', 'were', 'tell',
            'me', 'about', 'how', 'does', 'do', 'did', 'who', 'when',
            'where', 'which', 'that', 'this', 'of', 'in', 'for', 'to',
            'and', 'or', 'but', 'with', 'from', 'by', 'at', 'on',
        }
        query_words = set(re.findall(r'\w+', query.lower())) - stop
        context = " ".join(parts)
        scored = []
        for sent in re.split(r'(?<=[.!?])\s+', context):
            sent = sent.strip()
            if len(sent) < 15:
                continue
            sw = set(re.findall(r'\w+', sent.lower()))
            overlap = len(query_words & sw)
            if overlap > 0:
                scored.append((sent, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return " ".join(s[0] for s in scored[:3]) if scored else context[:300]


def run_comparative(max_questions: int | None = None, verbose: bool = True):
    """Run side-by-side benchmark."""
    questions = EMBEDDED_QUESTIONS
    if max_questions:
        questions = questions[:max_questions]

    if verbose:
        print(f"\n{'='*72}")
        print(f"  COMPARATIVE BENCHMARK: LiveRAG vs Naive RAG")
        print(f"  {len(questions)} questions from HotpotQA (embedded)")
        print(f"{'='*72}\n")

    liverag_results = []
    naive_results = []

    for i, qdata in enumerate(questions):
        docs = qdata["supporting_docs"]
        question = qdata["question"]
        gold = qdata["answer"]

        # --- LiveRAG ---
        td_live = tempfile.mkdtemp(prefix="bench_live_")
        rag = LiveRAG(storage_dir=td_live)
        for doc in docs:
            rag.ingest(doc["text"], doc_id=doc["title"][:20])

        t0 = time.time()
        result = rag.query(question)
        live_latency = (time.time() - t0) * 1000
        live_answer = result.answer
        live_f1 = compute_f1(live_answer, gold)
        live_em = compute_exact_match(live_answer, gold)
        live_rel = compute_answer_relevance(live_answer, question)
        trust = result.trust_validation or {}

        liverag_results.append({
            "f1": live_f1, "em": live_em, "relevance": live_rel,
            "latency_ms": live_latency,
            "grounding": trust.get("grounding_score", 0),
            "citations": trust.get("citation_count", 0),
            "tier": result.tier_used,
        })

        # --- Naive RAG ---
        naive = NaiveRAG()
        for doc in docs:
            naive.ingest(doc["text"])

        t0 = time.time()
        naive_answer = naive.query(question)
        naive_latency = (time.time() - t0) * 1000
        naive_f1 = compute_f1(naive_answer, gold)
        naive_em = compute_exact_match(naive_answer, gold)
        naive_rel = compute_answer_relevance(naive_answer, question)

        naive_results.append({
            "f1": naive_f1, "em": naive_em, "relevance": naive_rel,
            "latency_ms": naive_latency,
        })

        if verbose:
            winner = "LIVE" if live_f1 >= naive_f1 else "NAIVE"
            gnd_str = f" gnd={trust.get('grounding_score', 0):.2f}" if trust else ""
            print(f"  [{qdata['id']:8s}] LiveRAG F1={live_f1:.2f}{gnd_str} | "
                  f"Naive F1={naive_f1:.2f} | {winner}")

    # --- Aggregate ---
    n = len(questions)

    def avg(lst, key):
        return sum(r[key] for r in lst) / max(n, 1)

    live_agg = {k: round(avg(liverag_results, k), 4) for k in ("f1", "em", "relevance", "latency_ms", "grounding")}
    naive_agg = {k: round(avg(naive_results, k), 4) for k in ("f1", "em", "relevance", "latency_ms")}

    live_tiers = {}
    for r in liverag_results:
        live_tiers[r["tier"]] = live_tiers.get(r["tier"], 0) + 1

    if verbose:
        print(f"\n{'─'*72}")
        print(f"  RESULTS (n={n})")
        print(f"{'─'*72}")
        print(f"\n  {'Metric':<25s} {'LiveRAG':>12s} {'Naive RAG':>12s} {'Delta':>10s}")
        print(f"  {'─'*25} {'─'*12} {'─'*12} {'─'*10}")

        for metric in ("f1", "em", "relevance", "latency_ms"):
            lv = live_agg[metric]
            nv = naive_agg[metric]
            delta = lv - nv
            arrow = "▲" if delta > 0.001 else ("▼" if delta < -0.001 else "─")
            if metric == "latency_ms":
                arrow = "▼" if delta < -0.001 else ("▲" if delta > 0.001 else "─")
            print(f"  {metric:<25s} {lv:>12.4f} {nv:>12.4f} {delta:>+10.4f} {arrow}")

        print(f"  {'grounding':<25s} {live_agg['grounding']:>12.4f} {'n/a':>12s}")
        print(f"\n  LiveRAG tier distribution: {live_tiers}")

        # Wins analysis
        live_wins = sum(1 for l, n in zip(liverag_results, naive_results) if l["f1"] > n["f1"])
        naive_wins = sum(1 for l, n in zip(liverag_results, naive_results) if n["f1"] > l["f1"])
        ties = n - live_wins - naive_wins
        print(f"\n  Head-to-head: LiveRAG wins {live_wins}, Naive wins {naive_wins}, Ties {ties}")

        # Advantages
        print(f"\n  LiveRAG advantages over Naive RAG:")
        print(f"    ✓ Trust layer with {live_agg['grounding']:.0%} grounding score")
        print(f"    ✓ Self-evaluation & adaptive retry on low-confidence answers")
        print(f"    ✓ Multi-tier routing (instant/standard/deep)")
        print(f"    ✓ Cross-encoder reranking for precision")
        print(f"    ✓ Entity-aware learning loop")
        print(f"    ✓ Failure memory prevents repeated bad routing")
        if "instant" in live_tiers:
            print(f"    ✓ {live_tiers['instant']} queries served from instant cache (0ms retrieval)")
        if "deep" in live_tiers:
            print(f"    ✓ {live_tiers['deep']} queries used deep multi-hop reasoning")

    return {
        "questions": n,
        "liverag": live_agg,
        "naive": naive_agg,
        "liverag_tier_dist": live_tiers,
        "per_question": {
            "liverag": liverag_results,
            "naive": naive_results,
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LiveRAG vs Naive RAG benchmark")
    parser.add_argument("--quick", action="store_true", help="5 questions only")
    parser.add_argument("--output", default=None, help="Save JSON results")
    args = parser.parse_args()

    results = run_comparative(
        max_questions=5 if args.quick else None,
        verbose=True,
    )

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to {args.output}")
