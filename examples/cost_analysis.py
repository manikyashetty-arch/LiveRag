#!/usr/bin/env python3
"""
Run a quick cost analysis for LiveRAG.

Uses projected token-cost from query traces (works even without LLM enabled).
"""
from __future__ import annotations

import argparse
import os
import shutil

from liverag import LiveRAG
from eval_learning import DOCUMENTS, GROUND_TRUTH


def main() -> int:
    parser = argparse.ArgumentParser(description="LiveRAG projected OpenAI cost analysis.")
    parser.add_argument("--storage-dir", default="liverag_cost_probe")
    parser.add_argument("--queries-per-day", type=int, default=10000)
    args = parser.parse_args()

    if os.path.isdir(args.storage_dir):
        shutil.rmtree(args.storage_dir)

    rag = LiveRAG(storage_dir=args.storage_dir)
    for doc_id, text in DOCUMENTS.items():
        rag.ingest(text, doc_id)

    # Run a representative query workload.
    for _ in range(5):
        for gt in GROUND_TRUTH:
            rag.query(gt["query"])

    report = rag.get_cost_report()
    per_query = report["projected_cost_per_query_usd"]
    daily = per_query * args.queries_per_day
    monthly = daily * 30

    print("=== LiveRAG Cost Analysis ===")
    print(f"Queries tracked: {report['queries_tracked']}")
    print(f"Projected cost / query: ${per_query:.8f}")
    print(f"Projected daily cost ({args.queries_per_day:,} qpd): ${daily:.4f}")
    print(f"Projected monthly cost: ${monthly:.2f}")
    print(f"Observed LLM calls: {report['llm_usage_observed']['calls']}")
    print(f"Observed estimated LLM cost: ${report['llm_usage_observed']['estimated_cost_usd']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
