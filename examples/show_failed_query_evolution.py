#!/usr/bin/env python3
"""
Show how failed queries evolve through LiveRAG learning.

Reads:
  - <storage_dir>/logs/learning_state.json
  - <storage_dir>/logs/learning_log.md (optional, for quick reference)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Any


def _ts(ts: float | int | None) -> str:
    if not ts:
        return "n/a"
    try:
        return datetime.fromtimestamp(float(ts)).isoformat(timespec="seconds")
    except Exception:
        return "n/a"


def _extract_entity_candidates(query: str, known_entities: set[str]) -> list[str]:
    q = query.lower()
    matched = [e for e in known_entities if e.lower() in q]
    # Deterministic output
    return sorted(matched, key=lambda x: (-len(x), x.lower()))


def _load_state(logs_dir: Path) -> dict[str, Any]:
    state_path = logs_dir / "learning_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing file: {state_path}")
    with state_path.open() as f:
        return json.load(f)


def _print_overview(state: dict[str, Any]) -> None:
    failed = state.get("failed_queries", [])
    promotions = state.get("promotion_history", [])
    thresholds = state.get("adaptive_thresholds", {})
    weights = state.get("score_weights", {})
    print("=== LiveRAG Failed Query Evolution ===")
    print(f"Total queries: {state.get('total_queries', 0)}")
    print(f"Failed/corrected queries: {len(failed)}")
    print(f"Promotions recorded: {len(promotions)}")
    print(
        "Current threshold: "
        f"score>={thresholds.get('promote_score_threshold', 'n/a')} "
        f"and queries>={thresholds.get('promote_query_count', 'n/a')}"
    )
    print(
        "Current weights: "
        + ", ".join(f"{k}={v}" for k, v in weights.items())
    )
    print()


def _print_failed_query_breakdown(state: dict[str, Any]) -> None:
    failed = state.get("failed_queries", [])
    entity_stats = state.get("entity_stats", {})
    promotions = state.get("promotion_history", [])

    if not failed:
        print("No failed/corrected queries found.")
        return

    entity_names = set(entity_stats.keys())

    for i, fq in enumerate(failed, start=1):
        query = fq.get("query", "")
        ts = float(fq.get("timestamp", 0) or 0)
        tier = fq.get("tier", "unknown")
        print(f"[{i}] {query}")
        print(f"    failed_at={_ts(ts)} | tier_used={tier}")

        related = _extract_entity_candidates(query, entity_names)
        if not related:
            print("    related_entities: none matched in tracked entity stats")
            print()
            continue

        print(f"    related_entities ({len(related)}):")
        for entity in related[:6]:
            st = entity_stats.get(entity, {})
            promoted_after = [
                p
                for p in promotions
                if p.get("entity") == entity and float(p.get("timestamp", 0) or 0) >= ts
            ]
            promoted_note = (
                f"promoted_after_failure={len(promoted_after)}"
                if promoted_after
                else "promoted_after_failure=0"
            )
            print(
                "      - "
                f"{entity} | tier={st.get('tier', 'n/a')} "
                f"| queries={st.get('query_count', 0)} "
                f"| corrections={st.get('corrections', 0)} "
                f"| score={float(st.get('promotion_score', 0.0)):.3f} "
                f"| {promoted_note}"
            )
        if len(related) > 6:
            print(f"      ... {len(related) - 6} more entities omitted")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Show failed-query evolution from LiveRAG learning logs."
    )
    parser.add_argument(
        "--storage-dir",
        default="liverag_test_data",
        help="LiveRAG storage directory (default: liverag_test_data)",
    )
    args = parser.parse_args()

    logs_dir = Path(args.storage_dir) / "logs"
    state = _load_state(logs_dir)
    _print_overview(state)
    _print_failed_query_breakdown(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
