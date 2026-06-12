"""
LiveRAG CLI — zero-config entry point.

Usage:
    liverag serve [--port PORT]       Start the API server + web UI
    liverag query "your question"     Run a single query from the terminal
    liverag ingest FILE...            Ingest documents (.txt/.md/.html/.pdf/.docx)
    liverag status                    Show system status
    liverag evolve                    Trigger learning evolution
    liverag bench [--quick]           Run the HotpotQA benchmark
    liverag mcp                       Run as an MCP server over stdio
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def cmd_serve(args):
    from .server import run_server
    run_server(host=args.host, port=args.port)


def cmd_query(args):
    from .liverag import LiveRAG
    storage = os.environ.get("LIVERAG_STORAGE_DIR", "./liverag_data")
    rag = LiveRAG(storage_dir=storage)

    t0 = time.time()
    result = rag.query(args.query)
    elapsed = (time.time() - t0) * 1000

    trust = result.trust_validation or {}
    se = result.self_eval or {}
    print(f"\n  Tier:        {result.tier_used}")
    print(f"  Latency:     {elapsed:.0f}ms")
    print(f"  Confidence:  {result.confidence:.3f}")
    print(f"  Grounding:   {trust.get('grounding_score', 'n/a')}")
    print(f"  Citations:   {trust.get('citation_count', 'n/a')}")
    print(f"  Faithfulness:{se.get('faithfulness', 'n/a')}")
    print(f"\n  Answer:\n  {result.answer}\n")


def cmd_ingest(args):
    from .liverag import LiveRAG
    from .parsers import parse_file
    storage = os.environ.get("LIVERAG_STORAGE_DIR", "./liverag_data")
    rag = LiveRAG(storage_dir=storage)

    errors = 0
    for filepath in args.files:
        try:
            text = parse_file(filepath)
        except (ValueError, ImportError, OSError) as exc:
            # ValueError: unsupported extension; ImportError: missing optional
            # parser dep; OSError: missing/unreadable file. Keep going.
            if filepath.lower().endswith(".txt") and os.path.isfile(filepath):
                # Plain text always works — raw-read fallback.
                with open(filepath, encoding="utf-8", errors="replace") as f:
                    text = f.read()
            else:
                print(f"  Error: {filepath} — {exc}", file=sys.stderr)
                errors += 1
                continue
        if not text.strip():
            print(f"  Skipped (no extractable text): {filepath}", file=sys.stderr)
            errors += 1
            continue
        doc_id = os.path.splitext(os.path.basename(filepath))[0]
        result = rag.ingest(text, doc_id=doc_id)
        skipped = result.get("skipped_duplicate", False)
        if skipped:
            print(f"  Skipped (duplicate): {filepath}")
        else:
            print(f"  Ingested: {filepath} → {result['chunks_created']} chunks, "
                  f"{len(result['entities_found'])} entities")
    if errors:
        sys.exit(1)


def cmd_status(args):
    from .liverag import LiveRAG
    storage = os.environ.get("LIVERAG_STORAGE_DIR", "./liverag_data")
    rag = LiveRAG(storage_dir=storage)
    status = rag.get_status()
    print(json.dumps(status, indent=2, default=str))


def cmd_evolve(args):
    from .liverag import LiveRAG
    storage = os.environ.get("LIVERAG_STORAGE_DIR", "./liverag_data")
    rag = LiveRAG(storage_dir=storage)
    actions = rag.evolve()
    promoted = [p["entity"] for p in actions.get("promoted", [])]
    print(f"\n  Promoted: {promoted or 'none'}")
    print(f"  Demoted:  {actions.get('demoted') or 'none'}")
    print(f"  Flagged:  {actions.get('flagged') or 'none'}")
    print(f"  EUUs now: {rag.euu_store.get_stats()['total_euus']}\n")


def cmd_mcp(args):
    from .mcp_server import run_mcp_server
    try:
        run_mcp_server()
    except ImportError as exc:
        print(f"  Error: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_bench(args):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from benchmarks.hotpotqa_bench import HotpotQABenchmark
    bench = HotpotQABenchmark()
    results = bench.run(
        verbose=True,
        max_questions=5 if args.quick else None,
    )
    print(f"\n  Overall — EM: {results['overall']['em']:.3f}  "
          f"F1: {results['overall']['f1']:.3f}  "
          f"Grounding: {results['overall']['avg_grounding']:.3f}")


def main():
    parser = argparse.ArgumentParser(
        prog="liverag",
        description="LiveRAG — Self-learning RAG system",
    )
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Start API server + web UI")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument(
        "--host", default="127.0.0.1",
        help="Bind address (default 127.0.0.1; use 0.0.0.0 to expose externally)",
    )

    # query
    p_query = sub.add_parser("query", help="Run a single query")
    p_query.add_argument("query", type=str)

    # ingest
    p_ingest = sub.add_parser(
        "ingest", help="Ingest documents (.txt/.md/.html/.pdf/.docx)")
    p_ingest.add_argument("files", nargs="+")

    # status
    sub.add_parser("status", help="Show system status")

    # evolve
    sub.add_parser("evolve", help="Trigger learning evolution")

    # bench
    p_bench = sub.add_parser("bench", help="Run HotpotQA benchmark")
    p_bench.add_argument("--quick", action="store_true")

    # mcp
    sub.add_parser(
        "mcp", help="Run as an MCP server over stdio (requires liverag[mcp])")

    args = parser.parse_args()

    commands = {
        "serve": cmd_serve,
        "query": cmd_query,
        "ingest": cmd_ingest,
        "status": cmd_status,
        "evolve": cmd_evolve,
        "bench": cmd_bench,
        "mcp": cmd_mcp,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
