#!/usr/bin/env python3
"""
LiveRAG Benchmark Suite — Main Runner
======================================

Usage:
  python run_benchmarks.py                    # Run everything
  python run_benchmarks.py --regression       # Regression tests only
  python run_benchmarks.py --hotpotqa         # HotpotQA benchmark only
  python run_benchmarks.py --quick            # Quick smoke test (5 questions)
  python run_benchmarks.py --download         # Download HotpotQA from HuggingFace

Output:
  • Console: clear pass/fail indicators and summary tables
  • benchmarks/results/results_<TIMESTAMP>.json  — machine-readable full results
  • benchmarks/results/report_<TIMESTAMP>.md     — human-readable report

Rate limits:
  All rate limit handling is inside liverag/liverag.py (_llm_call).
  This script does not add extra sleep/retry logic.  The system works on
  a 30K TPM OpenAI tier by default.
"""
from __future__ import annotations

import os
import sys
import json
import time
import logging
import argparse
import platform
import datetime
from pathlib import Path

# ─── Path setup ──────────────────────────────────────────────────────────────
# This script lives in scripts/; the repo root (where the `liverag` package and
# `benchmarks/` live) is one level up. Allow running from any directory.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
_HERE = _ROOT

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_benchmarks")


# ─── RESULTS DIRECTORY ───────────────────────────────────────────────────────
RESULTS_DIR = _HERE / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─── HELPERS ─────────────────────────────────────────────────────────────────

def _ts() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _banner(text: str, width: int = 72) -> None:
    pad = max(0, (width - len(text) - 2) // 2)
    print("=" * width)
    print(" " * pad + text)
    print("=" * width)


def _section(text: str, width: int = 72) -> None:
    print(f"\n{'─' * width}")
    print(f"  {text}")
    print("─" * width)


def _get_system_info() -> dict:
    """Collect system and configuration information."""
    try:
        from liverag import LiveRAG
        import tempfile
        rag = LiveRAG(storage_dir=tempfile.mkdtemp())
        llm_enabled = rag.llm_enabled
        llm_model = rag._llm_model or "N/A"
    except Exception:
        llm_enabled = False
        llm_model = "N/A"

    return {
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "llm_enabled": llm_enabled,
        "llm_model": llm_model,
        "openai_key_set": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
        "timestamp": datetime.datetime.now().isoformat(),
    }


# ─── REGRESSION RUNNER ───────────────────────────────────────────────────────

def run_regression(verbose: bool = True) -> dict:
    _section("Regression Tests")
    from benchmarks.regression_tests import run_all_tests
    return run_all_tests(verbose=verbose)


# ─── HOTPOTQA RUNNER ─────────────────────────────────────────────────────────

def run_hotpotqa(quick: bool = False, download: bool = False,
                 verbose: bool = True) -> dict:
    _section("HotpotQA Benchmark")
    from benchmarks.hotpotqa_bench import HotpotQABenchmark
    bench = HotpotQABenchmark()
    return bench.run(
        verbose=verbose,
        try_download=download,
        max_questions=5 if quick else None,
    )


# ─── REPORT GENERATOR ────────────────────────────────────────────────────────

def _format_table(headers: list, rows: list, col_width: int = 18) -> str:
    """Format a simple markdown table."""
    sep = "|" + "|".join("-" * (col_width + 2) for _ in headers) + "|"
    header_row = "|" + "|".join(f" {h:<{col_width}} " for h in headers) + "|"
    lines = [header_row, sep]
    for row in rows:
        lines.append("|" + "|".join(f" {str(v):<{col_width}} " for v in row) + "|")
    return "\n".join(lines)


def build_markdown_report(
    sys_info: dict,
    regression_results: dict | None,
    hotpotqa_results: dict | None,
    timestamp: str,
    total_runtime_s: float,
) -> str:
    lines = [
        "# LiveRAG Benchmark Report",
        "",
        f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Run ID:** {timestamp}  ",
        f"**Total runtime:** {total_runtime_s:.1f}s  ",
        "",
        "---",
        "",
        "## System Information",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Python version | {sys_info['python_version']} |",
        f"| Platform | {sys_info['platform']} |",
        f"| LLM enabled | {sys_info['llm_enabled']} |",
        f"| LLM model | {sys_info['llm_model']} |",
        f"| OpenAI API key set | {sys_info['openai_key_set']} |",
        "",
        "---",
        "",
    ]

    # ── Regression tests ──────────────────────────────────────────────────────
    if regression_results:
        passed = regression_results["passed"]
        total = regression_results["total"]
        rate = regression_results["pass_rate"]
        rt = regression_results["total_time_s"]

        lines += [
            "## Regression Tests",
            "",
            f"**Result:** {passed}/{total} passed ({rate:.0%}) in {rt:.1f}s",
            "",
        ]

        # Group summary table
        group_headers = ["Group", "Passed", "Failed", "Pass Rate"]
        group_rows = []
        for group_name, gdata in regression_results["groups"].items():
            p = gdata["passed"]
            f = gdata["failed"]
            total_g = p + f
            group_rows.append([group_name, p, f, f"{p/max(total_g,1):.0%}"])

        lines.append("### By Group")
        lines.append("")
        lines.append(_format_table(group_headers, group_rows, col_width=28))
        lines.append("")

        # Individual test results
        lines.append("### Individual Test Results")
        lines.append("")
        test_headers = ["Test", "Status", "Details"]
        test_rows = []
        for r in regression_results["results"]:
            status = "PASS" if r["passed"] else "FAIL"
            test_rows.append([
                r["test"],
                status,
                r["details"][:60] + ("…" if len(r["details"]) > 60 else ""),
            ])
        lines.append(_format_table(test_headers, test_rows, col_width=35))
        lines.append("")
        lines.append("---")
        lines.append("")

    # ── HotpotQA ──────────────────────────────────────────────────────────────
    if hotpotqa_results:
        overall = hotpotqa_results["overall"]
        mode = hotpotqa_results["mode"]
        n = hotpotqa_results["total_questions"]
        rt = hotpotqa_results["total_time_s"]
        avg_lat = hotpotqa_results["avg_latency_ms"]

        lines += [
            "## HotpotQA Benchmark",
            "",
            f"**Mode:** {mode}  ",
            f"**Questions:** {n}  ",
            f"**Runtime:** {rt:.1f}s (avg latency: {avg_lat:.0f}ms/question)  ",
            "",
            "### Overall Metrics",
            "",
            f"| Metric | Score |",
            f"|---|---|",
            f"| Exact Match (EM) | {overall['em']:.3f} |",
            f"| F1 Score | {overall['f1']:.3f} |",
            f"| Answer Relevance | {overall['relevance']:.3f} |",
            "",
            "### By Question Type",
            "",
        ]

        type_headers = ["Type", "Count", "EM", "F1", "Relevance"]
        type_rows = []
        for qtype, metrics in hotpotqa_results["by_type"].items():
            type_rows.append([
                qtype,
                metrics["count"],
                f"{metrics['em']:.3f}",
                f"{metrics['f1']:.3f}",
                f"{metrics['relevance']:.3f}",
            ])
        lines.append(_format_table(type_headers, type_rows, col_width=14))
        lines.append("")

        # Per-question sample (top 5 by F1)
        per_q = hotpotqa_results.get("per_question", [])
        if per_q:
            sorted_q = sorted(per_q, key=lambda x: x["f1"], reverse=True)
            lines += [
                "### Top 5 Questions by F1",
                "",
                "| ID | Question (truncated) | Gold | Predicted | F1 |",
                "|---|---|---|---|---|",
            ]
            for r in sorted_q[:5]:
                q = r["question"][:45] + ("…" if len(r["question"]) > 45 else "")
                pred = r["predicted_answer"][:30] + ("…" if len(r["predicted_answer"]) > 30 else "")
                lines.append(
                    f"| {r['id']} | {q} | {r['gold_answer']} | {pred} | {r['f1']:.3f} |"
                )
            lines.append("")

            # Bottom 5
            lines += [
                "### Bottom 5 Questions by F1",
                "",
                "| ID | Question (truncated) | Gold | Predicted | F1 |",
                "|---|---|---|---|---|",
            ]
            for r in sorted_q[-5:]:
                q = r["question"][:45] + ("…" if len(r["question"]) > 45 else "")
                pred = r["predicted_answer"][:30] + ("…" if len(r["predicted_answer"]) > 30 else "")
                lines.append(
                    f"| {r['id']} | {q} | {r['gold_answer']} | {pred} | {r['f1']:.3f} |"
                )
            lines.append("")

        lines.append("---")
        lines.append("")

    # ── Known limitations ──────────────────────────────────────────────────────
    lines += [
        "## Known Limitations",
        "",
        "1. **Fallback mode EM/F1 is low** — extractive retrieval cannot synthesise "
        "answers requiring logical inference; F1 above 0.3 in fallback mode is good.",
        "",
        "2. **Comparison questions in fallback mode** — the extractive scorer often "
        "returns both comparison subjects rather than the single correct answer. "
        "EM is near 0 but F1 captures partial credit.",
        "",
        "3. **Bridge questions require multi-hop reasoning** — without an LLM, the "
        "system connects documents only through entity co-occurrence, which may miss "
        "implicit bridges not captured by regex extraction.",
        "",
        "4. **Rate limit tests skip when LLM is disabled** — the rate-limit resilience "
        "tests are vacuously true when no API key is configured.",
        "",
        "5. **EUU quality scales with LLM** — without an LLM, EUU summaries are "
        "simple concatenations of extracted facts rather than coherent prose.",
        "",
        "---",
        "",
        "*End of report*",
    ]

    return "\n".join(lines)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="LiveRAG Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--regression", action="store_true",
                        help="Run regression tests only")
    parser.add_argument("--hotpotqa", action="store_true",
                        help="Run HotpotQA benchmark only")
    parser.add_argument("--quick", action="store_true",
                        help="Quick smoke test: 5 questions only")
    parser.add_argument("--download", action="store_true",
                        help="Download HotpotQA from HuggingFace (requires datasets)")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-test output (only final summary)")
    args = parser.parse_args()

    # Determine what to run
    run_reg = args.regression or (not args.hotpotqa)
    run_hpqa = args.hotpotqa or (not args.regression)

    verbose = not args.quiet
    ts = _ts()
    t_global_start = time.time()

    _banner("LiveRAG Benchmark Suite")
    sys_info = _get_system_info()

    print(f"\nSystem:")
    print(f"  Python {sys_info['python_version']} on {sys_info['platform']}")
    print(f"  LLM enabled: {sys_info['llm_enabled']}  "
          f"(model: {sys_info['llm_model']})")
    if not sys_info["llm_enabled"]:
        print(
            "\n  NOTE: OPENAI_API_KEY not set. Running in fallback (extractive) mode.\n"
            "        Set OPENAI_API_KEY to enable LLM-powered evaluation."
        )

    results_payload = {
        "run_id": ts,
        "system_info": sys_info,
        "regression": None,
        "hotpotqa": None,
    }

    # ── Regression tests ──────────────────────────────────────────────────────
    if run_reg:
        reg_results = run_regression(verbose=verbose)
        results_payload["regression"] = reg_results

        passed = reg_results["passed"]
        total = reg_results["total"]
        rate = reg_results["pass_rate"]
        print(f"\n  Regression summary: {passed}/{total} passed ({rate:.0%})")

    # ── HotpotQA ──────────────────────────────────────────────────────────────
    if run_hpqa:
        hpqa_results = run_hotpotqa(
            quick=args.quick,
            download=args.download,
            verbose=verbose,
        )
        results_payload["hotpotqa"] = hpqa_results

        overall = hpqa_results["overall"]
        print(
            f"\n  HotpotQA summary ({hpqa_results['mode']} mode): "
            f"EM={overall['em']:.3f}  F1={overall['f1']:.3f}  "
            f"Relevance={overall['relevance']:.3f}"
        )

    total_runtime = time.time() - t_global_start
    results_payload["total_runtime_s"] = round(total_runtime, 2)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    json_path = RESULTS_DIR / f"results_{ts}.json"
    with open(json_path, "w") as fh:
        json.dump(results_payload, fh, indent=2)
    print(f"\nDetailed results → {json_path}")

    # ── Save Markdown report ──────────────────────────────────────────────────
    md = build_markdown_report(
        sys_info=sys_info,
        regression_results=results_payload.get("regression"),
        hotpotqa_results=results_payload.get("hotpotqa"),
        timestamp=ts,
        total_runtime_s=total_runtime,
    )
    md_path = RESULTS_DIR / f"report_{ts}.md"
    with open(md_path, "w") as fh:
        fh.write(md)
    print(f"Human-readable report → {md_path}")

    # ── Final banner ──────────────────────────────────────────────────────────
    _banner(f"Done in {total_runtime:.1f}s")

    # Exit with non-zero if regression tests failed
    if results_payload["regression"] and results_payload["regression"]["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
