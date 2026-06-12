#!/usr/bin/env python3
"""
LiveRAG Learning Evaluation
============================
Does the system ACTUALLY get smarter over time?

We measure:
1. Retrieval relevance — do answers contain the right information?
2. Routing accuracy — does the router send queries to the right tier?
3. Latency improvement — do promoted entities get faster responses?
4. Promotion precision — are the RIGHT entities being promoted?
5. Multi-cycle evolution — does repeated evolution keep improving things?
6. Self-eval scores — how does automated answer quality track over time?
7. Threshold calibration — do adaptive thresholds shift sensibly?

Methodology:
- Build a ground-truth dataset (query → expected answer keywords)
- Run queries BEFORE any evolution (baseline)
- Run evolution cycles
- Run the SAME queries AFTER evolution
- Compare metrics across cycles
"""

import os
import sys
import time
import re
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (scripts/..)
from liverag import LiveRAG


# ════════════════════════════════════════════════════════════════
# GROUND TRUTH — queries with expected answer content
# ════════════════════════════════════════════════════════════════

GROUND_TRUTH = [
    {
        "query": "What is Nextera Technologies?",
        "expected_keywords": ["artificial intelligence", "company", "founded", "2019"],
        "expected_tier_after_learning": "instant",
        "category": "hot_entity",
    },
    {
        "query": "Who founded Nextera Technologies?",
        "expected_keywords": ["Sarah Chen", "Marcus Williams"],
        "expected_tier_after_learning": "instant",
        "category": "hot_entity",
    },
    {
        "query": "What is Nextera Technologies revenue?",
        "expected_keywords": ["450", "million"],
        "expected_tier_after_learning": "instant",
        "category": "hot_entity",
    },
    {
        "query": "Tell me about NexCore pricing",
        "expected_keywords": ["5,000", "25,000", "Professional", "Enterprise"],
        "expected_tier_after_learning": "standard",
        "category": "moderate_entity",
    },
    {
        "query": "What integrations does NexCore support?",
        "expected_keywords": ["Salesforce", "SAP", "Microsoft"],
        "expected_tier_after_learning": "standard",
        "category": "moderate_entity",
    },
    {
        "query": "What was Q4 2025 revenue?",
        "expected_keywords": ["142", "million"],
        "expected_tier_after_learning": "standard",
        "category": "cold_entity",
    },
    {
        "query": "What is the customer retention rate?",
        "expected_keywords": ["94.7", "retention"],
        "expected_tier_after_learning": "standard",
        "category": "cold_entity",
    },
    {
        "query": "What is the remote work policy?",
        "expected_keywords": ["3 days", "remote", "manager"],
        "expected_tier_after_learning": "standard",
        "category": "cold_entity",
    },
    {
        "query": "How does NexCore relate to Nextera Technologies research?",
        "expected_keywords": ["NexFormer", "research", "NexCore"],
        "expected_tier_after_learning": "deep",
        "category": "multi_hop",
    },
    {
        "query": "What is the relationship between Marcus Williams and research papers?",
        "expected_keywords": ["Marcus Williams", "research", "papers"],
        "expected_tier_after_learning": "deep",
        "category": "multi_hop",
    },
]

# Documents (same corpus)
DOCUMENTS = {
    "company_overview": """
    Nextera Technologies is a leading artificial intelligence company founded in 2019 by 
    Dr. Sarah Chen and Marcus Williams. Nextera Technologies is headquartered in San Francisco 
    and has over 2,000 employees worldwide. The company specializes in enterprise AI solutions, 
    particularly in natural language processing and computer vision. Nextera Technologies 
    reported revenue of $450 million in fiscal year 2025, representing a 65% year-over-year 
    growth. The company's flagship product, NexCore, serves over 500 enterprise clients across 
    40 countries. Nextera Technologies went public on NASDAQ in March 2024 under the ticker 
    symbol NXTA. Dr. Sarah Chen serves as CEO while Marcus Williams leads the research division 
    as Chief Science Officer.
    """,
    "nexcore_product": """
    NexCore is Nextera Technologies' flagship enterprise AI platform. NexCore provides 
    automated document processing, intelligent search, and custom model training capabilities. 
    NexCore uses a proprietary transformer architecture called NexFormer, which achieves 
    state-of-the-art performance on document understanding benchmarks. NexCore integrates with 
    major enterprise systems including Salesforce, SAP, and Microsoft 365. The platform 
    processes over 10 million documents daily across all clients. NexCore pricing starts at 
    $5,000 per month for the Professional tier and $25,000 per month for the Enterprise tier. 
    NexCore 3.0 was released in January 2026 with improved multi-language support covering 
    45 languages and a new agentic workflow engine. Key competitors include DataBricks Mosaic, 
    Google Document AI, and AWS Textract.
    """,
    "research_division": """
    The Nextera Research Division, led by Marcus Williams, focuses on three key areas: 
    efficient transformers, multimodal AI, and AI safety. The team has published 47 papers 
    at top conferences including NeurIPS, ICML, and ACL. Their most cited paper, "Sparse 
    Attention Is All You Need" (2023), introduced the SparseFormer architecture which reduces 
    compute requirements by 60% while maintaining 98% accuracy. The research division employs 
    150 researchers, including 12 with PhD degrees from Stanford, MIT, and CMU. Recent work 
    on NexFormer V2 shows promising results in zero-shot document classification, achieving 
    89.3% accuracy on the DocBench benchmark without any fine-tuning. The division collaborates 
    with UC Berkeley and ETH Zurich on long-term AI safety research projects.
    """,
    "sales_q4_report": """
    Q4 2025 Sales Performance Report for Nextera Technologies. Total revenue for Q4 was 
    $142 million, exceeding the target of $130 million by 9.2%. Enterprise tier subscriptions 
    grew by 23% quarter-over-quarter, driven primarily by expansion in the healthcare and 
    financial services sectors. The average deal size increased from $180,000 to $215,000 ARR. 
    Top clients by revenue include JPMorgan Chase at $2.1 million ARR, Mayo Clinic at $1.8 
    million ARR, and Siemens AG at $1.5 million ARR. Customer retention rate remained strong 
    at 94.7%. Net Revenue Retention was 128%, indicating significant upsell within the existing 
    customer base. The sales team closed 67 new enterprise deals in Q4, with a win rate of 34% 
    against competitive bids. Pipeline for Q1 2026 stands at $380 million, representing 2.7x 
    coverage of the Q1 target.
    """,
    "engineering_updates": """
    Engineering Update — January 2026. The platform engineering team completed the migration 
    to Kubernetes 1.29, improving deployment velocity by 40%. The NexCore API now handles 
    50,000 requests per second at P99 latency of 45ms, up from 30,000 RPS in the previous 
    quarter. The team shipped 12 major features including real-time collaboration, automated 
    model retraining pipelines, and SOC2 Type II compliance tooling. Technical debt reduction 
    initiative removed 150,000 lines of legacy code. Infrastructure costs decreased by 18% 
    through GPU optimization and intelligent workload scheduling. The security team completed 
    a third-party penetration test with zero critical findings. Mobile SDK for iOS and Android 
    reached version 2.0 with offline processing capabilities. Team headcount grew from 180 to 
    210 engineers across San Francisco, London, and Bangalore offices.
    """,
    "hr_policies": """
    Nextera Technologies Employee Handbook — Updated January 2026. Remote work policy: 
    Employees may work remotely up to 3 days per week with manager approval. All employees 
    receive 25 days of paid time off plus 10 company holidays. Health insurance covers medical, 
    dental, and vision for employees and dependents. The 401k plan includes a 4% company match 
    vesting over 3 years. Stock options are granted annually based on performance review ratings. 
    Parental leave provides 16 weeks paid leave for all new parents regardless of gender. 
    Professional development budget of $3,000 per employee per year for conferences, courses, 
    and certifications. The company observes a no-meeting Friday policy to protect focus time. 
    Performance reviews are conducted quarterly using OKR-based evaluation framework.
    """,
    "market_analysis": """
    Enterprise AI Market Analysis 2026. The global enterprise AI market is projected to reach 
    $185 billion by 2027, growing at a CAGR of 37.5%. Key trends include the shift from 
    horizontal AI platforms to vertical-specific solutions, particularly in healthcare, legal, 
    and financial services. Nextera Technologies holds approximately 3.2% market share in the 
    document AI segment, ranking fourth behind Microsoft, Google, and AWS. Emerging competitors 
    include Cohere Enterprise, Anthropic Business, and several well-funded startups. Customer 
    demand is shifting toward agentic AI workflows that can autonomously complete multi-step 
    business processes. Privacy-preserving AI and on-premises deployment options are becoming 
    table stakes for enterprise deals. The average enterprise AI budget increased from $2.3 
    million to $4.1 million per company in 2025.
    """,
}


# ════════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════════

def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    """What fraction of expected keywords appear in the answer?"""
    if not expected_keywords:
        return 1.0
    answer_lower = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return found / len(expected_keywords)


def tier_accuracy(actual_tier: str, expected_tier: str) -> bool:
    """Did the query land on the expected tier?"""
    return actual_tier == expected_tier


def print_header(text):
    print(f"\n{'═' * 72}")
    print(f"  {text}")
    print(f"{'═' * 72}")


def print_metric_row(label, before, after, unit="", higher_is_better=True):
    """Print a before/after comparison row with delta."""
    delta = after - before
    if abs(delta) < 0.0001:
        arrow = "  "
        color = ""
    elif (delta > 0) == higher_is_better:
        arrow = " ▲"
        color = "+"
    else:
        arrow = " ▼"
        color = ""
    print(f"    {label:<35s}  {before:>8.3f}{unit}  →  {after:>8.3f}{unit}  ({color}{delta:+.3f}){arrow}")


# ════════════════════════════════════════════════════════════════
# EVALUATION HARNESS
# ════════════════════════════════════════════════════════════════

def run_evaluation_pass(rag: LiveRAG, label: str) -> dict:
    """Run all ground-truth queries and collect metrics."""
    results = {
        'label': label,
        'per_query': [],
        'avg_keyword_recall': 0.0,
        'avg_latency_ms': 0.0,
        'tier_accuracy': 0.0,
        'category_recall': defaultdict(list),
        'category_latency': defaultdict(list),
        'tier_distribution': defaultdict(int),
        'self_eval_scores': [],  # NEW: collect self-eval for each query
        'failed_queries': 0,
    }

    for gt in GROUND_TRUTH:
        result = rag.query(gt['query'])

        recall = keyword_recall(result.answer, gt['expected_keywords'])
        tier_correct = tier_accuracy(result.tier_used, gt['expected_tier_after_learning'])

        entry = {
            'query': gt['query'],
            'category': gt['category'],
            'keyword_recall': recall,
            'keywords_found': [kw for kw in gt['expected_keywords'] if kw.lower() in result.answer.lower()],
            'keywords_missing': [kw for kw in gt['expected_keywords'] if kw.lower() not in result.answer.lower()],
            'tier_used': result.tier_used,
            'tier_expected': gt['expected_tier_after_learning'],
            'tier_correct': tier_correct,
            'latency_ms': result.latency_ms,
            'confidence': result.confidence,
            'answer_length': len(result.answer),
            'self_eval': result.self_eval,
            'trust_validation': result.trust_validation,
        }
        results['per_query'].append(entry)
        results['category_recall'][gt['category']].append(recall)
        results['category_latency'][gt['category']].append(result.latency_ms)
        results['tier_distribution'][result.tier_used] += 1

        if result.self_eval:
            results['self_eval_scores'].append(result.self_eval)
            if result.self_eval.get('confidence', 1.0) < 0.5:
                results['failed_queries'] += 1

    n = len(results['per_query'])
    results['avg_keyword_recall'] = sum(e['keyword_recall'] for e in results['per_query']) / n
    results['avg_latency_ms'] = sum(e['latency_ms'] for e in results['per_query']) / n
    results['tier_accuracy'] = sum(1 for e in results['per_query'] if e['tier_correct']) / n

    # Aggregate self-eval averages
    if results['self_eval_scores']:
        results['avg_self_eval_faithfulness'] = sum(
            s['faithfulness'] for s in results['self_eval_scores']
        ) / len(results['self_eval_scores'])
        results['avg_self_eval_relevance'] = sum(
            s['relevance'] for s in results['self_eval_scores']
        ) / len(results['self_eval_scores'])
        results['avg_self_eval_confidence'] = sum(
            s['confidence'] for s in results['self_eval_scores']
        ) / len(results['self_eval_scores'])
    else:
        results['avg_self_eval_faithfulness'] = 0.0
        results['avg_self_eval_relevance'] = 0.0
        results['avg_self_eval_confidence'] = 0.0

    return results


def print_eval_details(results: dict):
    """Print detailed per-query results."""
    for e in results['per_query']:
        tier_icon = {"instant": "⚡", "standard": "🔍", "deep": "🧠", "cached": "♻️"}.get(e['tier_used'], "•")
        tier_check = "✓" if e['tier_correct'] else "✗"
        recall_bar = "█" * int(e['keyword_recall'] * 10) + "░" * (10 - int(e['keyword_recall'] * 10))
        se_str = ""
        if e.get('self_eval'):
            se = e['self_eval']
            se_str = f"  eval={se['confidence']:.2f}"
        print(f"    {tier_icon} [{e['tier_used']:8s}] {tier_check}  "
              f"recall={recall_bar} {e['keyword_recall']:.0%}  "
              f"{e['latency_ms']:5.1f}ms{se_str}  {e['query'][:40]}")
        if e['keywords_missing']:
            print(f"       missing: {e['keywords_missing']}")


def print_self_eval_section(label: str, results: dict):
    """Print self-eval scores per query."""
    print(f"\n  ── Self-eval scores: {label} ──────────────────────")
    print(f"    {'Query':<45s}  {'Faith':>6s}  {'Relev':>6s}  {'Conf':>6s}")
    print(f"    {'─'*45}  {'─'*6}  {'─'*6}  {'─'*6}")
    for e in results['per_query']:
        se = e.get('self_eval') or {}
        faith = se.get('faithfulness', 0.0)
        relev = se.get('relevance', 0.0)
        conf = se.get('confidence', 0.0)
        print(f"    {e['query'][:45]:<45s}  {faith:>6.3f}  {relev:>6.3f}  {conf:>6.3f}")
    print(f"\n    Averages: faithfulness={results['avg_self_eval_faithfulness']:.3f}  "
          f"relevance={results['avg_self_eval_relevance']:.3f}  "
          f"confidence={results['avg_self_eval_confidence']:.3f}")


def print_calibration_section(rag: LiveRAG):
    """Print threshold calibration history."""
    print(f"\n  ── Threshold calibration history ───────────────────")
    stats = rag.learning_loop.get_stats()
    thresholds = stats.get('adaptive_thresholds', {})
    weights = stats.get('score_weights', {})
    print(f"    Current promote_score_threshold: {thresholds.get('promote_score_threshold', 'N/A')}")
    print(f"    Current promote_query_count:     {thresholds.get('promote_query_count', 'N/A')}")
    print(f"    Current demote_days_inactive:    {thresholds.get('demote_days_inactive', 'N/A')}")
    print(f"    Current score_weights:           {weights}")
    print(f"    Calibration cycles run:          {stats.get('calibration_cycles', 0)}")
    cal_history = rag.learning_loop.calibration_history
    if cal_history:
        print(f"\n    Recent calibration events:")
        for cal in cal_history[-3:]:
            print(f"      avg_accuracy={cal['avg_accuracy']:.3f}  "
                  f"threshold {cal['old_threshold']:.3f}→{cal['new_threshold']:.3f}  "
                  f"n_promotions={cal['n_promotions_evaluated']}")
    else:
        print(f"\n    No calibration events yet (need >= 2 promotions with accuracy data).")


def main():
    print_header("LiveRAG Learning Evaluation")
    print("  Does the system actually get smarter over time?\n")

    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/..
    rag = LiveRAG(storage_dir=os.path.join(_root, "liverag_eval_data"))

    # ── Step 1: Ingest ───────────────────────────────────────
    print("  Ingesting documents...")
    for doc_id, text in DOCUMENTS.items():
        rag.ingest(text, doc_id)
    status = rag.get_status()
    print(f"  ✓ {status['documents']} docs, {status['chunks']} chunks, "
          f"{status['entities_tracked']} entities\n")

    # ════════════════════════════════════════════════════════════
    # CYCLE 0: BASELINE — no learning, no evolution
    # ════════════════════════════════════════════════════════════
    print_header("CYCLE 0: Baseline (no learning)")
    baseline = run_evaluation_pass(rag, "Baseline")
    print_eval_details(baseline)
    print(f"\n    Avg keyword recall: {baseline['avg_keyword_recall']:.1%}")
    print(f"    Avg latency:        {baseline['avg_latency_ms']:.2f}ms")
    print(f"    Tier accuracy:      {baseline['tier_accuracy']:.0%} "
          f"(vs expected post-learning tiers)")
    print(f"    Tier distribution:  {dict(baseline['tier_distribution'])}")

    # Show self-eval scores for baseline
    print_self_eval_section("Baseline", baseline)

    # ════════════════════════════════════════════════════════════
    # SIMULATE USAGE — create realistic query patterns
    # ════════════════════════════════════════════════════════════
    print_header("Simulating realistic usage (50 queries)...")

    # Hot entity: Nextera Technologies — queried heavily
    hot_queries = [
        "What is Nextera Technologies?",
        "Nextera Technologies revenue",
        "Nextera Technologies employees",
        "Nextera Technologies IPO",
        "Who is the CEO of Nextera Technologies?",
        "Nextera Technologies market share",
        "Nextera Technologies headquarters",
        "Nextera Technologies stock ticker",
    ]
    # Moderate: NexCore
    moderate_queries = [
        "What is NexCore?",
        "NexCore pricing",
        "NexCore integrations",
        "NexCore competitors",
    ]
    # Cold: single queries
    cold_queries = [
        "What is the PTO policy?",
        "Remote work rules",
    ]
    # Multi-hop
    multi_hop_queries = [
        "How does NexCore relate to Nextera Technologies?",
        "Compare NexCore pricing to market AI budgets",
    ]

    query_count = 0
    # Run hot queries 4x each
    for q in hot_queries:
        for _ in range(4):
            rag.query(q)
            query_count += 1
    # Moderate 2x each
    for q in moderate_queries:
        for _ in range(2):
            rag.query(q)
            query_count += 1
    # Cold 1x
    for q in cold_queries:
        rag.query(q)
        query_count += 1
    # Multi-hop 1x
    for q in multi_hop_queries:
        rag.query(q)
        query_count += 1
    # Simulate some corrections (explicit user_feedback still works)
    rag.query("What is NexFormer?", user_feedback={'corrected': True, 'accepted': False})
    query_count += 1

    print(f"  ✓ Ran {query_count} queries to build usage patterns\n")

    # Show promotion scores before evolution
    scores = rag.learning_loop.compute_promotion_scores()
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])[:10]
    print(f"  Top promotion scores:")
    for entity, score in sorted_scores:
        stats = rag.learning_loop.entity_stats[entity]
        print(f"    {score:.3f}  {entity:<30s} ({stats.query_count} queries)")

    # ════════════════════════════════════════════════════════════
    # CYCLE 1: First evolution
    # ════════════════════════════════════════════════════════════
    print_header("CYCLE 1: After first evolution")
    actions = rag.evolve()
    print(f"  Promoted: {[p['entity'] for p in actions['promoted']]}")
    print(f"  Demoted:  {actions['demoted']}")
    print(f"  Flagged:  {actions['flagged']}")
    print(f"  EUUs now: {rag.euu_store.get_stats()['total_euus']}")
    if 'calibration' in actions:
        print(f"  Calibration: threshold={actions['calibration']['promote_threshold']:.3f}  "
              f"weights={actions['calibration']['weights']}\n")

    cycle1 = run_evaluation_pass(rag, "Cycle 1")
    print_eval_details(cycle1)
    print(f"\n    Avg keyword recall: {cycle1['avg_keyword_recall']:.1%}")
    print(f"    Avg latency:        {cycle1['avg_latency_ms']:.2f}ms")
    print(f"    Tier accuracy:      {cycle1['tier_accuracy']:.0%}")
    print(f"    Tier distribution:  {dict(cycle1['tier_distribution'])}")

    # Show self-eval scores for cycle 1
    print_self_eval_section("Cycle 1", cycle1)

    # Show calibration state after cycle 1
    print_calibration_section(rag)

    # ════════════════════════════════════════════════════════════
    # MORE USAGE — simulate another round
    # ════════════════════════════════════════════════════════════
    print_header("Simulating more usage (another 30 queries)...")
    for q in hot_queries:
        for _ in range(2):
            rag.query(q)
    for q in moderate_queries:
        for _ in range(3):
            rag.query(q)
    # Some corrections on moderate queries to test flag mechanism
    rag.query("NexCore competitors", user_feedback={'corrected': True, 'accepted': False})
    rag.query("NexCore competitors", user_feedback={'corrected': True, 'accepted': False})
    print(f"  ✓ Ran additional queries\n")

    # ════════════════════════════════════════════════════════════
    # CYCLE 2: Second evolution
    # ════════════════════════════════════════════════════════════
    print_header("CYCLE 2: After second evolution")
    actions2 = rag.evolve()
    print(f"  Promoted: {[p['entity'] for p in actions2['promoted']]}")
    print(f"  Demoted:  {actions2['demoted']}")
    print(f"  Flagged:  {actions2['flagged']}")
    print(f"  EUUs now: {rag.euu_store.get_stats()['total_euus']}")
    if 'calibration' in actions2:
        print(f"  Calibration: threshold={actions2['calibration']['promote_threshold']:.3f}  "
              f"weights={actions2['calibration']['weights']}\n")

    cycle2 = run_evaluation_pass(rag, "Cycle 2")
    print_eval_details(cycle2)
    print(f"\n    Avg keyword recall: {cycle2['avg_keyword_recall']:.1%}")
    print(f"    Avg latency:        {cycle2['avg_latency_ms']:.2f}ms")
    print(f"    Tier accuracy:      {cycle2['tier_accuracy']:.0%}")
    print(f"    Tier distribution:  {dict(cycle2['tier_distribution'])}")

    # Show self-eval scores for cycle 2
    print_self_eval_section("Cycle 2", cycle2)

    # Show calibration state after cycle 2
    print_calibration_section(rag)

    # ════════════════════════════════════════════════════════════
    # COMPARATIVE ANALYSIS
    # ════════════════════════════════════════════════════════════
    print_header("COMPARATIVE ANALYSIS: Learning Over Time")

    print("\n  ── Overall metrics ─────────────────────────────────")
    print(f"    {'Metric':<35s}  {'Baseline':>10s}  {'Cycle 1':>10s}  {'Cycle 2':>10s}")
    print(f"    {'─'*35}  {'─'*10}  {'─'*10}  {'─'*10}")
    print(f"    {'Keyword recall':<35s}  {baseline['avg_keyword_recall']:>10.1%}"
          f"  {cycle1['avg_keyword_recall']:>10.1%}"
          f"  {cycle2['avg_keyword_recall']:>10.1%}")
    print(f"    {'Avg latency (ms)':<35s}  {baseline['avg_latency_ms']:>10.2f}"
          f"  {cycle1['avg_latency_ms']:>10.2f}"
          f"  {cycle2['avg_latency_ms']:>10.2f}")
    print(f"    {'Tier accuracy':<35s}  {baseline['tier_accuracy']:>10.0%}"
          f"  {cycle1['tier_accuracy']:>10.0%}"
          f"  {cycle2['tier_accuracy']:>10.0%}")
    # Self-eval comparison
    print(f"    {'Self-eval confidence':<35s}  {baseline['avg_self_eval_confidence']:>10.3f}"
          f"  {cycle1['avg_self_eval_confidence']:>10.3f}"
          f"  {cycle2['avg_self_eval_confidence']:>10.3f}")
    print(f"    {'Self-eval faithfulness':<35s}  {baseline['avg_self_eval_faithfulness']:>10.3f}"
          f"  {cycle1['avg_self_eval_faithfulness']:>10.3f}"
          f"  {cycle2['avg_self_eval_faithfulness']:>10.3f}")
    print(f"    {'Self-eval relevance':<35s}  {baseline['avg_self_eval_relevance']:>10.3f}"
          f"  {cycle1['avg_self_eval_relevance']:>10.3f}"
          f"  {cycle2['avg_self_eval_relevance']:>10.3f}")
    print(f"    {'Failed queries (#)':<35s}  {baseline['failed_queries']:>10d}"
          f"  {cycle1['failed_queries']:>10d}"
          f"  {cycle2['failed_queries']:>10d}")

    # Trust layer metrics
    for label_name, res in [("Baseline", baseline), ("Cycle 1", cycle1), ("Cycle 2", cycle2)]:
        trusts = [e.get('trust_validation') or {} for e in res['per_query']]
        res['avg_grounding'] = sum(t.get('grounding_score', 0) for t in trusts) / max(len(trusts), 1)
        res['avg_citation_cov'] = sum(t.get('citation_coverage', 0) for t in trusts) / max(len(trusts), 1)
        res['abstain_count'] = sum(1 for t in trusts if t.get('should_abstain'))
    print(f"    {'Avg grounding score':<35s}  {baseline['avg_grounding']:>10.3f}"
          f"  {cycle1['avg_grounding']:>10.3f}"
          f"  {cycle2['avg_grounding']:>10.3f}")
    print(f"    {'Avg citation coverage':<35s}  {baseline['avg_citation_cov']:>10.3f}"
          f"  {cycle1['avg_citation_cov']:>10.3f}"
          f"  {cycle2['avg_citation_cov']:>10.3f}")
    print(f"    {'Abstain count':<35s}  {baseline['abstain_count']:>10d}"
          f"  {cycle1['abstain_count']:>10d}"
          f"  {cycle2['abstain_count']:>10d}")

    # Failed-query recovery rate
    base_failed = baseline['failed_queries']
    c2_failed = cycle2['failed_queries']
    if base_failed > 0:
        recovery_rate = (base_failed - c2_failed) / base_failed
        print(f"    {'Failed-query recovery rate':<35s}  {'-':>10s}"
              f"  {'-':>10s}"
              f"  {recovery_rate:>10.1%}")
    else:
        print(f"    {'Failed-query recovery rate':<35s}  {'-':>10s}"
              f"  {'-':>10s}"
              f"  {'n/a':>10s}")

    # Per-category breakdown
    print("\n  ── Keyword recall by category ──────────────────────")
    for cat in ['hot_entity', 'moderate_entity', 'cold_entity', 'multi_hop']:
        b_vals = baseline['category_recall'].get(cat, [0])
        c1_vals = cycle1['category_recall'].get(cat, [0])
        c2_vals = cycle2['category_recall'].get(cat, [0])
        b_avg = sum(b_vals) / max(len(b_vals), 1)
        c1_avg = sum(c1_vals) / max(len(c1_vals), 1)
        c2_avg = sum(c2_vals) / max(len(c2_vals), 1)
        delta = c2_avg - b_avg
        arrow = "▲" if delta > 0.001 else ("▼" if delta < -0.001 else "─")
        print(f"    {cat:<20s}  {b_avg:>6.0%}  →  {c1_avg:>6.0%}  →  {c2_avg:>6.0%}  {arrow} {delta:+.0%}")

    # Latency by category
    print("\n  ── Avg latency (ms) by category ───────────────────")
    for cat in ['hot_entity', 'moderate_entity', 'cold_entity', 'multi_hop']:
        b_vals = baseline['category_latency'].get(cat, [0])
        c1_vals = cycle1['category_latency'].get(cat, [0])
        c2_vals = cycle2['category_latency'].get(cat, [0])
        b_avg = sum(b_vals) / max(len(b_vals), 1)
        c1_avg = sum(c1_vals) / max(len(c1_vals), 1)
        c2_avg = sum(c2_vals) / max(len(c2_vals), 1)
        delta = c2_avg - b_avg
        arrow = "▼" if delta < -0.001 else ("▲" if delta > 0.001 else "─")
        print(f"    {cat:<20s}  {b_avg:>6.2f}  →  {c1_avg:>6.2f}  →  {c2_avg:>6.2f}  {arrow} {delta:+.2f}")

    # Tier routing evolution
    print("\n  ── Tier routing evolution ──────────────────────────")
    for tier in ['instant', 'standard', 'deep']:
        b = baseline['tier_distribution'].get(tier, 0)
        c1 = cycle1['tier_distribution'].get(tier, 0)
        c2 = cycle2['tier_distribution'].get(tier, 0)
        print(f"    {tier:<10s}  {b:>3d}  →  {c1:>3d}  →  {c2:>3d}")

    # Per-query detail: who changed tier?
    print("\n  ── Queries that changed tier ──────────────────────")
    for i in range(len(GROUND_TRUTH)):
        b_tier = baseline['per_query'][i]['tier_used']
        c1_tier = cycle1['per_query'][i]['tier_used']
        c2_tier = cycle2['per_query'][i]['tier_used']
        if b_tier != c1_tier or c1_tier != c2_tier:
            q = GROUND_TRUTH[i]['query'][:50]
            print(f"    {q:<50s}  {b_tier:>8s} → {c1_tier:>8s} → {c2_tier:>8s}")

    # ════════════════════════════════════════════════════════════
    # THRESHOLD CALIBRATION OVER CYCLES
    # ════════════════════════════════════════════════════════════
    print_header("THRESHOLD CALIBRATION OVER CYCLES")
    print_calibration_section(rag)

    # ════════════════════════════════════════════════════════════
    # LEARNING VERDICT
    # ════════════════════════════════════════════════════════════
    print_header("LEARNING VERDICT")

    verdicts = []
    all_pass = True

    # Test 1: Tier accuracy improved or already high
    tier_improved = (
        cycle2['tier_accuracy'] > baseline['tier_accuracy']
        or cycle2['tier_accuracy'] >= 0.70
    )
    verdicts.append(("Tier accuracy improved or exceeds 70% after learning",
                     tier_improved,
                     f"{baseline['tier_accuracy']:.0%} → {cycle2['tier_accuracy']:.0%}"))

    # Test 2: Hot entities got promoted to instant
    hot_instant = sum(1 for e in cycle2['per_query']
                      if e['category'] == 'hot_entity' and e['tier_used'] == 'instant')
    hot_total = sum(1 for e in cycle2['per_query'] if e['category'] == 'hot_entity')
    hot_promoted = hot_instant > 0
    verdicts.append(("Hot entities promoted to instant tier",
                     hot_promoted,
                     f"{hot_instant}/{hot_total} hot queries served from instant"))

    # Test 3: Cold entities stayed in standard
    cold_standard = all(e['tier_used'] == 'standard'
                        for e in cycle2['per_query'] if e['category'] == 'cold_entity')
    verdicts.append(("Cold entities stayed in standard tier",
                     cold_standard,
                     "Not wastefully promoted"))

    # Test 4: Multi-hop queries route to deep
    multi_deep = sum(1 for e in cycle2['per_query']
                     if e['category'] == 'multi_hop' and e['tier_used'] == 'deep')
    multi_total = sum(1 for e in cycle2['per_query'] if e['category'] == 'multi_hop')
    verdicts.append(("Multi-hop queries route to deep tier",
                     multi_deep > 0,
                     f"{multi_deep}/{multi_total} multi-hop → deep"))

    # Test 5: Keyword recall maintained or improved
    recall_ok = cycle2['avg_keyword_recall'] >= baseline['avg_keyword_recall'] - 0.05
    verdicts.append(("Keyword recall maintained after evolution",
                     recall_ok,
                     f"{baseline['avg_keyword_recall']:.1%} → {cycle2['avg_keyword_recall']:.1%}"))

    # Test 6: Hot entity latency decreased (instant is faster)
    hot_lat_before = baseline['category_latency'].get('hot_entity', [999])
    hot_lat_after = cycle2['category_latency'].get('hot_entity', [999])
    hot_lat_b = sum(hot_lat_before) / max(len(hot_lat_before), 1)
    hot_lat_a = sum(hot_lat_after) / max(len(hot_lat_after), 1)
    hot_faster = hot_lat_a <= hot_lat_b
    verdicts.append(("Hot entity latency decreased or stable",
                     hot_faster,
                     f"{hot_lat_b:.2f}ms → {hot_lat_a:.2f}ms"))

    # Test 7: EUUs were created
    euu_created = rag.euu_store.get_stats()['total_euus'] > 0
    verdicts.append(("EUUs were created for promoted entities",
                     euu_created,
                     f"{rag.euu_store.get_stats()['total_euus']} EUUs with "
                     f"{rag.euu_store.get_stats()['total_facts']} facts"))

    # Test 8: System evolved across multiple cycles
    multi_cycle = len(rag.learning_loop.promotion_history) > 0
    verdicts.append(("Promotion history tracks evolution",
                     multi_cycle,
                     f"{len(rag.learning_loop.promotion_history)} promotions recorded"))

    # Test 9: Failed queries were tracked
    failed_tracked = len(rag.learning_loop.failed_queries) > 0
    verdicts.append(("Failed/corrected queries tracked for review",
                     failed_tracked,
                     f"{len(rag.learning_loop.failed_queries)} failures logged"))

    # Test 10: Routing distribution shifted
    baseline_instant = baseline['tier_distribution'].get('instant', 0)
    cycle2_instant = cycle2['tier_distribution'].get('instant', 0)
    routing_shifted = cycle2_instant > baseline_instant
    verdicts.append(("Routing shifted toward instant for hot entities",
                     routing_shifted,
                     f"instant queries: {baseline_instant} → {cycle2_instant}"))

    # Test 11: NEW — self_eval is populated on all query results
    all_have_self_eval = all(
        e.get('self_eval') is not None for e in cycle2['per_query']
    )
    verdicts.append(("Self-eval populated on all cycle-2 query results",
                     all_have_self_eval,
                     f"{sum(1 for e in cycle2['per_query'] if e.get('self_eval'))}/{len(cycle2['per_query'])} results have self_eval"))

    # Test 12: NEW — calibration was attempted (evolve returns calibration key)
    cal_present = 'calibration' in actions2
    verdicts.append(("Calibration key present in evolve() output",
                     cal_present,
                     str(actions2.get('calibration', 'MISSING'))))

    # Test 13: failed-query count should not increase after learning
    failed_not_worse = cycle2['failed_queries'] <= baseline['failed_queries'] + 1
    verdicts.append(("Failed-query count did not increase significantly",
                     failed_not_worse,
                     f"{baseline['failed_queries']} → {cycle2['failed_queries']}"))

    # Test 14: Trust validation populated on all cycle-2 results
    all_have_trust = all(
        e.get('trust_validation') is not None for e in cycle2['per_query']
    )
    verdicts.append(("Trust validation populated on all results",
                     all_have_trust,
                     f"{sum(1 for e in cycle2['per_query'] if e.get('trust_validation'))}/{len(cycle2['per_query'])} results have trust_validation"))

    # Test 15: Citation grounding detected in at least some answers
    trust_results = [e.get('trust_validation') or {} for e in cycle2['per_query']]
    cited = sum(1 for t in trust_results if t.get('citation_count', 0) > 0)
    verdicts.append(("Citation grounding detected in answers",
                     cited > 0,
                     f"{cited}/{len(trust_results)} answers have citations"))

    # Print verdicts
    for desc, passed, detail in verdicts:
        icon = "✅" if passed else "❌"
        if not passed:
            all_pass = False
        print(f"  {icon} {desc}")
        print(f"       {detail}")

    passed_count = sum(1 for _, p, _ in verdicts if p)
    total_count = len(verdicts)

    if all_pass:
        print(f"\n  🎉 ALL {total_count} LEARNING TESTS PASSED — LiveRAG is learning and trustworthy!")
    else:
        print(f"\n  ⚠  {passed_count}/{total_count} learning tests passed")

    # ════════════════════════════════════════════════════════════
    # SEGMENT KPI REPORT
    # ════════════════════════════════════════════════════════════
    print_header("SEGMENT KPI REPORT")
    kpi = rag.get_segment_kpi_report()
    overall = kpi.get("overall", {})
    print(f"\n  Overall ({overall.get('count', 0)} queries):")
    print(f"    quality/latency  = {overall.get('quality_per_latency', 0):.4f}")
    print(f"    abstain rate     = {overall.get('abstain_rate', 0):.1%}")
    print(f"    avg grounding    = {overall.get('avg_grounding_score', 0):.3f}")
    print(f"    avg citation cov = {overall.get('avg_citation_coverage', 0):.3f}")
    print(f"    avg latency      = {overall.get('avg_latency_ms', 0):.2f} ms")
    for seg_name, seg_data in sorted(kpi.get("segments", {}).items()):
        print(f"\n  {seg_name} ({seg_data.get('count', 0)} queries):")
        print(f"    quality/latency  = {seg_data.get('quality_per_latency', 0):.4f}")
        print(f"    abstain rate     = {seg_data.get('abstain_rate', 0):.1%}")
        print(f"    avg grounding    = {seg_data.get('avg_grounding_score', 0):.3f}")
        print(f"    avg citation cov = {seg_data.get('avg_citation_coverage', 0):.3f}")
        print(f"    avg latency      = {seg_data.get('avg_latency_ms', 0):.2f} ms")

    # Write the learning log
    print_header("HUMAN-READABLE LEARNING LOG")
    log = rag.write_memory_log()
    print(log)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
