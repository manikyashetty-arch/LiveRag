#!/usr/bin/env python3
"""
LiveRAG End-to-End Test
=======================
Simulates the full lifecycle:
  Phase 1: Day 1 — Ingest documents, run basic RAG queries
  Phase 2: Days 2-30 — Accumulate usage, varied queries with feedback
  Phase 3: Day 30+ — Evolution: promote hot entities, demote cold ones
  Phase 4: Post-evolution — Verify tier routing has changed
  Phase 5: New documents — Test adaptive behavior with fresh content
"""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (scripts/..)
from liverag import LiveRAG


# ════════════════════════════════════════════════════════════════
# TEST CORPUS — Simulating a company knowledge base
# ════════════════════════════════════════════════════════════════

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


def print_header(text: str):
    width = 70
    print(f"\n{'═' * width}")
    print(f"  {text}")
    print(f"{'═' * width}")


def print_subheader(text: str):
    print(f"\n  ── {text} {'─' * max(0, 55 - len(text))}")


def print_result(result):
    print(f"    Tier:       {result.tier_used}")
    print(f"    Latency:    {result.latency_ms:.1f}ms")
    print(f"    Confidence: {result.confidence:.3f}")
    print(f"    Entities:   {result.entities_involved[:5]}")
    print(f"    Sources:    {result.sources[:5]} (chunk IDs)")
    print(f"    Routing:    {result.routing_reasoning[:100]}")
    if result.self_eval:
        se = result.self_eval
        print(f"    Self-eval:  faithfulness={se['faithfulness']:.3f}  "
              f"relevance={se['relevance']:.3f}  "
              f"confidence={se['confidence']:.3f}")
    answer_preview = result.answer[:200] + "..." if len(result.answer) > 200 else result.answer
    print(f"    Answer:     {answer_preview}")


def main():
    print_header("LiveRAG End-to-End Test")
    print("  Simulating the full adaptive RAG lifecycle\n")

    # Initialize in a fresh temp dir — persisted state from earlier runs
    # changes promotion behavior and makes assertions flaky.
    import tempfile
    storage_dir = tempfile.mkdtemp(prefix="liverag_e2e_")
    rag = LiveRAG(storage_dir=storage_dir)
    print(f"  ✓ LiveRAG initialized (storage: {storage_dir})\n")

    # ════════════════════════════════════════════════════════════
    # PHASE 1: DAY 1 — Ingest documents
    # ════════════════════════════════════════════════════════════
    print_header("PHASE 1: Day 1 — Document Ingestion")

    for doc_id, text in DOCUMENTS.items():
        result = rag.ingest(text, doc_id)
        print(f"  ✓ Ingested '{doc_id}': {result['chunks_created']} chunks, "
              f"{len(result['entities_found'])} entities")

    status = rag.get_status()
    print(f"\n  System status after ingestion:")
    print(f"    Documents:  {status['documents']}")
    print(f"    Chunks:     {status['chunks']}")
    print(f"    Entities:   {status['entities_tracked']}")
    print(f"    EUUs:       {status['euus']['total_euus']} (none yet — Day 1)")

    # ════════════════════════════════════════════════════════════
    # PHASE 2: Days 2-30 — Query accumulation
    # ════════════════════════════════════════════════════════════
    print_header("PHASE 2: Days 2-30 — Query Accumulation")

    # Simulate varied query patterns — self-eval now handles quality signals
    # user_feedback is OPTIONAL; we include it on two queries for backwards compat testing
    queries_with_feedback = [
        # Hot entity: Nextera Technologies (queried frequently)
        ("What is Nextera Technologies?", None),
        ("Tell me about Nextera Technologies revenue", None),
        ("When did Nextera Technologies go public?", None),
        ("Who founded Nextera Technologies?", None),
        ("How many employees does Nextera Technologies have?", None),

        # Hot entity: NexCore (queried frequently)
        ("What is NexCore?", None),
        ("How much does NexCore cost?", None),
        ("What integrations does NexCore support?", None),
        ("Tell me about NexCore 3.0 features", None),
        ("How many documents does NexCore process daily?", None),
        ("What are NexCore competitors?", None),

        # Moderate: Sales/Q4 (a few queries)
        ("What was Q4 revenue?", None),
        ("Who are the top clients by revenue?", None),
        ("What is the customer retention rate?", None),

        # Cold: HR policies (rarely queried)
        ("What is the remote work policy?", None),

        # Multi-hop queries
        ("How does NexCore relate to Nextera Technologies research?", None),
        ("Compare NexCore pricing versus market average AI budget", None),
        ("What is the relationship between Marcus Williams and the research papers?", None),

        # Queries with explicit feedback (backwards compat — still works alongside self-eval)
        ("What is NexFormer?", {'corrected': True, 'accepted': False}),
        ("Tell me about SparseFormer", {'corrected': True, 'accepted': False}),

        # More hot entity queries to push promotion
        ("Nextera Technologies market share", None),
        ("NexCore enterprise tier details", None),
        ("Nextera Technologies stock ticker", None),
        ("NexCore API performance", None),
        ("NexCore latency benchmarks", None),
    ]

    print(f"  Running {len(queries_with_feedback)} queries...\n")

    self_eval_results = []
    for i, (query, feedback) in enumerate(queries_with_feedback):
        result = rag.query(query, user_feedback=feedback)
        tier_icon = {"instant": "⚡", "standard": "🔍", "deep": "🧠", "cached": "♻️"}.get(result.tier_used, "•")
        corrected_note = " ❌ CORRECTED" if (feedback or {}).get('corrected') else ""
        se_note = ""
        if result.self_eval:
            se_note = f" [eval: {result.self_eval['confidence']:.2f}]"
            self_eval_results.append(result.self_eval)
        print(f"  [{i+1:2d}] {tier_icon} [{result.tier_used:8s}] "
              f"{result.latency_ms:6.1f}ms | {query[:50]}{corrected_note}{se_note}")

    # Show self-eval summary
    if self_eval_results:
        print_subheader("Self-Eval Summary (Phase 2)")
        avg_faith = sum(s['faithfulness'] for s in self_eval_results) / len(self_eval_results)
        avg_relev = sum(s['relevance'] for s in self_eval_results) / len(self_eval_results)
        avg_conf = sum(s['confidence'] for s in self_eval_results) / len(self_eval_results)
        print(f"  Avg faithfulness: {avg_faith:.3f}")
        print(f"  Avg relevance:    {avg_relev:.3f}")
        print(f"  Avg confidence:   {avg_conf:.3f}")

    # Show learning state
    print_subheader("Learning Loop State After Phase 2")
    scores = rag.learning_loop.compute_promotion_scores()
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])[:15]
    print(f"  {'Entity':<35s} {'Queries':>7s} {'Score':>7s} {'Tier':>10s}")
    print(f"  {'─'*35} {'─'*7} {'─'*7} {'─'*10}")
    for entity, score in sorted_scores:
        stats = rag.learning_loop.entity_stats[entity]
        print(f"  {entity:<35s} {stats.query_count:>7d} {score:>7.3f} {stats.tier:>10s}")

    # ════════════════════════════════════════════════════════════
    # PHASE 3: Day 30+ — Evolution
    # ════════════════════════════════════════════════════════════
    print_header("PHASE 3: Day 30+ — Evolution (Promotion/Demotion)")

    print("  Running evolution cycle...")
    actions = rag.evolve()

    print(f"\n  Promotions ({len(actions['promoted'])} entities → instant tier):")
    for p in actions['promoted']:
        print(f"    ⬆ {p['entity']}: {p['facts']} facts precomputed "
              f"(queries: {p['query_count']}, score: {p['score']:.3f})")

    print(f"\n  Demotions ({len(actions['demoted'])} entities → standard tier):")
    for d in actions['demoted']:
        print(f"    ⬇ {d}")

    print(f"\n  Flagged for review ({len(actions['flagged'])} entities):")
    for f in actions['flagged']:
        print(f"    ⚠ {f}")

    # Show calibration info
    if 'calibration' in actions:
        print_subheader("Adaptive Threshold Calibration")
        cal = actions['calibration']
        print(f"  Promote threshold: {cal['promote_threshold']:.3f}")
        print(f"  Score weights:     {cal['weights']}")

    # Show EUU details for promoted entities
    print_subheader("Precomputed EUU Details")
    for entity_name in rag.euu_store.euus:
        euu = rag.euu_store.get_euu(entity_name)
        print(f"\n  📦 EUU: {entity_name}")
        print(f"     Facts: {len(euu.facts)}")
        print(f"     Causal chains: {len(euu.causal_chains)}")
        print(f"     Cross-doc bridges: {len(euu.cross_doc_bridges)}")
        summary_preview = euu.summary[:150] + "..." if len(euu.summary) > 150 else euu.summary
        print(f"     Summary: {summary_preview}")

    # ════════════════════════════════════════════════════════════
    # PHASE 4: Post-Evolution — Verify routing changed
    # ════════════════════════════════════════════════════════════
    print_header("PHASE 4: Post-Evolution — Routing Verification")
    print("  Same queries should now route differently:\n")

    verification_queries = [
        "What is Nextera Technologies?",      # Should be INSTANT now
        "NexCore pricing information",          # Should be INSTANT now
        "What is the remote work policy?",      # Should still be STANDARD
        "How does NexCore relate to Nextera Technologies?",  # Should be DEEP
        "Tell me about Q4 sales performance",   # May be STANDARD or promoted
    ]

    for query in verification_queries:
        result = rag.query(query)
        tier_icon = {"instant": "⚡", "standard": "🔍", "deep": "🧠", "cached": "♻️"}.get(result.tier_used, "•")
        print(f"  {tier_icon} [{result.tier_used:8s}] {result.latency_ms:6.1f}ms | {query}")
        if result.tier_used == "instant":
            print(f"     └─ Served from precomputed EUU (O(1) lookup)")
        print_result(result)
        print()

    # ════════════════════════════════════════════════════════════
    # PHASE 5: New document ingestion
    # ════════════════════════════════════════════════════════════
    print_header("PHASE 5: New Document — Adaptive Behavior")

    new_doc = """
    Breaking News: Nextera Technologies Acquires DataFlow Inc. for $2.3 Billion.
    Nextera Technologies announced today the acquisition of DataFlow Inc., a leading 
    real-time data processing company. The acquisition will enhance NexCore's capabilities 
    in streaming data analysis and real-time AI inference. DataFlow Inc. brings 300 
    engineers and proprietary technology for sub-millisecond data routing. CEO Dr. Sarah 
    Chen stated this positions Nextera Technologies as the leader in real-time enterprise AI. 
    The deal is expected to close in Q2 2026, pending regulatory approval. DataFlow Inc. 
    was founded in 2020 and has processed over 50 petabytes of streaming data for clients 
    including Netflix, Uber, and Spotify.
    """

    ingest_result = rag.ingest(new_doc, "acquisition_news")
    print(f"  ✓ New document ingested: {ingest_result['chunks_created']} chunks, "
          f"{len(ingest_result['entities_found'])} entities")
    print(f"    Entities found: {ingest_result['entities_found'][:10]}")
    print(f"\n  New document starts as raw chunks (standard tier).")
    print(f"  If queried frequently, it will be promoted in the next evolution cycle.\n")

    # Query the new content
    new_queries = [
        "Tell me about the DataFlow acquisition",
        "How does DataFlow affect NexCore?",
        "What did Sarah Chen say about the acquisition?",
    ]

    for query in new_queries:
        result = rag.query(query)
        tier_icon = {"instant": "⚡", "standard": "🔍", "deep": "🧠", "cached": "♻️"}.get(result.tier_used, "•")
        se_note = f" [eval: {result.self_eval['confidence']:.2f}]" if result.self_eval else ""
        print(f"  {tier_icon} [{result.tier_used:8s}] {result.latency_ms:6.1f}ms | {query}{se_note}")

    # ════════════════════════════════════════════════════════════
    # FINAL STATUS
    # ════════════════════════════════════════════════════════════
    print_header("FINAL SYSTEM STATUS")

    status = rag.get_status()
    print(f"  Documents:           {status['documents']}")
    print(f"  Chunks:              {status['chunks']}")
    print(f"  Entities tracked:    {status['entities_tracked']}")
    print(f"  EUUs (precomputed):  {status['euus']['total_euus']}")
    print(f"  Total facts in EUUs: {status['euus']['total_facts']}")
    print(f"  Total queries:       {status['learning']['total_queries']}")
    print(f"  Tier distribution:   {status['learning']['tier_distribution']}")
    print(f"  Promotions made:     {status['learning']['promotions']}")
    print(f"  Failed queries:      {status['learning']['failed_queries']}")
    print(f"  Routing stats:       {status['routing']['tier_distribution']}")
    print(f"  Adaptive thresholds: {status['learning']['adaptive_thresholds']}")
    print(f"  Score weights:       {status['learning']['score_weights']}")
    print(f"  Calibration cycles:  {status['learning']['calibration_cycles']}")

    # Write the human-readable learning log
    print_subheader("Writing Human-Readable Learning Log (OpenClaw-style)")
    log = rag.write_memory_log()
    print(log)

    # ════════════════════════════════════════════════════════════
    # ASSERTIONS — Verify the system works correctly
    # ════════════════════════════════════════════════════════════
    print_header("ASSERTIONS — Verifying System Behavior")

    errors = []

    # 1. Documents were ingested
    if status['documents'] < 7:
        errors.append(f"Expected >= 7 documents, got {status['documents']}")
    print(f"  {'✓' if status['documents'] >= 7 else '✗'} Documents ingested: {status['documents']} >= 7")

    # 2. Chunks were created
    if status['chunks'] < 10:
        errors.append(f"Expected >= 10 chunks, got {status['chunks']}")
    print(f"  {'✓' if status['chunks'] >= 10 else '✗'} Chunks created: {status['chunks']} >= 10")

    # 3. Entities were extracted
    if status['entities_tracked'] < 5:
        errors.append(f"Expected >= 5 entities, got {status['entities_tracked']}")
    print(f"  {'✓' if status['entities_tracked'] >= 5 else '✗'} Entities tracked: {status['entities_tracked']} >= 5")

    # 4. At least one EUU was created (something got promoted)
    if status['euus']['total_euus'] < 1:
        errors.append(f"Expected >= 1 EUU after evolution, got {status['euus']['total_euus']}")
    print(f"  {'✓' if status['euus']['total_euus'] >= 1 else '✗'} EUUs created: {status['euus']['total_euus']} >= 1")

    # 5. Learning loop tracked queries
    if status['learning']['total_queries'] < 20:
        errors.append(f"Expected >= 20 queries logged, got {status['learning']['total_queries']}")
    print(f"  {'✓' if status['learning']['total_queries'] >= 20 else '✗'} Queries logged: {status['learning']['total_queries']} >= 20")

    # 6. At least one promotion happened
    if status['learning']['promotions'] < 1:
        errors.append(f"Expected >= 1 promotion, got {status['learning']['promotions']}")
    print(f"  {'✓' if status['learning']['promotions'] >= 1 else '✗'} Promotions: {status['learning']['promotions']} >= 1")

    # 7. Multiple tiers were used
    tier_types = [t for t, c in status['routing']['tier_distribution'].items() if c > 0]
    if len(tier_types) < 2:
        errors.append(f"Expected >= 2 tier types used, got {tier_types}")
    print(f"  {'✓' if len(tier_types) >= 2 else '✗'} Tier diversity: {tier_types}")

    # 8. Failed queries were tracked
    if status['learning']['failed_queries'] < 1:
        errors.append(f"Expected >= 1 failed query tracked, got {status['learning']['failed_queries']}")
    print(f"  {'✓' if status['learning']['failed_queries'] >= 1 else '✗'} Failed queries tracked: {status['learning']['failed_queries']} >= 1")

    # 9. NEW: self_eval is populated on query results
    last_result = rag.query("What is Nextera Technologies?")
    has_self_eval = (
        last_result.self_eval is not None
        and isinstance(last_result.self_eval, dict)
        and 'faithfulness' in last_result.self_eval
        and 'relevance' in last_result.self_eval
        and 'confidence' in last_result.self_eval
    )
    if not has_self_eval:
        errors.append("Expected self_eval dict on QueryResult, got: " + str(last_result.self_eval))
    print(f"  {'✓' if has_self_eval else '✗'} Self-eval populated on query results: {last_result.self_eval}")

    # 10. NEW: evolve() returns calibration info
    actions2 = rag.evolve()
    has_calibration = (
        'calibration' in actions2
        and 'promote_threshold' in actions2['calibration']
        and 'weights' in actions2['calibration']
    )
    if not has_calibration:
        errors.append("Expected calibration key in evolve() return dict")
    print(f"  {'✓' if has_calibration else '✗'} Calibration info in evolve() output: "
          f"{actions2.get('calibration', {})}")

    # 11. NEW: adaptive thresholds are present in learning stats
    has_adaptive = (
        'adaptive_thresholds' in status['learning']
        and 'promote_score_threshold' in status['learning']['adaptive_thresholds']
    )
    if not has_adaptive:
        errors.append("Expected adaptive_thresholds in learning stats")
    print(f"  {'✓' if has_adaptive else '✗'} Adaptive thresholds in learning stats")

    # Summary
    if errors:
        print(f"\n  ❌ {len(errors)} ASSERTION(S) FAILED:")
        for e in errors:
            print(f"    - {e}")
        return 1
    else:
        print(f"\n  ✅ ALL ASSERTIONS PASSED — LiveRAG is working end-to-end!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
