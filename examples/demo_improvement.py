import os
import time
from liverag import LiveRAG

def test_learning_improvement():
    # Set OPENAI_API_KEY in your environment to enable LLM synthesis; without
    # it the demo runs in extractive fallback mode.

    storage_dir = "/tmp/liverag_demo"
    # Clean up old data if it exists
    if os.path.exists(storage_dir):
        os.system(f"rm -rf {storage_dir}")
        
    rag = LiveRAG(storage_dir=storage_dir)

    print("=== INGESTING KNOWLEDGE ===")
    text = """
    NexCore is the flagship AI platform developed by Nextera Technologies. It integrates specialized enterprise models with advanced data compliance guardrails. The platform is priced at $500/month per user for the enterprise tier. NexCore has recently integrated with DataFlow, a leading ETL tool, which increased data processing speeds by 40%. The CEO of Nextera Technologies is Sarah Chen, who founded the company in 2019 in San Francisco. NexCore's primary competitor is DataSphere, but NexCore is considered more secure.
    """
    rag.ingest(text, doc_id="nextera_overview")
    print("Done.\n")

    queries = [
        "What is the pricing for NexCore?",
        "Who is the CEO of Nextera Technologies?",
        "When was Nextera Technologies founded?",
        "How did DataFlow affect NexCore?", 
        "Where was the company founded?"
    ]

    print("=== ROUND 1: Initial Queries (Cold Start) ===")
    # Run the queries for the first time
    for q in queries:
        res = rag.query(q)
        print(f"Q: {q}")
        print(f"Tier: {res.tier_used.ljust(9)} | Latency: {res.latency_ms:6.1f}ms | Confidence: {res.confidence}")
        print(f"Answer: {res.answer}\n")

    print("\n--- Simulating 5 more user queries tracking the same entities ---")
    # Run queries a few more times to simulate traffic so the learning loop has enough data
    for _ in range(5):
        for q in queries:
            rag.query(q)
    print("Simulated 25 queries.\n")

    print("=== EVOLVING SYSTEM (Finding Hot Entities) ===")
    actions = rag.evolve()
    promoted = [p['entity'] for p in actions.get('promoted', [])]
    print(f"Promoted entities to Instant tier: {promoted}\n")

    print("=== ROUND 2: Same Queries (After Learning) ===")
    # Run the exact same queries again — latency should drop, confidence should rise
    for q in queries:
        res = rag.query(q)
        print(f"Q: {q}")
        print(f"Tier: {res.tier_used.ljust(9)} | Latency: {res.latency_ms:6.1f}ms | Confidence: {res.confidence}")
        print(f"Answer: {res.answer}\n")

if __name__ == "__main__":
    test_learning_improvement()
