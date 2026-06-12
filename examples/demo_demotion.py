import os
import time
from liverag import LiveRAG
from liverag.learning_loop import QueryRecord

def demo_self_healing():
    # Set OPENAI_API_KEY in your environment to enable LLM synthesis; without
    # it the demo runs in extractive fallback mode (the learning loop, which
    # this demo showcases, works either way).

    storage_dir = "/tmp/liverag_demo2"
    if os.path.exists(storage_dir):
        os.system(f"rm -rf {storage_dir}")
        
    rag = LiveRAG(storage_dir=storage_dir)

    print("=== PHASE 1: Initial Knowledge & Promotion ===")
    rag.ingest("NexCore version 1.0 was released in 2023. It focuses on text generation.", doc_id="doc1")
    
    # Simulate queries to force promotion
    for _ in range(10):
        rag.query("What does NexCore 1.0 focus on?")
    
    actions = rag.evolve()
    print(f"Promoted entities: {[p['entity'] for p in actions.get('promoted', [])]}")
    
    # Verify it answers from Instant tier
    res1 = rag.query("What does NexCore 1.0 focus on?")
    print(f"\nQuerying known info:")
    print(f"Tier: {res1.tier_used} | Answer: {res1.answer}")


    print("\n=== PHASE 2: New Information Arrives ===")
    print("Ingesting: 'NexCore version 2.0 was just released yesterday, adding image generation capabilities!'")
    rag.ingest("NexCore version 2.0 was just released yesterday, adding image generation capabilities!", doc_id="doc2")
    
    # Because NexCore is on the Instant tier, it uses the PRECOMPUTED knowledge unit (which is now stale).
    # Watch it give a bad answer and get a poor self-evaluation score.
    print("\n--- User asks about the new feature ---")
    query_v2 = "Does NexCore support image generation?"
    
    print("\n(Simulating multiple users asking about image generation over the next hour...)")
    failed_evals = []
    for i in range(5):
        res_fail = rag.query(query_v2)
        if i == 0:
            print(f"Tier used: {res_fail.tier_used} (stale precomputed unit)")
            print(f"Answer: {res_fail.answer}")
            print(f"Self-Evaluation Score (Relevance): {res_fail.self_eval.get('relevance')} / 1.0 -> POOR!")
        failed_evals.append(res_fail.self_eval.get('relevance', 0))
    

    print("\n=== PHASE 3: Evolution (Self-Healing) ===")
    print("Calling rag.evolve(). The system will notice 'NexCore' has terrible recent evaluation scores.")
    actions2 = rag.evolve()
    print(f"Demoted entities: {actions2.get('demoted', [])}")
    
    
    print("\n=== PHASE 4: The Recovery ===")
    print("Because NexCore was demoted, the system deletes the stale precomputed unit and falls back to live Standard search.")
    res_fixed = rag.query(query_v2)
    print(f"Tier used: {res_fixed.tier_used}")
    print(f"Confidence: {res_fixed.confidence}")
    print(f"Answer: {res_fixed.answer}")

if __name__ == "__main__":
    demo_self_healing()
