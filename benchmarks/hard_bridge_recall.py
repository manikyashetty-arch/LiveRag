"""
Hard multi-hop bridge recall: the case where hybrid retrieval provably fails
and the entity-graph deep tier provably helps.

Each question is a 2-hop bridge:  X --(in)--> PLACE,  PLACE --(capital)--> ANSWER.
The query names only X and asks about ANSWER. The ANSWER document (about PLACE)
shares NO distinctive terms with the query, and the corpus is salted with many
"The capital of <other> is <other>" distractors that DO lexically match the
word "capital". So:

  - Hybrid retrieval ranks the lexical "capital" distractors above the real
    second-hop doc and misses it.
  - The graph walk reaches it: query entity X -> PLACE (co-occur in hop-1 doc)
    -> the second-hop doc (contains PLACE).

Metric: recall of the SECOND-HOP (answer) document at a tight budget@k.
Offline, deterministic, no LLM. Run: python benchmarks/hard_bridge_recall.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import shutil

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.pop("OPENAI_API_KEY", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from liverag import LiveRAG  # noqa: E402

# 12 deterministic bridge chains: (company, place, capital).
# Multi-word proper nouns so the regex (LLM-free) extractor catches them — in
# extractive mode single-token names like "Aldoria" are NOT extracted, so the
# graph would have no bridge node to hop through. (With an LLM extractor this
# constraint disappears.)
CHAINS = [
    ("Vornex Labs", "Aldoria Federation", "Port Brennar"),
    ("Quillon Systems", "Marovia Republic", "New Castelle"),
    ("Threnody Works", "Pelagia Union", "Fort Doravin"),
    ("Halcyon Mills", "Velderia Commonwealth", "Lake Ostrahm"),
    ("Stratos Forge", "Calanthe Dominion", "Cape Yurevo"),
    ("Nimbus Optics", "Drennland Province", "Mount Falkmoor"),
    ("Embered Foods", "Sorrenval Territory", "Saint Tirgate"),
    ("Wexler Drives", "Antarra Confederacy", "West Belluvo"),
    ("Cobalt Reach", "Mornhaven Realm", "Old Quistral"),
    ("Pyrelight Holdings", "Galdoria Kingdom", "North Veskport"),
    ("Ardent Cliffs", "Tuvalia Protectorate", "Grand Miressa"),
    ("Solace Engines", "Brakken Land", "Olvashen City"),
]

# Lexical distractors that match the word "capital" but are off-topic.
CAPITAL_DISTRACTORS = [
    ("Eldovia State", "Karns Bury"), ("Provance Union", "Lind Holt"),
    ("Wessaly Realm", "Tru Mont"), ("Naskora Region", "Belgrade Falls"),
    ("Othenia State", "New Cresca"), ("Durnval Province", "Ash Moor"),
    ("Lasveth Domain", "Fort Quorin"), ("Mirathia Union", "San Dolt"),
    ("Fennmark State", "Ol Brecht"), ("Trevalia Realm", "Port Hosk"),
]


def _doc_ids_in_order(rag, sources):
    out, seen = [], set()
    for cid in sources:
        if cid < len(rag.chunks) and rag.chunks[cid].text:
            d = rag.chunks[cid].doc_id
            if d not in seen:
                seen.add(d)
                out.append(d)
    return out


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def run(budgets=(2, 3, 5, 8)):
    storage = tempfile.mkdtemp(prefix="liverag_hardbridge_")
    try:
        rag = LiveRAG(storage_dir=storage, chunk_size=120, chunk_overlap=15)

        answer_doc = {}  # company -> answer doc_id (the second hop)
        for company, place, capital in CHAINS:
            # Hop-1 doc: links company -> place (matches the query lexically).
            rag.ingest(f"{company} operates its main research campus in {place}.",
                       doc_id=f"{company}__hop1")
            # Hop-2 doc: the ANSWER. Mentions PLACE, never the company or query terms.
            rag.ingest(f"{place} is a federation in the eastern reaches. "
                       f"The capital of {place} is {capital}.",
                       doc_id=f"{company}__hop2")
            answer_doc[company] = f"{company}__hop2"

        # Salt with lexical "capital" distractors (compete with the real hop-2 doc).
        for i, (place, capital) in enumerate(CAPITAL_DISTRACTORS):
            rag.ingest(f"{place} is a coastal republic. The capital of {place} is {capital}.",
                       doc_id=f"distractor__{i}")

        hy_docs, gd_docs, routed_deep = {}, {}, 0
        for company, place, capital in CHAINS:
            q = f"What is the capital of the country where {company} operates?"
            tier, entities, _r = rag.query_router.route(q)
            if tier.value == "deep":
                routed_deep += 1
            hy = rag._standard_retrieval(q, top_k=max(budgets))
            gd = rag._deep_reasoning(q, entities)
            hy_docs[company] = _doc_ids_in_order(rag, hy.sources)
            gd_docs[company] = _doc_ids_in_order(rag, gd.sources)

        print(f"\nHard 2-hop bridge: recall of the ANSWER (2nd-hop) doc")
        print(f"{len(CHAINS)} bridge questions, "
              f"{len(CHAINS)*2 + len(CAPITAL_DISTRACTORS)} docs "
              f"({len(CAPITAL_DISTRACTORS)} lexical 'capital' distractors)")
        print(f"queries routed to deep tier: {routed_deep}/{len(CHAINS)}\n")
        print(f"{'budget k':>9} | {'hybrid':>8} | {'graph-deep':>10} | {'lift':>8}")
        print("-" * 46)
        for k in budgets:
            hy_r = _mean([1.0 if answer_doc[c] in hy_docs[c][:k] else 0.0 for c, _, _ in CHAINS])
            gd_r = _mean([1.0 if answer_doc[c] in gd_docs[c][:k] else 0.0 for c, _, _ in CHAINS])
            lift = f"{(gd_r - hy_r) / hy_r * 100:+.0f}%" if hy_r else ("+inf" if gd_r else "n/a")
            print(f"{k:>9} | {hy_r:>8.3f} | {gd_r:>10.3f} | {lift:>8}")
    finally:
        shutil.rmtree(storage, ignore_errors=True)


if __name__ == "__main__":
    run()
