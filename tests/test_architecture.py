"""
Tests for the v0.3 architecture: entity knowledge graph + Personalized
PageRank deep tier, the cost-aware adaptive execution controller, and
entity-aware (non-static) routing.
"""
import types

from liverag import LiveRAG
from liverag.knowledge_graph import EntityGraph
from liverag.policy import AdaptiveExecutionController


# ─── Fake extractor for graph unit tests ─────────────────────────────────────

def _fake_extractor(chunk_entities, relationships=None):
    """A minimal stand-in exposing the attributes EntityGraph reads."""
    ext = types.SimpleNamespace()
    ext._chunk_entity_map = {cid: set(ents) for cid, ents in chunk_entities.items()}
    ext.relationships = relationships or []
    # entity -> set of chunk ids
    doc_map = {}
    for cid, ents in chunk_entities.items():
        for e in ents:
            doc_map.setdefault(e, set()).add(cid)
    ext.entity_doc_map = doc_map
    return ext


# ─── EntityGraph + PPR ───────────────────────────────────────────────────────

def test_ppr_surfaces_multi_hop_bridge():
    # Chain A-B, B-C, C-D across separate chunks: A and D never co-occur.
    ext = _fake_extractor({0: ["A", "B"], 1: ["B", "C"], 2: ["C", "D"]})
    g = EntityGraph()
    g.build_from_extractor(ext)
    scores = g.personalized_pagerank({"A": 1.0})
    # Every node reachable from A gets mass; the bridge B (one hop) outranks D.
    assert scores["B"] > scores["D"] > 0
    assert set(scores) == {"A", "B", "C", "D"}


def test_ppr_empty_graph_returns_empty():
    g = EntityGraph()
    g.build_from_extractor(_fake_extractor({}))
    assert g.personalized_pagerank({"X": 1.0}) == {}


def test_relationship_edges_weighted_above_cooccurrence():
    ext = _fake_extractor(
        {0: ["A", "B"], 1: ["A", "C"]},
        relationships=[("A", "founded", "C", 1)],
    )
    g = EntityGraph()
    g.build_from_extractor(ext)
    scores = g.personalized_pagerank({"A": 1.0})
    # A relates to C (relationship, weight 2) and co-occurs with B (weight 1),
    # so C should carry more PPR mass than B.
    assert scores["C"] > scores["B"]


def test_rank_chunks_by_ppr_mass():
    # C is connected via B (chunk 1), so it carries some PPR mass but less than A.
    ext = _fake_extractor({0: ["A", "B"], 1: ["B", "C"], 2: ["A"]})
    g = EntityGraph()
    g.build_from_extractor(ext)
    scores = g.personalized_pagerank({"A": 1.0})
    ranked = g.rank_chunks(scores, ext, top_k=3)
    ranked_ids = [cid for cid, _ in ranked]
    # The A-bearing chunks (0, 2) outrank the B/C chunk (1), which is one hop out.
    assert ranked_ids[0] in (0, 2)
    assert 1 in ranked_ids  # reachable via the B bridge, just lower


def test_mark_dirty_triggers_rebuild():
    ext = _fake_extractor({0: ["A", "B"]})
    g = EntityGraph()
    g.build_from_extractor(ext)
    assert g.node_count == 2
    # Mutate the extractor and rebuild only after marking dirty.
    ext._chunk_entity_map[1] = {"C", "D"}
    ext.entity_doc_map["C"] = {1}
    ext.entity_doc_map["D"] = {1}
    g.build_from_extractor(ext)  # not dirty → no change
    assert g.node_count == 2
    g.mark_dirty()
    g.build_from_extractor(ext)
    assert g.node_count == 4


# ─── AdaptiveExecutionController ─────────────────────────────────────────────

def test_difficulty_orders_easy_below_hard():
    c = AdaptiveExecutionController()
    easy = c.estimate_difficulty("what is X", "low", entity_count=1, retrieval_top_score=0.9)
    hard = c.estimate_difficulty(
        "compare the long-term causal impact of X on Y and Z across regions",
        "high", entity_count=3, retrieval_top_score=0.1,
    )
    assert hard > easy
    assert 0.0 <= easy <= 1.0 and 0.0 <= hard <= 1.0


def test_pool_scales_with_difficulty():
    c = AdaptiveExecutionController(min_pool=8, max_pool=80)
    assert c.plan_retrieval(0.0) == 8
    assert c.plan_retrieval(1.0) == 80
    assert 8 < c.plan_retrieval(0.5) < 80


def test_skip_llm_when_easy_and_well_grounded():
    c = AdaptiveExecutionController(skip_llm_grounding_threshold=0.8)
    use, _ = c.should_use_llm(difficulty=0.2, extractive_grounding=0.9, llm_available=True)
    assert use is False
    assert c.stats()["llm_calls_saved"] == 1


def test_always_use_llm_on_hard_query():
    c = AdaptiveExecutionController()
    use, _ = c.should_use_llm(difficulty=0.8, extractive_grounding=0.99, llm_available=True)
    assert use is True


def test_never_use_llm_when_unavailable():
    c = AdaptiveExecutionController()
    use, _ = c.should_use_llm(difficulty=0.9, extractive_grounding=0.1, llm_available=False)
    assert use is False


def test_small_llm_lift_lowers_the_skip_bar():
    c = AdaptiveExecutionController(skip_llm_grounding_threshold=0.85, alpha=0.5)
    before = c.skip_llm_grounding_threshold
    # The LLM barely improved grounding over extractive, repeatedly.
    for _ in range(10):
        c.record_llm_outcome(extractive_grounding=0.80, llm_grounding=0.80)
    assert c.skip_llm_grounding_threshold < before  # learns to skip more


# ─── Integration: entity-aware routing + graph deep tier ─────────────────────

def test_query_naming_two_entities_routes_deep(tmp_path, monkeypatch):
    # Deep is escalation-only by default; opt in to direct routing to verify
    # the multi-hop → deep path and the graph build.
    monkeypatch.setenv("LIVERAG_DEEP_ROUTING", "1")
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=70, chunk_overlap=10)
    rag.ingest("Helia Robotics was founded by Mara Veldt. Helia Robotics builds the Atlas Arm.", doc_id="d1")
    rag.ingest("The Atlas Arm uses the Pulsar Controller for motion planning.", doc_id="d2")
    rag.ingest("The Pulsar Controller was designed by the Cygnus Lab in Oslo.", doc_id="d3")
    r = rag.query("How is Helia Robotics connected to the Cygnus Lab?")
    assert r.tier_used == "deep"
    assert rag.knowledge_graph.node_count > 0


def test_deep_tier_bridges_non_cooccurring_documents(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=70, chunk_overlap=10)
    rag.ingest("Helia Robotics builds the Atlas Arm.", doc_id="d1")
    rag.ingest("The Atlas Arm uses the Pulsar Controller.", doc_id="d2")
    rag.ingest("The Pulsar Controller was designed by the Cygnus Lab.", doc_id="d3")
    r = rag.query("What links Helia Robotics and the Cygnus Lab?")
    # Evidence must include chunks from documents that never co-occur with both
    # query entities — the graph walk is what reaches them.
    doc_ids = {rag.chunks[cid].doc_id for cid in r.sources if cid < len(rag.chunks)}
    assert len(doc_ids) >= 2


def test_graph_deep_recovers_hard_bridge_hybrid_misses(tmp_path):
    """
    The canonical multi-hop win: an answer doc that shares no terms with the
    query, reachable only via an entity bridge, amid lexical distractors.
    Hybrid retrieval misses it; the graph deep tier recovers it.
    """
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=120, chunk_overlap=15)
    rag.ingest("Vornex Labs operates its main research campus in Aldoria Federation.",
               doc_id="hop1")
    rag.ingest("Aldoria Federation is a federation in the eastern reaches. "
               "The capital of Aldoria Federation is Port Brennar.", doc_id="hop2")
    # Lexical "capital" distractors that compete with the real answer doc.
    for i, (place, cap) in enumerate([
        ("Eldovia State", "Karns Bury"), ("Provance Union", "Lind Holt"),
        ("Wessaly Realm", "Tru Mont"), ("Othenia State", "New Cresca"),
        ("Durnval Province", "Ash Moor"),
    ]):
        rag.ingest(f"{place} is a coastal republic. The capital of {place} is {cap}.",
                   doc_id=f"d{i}")

    q = "What is the capital of the country where Vornex Labs operates?"
    _t, entities, _r = rag.query_router.route(q)

    def _docs(result, k):
        out, seen = [], set()
        for cid in result.sources:
            if cid < len(rag.chunks) and rag.chunks[cid].text:
                d = rag.chunks[cid].doc_id
                if d not in seen:
                    seen.add(d); out.append(d)
        return out[:k]

    hybrid = rag._standard_retrieval(q, top_k=8)
    deep = rag._deep_reasoning(q, entities)
    # Hybrid buries the bridge answer behind lexical distractors; graph finds it.
    assert "hop2" not in _docs(hybrid, 3)
    assert "hop2" in _docs(deep, 3)


def test_graph_deep_no_regression_when_lexical_match_is_clear(tmp_path):
    """When a doc clearly answers lexically, adaptive fusion must not let graph
    centrality displace it — the deep tier still surfaces the obvious doc."""
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=80, chunk_overlap=10)
    rag.ingest("The Eiffel Tower was completed in 1889 in Paris.", doc_id="eiffel")
    rag.ingest("The Great Wall of China was built over many centuries.", doc_id="wall")
    rag.ingest("Mount Everest is the tallest mountain on Earth.", doc_id="everest")
    _t, entities, _r = rag.query_router.route("When was the Eiffel Tower completed?")
    deep = rag._deep_reasoning("When was the Eiffel Tower completed?", entities)
    top_doc = next(rag.chunks[c].doc_id for c in deep.sources if c < len(rag.chunks))
    assert top_doc == "eiffel"


def test_status_exposes_graph_and_cost_subsystems(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"))
    rag.ingest("Acme Corp builds rockets.", doc_id="a")
    st = rag.get_status()
    assert "knowledge_graph" in st and "entities" in st["knowledge_graph"]
    assert "adaptive_cost" in st  # None when disabled, dict when on


def test_router_sees_ingested_entities_without_query_history(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=60, chunk_overlap=10)
    rag.ingest("Zephyr Systems builds the Orbit Engine in Helsinki.", doc_id="d")
    # On a brand-new instance with zero query history, the router should still
    # recognize the ingested entity (entity-aware routing).
    _tier, entities, _reason = rag.query_router.route("Tell me about Zephyr Systems")
    assert any("Zephyr" in e for e in entities)
