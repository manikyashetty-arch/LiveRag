"""End-to-end tests for liverag.liverag.LiveRAG in extractive (no-LLM) mode."""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest

from liverag import LiveRAG, QueryTier
from liverag.learning_loop import QueryRecord

# ─── HELPERS ─────────────────────────────────────────────────────────────────

_DIVERSE_NEXCORE_QUERIES = [
    "What is NexCore?",
    "Who founded NexCore?",
    "Where is NexCore located?",
    "NexCore funding history",
    "Give an overview of NexCore",
    "NexCore products list",
]


def _boost_entity(rag, entity, queries=_DIVERSE_NEXCORE_QUERIES):
    """Feed diverse synthetic demand so the entity becomes promotion-eligible."""
    now = time.time()
    for q in queries:
        rag.learning_loop.record_query(QueryRecord(
            query=q, timestamp=now, entities_hit=[entity],
            tier_used="standard", latency_ms=900.0, relevance_score=1.0,
        ))


def _create_euu_for(rag, entity):
    info = rag.entity_extractor.get_entity_info(entity)
    assert info["contexts"], f"expected extractor contexts for {entity}"
    return rag.euu_store.create_euu(
        entity=entity,
        contexts=info["contexts"],
        chunk_ids=info["chunk_ids"],
        relationships=info["relationships"],
    )


# ─── LIFECYCLE ───────────────────────────────────────────────────────────────


def test_ingest_query_lifecycle(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    assert not rag.llm_enabled  # extractive mode enforced by the env guard
    assert len(rag.documents) == len(small_corpus)
    assert len(rag.chunks) >= len(small_corpus)

    result = rag.query("When was NexCore founded?")
    assert result.answer and isinstance(result.answer, str)
    assert "2019" in result.answer
    assert result.tier_used in {"instant", "standard", "deep", "cached"}
    assert 0.0 <= result.confidence <= 1.0
    assert result.sources
    assert result.self_eval is not None
    assert result.trust_validation is not None
    assert rag.learning_loop.total_queries == 1


def test_tier_diversity(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)

    # Router decisions are deterministic: factual → standard; multi-hop →
    # standard by default (deep is escalation-only), or deep with direct
    # routing enabled.
    assert rag.query_router.route("What does IronForge sell?")[0] == QueryTier.STANDARD
    assert rag.query_router.route("Compare NexCore and DataFlow")[0] == QueryTier.STANDARD
    rag.query_router.deep_routing = True
    assert rag.query_router.route("Compare NexCore and DataFlow")[0] == QueryTier.DEEP
    rag.query_router.deep_routing = False

    for q in ("What does IronForge sell?",
              "Compare NexCore and DataFlow",
              "Where is Aurora Robotics based?"):
        result = rag.query(q)
        assert result.tier_used in {"instant", "standard", "deep", "cached"}
        assert 0.0 <= result.confidence <= 1.0
        if result.self_eval:
            for key in ("faithfulness", "relevance", "confidence"):
                assert 0.0 <= result.self_eval[key] <= 1.0


# ─── INGEST IDEMPOTENCE + DOCUMENT UPDATES ───────────────────────────────────


def test_duplicate_ingest_skipped(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    n_chunks = len(rag.chunks)

    result = rag.ingest(small_corpus["doc-nexcore"], doc_id="doc-nexcore")
    assert result["skipped_duplicate"] is True
    assert result["chunks_created"] == 0
    assert len(rag.chunks) == n_chunks


def test_changed_reingest_updates_content_and_euu(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)

    # Promote NexCore knowledge into an EUU built from v1 content.
    euu = _create_euu_for(rag, "NexCore")
    assert "zephyrium" in json.dumps(euu.to_dict()).lower()

    new_text = (
        "NexCore is a cloud analytics company founded in 2019 in Berlin. "
        "NexCore discontinued the Pulse engine and launched the novalith "
        "compute engine instead. NexCore now operates from Munich offices."
    )
    result = rag.ingest(new_text, doc_id="doc-nexcore")
    assert result["updated_existing"] is True
    assert result["chunks_created"] >= 1

    # Old content is no longer retrievable through either index.
    assert rag.bm25.search("zephyrium") == []
    answer = rag.query("What are zephyrium alloy racks used for?").answer
    assert "zephyrium" not in answer.lower()

    # The EUU was rebuilt from the new document version.
    rebuilt = rag.euu_store.get_euu("NexCore")
    dump = json.dumps(rebuilt.to_dict()).lower()
    assert "zephyrium" not in dump
    assert "novalith" in dump


def test_tombstoned_chunks_never_in_sources(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    old_chunk_ids = {c.id for c in rag.chunks if c.doc_id == "doc-nexcore"}

    rag.ingest(
        "NexCore is a cloud analytics company that now sells the novalith "
        "compute engine. NexCore moved its headquarters to Munich in 2025.",
        doc_id="doc-nexcore",
    )

    for q in ("Tell me about the NexCore engine",
              "Where is the NexCore headquarters?",
              "NexCore Pulse engine zephyrium racks"):
        result = rag.query(q)
        for cid in result.sources:
            assert rag.chunks[cid].text, f"tombstoned chunk {cid} surfaced for {q!r}"
            assert cid not in old_chunk_ids


# ─── DELETE ──────────────────────────────────────────────────────────────────


def test_delete_document_removes_content(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    result = rag.delete_document("doc-quantumnet")
    assert result["deleted"] is True
    # Extractor-agnostic: regex yields "QuantumNet", PhraseRank a salience span
    # like "QuantumNet studies" — either way an affected entity references it.
    assert any("QuantumNet" in e for e in result["entities_affected"])
    assert "doc-quantumnet" not in rag.documents
    assert rag.bm25.search("qubits quantum key distribution") == []

    # The deleted document's facts must never surface in an answer.
    answer = rag.query("What does QuantumNet study?").answer.lower()
    assert "quantum key" not in answer
    assert "zurich" not in answer


def test_query_after_deleting_only_doc_abstains_or_says_no_info(rag_factory):
    rag = rag_factory()
    rag.ingest(
        "VoidCorp is a stealth startup researching dark fiber routing.",
        doc_id="doc-void",
    )
    assert rag.delete_document("doc-void")["deleted"] is True

    result = rag.query("What does VoidCorp research?")
    answer = result.answer.lower()
    assert (
        "don't have enough grounded evidence" in answer
        or "no relevant information" in answer
        or "low confidence" in answer
    )
    assert "dark fiber" not in answer


def test_delete_nonexistent_document(rag_factory):
    rag = rag_factory()
    result = rag.delete_document("no-such-doc")
    assert result["deleted"] is False


# ─── PERSISTENCE ─────────────────────────────────────────────────────────────


def test_persistence_across_instances(rag_factory, small_corpus, tmp_path, caplog):
    rag1 = rag_factory(subdir="shared", corpus=small_corpus)
    rag1.query("When was NexCore founded?")
    rag1.query("What does DataFlow develop?")
    _create_euu_for(rag1, "NexCore")
    rag1.learning_loop.apply_promotion("NexCore", "instant")
    rag1.evolve()  # persists learning state + EUUs

    # Embedding cache was written during ingest.
    cache_dir = tmp_path / "shared" / "cache"
    assert (cache_dir / "embeddings.npy").exists()
    assert (cache_dir / "embeddings.meta").exists()

    with caplog.at_level(logging.INFO, logger="liverag.vector_store"):
        rag2 = rag_factory(subdir="shared")

    # Chunks, documents, EUUs, and learning stats are all restored.
    assert len(rag2.chunks) == len(rag1.chunks)
    assert rag2.documents == rag1.documents
    assert rag2.euu_store.has_euu("NexCore")
    assert rag2.learning_loop.entity_stats["NexCore"].tier == "instant"
    assert rag2.learning_loop.total_queries >= 2
    # The cached embeddings were used instead of re-encoding the corpus.
    assert "cached embeddings" in caplog.text
    assert len(rag2.vector_store._embeddings) == len(rag2.chunks)

    # The restored instance answers queries normally.
    assert "2020" in rag2.query("When was DataFlow founded?").answer


def test_euu_tier_reconciliation_on_reload(rag_factory, small_corpus, tmp_path):
    rag1 = rag_factory(subdir="recon", corpus=small_corpus)
    _create_euu_for(rag1, "NexCore")
    rag1.learning_loop.apply_promotion("NexCore", "instant")
    rag1.learning_loop.save_state()

    # Simulate a crash that lost the EUU files but kept learning state.
    euu_dir = tmp_path / "recon" / "euus"
    for path in euu_dir.glob("*.json"):
        path.unlink()

    rag2 = rag_factory(subdir="recon")
    assert not rag2.euu_store.has_euu("NexCore")
    # Split-brain repaired: instant tier without an EUU resets to standard.
    assert rag2.learning_loop.entity_stats["NexCore"].tier == "standard"


# ─── INPUT VALIDATION ────────────────────────────────────────────────────────


def test_invalid_chunk_config_raises(tmp_path):
    with pytest.raises(ValueError):
        LiveRAG(storage_dir=str(tmp_path / "bad1"), chunk_size=40, chunk_overlap=40)
    with pytest.raises(ValueError):
        LiveRAG(storage_dir=str(tmp_path / "bad2"), chunk_size=40, chunk_overlap=60)
    with pytest.raises(ValueError):
        LiveRAG(storage_dir=str(tmp_path / "bad3"), chunk_size=0)


def test_empty_query_and_ingest_raise(rag_factory):
    rag = rag_factory()
    with pytest.raises(ValueError):
        rag.query("")
    with pytest.raises(ValueError):
        rag.query("   \n ")
    with pytest.raises(ValueError):
        rag.ingest("")
    with pytest.raises(ValueError):
        rag.ingest("  \t ")
    with pytest.raises(ValueError):
        rag.ingest("valid text", doc_id=123)


# ─── PROMOTION END-TO-END ────────────────────────────────────────────────────


def test_promotion_end_to_end(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    rag.learning_loop.holdout_pct = 0
    _boost_entity(rag, "NexCore")

    actions = rag.evolve()

    promoted = [p["entity"] for p in actions["promoted"]]
    assert "NexCore" in promoted
    assert rag.euu_store.has_euu("NexCore")
    assert rag.learning_loop.entity_stats["NexCore"].tier == "instant"

    # evolve() output always reports the holdout control group and lift.
    assert isinstance(actions["holdout"], list)
    lift = actions["learning_lift"]
    assert {"promoted", "control", "lift", "holdout_pct", "note"} <= set(lift)
    for group in ("promoted", "control"):
        assert {"entities", "queries"} <= set(lift[group])

    # Promoted entity now routes to the instant tier...
    tier, entities, _ = rag.query_router.route("Tell me about NexCore")
    assert tier == QueryTier.INSTANT
    assert "NexCore" in entities

    # ...and the instant tier serves an EUU-grounded answer.
    result = rag.query("Tell me about NexCore")
    assert result.tier_used == "instant"
    assert "nexcore" in result.answer.lower()


def test_holdout_entity_never_promoted_e2e(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    rag.learning_loop.holdout_pct = 100  # every eligible entity becomes control
    _boost_entity(rag, "NexCore")

    actions = rag.evolve()
    assert actions["promoted"] == []
    assert "NexCore" in actions["holdout"]
    assert not rag.euu_store.has_euu("NexCore")
    assert rag.learning_loop.entity_stats["NexCore"].holdout is True


# ─── CONCURRENCY ─────────────────────────────────────────────────────────────


def test_concurrent_queries(rag_factory, small_corpus):
    rag = rag_factory(corpus=small_corpus)
    queries = [
        "When was NexCore founded?",
        "What does DataFlow develop?",
        "What does IronForge sell?",
        "What does QuantumNet study?",
        "What does Aurora Robotics produce?",
    ]

    def worker():
        for q in queries:
            result = rag.query(q)
            assert result.answer
            assert 0.0 <= result.confidence <= 1.0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker) for _ in range(8)]
        for future in as_completed(futures):
            future.result()  # re-raises any worker exception

    assert rag.learning_loop.total_queries == 8 * len(queries)
