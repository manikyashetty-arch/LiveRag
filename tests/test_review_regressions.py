"""
Regressions for bugs surfaced by the adversarial review (v0.2.0 hardening).

Each test pins a specific cross-module / concurrency / security fix that the
original feature tests missed. Keep them — they guard the seams.
"""
import json
import threading
import time

import pytest

from liverag import LiveRAG
from liverag.answer_cache import AnswerCache
from liverag.learning_loop import LearningLoop


# ─── Answer cache: source-keyed invalidation + semantic slot guard ───────────

def test_invalidate_sources_drops_entity_less_entries():
    """Entries with no entities must still be invalidatable by source chunk."""
    cache = AnswerCache()
    cache.put("q1", "answer one", sources=[3, 7], entities=[], confidence=0.9)
    cache.put("q2", "answer two", sources=[9], entities=[], confidence=0.9)
    assert cache.invalidate_sources({7}) == 1
    assert cache.get("q1") is None
    assert cache.get("q2") is not None


def test_semantic_cache_does_not_alias_question_type():
    """'who founded X' must not be served the cached 'when was X founded'
    answer — the interrogative is a required-matching slot."""
    def embed(texts):
        # Identical vectors → cosine 1.0, so only the slot guard can separate.
        return [[1.0, 0.0] for _ in texts]
    cache = AnswerCache(similarity_threshold=0.5, embed_fn=embed)
    cache.put("when was Acme founded", "1990", sources=[0], entities=["Acme"], confidence=0.9)
    assert cache.get("who founded Acme") is None       # different interrogative
    assert cache.get("when did Acme get founded") is not None  # same interrogative


def test_semantic_slot_guard_blocks_year_aliasing():
    """A high-cosine neighbor with different literals (years) must not match."""
    # Fake embedder: identical vectors → cosine 1.0 for everything, so only the
    # literal-slot guard can separate these two questions.
    def embed(texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    cache = AnswerCache(similarity_threshold=0.5, embed_fn=embed)
    cache.put("revenue in 2021", "5M in 2021", sources=[0], entities=["Acme"], confidence=0.9)
    # Same vector, different year → slot mismatch → no semantic hit.
    assert cache.get("revenue in 2022") is None
    # Same year, different phrasing → slot match → semantic hit allowed.
    assert cache.get("the revenue in 2021") is not None


# ─── LiveRAG ingest/delete invariants ────────────────────────────────────────

def test_changed_reingest_does_not_serve_stale_cached_answer(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=60, chunk_overlap=10)
    rag.ingest("the launch happens on a sunday and nothing changes after that", doc_id="d")
    q = "when is the launch"
    rag.query(q)
    rag.query(q)  # ensure cached
    rag.ingest("the launch happens on a saturday instead of any other day at all", doc_id="d")
    r = rag.query(q)
    assert "sunday" not in r.answer.lower()


def test_delete_then_query_does_not_serve_deleted_content(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=60, chunk_overlap=10)
    rag.ingest("the secret code is plum and only appears in this single document", doc_id="d")
    q = "what is the secret code"
    rag.query(q)
    rag.query(q)
    rag.delete_document("d")
    r = rag.query(q)
    assert "plum" not in r.answer.lower()


def test_duplicate_sentence_across_docs_survives_one_deletion(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=80, chunk_overlap=5)
    sentence = "NexCore is a database company headquartered in Berlin and serving Europe."
    rag.ingest(sentence, doc_id="docA")
    rag.ingest(sentence, doc_id="docB")
    assert rag.entity_extractor.get_entity_info("NexCore")["contexts"]
    rag.delete_document("docA")
    # docB still asserts the sentence — the fact must survive.
    info = rag.entity_extractor.get_entity_info("NexCore")
    assert info["contexts"], "fact wrongly dropped when a duplicate doc was deleted"


def test_corrupt_corpus_resets_to_clean_state(tmp_path):
    storage = tmp_path / "rag"
    rag = LiveRAG(storage_dir=str(storage))
    rag.ingest("Acme builds rockets.", doc_id="a")
    (storage / "corpus.json").write_text('{"documents": {"a": "x"}, "chunks": [BROKEN')
    rag2 = LiveRAG(storage_dir=str(storage))
    # Half-loaded state would leave chunks/index disagreeing; we require a clean reset.
    assert len(rag2.documents) == 0
    assert len(rag2.chunks) == 0
    assert rag2.bm25.n_docs == 0


# ─── Learning loop: holdout salt, cached-tier stats hygiene ──────────────────

def test_holdout_seed_persists_across_restart(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    seed = loop.holdout_seed
    assert seed  # non-empty per-install secret
    loop.save_state()
    loop2 = LearningLoop(str(tmp_path / "logs"))
    assert loop2.holdout_seed == seed


def test_holdout_assignment_is_salted():
    """The same entity lands in different arms under different seeds."""
    entity = "NexCore"
    arms = {
        LearningLoop._holdout_assignment(entity, 50, seed=s)
        for s in ("seed-a", "seed-b", "seed-c", "seed-d", "seed-e")
    }
    # With a 50% split and five distinct salts, both arms should appear.
    assert arms == {True, False}


def test_cached_records_do_not_pollute_latency_or_post_promo(tmp_path):
    from liverag.learning_loop import QueryRecord
    loop = LearningLoop(str(tmp_path / "logs"))
    loop.entity_stats["E"].tier = "instant"
    # A real instant-tier query at 120ms, then a 0ms cache hit.
    loop.record_query(QueryRecord(query="q one", timestamp=time.time(),
                                  entities_hit=["E"], tier_used="instant",
                                  latency_ms=120.0, relevance_score=0.8))
    loop.record_query(QueryRecord(query="q two phrasing", timestamp=time.time(),
                                  entities_hit=["E"], tier_used="cached",
                                  latency_ms=0.01, relevance_score=0.95))
    stats = loop.entity_stats["E"]
    # Demand counted (both queries), but latency/post-promo only from the real one.
    assert stats.query_count == 2
    assert stats.post_promo_latency_n == 1
    assert stats.avg_latency_ms == pytest.approx(120.0)


# ─── Concurrency: cache hit not blocked by a lock-holding query ──────────────

def test_cache_hit_not_blocked_by_held_lock(tmp_path):
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=60, chunk_overlap=10)
    rag.ingest("Quantum Dynamics is a laser startup founded by Ana Ruiz in Lisbon.", doc_id="qd")
    q = "Who founded Quantum Dynamics?"
    rag.query(q)
    rag.query(q)
    assert rag.answer_cache.stats()["entries"] >= 1

    holding, release = threading.Event(), threading.Event()

    def hold_lock():
        with rag._lock:
            holding.set()
            release.wait(5)

    t = threading.Thread(target=hold_lock)
    t.start()
    assert holding.wait(2)
    try:
        t0 = time.time()
        r = rag.query(q)
        elapsed_ms = (time.time() - t0) * 1000
    finally:
        release.set()
        t.join()

    assert r.tier_used == "cached"
    assert elapsed_ms < 1000, f"cache hit blocked on the held lock ({elapsed_ms:.0f}ms)"


def test_status_does_not_raise_under_concurrent_queries(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=50, chunk_overlap=10)
    for i in range(4):
        rag.ingest(f"Company{i} builds product{i} and serves market{i} reliably.", doc_id=f"d{i}")

    errors = []

    def spin_queries():
        try:
            for i in range(15):
                rag.query(f"what does Company{i % 4} build")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def spin_status():
        try:
            for _ in range(30):
                rag.get_status()
                rag.get_segment_kpi_report()
                rag.get_cost_report()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(spin_queries), ex.submit(spin_queries),
                ex.submit(spin_status), ex.submit(spin_status)]
        for f in futs:
            f.result()

    assert not errors, f"concurrent status/query raised: {errors[:3]}"
