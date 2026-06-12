"""
Tests for iterative multi-hop retrieval (self-ask / IRCoT).

LLM-free / structural: they exercise the flag plumbing, the retrieval-only
core, the hop-0 path, eval_context wiring, and graceful no-LLM behavior. The
actual bridge-following quality and the measured lift are exercised by
benchmarks/real_qa_bench.py --condition multihop, not the unit suite.
"""
import os
import tempfile

from liverag import LiveRAG


def _rag(**env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        return LiveRAG(storage_dir=tempfile.mkdtemp())
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_multihop_on_by_default(monkeypatch):
    # Default-ON after the n=60 holdout showed a consistent multi-hop lift.
    monkeypatch.delenv("LIVERAG_ENABLE_MULTIHOP", raising=False)
    rag = LiveRAG(storage_dir=tempfile.mkdtemp())
    assert rag._enable_multihop is True


def test_multihop_flag_can_be_disabled():
    rag = _rag(LIVERAG_ENABLE_MULTIHOP="0")
    assert rag._enable_multihop is False


def test_llm_usage_has_multihop_counter():
    rag = LiveRAG(storage_dir=tempfile.mkdtemp())
    assert rag._llm_usage.get("multihop_calls") == 0


def test_retrieve_ranked_returns_chunks():
    rag = LiveRAG(storage_dir=tempfile.mkdtemp())
    rag.ingest("Paris is the capital of France. France is in Europe.", doc_id="d1")
    ranked = rag._retrieve_ranked("What is the capital of France?", top_k=3)
    assert isinstance(ranked, list)
    assert ranked and all(isinstance(t, tuple) and len(t) == 2 for t in ranked)


def test_iterative_no_llm_does_hop0_only():
    """With no LLM, iterative retrieval still returns a hop-0 answer and makes
    ZERO planner calls (the follow-up loop is LLM-gated)."""
    rag = _rag(LIVERAG_ENABLE_MULTIHOP="1")
    rag._llm_client = None  # force no-LLM
    rag.ingest("Marie Curie won the Nobel Prize in Physics in 1903.", doc_id="d1")
    result = rag._iterative_multihop_retrieval("When did Marie Curie win the Nobel Prize?", top_k=5)
    assert result.answer
    assert result.tier_used == "standard"
    assert result.eval_context  # synthesis evidence exposed
    assert rag._llm_usage["multihop_calls"] == 0  # no planner without an LLM


def test_query_with_multihop_on_no_llm_does_not_crash():
    rag = _rag(LIVERAG_ENABLE_MULTIHOP="1")
    rag._llm_client = None
    rag.ingest("The capital of France is Paris.", doc_id="d1")
    result = rag.query("What is the capital of France?")
    assert result.answer
    # The standard path was taken via the multihop dispatch — no error.
    assert result.tier_used in ("standard", "instant")


def test_multihop_dispatch_off_uses_plain_standard():
    """With multihop off, the dispatch returns plain hybrid retrieval (routing
    must NOT mention iterative)."""
    rag = _rag(LIVERAG_ENABLE_MULTIHOP="0")
    rag._llm_client = None
    rag.ingest("Berlin is the capital of Germany.", doc_id="d1")
    result = rag.query("What is the capital of Germany?")
    assert "Iterative multi-hop" not in result.routing_reasoning
