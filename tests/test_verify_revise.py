"""
Tests for Verify-and-Revise (VR) — the flag-gated self-correction loop.

These are LLM-free / structural: they exercise the gating, the flag plumbing,
the cost counter, and the graceful no-LLM degradation. The actual correction
quality (a wrong draft being fixed over the evidence) and the measured lift are
exercised by benchmarks/real_qa_bench.py --condition revise, not the unit suite.
"""
import os
import tempfile

import pytest

from liverag import LiveRAG


def _rag(**env):
    """Fresh LiveRAG with a temp store and optional env overrides applied."""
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


def test_revise_off_by_default(monkeypatch):
    monkeypatch.delenv("LIVERAG_ENABLE_REVISE", raising=False)
    rag = LiveRAG(storage_dir=tempfile.mkdtemp())
    assert rag._enable_revise is False


def test_revise_flag_reads_env():
    rag = _rag(LIVERAG_ENABLE_REVISE="1")
    assert rag._enable_revise is True


def test_llm_usage_has_revise_counter():
    rag = LiveRAG(storage_dir=tempfile.mkdtemp())
    assert "revise_calls" in rag._llm_usage
    assert rag._llm_usage["revise_calls"] == 0


def test_revise_against_evidence_no_llm_returns_draft():
    rag = _rag(LIVERAG_ENABLE_REVISE="1")
    rag._llm_client = None  # force the cheap path (llm_enabled is read-only)
    draft = "Napoleon designed it."
    out = rag._revise_against_evidence(
        "Who designed the tower?", draft,
        ["The tower was designed by Gustave Eiffel."],
        ["Napoleon designed it."], "It was Gustave Eiffel.")
    assert out == draft  # unchanged when no LLM is available
    assert rag._llm_usage["revise_calls"] == 0  # and no call was billed


def test_revise_against_evidence_empty_context_returns_draft():
    rag = _rag(LIVERAG_ENABLE_REVISE="1")
    draft = "some answer"
    assert rag._revise_against_evidence("q", draft, [], [], "") == draft
    assert rag._revise_against_evidence("q", draft, ["  ", ""], [], "") == draft


def test_standard_retrieval_populates_eval_context():
    """VR re-reads result.eval_context, so it must be the synthesis evidence."""
    rag = _rag(LIVERAG_ENABLE_REVISE="1")
    rag.ingest("The capital of France is Paris. It sits on the Seine.", doc_id="d1")
    result = rag.query("What is the capital of France?")
    assert isinstance(result.eval_context, list)
    # A standard/instant answer over real content must expose the evidence it saw.
    assert result.eval_context, "eval_context should not be empty for a content hit"


def test_extended_self_eval_keys_only_when_enabled():
    """The control arm (revise off, LLM off) must not gain the new fields, so its
    self-eval JSON shape is byte-identical to today's heuristic fallback."""
    rag = LiveRAG(storage_dir=tempfile.mkdtemp())
    rag._llm_client = None  # heuristic fallback path (llm_enabled is read-only)
    se = rag._self_evaluate("q", "a", ["some context"])
    assert "unsupported_claims" not in se
    assert "fix_hint" not in se
    assert set(se) == {"faithfulness", "relevance", "confidence", "answerable"}


def test_query_with_revise_on_no_llm_does_not_crash():
    """Revise on + LLM off: VR must be skipped (llm_used False) with no error."""
    rag = _rag(LIVERAG_ENABLE_REVISE="1")
    rag._llm_client = None
    rag.ingest("Marie Curie won two Nobel Prizes.", doc_id="d1")
    result = rag.query("How many Nobel Prizes did Marie Curie win?")
    assert result.answer  # produced an answer
    assert "| revised" not in result.routing_reasoning  # VR did not fire
