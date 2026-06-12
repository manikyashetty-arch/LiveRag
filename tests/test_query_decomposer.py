"""Tests for liverag.query_decomposer — heuristic (no-LLM) decomposition."""
import pytest

from liverag.query_decomposer import QueryDecomposer


@pytest.fixture
def decomposer():
    return QueryDecomposer()  # no llm_call → heuristic mode


# ─── COMPARISON ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("query", [
    "Compare NexCore vs DataFlow",
    "Compare NexCore and DataFlow",
    "What is the difference between NexCore and DataFlow?",
])
def test_comparison_decomposition(decomposer, query):
    assert decomposer.is_decomposable(query)
    subs = decomposer.decompose(query)
    assert len(subs) >= 2
    assert all(sq.endswith("?") for sq in subs)
    joined = " ".join(subs).lower()
    assert "nexcore" in joined and "dataflow" in joined


# ─── RELATIONSHIP ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("query", [
    "How does caching relate to latency?",
    "What is the relationship between caching and latency?",
])
def test_relationship_decomposition(decomposer, query):
    assert decomposer.is_decomposable(query)
    subs = decomposer.decompose(query)
    assert len(subs) >= 2
    assert all(sq.endswith("?") for sq in subs)
    joined = " ".join(subs).lower()
    assert "caching" in joined and "latency" in joined


# ─── CAUSAL ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("query", [
    "Why does smoking cause cancer?",
    "What is the impact of caching on latency?",
])
def test_causal_decomposition(decomposer, query):
    assert decomposer.is_decomposable(query)
    subs = decomposer.decompose(query)
    assert len(subs) >= 2
    assert all(sq.endswith("?") for sq in subs)


# ─── PASSTHROUGH ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("query", [
    "What is NexCore?",
    "When was DataFlow founded?",
    "List the IronForge products",
])
def test_non_decomposable_passthrough(decomposer, query):
    assert decomposer.is_decomposable(query) is False
    assert decomposer.decompose(query) == [query]  # returned unchanged


def test_keyword_signal_without_pattern_returns_original(decomposer):
    # 'both' triggers is_decomposable but matches no split pattern —
    # the original query passes through unchanged.
    query = "Are both products available?"
    assert decomposer.is_decomposable(query)
    assert decomposer.decompose(query) == [query]
