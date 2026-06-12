"""Tests for liverag.query_router — tier selection, failure memory, precision."""
import pytest

from liverag.euu import EUUStore
from liverag.learning_loop import LearningLoop
from liverag.query_router import QueryRouter, QueryTier


@pytest.fixture
def router(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    store = EUUStore(str(tmp_path / "euus"))
    store.create_euu(
        "NexCore",
        ["NexCore is a cloud analytics company founded in 2019"],
        [0],
    )
    return QueryRouter(learning_loop=loop, euu_store=store)


# ─── TIER SELECTION ──────────────────────────────────────────────────────────


def test_multi_hop_default_routes_standard_with_escalation(router):
    # Default: deep is escalation-only, so multi-hop goes to the wide-breadth
    # standard tier (the corrective policy escalates to deep if confidence is
    # low). Benchmarks showed direct deep routing hurts easy multi-hop.
    for query in (
        "Compare NexCore and DataFlow",
        "What is the difference between NexCore and DataFlow?",
        "How does NexCore affect the analytics market?",
    ):
        tier, _, reasoning = router.route(query)
        assert tier == QueryTier.STANDARD, query
        assert "escalation" in reasoning.lower() or "hybrid" in reasoning.lower()


def test_multi_hop_routes_deep_when_direct_routing_enabled(router):
    router.deep_routing = True  # opt-in to direct deep routing
    for query in (
        "Compare NexCore and DataFlow",
        "How does NexCore affect the analytics market?",
    ):
        tier, _, reasoning = router.route(query)
        assert tier == QueryTier.DEEP, query
        assert "Multi-hop" in reasoning


def test_entity_with_euu_routes_instant(router):
    tier, entities, reasoning = router.route("What is NexCore?")
    assert tier == QueryTier.INSTANT
    assert entities == ["NexCore"]
    assert "EUU" in reasoning


def test_detail_intent_prefers_standard_over_instant(router):
    tier, entities, reasoning = router.route("What is NexCore pricing?")
    assert tier == QueryTier.STANDARD
    assert "NexCore" in entities
    assert "detail/operational" in reasoning


def test_unknown_entity_routes_standard(router):
    tier, entities, _ = router.route("Tell me about UnknownCo widgets")
    assert tier == QueryTier.STANDARD
    assert entities == []


# ─── FAILURE MEMORY ──────────────────────────────────────────────────────────


def test_repeated_instant_failures_avoid_instant(router):
    query = "What is NexCore?"
    # No decay so two failures count fully (attempts >= 2 gate).
    router.memory_decay = 1.0

    assert router._should_avoid_instant(query, ["NexCore"]) is False
    router.record_outcome(query, "instant", ["NexCore"], confidence=0.2)
    assert router._should_avoid_instant(query, ["NexCore"]) is False  # one failure
    router.record_outcome(query, "instant", ["NexCore"], confidence=0.2)
    assert router._should_avoid_instant(query, ["NexCore"]) is True

    # Routing now bypasses the instant tier for this pattern.
    tier, _, reasoning = router.route(query)
    assert tier == QueryTier.STANDARD
    assert "failure-memory" in reasoning


def test_successful_outcomes_do_not_trigger_avoidance(router):
    query = "What is NexCore?"
    router.memory_decay = 1.0
    for _ in range(4):
        router.record_outcome(query, "instant", ["NexCore"], confidence=0.9)
    assert router._should_avoid_instant(query, ["NexCore"]) is False
    assert router.route(query)[0] == QueryTier.INSTANT


def test_repeated_deep_failures_avoid_deep(router):
    # With direct deep routing enabled, repeated deep failures push the query
    # back to standard via failure memory.
    router.deep_routing = True
    query = "Compare NexCore and DataFlow"
    router.memory_decay = 1.0
    router.record_outcome(query, "deep", [], confidence=0.1)
    router.record_outcome(query, "deep", [], confidence=0.1)
    assert router._should_avoid_deep(query) is True
    tier, _, _reasoning = router.route(query)
    assert tier == QueryTier.STANDARD


# ─── ROUTING STATS ───────────────────────────────────────────────────────────


def test_routing_stats_counts(router):
    router.deep_routing = True  # exercise all three tiers
    queries = [
        "What is NexCore?",                 # instant
        "Compare NexCore and DataFlow",     # deep
        "Anything about quantum stuff",     # standard
    ]
    for q in queries:
        router.route(q)

    stats = router.get_routing_stats()
    assert stats["total_routed"] == 3
    dist = stats["tier_distribution"]
    assert sum(dist.values()) == 3
    assert dist["instant"] == 1
    assert dist["deep"] == 1
    assert dist["standard"] == 1


# ─── ENTITY EXTRACTION PRECISION ─────────────────────────────────────────────


def test_extract_query_entities_word_boundaries(router):
    known = {"AI", "NexCore", "NexCoreX"}

    # 'AI' (len <= 2) is always skipped; 'NexCore' must not match inside
    # 'NexCoreX' (word-boundary precision).
    found = router._extract_query_entities("Does NexCoreX use AI daily?", known)
    assert found == ["NexCoreX"]

    found = router._extract_query_entities("What about paid waiters?", {"AI"})
    assert found == []  # 'AI' never matches inside 'paid' / 'waiters'

    found = router._extract_query_entities("what is nexcore exactly", {"NexCore"})
    assert found == ["NexCore"]  # case-insensitive whole-word match


def test_extract_query_entities_handles_special_chars(router):
    # re.escape must keep entities with regex metacharacters safe ('.' here).
    found = router._extract_query_entities("Is Node.js fast enough?", {"Node.js"})
    assert found == ["Node.js"]
    # The '.' is escaped — it must not act as a wildcard.
    found = router._extract_query_entities("Is nodeXjs fast enough?", {"Node.js"})
    assert found == []
