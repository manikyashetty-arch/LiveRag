"""
Query Router for LiveRAG.
Routes queries to the optimal tier based on learned usage patterns.
Starts simple (everything → standard RAG), evolves as usage data accumulates.
"""
import os
import re
from enum import Enum
from collections import defaultdict, deque
import time


class QueryTier(Enum):
    INSTANT = "instant"       # Precomputed EUU lookup — O(1)
    STANDARD = "standard"     # Hybrid BM25 + vector search
    DEEP = "deep"             # Multi-step reasoning across documents


class QueryRouter:
    """
    Routes queries to the right retrieval tier.
    
    Day 1: Everything goes to STANDARD (basic RAG).
    Day 30+: Uses learned entity stats to route optimally.
    """

    def __init__(self, learning_loop=None, euu_store=None, entity_extractor=None):
        self.learning_loop = learning_loop
        self.euu_store = euu_store
        # Entity extractor lets the router see entities the moment they are
        # INGESTED, not only after they have been queried — so deep multi-hop
        # routing works on day one instead of waiting for query history.
        self.entity_extractor = entity_extractor
        # Deep tier as a primary route vs. a confidence-gated escalation.
        # Benchmarks show that once retrieval breadth is adaptive, routing
        # multi-hop DIRECTLY to deep can slightly hurt easy multi-hop (the
        # graph occasionally reranks a worse passage up) while only helping the
        # hardest. So by default the wide-breadth standard tier is the
        # workhorse and deep is reached only via low-confidence escalation —
        # it can recover hard cases but never drag down confident ones.
        self.deep_routing = os.environ.get("LIVERAG_DEEP_ROUTING", "0") == "1"
        self.routing_log = deque(maxlen=2000)
        self._tier_counts = {'instant': 0, 'standard': 0, 'deep': 0}
        self._total_routed = 0
        # Failure-memory signals for adaptive routing.
        self.query_outcomes = defaultdict(
            lambda: {"attempts": 0.0, "failures": 0.0, "last_failed_tier": None, "last_seen": 0.0}
        )
        self.entity_outcomes = defaultdict(lambda: {"attempts": 0.0, "failures": 0.0, "last_seen": 0.0})
        self.memory_decay = 0.995
        self.max_query_history = 2000
        self.max_entity_history = 2000

    def _query_signature(self, query: str) -> str:
        """Normalize a query into a stable signature for trend tracking."""
        normalized = re.sub(r"\W+", " ", query.lower()).strip()
        return re.sub(r"\s+", " ", normalized)

    def record_outcome(
        self,
        query: str,
        tier_used: str,
        entities: list[str],
        confidence: float,
    ):
        """Record routing outcome quality for future routing decisions."""
        sig = self._query_signature(query)
        q_stats = self.query_outcomes[sig]
        q_stats["attempts"] = q_stats["attempts"] * self.memory_decay + 1.0
        failed = confidence < 0.5
        if failed:
            q_stats["failures"] = q_stats["failures"] * self.memory_decay + 1.0
            q_stats["last_failed_tier"] = tier_used
        else:
            q_stats["failures"] = q_stats["failures"] * self.memory_decay
        q_stats["last_seen"] = time.time()

        for entity in entities:
            e_stats = self.entity_outcomes[entity]
            e_stats["attempts"] = e_stats["attempts"] * self.memory_decay + 1.0
            if failed:
                e_stats["failures"] = e_stats["failures"] * self.memory_decay + 1.0
            else:
                e_stats["failures"] = e_stats["failures"] * self.memory_decay
            e_stats["last_seen"] = time.time()

        self._prune_outcome_memory()

    def _prune_outcome_memory(self):
        """Bound in-memory routing history to prevent stale growth."""
        if len(self.query_outcomes) > self.max_query_history:
            oldest = sorted(
                self.query_outcomes.items(),
                key=lambda kv: kv[1].get("last_seen", 0.0),
            )[: len(self.query_outcomes) - self.max_query_history]
            for key, _ in oldest:
                del self.query_outcomes[key]
        if len(self.entity_outcomes) > self.max_entity_history:
            oldest = sorted(
                self.entity_outcomes.items(),
                key=lambda kv: kv[1].get("last_seen", 0.0),
            )[: len(self.entity_outcomes) - self.max_entity_history]
            for key, _ in oldest:
                del self.entity_outcomes[key]

    def _should_avoid_instant(self, query: str, instant_entities: list[str]) -> bool:
        """
        Avoid instant tier when history says similar requests repeatedly fail there.
        """
        sig = self._query_signature(query)
        q_stats = self.query_outcomes.get(sig, {})
        q_attempts = q_stats.get("attempts", 0)
        q_failures = q_stats.get("failures", 0)
        q_failure_rate = (q_failures / q_attempts) if q_attempts else 0.0

        # Query-level pattern: repeated failures for this exact/similar query.
        if q_attempts >= 2 and q_failure_rate >= 0.5 and q_stats.get("last_failed_tier") == "instant":
            return True

        # Entity-level pattern: entity often fails in responses.
        for entity in instant_entities:
            e_stats = self.entity_outcomes.get(entity, {})
            e_attempts = e_stats.get("attempts", 0)
            e_failures = e_stats.get("failures", 0)
            if e_attempts >= 4 and (e_failures / e_attempts) >= 0.4:
                return True

        return False

    def _should_avoid_deep(self, query: str) -> bool:
        """
        Avoid deep tier for a query signature when deep repeatedly fails.
        """
        sig = self._query_signature(query)
        q_stats = self.query_outcomes.get(sig, {})
        attempts = q_stats.get("attempts", 0)
        failures = q_stats.get("failures", 0)
        if attempts == 0:
            return False
        failure_rate = failures / attempts
        return attempts >= 2 and failure_rate >= 0.5 and q_stats.get("last_failed_tier") == "deep"

    def _extract_query_entities(self, query: str, known_entities: set[str]) -> list[str]:
        """
        Find which known entities are mentioned in the query.

        Uses word-boundary regex to avoid false positives like "AI" matching
        "wait" or "paid". Skips very short entities (≤2 chars) to reduce noise.
        """
        found = []
        query_lower = query.lower()
        for entity in known_entities:
            # Skip very short entities — too many false positives
            if len(entity) <= 2:
                continue
            entity_lower = entity.lower()
            # Use word-boundary matching for precision
            # re.escape handles special chars in entity names
            pattern = r'\b' + re.escape(entity_lower) + r'\b'
            if re.search(pattern, query_lower):
                found.append(entity)
        return found

    def _is_multi_hop_query(self, query: str) -> bool:
        """Heuristic: does this query likely need multi-document reasoning?"""
        # Prefix-matched stems so inflections fire too (connect → connected,
        # relate → relationship, affect → affects).
        multi_hop_signals = [
            r'\baffect\w*\b',
            r'\brelat\w*\b',
            r'\bcompar\w*\b',
            r'\bdifferen\w*\s+between\b',
            r'\bcaus\w*\b.*\beffect\b',
            r'\bconnect\w*\b',
            r'\bimpact\w*\b',
            r'\bcombin\w*\b',
            r'\bboth\b',
            r'\bversus\b|\bvs\.?\b',
            r'\bhow\s+(?:is|are|does|do)\b.*\b(?:related|linked|connected)\b',
        ]
        for pattern in multi_hop_signals:
            if re.search(pattern, query.lower()):
                return True
        return False

    def _prefer_standard_over_instant(self, query: str) -> bool:
        """
        Some intent types are better served by live retrieval even when EUUs exist.
        This avoids over-routing every hot-entity question to instant tier.
        """
        q = query.lower()
        # Detail / operational intents usually need fresh multi-passage grounding.
        standard_signals = [
            "pricing", "price", "cost", "integrations", "integration", "support",
            "competitors", "competition", "policy", "retention", "features",
            "performance", "latency", "benchmark", "tier", "workflow",
        ]
        return any(sig in q for sig in standard_signals)

    def route(self, query: str) -> tuple[QueryTier, list[str], str]:
        """
        Route a query to the optimal tier.
        
        Returns: (tier, entities_found, reasoning)
        """
        # Get all known entities
        known_entities = set()
        if self.learning_loop:
            known_entities.update(self.learning_loop.entity_stats.keys())
        if self.euu_store:
            known_entities.update(self.euu_store.euus.keys())
        if self.entity_extractor is not None:
            known_entities.update(self.entity_extractor.entity_doc_map.keys())

        # Find entities in query
        query_entities = self._extract_query_entities(query, known_entities)

        # Check if any entity has a precomputed EUU
        instant_entities = [
            e for e in query_entities
            if self.euu_store and self.euu_store.has_euu(e)
        ]

        # Multi-hop detection. Two signals, no brittle single source of truth:
        #  (a) STRUCTURAL — a query naming 2+ known entities is inherently
        #      cross-entity and benefits from the graph walk. This is robust
        #      and keyword-free.
        #  (b) LINGUISTIC — comparison/relation phrasing (prefix-matched, so
        #      "connect" also fires on "connected"/"connection").
        is_multi_hop = len(query_entities) >= 2 or self._is_multi_hop_query(query)

        # Routing logic. Multi-hop takes precedence over instant: a
        # comparison/relationship query needs retrieval+reasoning, not a
        # single-entity EUU lookup.
        if is_multi_hop and self.deep_routing and not self._should_avoid_deep(query):
            # Opt-in: route multi-hop straight to deep reasoning.
            tier = QueryTier.DEEP
            reasoning = (
                f"Multi-hop query detected. "
                f"Entities: {query_entities or 'none identified'}. "
                f"Using deep reasoning tier."
            )
        elif is_multi_hop:
            # Default: send multi-hop to the wide-breadth standard tier; the
            # corrective policy escalates to deep only if confidence is low.
            tier = QueryTier.STANDARD
            reasoning = (
                f"Multi-hop query → wide-breadth hybrid (deep reserved for "
                f"low-confidence escalation). "
                f"Entities: {query_entities or 'none identified'}."
            )
        elif (
            instant_entities
            and not self._should_avoid_instant(query, instant_entities)
            and not self._prefer_standard_over_instant(query)
        ):
            # Has precomputed EUU — instant lookup
            tier = QueryTier.INSTANT
            reasoning = (
                f"Entities with precomputed EUUs: {instant_entities}. "
                f"Using instant lookup tier."
            )
        elif instant_entities and self._prefer_standard_over_instant(query):
            tier = QueryTier.STANDARD
            reasoning = (
                f"Entities with EUUs found ({instant_entities}) but intent looks "
                f"detail/operational; live retrieval preferred. "
                f"Using hybrid search tier."
            )
        elif instant_entities:
            # Failure-memory override: similar requests did poorly in instant tier.
            tier = QueryTier.STANDARD
            reasoning = (
                f"Entities with EUUs found ({instant_entities}) but failure-memory "
                f"indicates instant underperforms for this pattern. "
                f"Using hybrid search tier."
            )
        else:
            # Default: standard hybrid RAG
            tier = QueryTier.STANDARD
            reasoning = (
                f"Standard query. "
                f"Entities: {query_entities or 'none identified'}. "
                f"Using hybrid search tier."
            )

        self.routing_log.append({
            'query': query,
            'tier': tier.value,
            'entities': query_entities,
            'reasoning': reasoning,
        })
        self._tier_counts[tier.value] = self._tier_counts.get(tier.value, 0) + 1
        self._total_routed += 1

        return tier, query_entities, reasoning

    def get_routing_stats(self) -> dict:
        """Stats about routing decisions."""
        return {
            'total_routed': self._total_routed,
            'tier_distribution': dict(self._tier_counts),
            'query_outcomes_tracked': len(self.query_outcomes),
            'entity_outcomes_tracked': len(self.entity_outcomes),
        }
