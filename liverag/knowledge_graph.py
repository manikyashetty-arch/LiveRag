"""
Entity knowledge graph + Personalized PageRank for LiveRAG's deep tier.

The deep tier used to expand multi-hop queries with a hand-tuned heuristic
("top-5 co-occurring entities where co_count >= 2, capped at 8 chunks"). That
is exactly the kind of static rule that misses real bridges and over-pulls
noise. This module replaces it with a principled, parameter-light walk:

  - Nodes are entities; edges are weighted by co-occurrence strength and by
    explicitly extracted relationships (which carry more signal than mere
    co-mention).
  - A Personalized PageRank restart distribution is seeded by the query's
    entities AND — crucially — by the promoted/hot EUU entities. So the
    instant tier's learned "what matters" set steers the deep tier's walk:
    the three tiers stop being three products and become one system.
  - The walk surfaces entities that are *graph-close* to the query even when
    they never co-occur in a single chunk (true multi-hop), then chunks are
    ranked by how much PPR mass their entities carry.

The graph is built lazily from the entity extractor's existing state (no
separate index, no full-corpus LLM pass) and rebuilt only when the corpus
changes — so it stays cheap and never goes stale.

PageRank is pure-Python power iteration over dict adjacency (graphs here are
entity-scale: hundreds to low-thousands of nodes), so the core stays
dependency-free; it uses numpy only if it is already present, purely for speed.
"""
import logging

logger = logging.getLogger(__name__)


class EntityGraph:
    """Lazy, incremental entity graph with Personalized PageRank."""

    def __init__(self, cooccurrence_weight: float = 1.0,
                 relationship_weight: float = 2.0):
        # Relationships are stronger evidence of a real link than co-mention.
        self.cooccurrence_weight = cooccurrence_weight
        self.relationship_weight = relationship_weight

        self._adjacency: dict[str, dict[str, float]] = {}
        self._dirty = True

    # ─── BUILD ────────────────────────────────────────────────────────────────

    def mark_dirty(self):
        """Flag the graph for rebuild on next use (called when the corpus changes)."""
        self._dirty = True

    def build_from_extractor(self, extractor):
        """
        (Re)build adjacency from the extractor's co-occurrence and relationship
        state. Idempotent and cheap; skipped when not dirty.
        """
        if not self._dirty:
            return

        adjacency: dict[str, dict[str, float]] = {}

        def _add_edge(a: str, b: str, w: float):
            if a == b:
                return
            adjacency.setdefault(a, {})
            adjacency[a][b] = adjacency[a].get(b, 0.0) + w

        # Co-occurrence edges: entities sharing a chunk are linked, weighted by
        # how many chunks they share.
        for _chunk_id, ents in getattr(extractor, "_chunk_entity_map", {}).items():
            ents = [e for e in ents if e]
            for i, a in enumerate(ents):
                for b in ents[i + 1:]:
                    _add_edge(a, b, self.cooccurrence_weight)
                    _add_edge(b, a, self.cooccurrence_weight)

        # Relationship edges: explicit (subject, relation, object) triples.
        for rel in getattr(extractor, "relationships", []):
            if len(rel) >= 3 and rel[0] and rel[2]:
                _add_edge(rel[0], rel[2], self.relationship_weight)
                _add_edge(rel[2], rel[0], self.relationship_weight)

        self._adjacency = adjacency
        self._dirty = False

    @property
    def node_count(self) -> int:
        return len(self._adjacency)

    def neighbors(self, entity: str) -> dict[str, float]:
        return self._adjacency.get(entity, {})

    # ─── PERSONALIZED PAGERANK ──────────────────────────────────────────────────

    def personalized_pagerank(
        self,
        seeds: dict[str, float],
        alpha: float = 0.85,
        max_iter: int = 50,
        tol: float = 1e-6,
    ) -> dict[str, float]:
        """
        Personalized PageRank with restart distribution `seeds`.

        Args:
            seeds: entity -> restart weight (need not be normalized; entities
                   absent from the graph are dropped). Hot/anchor entities can
                   be folded in here with smaller weights.
            alpha: damping (teleport-back probability is 1-alpha).
            max_iter / tol: power-iteration controls.

        Returns:
            entity -> stationary score (sums to ~1 over reachable nodes).
            Empty dict when the graph or seeds are empty.
        """
        if not self._adjacency:
            return {}

        nodes = list(self._adjacency.keys())
        # Restrict seeds to known nodes and normalize.
        seed_vec = {n: max(0.0, float(seeds.get(n, 0.0))) for n in nodes}
        seed_total = sum(seed_vec.values())
        if seed_total <= 0:
            # No seed overlaps the graph — uniform restart (plain PageRank).
            uniform = 1.0 / len(nodes)
            seed_vec = {n: uniform for n in nodes}
            seed_total = 1.0
        else:
            seed_vec = {n: w / seed_total for n, w in seed_vec.items()}

        # Pre-normalize outgoing edge weights into transition probabilities.
        out_total = {n: sum(self._adjacency[n].values()) for n in nodes}

        rank = dict(seed_vec)
        for _ in range(max_iter):
            nxt = {n: (1.0 - alpha) * seed_vec[n] for n in nodes}
            dangling_mass = 0.0
            for n in nodes:
                score = rank[n]
                if score == 0.0:
                    continue
                tot = out_total[n]
                if tot <= 0:
                    # Dangling node: redistribute via the teleport (seed) vector.
                    dangling_mass += score
                    continue
                share = alpha * score
                for nbr, w in self._adjacency[n].items():
                    nxt[nbr] = nxt.get(nbr, 0.0) + share * (w / tot)
            if dangling_mass:
                for n in nodes:
                    nxt[n] += alpha * dangling_mass * seed_vec[n]

            # Convergence check (L1).
            delta = sum(abs(nxt[n] - rank[n]) for n in nodes)
            rank = nxt
            if delta < tol:
                break

        return rank

    # ─── CHUNK RANKING ──────────────────────────────────────────────────────────

    def rank_chunks(
        self,
        entity_scores: dict[str, float],
        extractor,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        """
        Score chunks by the PPR mass of the entities they contain.

        A chunk's score is the sum of its entities' PPR scores — chunks dense
        in highly-ranked (query-proximal) entities float to the top. This is
        the graph-native analogue of "passages about the things that matter to
        this query".

        Returns (chunk_id, score) sorted desc, top_k.
        """
        if not entity_scores:
            return []
        chunk_scores: dict[int, float] = {}
        for entity, score in entity_scores.items():
            if score <= 0:
                continue
            for chunk_id in extractor.entity_doc_map.get(entity, ()):  # set of ids
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + score
        ranked = sorted(chunk_scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]
