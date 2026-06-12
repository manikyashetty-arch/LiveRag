"""
Faithful reimplementation of Microsoft GraphRAG *local search* — the core
retrieval mechanism, adapted to LiveRAG's per-question distractor setting.

WHY LOCAL SEARCH (and not global search)
-----------------------------------------
GraphRAG ships two query modes:

  * GLOBAL search — a map-reduce over LLM-written *community summaries*, meant
    for corpus-level "sensemaking" questions ("what are the main themes?").
  * LOCAL search — entity-centric: it starts from the entities mentioned in the
    user's question, walks out to their graph neighbours and the *community*
    they belong to, gathers the text units / relationships / claims attached to
    those entities, and ranks them against the question.

Factoid / multi-hop QA (HotpotQA, 2Wiki, MuSiQue) is exactly the entity-centric
regime local search was designed for, so this module implements LOCAL search
faithfully. Global community-summary map-reduce is deliberately NOT implemented
— it is out of scope for factoid QA and would be a per-question LLM map-reduce
that this harness explicitly forbids.

THE LOCAL-SEARCH PIPELINE (what the real system does, mapped to primitives here)
--------------------------------------------------------------------------------
  1. Map the query to graph entities.
       Real GraphRAG embeds the query and finds the nearest entity nodes; here
       we use LiveRAG's exact-match query-entity extractor (the same primitive
       the HippoRAG baseline uses) and back it with an embedding-based nearest-
       entity fallback so sparse/zero matches still seed the walk.
  2. Build the LOCAL context window around those seed entities:
       - the seed entities themselves,
       - their direct graph neighbours (1 hop on the entity graph),
       - the other members of each seed's COMMUNITY (precomputed connected
         components / dense neighbourhoods of the entity graph — this is the
         cheap analogue of GraphRAG's Leiden communities).
  3. Collect the candidate TEXT UNITS (chunks): every chunk that contains any
     entity in the local context window (via entity_doc_map), prioritised by
     how many in-context entities each chunk carries (GraphRAG ranks text units
     by the number of in-context entities referencing them). A dense top-k is
     mixed in as backfill so retrieval still works when entity extraction is
     sparse — exactly the failure mode local search guards against in practice.
  4. Rank the assembled candidate window against the query with the cross-
     encoder reranker and return the best-first chunk ids.

No global community-summary LLM map-reduce. The only optional LLM use is the
entity extraction that LiveRAG already performed at ingest time; retrieve()
itself issues NO LLM calls, so it stays cheap across many questions and degrades
gracefully when rag.llm_enabled is False.
"""
from __future__ import annotations


class GraphRAGLocal:
    name = "GraphRAG-local-style"

    # ─── INDEX ────────────────────────────────────────────────────────────────

    def index(self, rag, contexts):
        """Build the entity graph and precompute lightweight communities.

        Communities here = connected components of the (undirected) entity graph,
        with very large components split into denser neighbourhoods so a single
        sprawling component doesn't make every entity "local" to every other.
        This is the cheap, dependency-free analogue of GraphRAG's Leiden
        clustering; it never calls the LLM.
        """
        rag.knowledge_graph.build_from_extractor(rag.entity_extractor)
        self._adj = self._extract_adjacency(rag)
        self._community_of = self._build_communities(self._adj)

    @staticmethod
    def _extract_adjacency(rag):
        """Pull an undirected adjacency dict {entity: set(neighbours)}.

        Prefer the knowledge graph's adjacency (co-occurrence + relationship
        edges). Fall back to entity co-occurrence via the extractor's
        chunk->entities map if the graph exposes nothing usable.
        """
        adj: dict[str, set] = {}

        def link(a, b):
            if a == b:
                return
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

        kg = rag.knowledge_graph
        kg_adj = getattr(kg, "_adjacency", None)
        if isinstance(kg_adj, dict) and kg_adj:
            for a, nbrs in kg_adj.items():
                for b in nbrs:
                    link(a, b)
            return adj

        # Fallback: co-occurrence within chunks.
        chunk_ent = getattr(rag.entity_extractor, "_chunk_entity_map", {})
        for ents in chunk_ent.values():
            ents = [e for e in ents if e]
            for i, a in enumerate(ents):
                for b in ents[i + 1:]:
                    link(a, b)
        return adj

    @staticmethod
    def _build_communities(adj):
        """Assign each entity a community id via connected components, then
        sub-split components that are too large to be meaningfully 'local'.

        Returns {entity: community_id}. Cheap BFS; no external deps.
        """
        community_of: dict[str, int] = {}
        if not adj:
            return community_of

        # Connected components.
        comp_id = 0
        for start in adj:
            if start in community_of:
                continue
            # BFS over this component.
            stack = [start]
            community_of[start] = comp_id
            while stack:
                node = stack.pop()
                for nbr in adj.get(node, ()):
                    if nbr not in community_of:
                        community_of[nbr] = comp_id
                        stack.append(nbr)
            comp_id += 1

        # Split oversized components by local density so they stay useful as a
        # "local" neighbourhood. A component bigger than this is re-partitioned
        # greedily around high-degree hubs.
        MAX_COMMUNITY = 12
        sizes: dict[int, int] = {}
        for cid in community_of.values():
            sizes[cid] = sizes.get(cid, 0) + 1

        next_id = comp_id
        for cid, size in list(sizes.items()):
            if size <= MAX_COMMUNITY:
                continue
            members = [e for e, c in community_of.items() if c == cid]
            # Order by degree desc so hubs anchor sub-communities.
            members.sort(key=lambda e: len(adj.get(e, ())), reverse=True)
            assigned: dict[str, int] = {}
            for hub in members:
                if hub in assigned:
                    continue
                sub = next_id
                next_id += 1
                assigned[hub] = sub
                # Pull in still-unassigned direct neighbours, capped.
                room = MAX_COMMUNITY - 1
                for nbr in adj.get(hub, ()):
                    if room <= 0:
                        break
                    if nbr in members and nbr not in assigned:
                        assigned[nbr] = sub
                        room -= 1
            for e, sub in assigned.items():
                community_of[e] = sub
        return community_of

    # ─── RETRIEVE ───────────────────────────────────────────────────────────────

    def retrieve(self, rag, query, k):
        if k <= 0:
            return []
        n = len(rag.chunks)
        if n == 0:
            return []

        adj = getattr(self, "_adj", None)
        if adj is None:  # index() wasn't called — build lazily and cheaply.
            self.index(rag, None)
            adj = self._adj
        community_of = self._community_of

        # (1) Map query -> seed entities.
        known = set(rag.entity_extractor.entity_doc_map.keys())
        seeds = self._seed_entities(rag, query, known, adj)

        # (2) Build the local context window of entities:
        #     seeds + 1-hop neighbours + community co-members.
        local_entities = set(seeds)
        for e in seeds:
            local_entities.update(adj.get(e, ()))
        seed_communities = {community_of[e] for e in seeds if e in community_of}
        if seed_communities:
            for ent, cid in community_of.items():
                if cid in seed_communities:
                    local_entities.add(ent)

        # (3) Collect candidate text units (chunks). Score each chunk by how many
        #     in-context entities reference it (GraphRAG's text-unit ranking),
        #     then mix in a dense top-k as backfill for sparse-entity questions.
        edm = rag.entity_extractor.entity_doc_map
        chunk_entity_hits: dict[int, int] = {}
        for ent in local_entities:
            for cid in edm.get(ent, ()):
                if 0 <= cid < n and rag.chunks[cid].text:
                    chunk_entity_hits[cid] = chunk_entity_hits.get(cid, 0) + 1

        # Order graph candidates by in-context entity count (desc), tie-broken by id.
        graph_candidates = [
            cid for cid, _ in sorted(
                chunk_entity_hits.items(), key=lambda kv: (-kv[1], kv[0])
            )
        ]

        # Dense backfill — keeps recall up when the query maps to few/no entities.
        dense_pool = max(k * 3, 12)
        dense_candidates = [
            i for i, _ in rag.vector_store.search(query, top_k=dense_pool)
            if 0 <= i < n and rag.chunks[i].text
        ]

        # Assemble the candidate window (graph-first, dense backfill), dedup.
        cand_ids: list[int] = []
        seen = set()
        for cid in graph_candidates + dense_candidates:
            if cid not in seen:
                seen.add(cid)
                cand_ids.append(cid)

        # Lexical safety net so we never return an empty window.
        if not cand_ids:
            try:
                for i, _ in rag.bm25.search(query, top_k=max(k, 10)):
                    if 0 <= i < n and rag.chunks[i].text and i not in seen:
                        seen.add(i)
                        cand_ids.append(i)
            except Exception:
                pass
        if not cand_ids:
            cand_ids = [i for i in range(n) if rag.chunks[i].text][: max(k, 10)]
        if not cand_ids:
            return []

        # (4) Rank the local context window against the query.
        # Seed initial scores with the in-context entity count so the reranker's
        # original-score term reflects graph proximity (text units referenced by
        # more in-context entities start higher), as in GraphRAG local search.
        max_hits = max(chunk_entity_hits.values()) if chunk_entity_hits else 1
        candidates = [
            (
                cid,
                rag.chunks[cid].text,
                chunk_entity_hits.get(cid, 0) / max_hits if max_hits else 0.0,
            )
            for cid in cand_ids
        ]

        try:
            ranked = rag.reranker.rerank(query, candidates, top_k=k)
            ids = [cid for cid, _ in ranked if 0 <= cid < n and rag.chunks[cid].text]
        except Exception:
            ids = []

        if not ids:
            # Reranker unavailable/failed — fall back to the assembled order.
            ids = cand_ids[:k]

        return ids[:k]

    # ─── SEED ENTITY MAPPING ──────────────────────────────────────────────────

    @staticmethod
    def _seed_entities(rag, query, known, adj):
        """Map the query to seed entity nodes.

        Primary: LiveRAG's exact-match query-entity extractor (the same path the
        HippoRAG baseline uses). Fallback: embedding-based nearest entities so a
        zero-match query still seeds the local walk.
        """
        seeds: list[str] = []
        try:
            router = getattr(rag, "query_router", None)
            if router is not None and hasattr(router, "_extract_query_entities"):
                seeds = list(router._extract_query_entities(query, known))
        except Exception:
            seeds = []

        if not seeds:
            # Lightweight inline substring match against known entities.
            ql = query.lower()
            for ent in known:
                if len(ent) > 2 and ent.lower() in ql:
                    seeds.append(ent)

        if seeds:
            return [e for e in seeds if e in adj or e in known]

        # Embedding-based nearest-entity fallback (only when nothing matched).
        nearest = GraphRAGLocal._nearest_entities(rag, query, known, top=5)
        return nearest

    @staticmethod
    def _nearest_entities(rag, query, known, top=5):
        """Find entities whose name embeds closest to the query (best-effort)."""
        if not known:
            return []
        try:
            import numpy as np
        except Exception:
            return []
        vs = rag.vector_store
        if getattr(vs, "backend", None) != "sbert":
            return []
        try:
            ents = [e for e in known if e]
            if not ents:
                return []
            q = vs._encode([query], is_query=True)
            mat = vs._encode(ents, is_query=False)
            sims = (mat @ q.T).flatten()
            order = np.argsort(sims)[::-1][:top]
            return [ents[i] for i in order if sims[i] > 0]
        except Exception:
            return []
