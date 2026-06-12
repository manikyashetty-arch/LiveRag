"""
RAPTOR-style baseline: Recursive Abstractive Processing for Tree-Organized Retrieval.

Faithful reimplementation of RAPTOR's CORE RETRIEVAL MECHANISM (Sarthi et al., 2024)
for the controlled arch_compare harness — NOT the official package.

The published idea:
  1. Embed the leaf chunks.
  2. Cluster the embeddings (RAPTOR uses soft GMM clustering with UMAP; we use a
     dependency-light cosine k-means with k ≈ ceil(n/3), which captures the same
     "group semantically similar chunks" behaviour on a tiny per-question corpus).
  3. For each cluster, LLM-summarize the member texts into ONE abstractive summary
     node. Embed that summary.
  4. Recurse on the summary nodes (one or two levels) until few nodes remain,
     forming a tree of progressively more abstract summaries.
  5. COLLAPSED-TREE RETRIEVAL: at query time, flatten the whole tree (leaves +
     every summary node) into one pool, score all nodes by cosine to the query,
     take the top nodes, and EXPAND any summary-node hit to its underlying LEAF
     chunk ids. Return up to k unique real chunk indices, best-first.

Cost is bounded: at most (#clusters) summary LLM calls per level at index time,
each on length-capped text, and the summaries are cached on the node. With no
LLM available the summary node is built by concatenating/truncating its cluster's
text, so retrieval still works end-to-end.
"""
from __future__ import annotations

# Bounds — keep index-time LLM cost and recursion shallow for the small corpus.
_MAX_LEVELS = 2            # recurse at most twice above the leaves
_MIN_NODES_TO_CLUSTER = 4  # stop recursing once a level has <= 3 nodes
_MAX_KMEANS_ITERS = 25
_SUMMARY_CHAR_CAP = 1600   # cap text fed to one summary call
_SUMMARY_MAX_TOKENS = 220


_SUMMARY_SYSTEM_PROMPT = (
    "You are a precise summarization engine. Given several related passages, "
    "write ONE concise, information-dense summary that preserves the key named "
    "entities, facts, numbers, and relationships across the passages. "
    "Do not add information that is not present. Return only the summary text."
)


class _Node:
    """A tree node: either a leaf (wraps one rag.chunk) or a summary."""

    __slots__ = ("text", "embedding", "leaves", "is_leaf")

    def __init__(self, text, embedding, leaves, is_leaf):
        self.text = text
        self.embedding = embedding          # 1-D normalized np vector (or None)
        self.leaves = leaves                # set[int] of underlying leaf chunk ids
        self.is_leaf = is_leaf


class Raptor:
    name = "RAPTOR-style (recursive summary tree)"

    def __init__(self):
        self._nodes: list[_Node] = []       # leaves + summary nodes (collapsed tree)
        self._embed_fn = None

    # ─── INDEX ────────────────────────────────────────────────────────────────

    def index(self, rag, contexts):
        import numpy as np
        from benchmarks.arch_compare import embed_fn_for

        self._nodes = []
        self._embed_fn = embed_fn_for(rag)

        # Valid (non-tombstoned) leaf chunk ids.
        leaf_ids = [i for i, c in enumerate(rag.chunks) if c.text and c.text.strip()]
        if not leaf_ids:
            return

        leaf_texts = [rag.chunks[i].text for i in leaf_ids]
        leaf_embs = self._embed(rag, leaf_texts, is_query=False)  # may be None

        # Leaf nodes (always present — these are what retrieval ultimately returns).
        leaf_nodes = []
        for pos, cid in enumerate(leaf_ids):
            emb = leaf_embs[pos] if leaf_embs is not None else None
            n = _Node(rag.chunks[cid].text, emb, {cid}, is_leaf=True)
            leaf_nodes.append(n)
        self._nodes.extend(leaf_nodes)

        # Without embeddings we cannot cluster meaningfully; the leaf nodes alone
        # still give a correct (if un-summarized) collapsed tree.
        if leaf_embs is None or len(leaf_nodes) <= 3:
            return

        # Build summary levels by recursive clustering over node embeddings.
        current = leaf_nodes
        for _level in range(_MAX_LEVELS):
            if len(current) < _MIN_NODES_TO_CLUSTER:
                break
            summaries = self._build_level(rag, current, np)
            if not summaries or len(summaries) >= len(current):
                # No real abstraction happened (e.g. every node its own cluster).
                break
            self._nodes.extend(summaries)
            current = summaries

    def _build_level(self, rag, nodes, np):
        """Cluster `nodes` and produce one summary node per cluster."""
        embs = np.vstack([n.embedding for n in nodes])
        n = len(nodes)
        k = max(1, -(-n // 3))   # ceil(n/3)
        if k >= n:
            return []
        labels = self._cosine_kmeans(embs, k, np)

        summaries = []
        for cluster in range(k):
            members = [nodes[i] for i in range(n) if labels[i] == cluster]
            if not members:
                continue
            if len(members) == 1:
                # Singleton: promoting it adds no abstraction — skip so the leaf
                # still represents this region via the collapsed pool.
                continue
            leaves = set()
            for m in members:
                leaves |= m.leaves
            summary_text = self._summarize(rag, [m.text for m in members])
            summary_emb = self._embed(rag, [summary_text], is_query=False)
            emb_vec = summary_emb[0] if summary_emb is not None else None
            summaries.append(_Node(summary_text, emb_vec, leaves, is_leaf=False))
        return summaries

    # ─── CLUSTERING (cosine k-means, numpy only) ───────────────────────────────

    def _cosine_kmeans(self, embs, k, np):
        """
        K-means on L2-normalized vectors (cosine == dot product). Deterministic
        k-means++-style seeding for stable, reproducible clusters across the
        many questions in the harness.
        """
        n = embs.shape[0]
        # Normalize (sbert vectors are already unit-norm, but be safe).
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X = embs / norms

        rng = np.random.RandomState(0)
        # k-means++ seeding using cosine distance (= 1 - dot for unit vectors).
        first = 0
        centers_idx = [first]
        closest = 1.0 - X @ X[first]
        for _ in range(1, k):
            closest = np.maximum(closest, 0.0)
            total = closest.sum()
            if total <= 0:
                # All remaining points coincide — pad with arbitrary distinct idx.
                remaining = [i for i in range(n) if i not in centers_idx]
                if not remaining:
                    break
                nxt = remaining[0]
            else:
                probs = closest / total
                nxt = int(rng.choice(n, p=probs))
            centers_idx.append(nxt)
            d = 1.0 - X @ X[nxt]
            closest = np.minimum(closest, d)
        centers = X[centers_idx].copy()

        labels = np.zeros(n, dtype=int)
        for _ in range(_MAX_KMEANS_ITERS):
            sims = X @ centers.T                     # (n, k) cosine similarities
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels) and _ > 0:
                labels = new_labels
                break
            labels = new_labels
            for c in range(len(centers)):
                members = X[labels == c]
                if len(members) == 0:
                    continue
                mean = members.mean(axis=0)
                nm = np.linalg.norm(mean)
                if nm > 0:
                    centers[c] = mean / nm
        return labels

    # ─── SUMMARIZATION ──────────────────────────────────────────────────────────

    def _summarize(self, rag, texts):
        """One bounded LLM summary per cluster; concat/truncate fallback if no LLM."""
        joined = "\n\n".join(t.strip() for t in texts if t and t.strip())
        if len(joined) > _SUMMARY_CHAR_CAP:
            joined = joined[:_SUMMARY_CHAR_CAP]

        if not getattr(rag, "llm_enabled", False):
            return self._fallback_summary(texts)

        user_prompt = (
            "Summarize the following related passages into one concise, "
            "fact-preserving paragraph.\n\nPassages:\n" + joined
        )
        try:
            out = rag._llm_call(
                _SUMMARY_SYSTEM_PROMPT, user_prompt,
                max_tokens=_SUMMARY_MAX_TOKENS, temperature=0.0,
            )
            out = (out or "").strip()
            return out if out else self._fallback_summary(texts)
        except Exception:  # noqa: BLE001 — LLM may raise / be slow; degrade gracefully
            return self._fallback_summary(texts)

    @staticmethod
    def _fallback_summary(texts):
        """No-LLM summary: lead-biased concatenation of cluster text, truncated."""
        parts = []
        budget = _SUMMARY_CHAR_CAP
        for t in texts:
            t = (t or "").strip()
            if not t:
                continue
            take = t[: max(0, budget)]
            parts.append(take)
            budget -= len(take)
            if budget <= 0:
                break
        return " ".join(parts)

    # ─── EMBEDDING HELPER ─────────────────────────────────────────────────────

    def _embed(self, rag, texts, is_query):
        """Encode via the harness embed_fn; None when no embedding backend."""
        if self._embed_fn is None:
            return None
        try:
            mat = self._embed_fn(texts)
        except Exception:  # noqa: BLE001
            return None
        if mat is None:
            return None
        import numpy as np
        mat = np.asarray(mat, dtype=float)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        return mat

    # ─── RETRIEVE (collapsed-tree) ────────────────────────────────────────────

    def retrieve(self, rag, query, k):
        if k <= 0 or not self._nodes:
            return self._dense_fallback(rag, query, k)

        import numpy as np

        q = self._embed(rag, [query], is_query=True)
        scored_nodes = [n for n in self._nodes if n.embedding is not None]
        if q is None or not scored_nodes:
            return self._dense_fallback(rag, query, k)

        qv = q[0]
        nq = np.linalg.norm(qv)
        if nq > 0:
            qv = qv / nq

        mat = np.vstack([n.embedding for n in scored_nodes])
        mnorms = np.linalg.norm(mat, axis=1, keepdims=True)
        mnorms[mnorms == 0] = 1.0
        mat = mat / mnorms
        sims = mat @ qv                                   # cosine similarity

        order = np.argsort(sims)[::-1]                    # best-first

        # Walk nodes best-first; expand each (summary -> its leaves) and collect
        # unique, valid, non-tombstoned leaf chunk ids until we have k.
        ids: list[int] = []
        seen: set[int] = set()
        for j in order:
            node = scored_nodes[int(j)]
            for cid in self._sorted_leaves(node, sims, scored_nodes, rag, qv, mat):
                if cid in seen:
                    continue
                if 0 <= cid < len(rag.chunks) and rag.chunks[cid].text:
                    seen.add(cid)
                    ids.append(cid)
                    if len(ids) >= k:
                        return ids

        if len(ids) < k:
            for cid in self._dense_fallback(rag, query, k):
                if cid not in seen:
                    seen.add(cid)
                    ids.append(cid)
                    if len(ids) >= k:
                        break
        return ids[:k]

    @staticmethod
    def _sorted_leaves(node, sims, scored_nodes, rag, qv, mat):
        """
        Order a node's leaf ids best-first. A leaf node yields its single id.
        A summary node yields its underlying leaves ordered by each leaf's own
        cosine to the query (so the most relevant member surfaces first).
        """
        if node.is_leaf or len(node.leaves) == 1:
            return list(node.leaves)
        import numpy as np
        leaf_list = list(node.leaves)
        # Score each leaf chunk directly against the query for stable ordering.
        try:
            from benchmarks.arch_compare import embed_fn_for
            ef = embed_fn_for(rag)
            if ef is not None:
                texts = [rag.chunks[c].text for c in leaf_list]
                lm = np.asarray(ef(texts), dtype=float)
                ln = np.linalg.norm(lm, axis=1, keepdims=True)
                ln[ln == 0] = 1.0
                lm = lm / ln
                lsims = lm @ qv
                leaf_list = [leaf_list[i] for i in np.argsort(lsims)[::-1]]
        except Exception:  # noqa: BLE001
            pass
        return leaf_list

    # ─── FALLBACK ────────────────────────────────────────────────────────────

    @staticmethod
    def _dense_fallback(rag, query, k):
        """Plain dense top-k over the live vector store (always valid ids)."""
        if k <= 0:
            return []
        out = []
        try:
            for i, _ in rag.vector_store.search(query, top_k=max(k, 1) * 2):
                if 0 <= i < len(rag.chunks) and rag.chunks[i].text:
                    out.append(i)
                    if len(out) >= k:
                        break
        except Exception:  # noqa: BLE001
            pass
        return out
