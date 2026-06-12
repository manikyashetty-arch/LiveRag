"""
PageIndex-style retrieval: VECTORLESS, reasoning-based tree navigation.

Faithful reimplementation of PageIndex's CORE RETRIEVAL MECHANISM for the
controlled arch_compare harness. PageIndex's thesis is that retrieval should be
*reasoning over a document tree*, not embedding similarity: you build a
hierarchical "table of contents" tree over the corpus, give each node a short
title/summary, and then have an LLM NAVIGATE the tree — at each level it reads
the child nodes' titles and SELECTS which to descend into — until it reaches
the leaf chunks. There is deliberately NO embedding/vector step in the
retrieval path (that is the whole point of PageIndex).

What we implement here:

  index():
    Build a shallow tree. Chunks are grouped by `doc_id` into per-document
    nodes (the natural document boundary). A document with many chunks is split
    into a few contiguous sub-nodes so the tree has real branching to reason
    over. Each node gets ONE short title/summary — a single bounded LLM call per
    node (cached), or a cheap first-sentence heuristic when no LLM is present.
    We keep node->children and node->leaf-chunk-id maps.

  retrieve(query, k):
    Starting at the root, present the LLM with the current level's child nodes
    (id + title/summary) and ask it to return a JSON list of the node indices
    worth descending into. Descend level by level until leaf (chunk) nodes are
    reached; collect those chunks. Navigation is bounded to a small number of
    LLM calls per query (<= MAX_NAV_CALLS) and a small depth. The LLM's JSON
    selection is parsed robustly (fences stripped, array located); on parse
    failure we keep all children at that level (breadth-first widening).

  No-LLM fallback:
    When rag.llm_enabled is False there is no reasoning engine, so retrieve()
    falls back to BM25 over the chunk texts (lexical) so it still returns
    sensible ids. This fallback is NOT the PageIndex mechanism — it is the
    honest no-API-key degradation path.

Return: up to k unique, real (non-tombstoned) chunk ids, best-first.
"""
from __future__ import annotations

import json
import re

# ─── Tunables (bounded so this scales over many benchmark questions) ──────────

_MAX_CHUNKS_PER_LEAF = 1     # leaf nodes wrap a single chunk (true TOC leaf)
_MAX_SUBNODES_PER_DOC = 4    # split a long doc into at most this many sub-nodes
_MAX_NAV_CALLS = 3           # hard cap on navigation LLM calls per query
_MAX_DEPTH = 3               # hard cap on tree-descent levels per query
_SUMMARY_MAX_TOKENS = 40     # node title/summary generation budget
_NAV_MAX_TOKENS = 80         # navigation selection budget
_SUMMARY_CHARS = 600         # chars of node text shown to the summariser


_SUMMARY_SYSTEM = (
    "You write a concise descriptive title (<= 12 words) for a passage so a "
    "reader can tell from the title alone what topics/entities it covers. "
    "Return ONLY the title text, no quotes, no preamble."
)

_NAV_SYSTEM = (
    "You navigate a document tree to find passages that answer a question. "
    "You are given a question and a numbered list of candidate sections with "
    "short descriptions. Choose the section numbers most likely to contain the "
    "answer (you may choose several). Reply with ONLY a JSON array of integers, "
    "e.g. [0, 2]. No other text."
)


class _Node:
    """A tree node. Internal nodes have children; leaf nodes carry chunk ids."""
    __slots__ = ("title", "children", "chunk_ids", "text_sample")

    def __init__(self):
        self.title = ""
        self.children: list[_Node] = []
        self.chunk_ids: list[int] = []      # populated only on leaves
        self.text_sample = ""               # representative text (for summary/heuristic)

    @property
    def is_leaf(self) -> bool:
        return not self.children


class PageIndexNav:
    name = "PageIndex-style (LLM tree navigation)"

    def __init__(self):
        self._root: _Node | None = None
        self._summary_cache: dict[str, str] = {}

    # ─── INDEX: build the document tree + node titles ─────────────────────────

    def index(self, rag, contexts):
        self._root = self._build_tree(rag)
        self._title_nodes(rag, self._root)

    def _build_tree(self, rag) -> _Node:
        """Group live chunks by doc_id; split long docs into contiguous sub-nodes."""
        # Preserve corpus order; collect live (non-tombstoned) chunks per doc.
        by_doc: dict[str, list[int]] = {}
        order: list[str] = []
        for i, ch in enumerate(rag.chunks):
            if not getattr(ch, "text", ""):
                continue
            did = getattr(ch, "doc_id", None) or "doc"
            if did not in by_doc:
                by_doc[did] = []
                order.append(did)
            by_doc[did].append(i)

        root = _Node()
        root.title = "root"

        for did in order:
            ids = by_doc[did]
            doc_node = _Node()
            doc_node.title = self._doc_title(did)
            doc_node.text_sample = self._sample_text(rag, ids)

            # Build leaf nodes. If a doc has many chunks, group them into a few
            # contiguous sub-nodes so the tree branches; otherwise one leaf per
            # chunk directly under the doc node.
            if len(ids) > _MAX_SUBNODES_PER_DOC:
                groups = self._contiguous_groups(ids, _MAX_SUBNODES_PER_DOC)
                for grp in groups:
                    sub = _Node()
                    sub.text_sample = self._sample_text(rag, grp)
                    for cid in grp:
                        leaf = _Node()
                        leaf.chunk_ids = [cid]
                        leaf.text_sample = self._chunk_text(rag, cid)
                        sub.children.append(leaf)
                    doc_node.children.append(sub)
            else:
                for cid in ids:
                    leaf = _Node()
                    leaf.chunk_ids = [cid]
                    leaf.text_sample = self._chunk_text(rag, cid)
                    doc_node.children.append(leaf)

            root.children.append(doc_node)

        return root

    @staticmethod
    def _contiguous_groups(ids: list[int], n_groups: int) -> list[list[int]]:
        """Split an ordered id list into <= n_groups contiguous chunks."""
        n = len(ids)
        n_groups = max(1, min(n_groups, n))
        size = (n + n_groups - 1) // n_groups
        return [ids[i:i + size] for i in range(0, n, size)]

    @staticmethod
    def _doc_title(doc_id: str) -> str:
        """Recover a readable title from the _safe_id('Title', j) doc id."""
        base = re.sub(r"__\d+$", "", doc_id or "")
        return base.replace("_", " ").strip() or (doc_id or "document")

    @staticmethod
    def _chunk_text(rag, cid: int) -> str:
        if 0 <= cid < len(rag.chunks):
            return rag.chunks[cid].text or ""
        return ""

    def _sample_text(self, rag, ids: list[int]) -> str:
        """A bounded text sample for an internal node (first chunk(s) joined)."""
        parts = []
        total = 0
        for cid in ids:
            t = self._chunk_text(rag, cid)
            if not t:
                continue
            parts.append(t)
            total += len(t)
            if total >= _SUMMARY_CHARS:
                break
        return " ".join(parts)[:_SUMMARY_CHARS]

    def _title_nodes(self, rag, root: _Node):
        """Assign a title/summary to every node (1 bounded LLM call each, cached)."""
        # Collect internal nodes that need a descriptive title (root excluded;
        # leaves use their own chunk text directly during navigation, but we
        # still give them a short heuristic title for the prompt).
        for node in self._iter_nodes(root):
            if node is root:
                continue
            if node.is_leaf:
                # Leaves: cheap heuristic title only (avoid 1 LLM call per chunk).
                node.title = self._heuristic_title(node.text_sample, node.title)
            else:
                # Internal nodes (docs / sub-nodes): one bounded LLM summary,
                # falling back to heuristic. Document nodes already have a real
                # title from the doc_id, so only summarise when we lack one.
                base = node.title
                summary = self._summarize(rag, node.text_sample)
                if summary:
                    node.title = (f"{base}: {summary}" if base and base not in summary
                                  else summary)
                else:
                    node.title = self._heuristic_title(node.text_sample, base)

    def _iter_nodes(self, node: _Node):
        yield node
        for c in node.children:
            yield from self._iter_nodes(c)

    @staticmethod
    def _heuristic_title(text: str, fallback: str = "") -> str:
        if not text:
            return fallback or "section"
        # First sentence, capped.
        m = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)
        first = (m[0] if m else text).strip()
        first = re.sub(r"\s+", " ", first)[:160]
        if fallback and fallback.lower() not in first.lower():
            return f"{fallback}: {first}"
        return first or (fallback or "section")

    def _summarize(self, rag, text: str) -> str:
        """One bounded, cached LLM title call. Returns '' on no-LLM or failure."""
        if not text or not getattr(rag, "llm_enabled", False):
            return ""
        key = text[:_SUMMARY_CHARS]
        if key in self._summary_cache:
            return self._summary_cache[key]
        out = ""
        try:
            raw = rag._llm_call(
                _SUMMARY_SYSTEM,
                f"Passage:\n{key}\n\nTitle:",
                max_tokens=_SUMMARY_MAX_TOKENS,
                temperature=0.0,
            )
            out = re.sub(r"\s+", " ", (raw or "").strip().strip('"').strip())[:160]
        except Exception:
            out = ""
        self._summary_cache[key] = out
        return out

    # ─── RETRIEVE: LLM navigation down the tree (vectorless) ──────────────────

    def retrieve(self, rag, query, k):
        if self._root is None:
            self._root = self._build_tree(rag)
            self._title_nodes(rag, self._root)

        # No reasoning engine → honest lexical fallback (NOT the PageIndex path).
        if not getattr(rag, "llm_enabled", False):
            return self._bm25_fallback(rag, query, k)

        nav_calls = [0]  # mutable budget shared across the descent
        # frontier: list of nodes currently under consideration (level by level)
        frontier = list(self._root.children)
        if not frontier:
            return self._bm25_fallback(rag, query, k)

        selected_leaves: list[_Node] = []
        depth = 0
        while frontier and depth < _MAX_DEPTH:
            leaves = [n for n in frontier if n.is_leaf]
            internals = [n for n in frontier if not n.is_leaf]
            selected_leaves.extend(leaves)

            if not internals:
                break

            # Ask the LLM which internal nodes to descend into.
            chosen = self._navigate(rag, query, internals, nav_calls)
            if not chosen:
                # Parse failure / budget exhausted → widen (keep all internals).
                chosen = internals

            # Next frontier = children of the chosen internal nodes.
            nxt: list[_Node] = []
            for node in chosen:
                nxt.extend(node.children)
            frontier = nxt
            depth += 1

            # Budget exhausted: stop descending, but the remaining frontier's
            # leaves are still valuable — fold them in below.
            if nav_calls[0] >= _MAX_NAV_CALLS:
                selected_leaves.extend(n for n in frontier if n.is_leaf)
                # Flatten any remaining internal frontier to their leaves too.
                pending = [n for n in frontier if not n.is_leaf]
                while pending:
                    nd = pending.pop()
                    for c in nd.children:
                        (selected_leaves.append(c) if c.is_leaf
                         else pending.append(c))
                break

        # Collect chunk ids best-first (navigation/order preserved), dedup.
        ids = self._collect_ids(rag, selected_leaves, k)
        if ids:
            return ids
        # Navigation yielded nothing usable → lexical safety net.
        return self._bm25_fallback(rag, query, k)

    def _navigate(self, rag, query, internals: list[_Node], nav_calls: list[int]):
        """One bounded navigation call: pick which internal nodes to descend."""
        if nav_calls[0] >= _MAX_NAV_CALLS:
            return internals  # out of budget → keep all (breadth-first widen)

        listing = "\n".join(
            f"[{i}] {self._clip(n.title, 200)}" for i, n in enumerate(internals)
        )
        user = (
            f"Question: {query}\n\n"
            f"Sections:\n{listing}\n\n"
            f"Return a JSON array of the section numbers (0-based) most likely "
            f"to contain the answer."
        )
        nav_calls[0] += 1
        try:
            raw = rag._llm_call(
                _NAV_SYSTEM, user,
                max_tokens=_NAV_MAX_TOKENS, temperature=0.0,
            )
        except Exception:
            return internals  # LLM failure → widen rather than drop everything

        picks = self._parse_indices(raw, len(internals))
        if not picks:
            return internals
        return [internals[i] for i in picks]

    # ─── Parsing / collection helpers ─────────────────────────────────────────

    @staticmethod
    def _parse_indices(raw: str, n: int) -> list[int]:
        """Robustly extract a JSON array of 0-based indices from an LLM reply."""
        if not raw:
            return []
        s = raw.strip()
        # Strip markdown fences.
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
            s = re.sub(r"\n?```$", "", s).strip()
        out: list[int] = []
        # Locate the first JSON array.
        lb, rb = s.find("["), s.rfind("]")
        if lb != -1 and rb != -1 and rb > lb:
            frag = s[lb:rb + 1]
            try:
                arr = json.loads(frag)
                if isinstance(arr, list):
                    for v in arr:
                        try:
                            iv = int(v)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= iv < n and iv not in out:
                            out.append(iv)
            except Exception:
                out = []
        if not out:
            # Last resort: scrape any integers in range from the raw text.
            for tok in re.findall(r"-?\d+", s):
                iv = int(tok)
                if 0 <= iv < n and iv not in out:
                    out.append(iv)
        return out

    def _collect_ids(self, rag, leaves: list[_Node], k: int) -> list[int]:
        ids: list[int] = []
        seen: set[int] = set()
        for leaf in leaves:
            for cid in leaf.chunk_ids:
                if cid in seen:
                    continue
                if 0 <= cid < len(rag.chunks) and rag.chunks[cid].text:
                    seen.add(cid)
                    ids.append(cid)
                    if len(ids) >= k:
                        return ids
        return ids

    @staticmethod
    def _clip(text: str, n: int) -> str:
        text = re.sub(r"\s+", " ", (text or "").strip())
        return text if len(text) <= n else text[:n - 1] + "…"

    # ─── No-LLM lexical fallback ──────────────────────────────────────────────

    def _bm25_fallback(self, rag, query, k):
        ids: list[int] = []
        seen: set[int] = set()
        try:
            hits = rag.bm25.search(query, top_k=max(k * 3, k))
        except Exception:
            hits = []
        for idx, _ in hits:
            if idx in seen:
                continue
            if 0 <= idx < len(rag.chunks) and rag.chunks[idx].text:
                seen.add(idx)
                ids.append(idx)
                if len(ids) >= k:
                    return ids
        # If BM25 under-fills (e.g. no lexical overlap), pad with corpus order.
        if len(ids) < k:
            for i, ch in enumerate(rag.chunks):
                if i in seen or not getattr(ch, "text", ""):
                    continue
                ids.append(i)
                if len(ids) >= k:
                    break
        return ids
