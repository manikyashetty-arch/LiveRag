"""
Semantic answer cache for LiveRAG.

Hot, verified answers are served O(1) without re-running retrieval or the
LLM. Lookup is two-stage: exact normalized-signature match first, then an
optional semantic match (brute-force cosine over cached query embeddings)
when an embed_fn is provided. Entries expire after a TTL, are evicted LRU
at capacity, and can be invalidated by entity when the underlying
documents change.

The cache itself applies no quality gating — call sites decide what is
good enough to cache (e.g. only VERIFIED answers above a confidence bar).
No persistence in v1; the cache is in-memory only.
"""
import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# ─── CACHE ────────────────────────────────────────────────────────────────────


class AnswerCache:
    """Thread-safe LRU + TTL answer cache with optional semantic matching."""

    def __init__(
        self,
        max_entries: int = 500,
        similarity_threshold: float = 0.97,
        ttl_seconds: float = 24 * 3600,
        embed_fn: Optional[Callable[[list], object]] = None,
        clock: Optional[Callable[[], float]] = None,
    ):
        """
        Args:
            max_entries: LRU capacity; least-recently-used entries are
                evicted beyond this.
            similarity_threshold: Minimum cosine similarity for a semantic
                match (only used when embed_fn is set).
            ttl_seconds: Entries older than this are evicted on access.
            embed_fn: Optional callable(list[str]) -> matrix of embeddings
                (e.g. sbert encode). When None, only exact
                normalized-signature matching is used.
            clock: Optional callable returning epoch seconds (defaults to
                time.time). Injectable for testing TTL behavior.
        """
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.embed_fn = embed_fn
        self._clock = clock if clock is not None else time.time

        self._lock = threading.Lock()
        # signature -> entry dict, ordered oldest-used -> newest-used
        self._entries: 'OrderedDict[str, dict]' = OrderedDict()
        # signature -> unit-norm embedding (only when embed_fn is set)
        self._embeddings: dict = {}

        # Counters
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    # ─── NORMALIZATION ────────────────────────────────────────────────────────

    def normalize(self, query: str) -> str:
        """Lowercase, strip non-word chars, collapse whitespace."""
        text = query.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    # Interrogatives that change what's being ASKED even at near-identical
    # embeddings ("who founded X" vs "when was X founded" embed ~0.95 apart but
    # want different answers). Treated as required-matching slots.
    _WH_WORDS = ("who", "when", "where", "what", "which", "why", "how many",
                 "how much", "how", "whose", "whom")

    @staticmethod
    def _literal_slots(text: str) -> frozenset:
        """
        Query-specific literals that must match for two queries to be the same
        question: digit runs (years/amounts), quarters, month names, AND the
        interrogative type. Guards against semantic aliasing where
        '...revenue in 2021?' vs '...in 2022?' or 'who founded X' vs 'when was
        X founded' embed close but are factually distinct.
        """
        lowered = text.lower()
        slots = set(re.findall(r'\d+', lowered))
        for m in ('january', 'february', 'march', 'april', 'may', 'june',
                  'july', 'august', 'september', 'october', 'november',
                  'december', 'q1', 'q2', 'q3', 'q4'):
            if re.search(r'\b' + m + r'\b', lowered):
                slots.add(m)
        # Record the FIRST interrogative present (the primary question type).
        for wh in AnswerCache._WH_WORDS:
            if re.search(r'\b' + wh.replace(' ', r'\s+') + r'\b', lowered):
                slots.add("wh:" + wh.split()[0])
                break
        return frozenset(slots)

    # ─── LOOKUP ───────────────────────────────────────────────────────────────

    def get(self, query: str) -> Optional[dict]:
        """
        Look up a cached answer for the query.

        Tries an exact normalized-signature match first, then a semantic
        match (cosine >= similarity_threshold) when embed_fn is available.
        Expired entries are evicted on access. Increments per-entry and
        global hit counters on a hit.

        Returns:
            {'answer', 'sources', 'entities', 'confidence', 'cached_at',
             'hits', 'match': 'exact'|'semantic'} or None on a miss.
        """
        sig = self.normalize(query)

        with self._lock:
            self._evict_expired(self._clock())
            entry = self._entries.get(sig)
            if entry is not None:
                return self._record_hit(sig, entry, 'exact')

        if self.embed_fn is None:
            with self._lock:
                self._misses += 1
            return None

        # Embed outside the lock — embed_fn may be slow (e.g. sbert)
        query_vec = self._embed_one(sig)

        query_slots = self._literal_slots(query)
        with self._lock:
            if query_vec is not None:
                self._evict_expired(self._clock())
                best_sig = self._best_semantic_match(query_vec, query_slots)
                if best_sig is not None:
                    return self._record_hit(
                        best_sig, self._entries[best_sig], 'semantic'
                    )
            self._misses += 1
            return None

    # ─── STORAGE ──────────────────────────────────────────────────────────────

    def put(
        self,
        query: str,
        answer: str,
        sources: list,
        entities: list,
        confidence: float,
    ):
        """
        Store an answer unconditionally — quality gating is the call site's
        job. Evicts least-recently-used entries beyond max_entries.
        """
        sig = self.normalize(query)
        # Embed outside the lock; gracefully degrades to exact-only on failure
        vec = self._embed_one(sig) if self.embed_fn is not None else None

        entry = {
            'query': query,
            'answer': answer,
            'sources': list(sources),
            'entities': list(entities),
            'confidence': float(confidence),
            'cached_at': self._clock(),
            'hits': 0,
            'slots': self._literal_slots(query),
        }

        with self._lock:
            if sig in self._entries:
                del self._entries[sig]
            self._entries[sig] = entry
            if vec is not None:
                self._embeddings[sig] = vec
            else:
                self._embeddings.pop(sig, None)

            # LRU eviction
            while len(self._entries) > self.max_entries:
                old_sig, _ = self._entries.popitem(last=False)
                self._embeddings.pop(old_sig, None)

    # ─── INVALIDATION ─────────────────────────────────────────────────────────

    def invalidate_entities(self, entities: set) -> int:
        """
        Drop every entry whose entities intersect the given set (called when
        the underlying documents change). Comparison is case-insensitive.

        Returns:
            Number of entries dropped.
        """
        targets = {str(e).casefold() for e in entities}
        with self._lock:
            doomed = [
                sig for sig, entry in self._entries.items()
                if targets & {str(e).casefold() for e in entry['entities']}
            ]
            for sig in doomed:
                del self._entries[sig]
                self._embeddings.pop(sig, None)
            self._invalidations += len(doomed)
            if doomed:
                logger.info(
                    "Invalidated %d cached answer(s) for entities: %s",
                    len(doomed), sorted(targets),
                )
            return len(doomed)

    def invalidate_sources(self, chunk_ids) -> int:
        """
        Drop every entry that cites any of the given source chunk ids. This
        catches stale answers that carry NO extracted entities (so
        invalidate_entities can never reach them) — the common case when
        retrieved chunks had no proper nouns, e.g. in extractive mode.

        Returns the number of entries dropped.
        """
        targets = {int(c) for c in chunk_ids}
        if not targets:
            return 0
        with self._lock:
            doomed = [
                sig for sig, entry in self._entries.items()
                if targets & {int(s) for s in entry.get('sources', [])}
            ]
            for sig in doomed:
                del self._entries[sig]
                self._embeddings.pop(sig, None)
            self._invalidations += len(doomed)
            if doomed:
                logger.info(
                    "Invalidated %d cached answer(s) citing changed chunks",
                    len(doomed),
                )
            return len(doomed)

    def clear(self):
        """Drop all entries (cumulative hit/miss counters are preserved)."""
        with self._lock:
            self._entries.clear()
            self._embeddings.clear()

    # ─── STATS ────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                'entries': len(self._entries),
                'hits': self._hits,
                'misses': self._misses,
                'hit_rate': (self._hits / total) if total else 0.0,
                'invalidations': self._invalidations,
            }

    # ─── INTERNALS (callers must hold self._lock unless noted) ───────────────

    def _evict_expired(self, now: float):
        """Evict every entry past its TTL."""
        expired = [
            sig for sig, entry in self._entries.items()
            if now - entry['cached_at'] >= self.ttl_seconds
        ]
        for sig in expired:
            del self._entries[sig]
            self._embeddings.pop(sig, None)
        if expired:
            logger.debug("Evicted %d expired cache entries", len(expired))

    def _record_hit(self, sig: str, entry: dict, match: str) -> dict:
        """Bump counters, refresh LRU position, and build the result dict."""
        entry['hits'] += 1
        self._hits += 1
        self._entries.move_to_end(sig)
        return {
            'answer': entry['answer'],
            'sources': entry['sources'],
            'entities': entry['entities'],
            'confidence': entry['confidence'],
            'cached_at': entry['cached_at'],
            'hits': entry['hits'],
            'match': match,
        }

    def _embed_one(self, text: str):
        """
        Embed a single normalized signature into a unit-norm vector.
        Returns None (degrading to exact-only matching) on any failure.
        Safe to call without the lock.
        """
        try:
            import numpy as np  # Lazy: only needed for semantic matching
            matrix = self.embed_fn([text])
            vec = np.asarray(matrix, dtype=np.float64).reshape(-1)
            norm = np.linalg.norm(vec)
            if norm == 0 or not np.isfinite(norm):
                return None
            return vec / norm
        except Exception as exc:
            logger.warning(
                "embed_fn failed (%s); falling back to exact matching", exc
            )
            return None

    def _best_semantic_match(self, query_vec, query_slots=frozenset()) -> Optional[str]:
        """
        Brute-force cosine search over cached embeddings, in descending
        similarity order, returning the first candidate whose literal slots
        (years/amounts/quarters) match the incoming query. A high cosine
        between '...in 2021?' and '...in 2022?' is rejected here.
        """
        if not self._embeddings:
            return None
        import numpy as np  # Lazy: only needed for semantic matching

        sigs = [sig for sig in self._embeddings if sig in self._entries]
        if not sigs:
            return None
        matrix = np.vstack([self._embeddings[sig] for sig in sigs])
        # All vectors are unit-norm, so the dot product is the cosine
        sims = matrix @ query_vec
        order = np.argsort(sims)[::-1]
        for idx in order:
            if sims[idx] < self.similarity_threshold:
                break
            sig = sigs[int(idx)]
            if self._entries[sig].get('slots', frozenset()) == query_slots:
                return sig
        return None
