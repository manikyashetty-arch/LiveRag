"""
Tests for the LiveRAG semantic answer cache.
Covers exact/normalized/semantic matching, TTL expiry (injected fake
clock), LRU eviction, entity invalidation, stats, and a thread-safety
smoke test.
"""
import threading

import numpy as np
import pytest

from liverag.answer_cache import AnswerCache

# ─── TEST HELPERS ─────────────────────────────────────────────────────────────


class FakeClock:
    """Injectable clock for deterministic TTL testing."""

    def __init__(self, start: float = 1_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float):
        self.now += seconds


_VOCAB = [
    'who', 'founded', 'acme', 'corp', 'when', 'was', 'created',
    'what', 'is', 'globex', 'revenue', 'the', 'of',
]


def fake_embed(texts: list) -> np.ndarray:
    """Deterministic bag-of-words embeddings over a tiny vocabulary."""
    rows = []
    for text in texts:
        tokens = text.lower().split()
        vec = np.array([float(tokens.count(w)) for w in _VOCAB])
        norm = np.linalg.norm(vec)
        rows.append(vec / norm if norm else vec)
    return np.vstack(rows)


def make_cache(**kwargs) -> AnswerCache:
    defaults = dict(max_entries=10, ttl_seconds=3600.0)
    defaults.update(kwargs)
    return AnswerCache(**defaults)


def put_simple(cache: AnswerCache, query: str, answer: str = 'an answer',
               entities=('Acme Corp',)):
    cache.put(query, answer, sources=[0, 1], entities=list(entities),
              confidence=0.9)


# ─── EXACT MATCHING & NORMALIZATION ───────────────────────────────────────────


def test_exact_hit():
    cache = make_cache()
    put_simple(cache, 'Who founded Acme Corp?', answer='Jane Doe')
    result = cache.get('Who founded Acme Corp?')
    assert result is not None
    assert result['answer'] == 'Jane Doe'
    assert result['match'] == 'exact'
    assert result['sources'] == [0, 1]
    assert result['entities'] == ['Acme Corp']
    assert result['confidence'] == pytest.approx(0.9)
    assert result['hits'] == 1


def test_miss():
    cache = make_cache()
    put_simple(cache, 'Who founded Acme Corp?')
    assert cache.get('What is the revenue of Globex?') is None
    stats = cache.stats()
    assert stats['misses'] == 1
    assert stats['hits'] == 0


def test_normalization_equivalence():
    cache = make_cache()
    put_simple(cache, 'Who founded X?', answer='Founder Y')
    result = cache.get('who founded x')
    assert result is not None
    assert result['match'] == 'exact'
    assert result['answer'] == 'Founder Y'
    # Punctuation and extra whitespace are also irrelevant
    result2 = cache.get('  WHO   founded... X?!  ')
    assert result2 is not None
    assert result2['match'] == 'exact'


def test_normalize():
    cache = make_cache()
    assert cache.normalize('  Who FOUNDED,   Acme-Corp?! ') == 'who founded acme corp'


def test_hits_increment():
    cache = make_cache()
    put_simple(cache, 'Who founded Acme Corp?')
    assert cache.get('Who founded Acme Corp?')['hits'] == 1
    assert cache.get('Who founded Acme Corp?')['hits'] == 2
    stats = cache.stats()
    assert stats['hits'] == 2
    assert stats['hit_rate'] == pytest.approx(1.0)


# ─── TTL EXPIRY ───────────────────────────────────────────────────────────────


def test_ttl_expiry():
    clock = FakeClock()
    cache = make_cache(ttl_seconds=100.0, clock=clock)
    put_simple(cache, 'Who founded Acme Corp?')

    clock.advance(50.0)
    assert cache.get('Who founded Acme Corp?') is not None  # still fresh

    clock.advance(60.0)  # total 110s > 100s TTL
    assert cache.get('Who founded Acme Corp?') is None
    assert cache.stats()['entries'] == 0  # evicted on access


def test_ttl_expiry_only_drops_old_entries():
    clock = FakeClock()
    cache = make_cache(ttl_seconds=100.0, clock=clock)
    put_simple(cache, 'old query')
    clock.advance(90.0)
    put_simple(cache, 'new query')
    clock.advance(20.0)  # old: 110s (expired), new: 20s (fresh)
    assert cache.get('old query') is None
    assert cache.get('new query') is not None
    assert cache.stats()['entries'] == 1


# ─── LRU EVICTION ─────────────────────────────────────────────────────────────


def test_lru_eviction():
    cache = make_cache(max_entries=3)
    put_simple(cache, 'query one')
    put_simple(cache, 'query two')
    put_simple(cache, 'query three')
    put_simple(cache, 'query four')  # evicts 'query one'
    assert cache.stats()['entries'] == 3
    assert cache.get('query one') is None
    assert cache.get('query two') is not None


def test_lru_access_refreshes_recency():
    cache = make_cache(max_entries=3)
    put_simple(cache, 'query one')
    put_simple(cache, 'query two')
    put_simple(cache, 'query three')
    assert cache.get('query one') is not None  # refresh 'one'
    put_simple(cache, 'query four')  # now 'two' is LRU and gets evicted
    assert cache.get('query two') is None
    assert cache.get('query one') is not None
    assert cache.get('query four') is not None


def test_put_same_query_overwrites():
    cache = make_cache(max_entries=3)
    put_simple(cache, 'Who founded Acme Corp?', answer='old')
    put_simple(cache, 'who founded acme corp', answer='new')
    assert cache.stats()['entries'] == 1
    assert cache.get('Who founded Acme Corp?')['answer'] == 'new'


# ─── ENTITY INVALIDATION ──────────────────────────────────────────────────────


def test_invalidate_entities():
    cache = make_cache()
    put_simple(cache, 'about acme', entities=['Acme Corp', 'Jane Doe'])
    put_simple(cache, 'about globex', entities=['Globex'])
    put_simple(cache, 'about both', entities=['Acme Corp', 'Globex'])

    dropped = cache.invalidate_entities({'Acme Corp'})
    assert dropped == 2
    assert cache.get('about acme') is None
    assert cache.get('about both') is None
    assert cache.get('about globex') is not None
    assert cache.stats()['invalidations'] == 2


def test_invalidate_entities_no_match():
    cache = make_cache()
    put_simple(cache, 'about globex', entities=['Globex'])
    assert cache.invalidate_entities({'Initech'}) == 0
    assert cache.get('about globex') is not None


def test_clear():
    cache = make_cache()
    put_simple(cache, 'query one')
    put_simple(cache, 'query two')
    cache.clear()
    assert cache.stats()['entries'] == 0
    assert cache.get('query one') is None


# ─── SEMANTIC MATCHING ────────────────────────────────────────────────────────


def test_semantic_match():
    cache = make_cache(embed_fn=fake_embed, similarity_threshold=0.92)
    put_simple(cache, 'Who founded Acme Corp?', answer='Jane Doe')
    # Different word order -> different signature, identical bag-of-words
    result = cache.get('founded Acme Corp who?')
    assert result is not None
    assert result['match'] == 'semantic'
    assert result['answer'] == 'Jane Doe'


def test_semantic_below_threshold_misses():
    cache = make_cache(embed_fn=fake_embed, similarity_threshold=0.92)
    put_simple(cache, 'Who founded Acme Corp?')
    assert cache.get('What is the revenue of Globex?') is None
    assert cache.stats()['misses'] == 1


def test_no_embed_fn_means_exact_only():
    cache = make_cache(embed_fn=None)
    put_simple(cache, 'Who founded Acme Corp?')
    # Same words reordered would semantically match, but exact-only misses
    assert cache.get('founded Acme Corp who?') is None


def test_semantic_match_respects_ttl():
    clock = FakeClock()
    cache = make_cache(embed_fn=fake_embed, ttl_seconds=100.0, clock=clock)
    put_simple(cache, 'Who founded Acme Corp?')
    clock.advance(200.0)
    assert cache.get('founded Acme Corp who?') is None


# ─── THREAD SAFETY ────────────────────────────────────────────────────────────


def test_thread_safety_smoke():
    cache = make_cache(max_entries=50, embed_fn=fake_embed)
    errors: list = []

    def worker(worker_id: int):
        try:
            for i in range(100):
                query = f'who founded acme corp {worker_id} {i % 7}'
                cache.put(query, f'answer-{worker_id}-{i}', sources=[i],
                          entities=[f'Entity{i % 5}'], confidence=0.8)
                cache.get(query)
                cache.get('who founded acme corp 0 0')
                if i % 25 == 0:
                    cache.invalidate_entities({f'Entity{i % 5}'})
                cache.stats()
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    stats = cache.stats()
    assert stats['entries'] <= 50
    assert stats['hits'] + stats['misses'] > 0
