"""Tests for liverag.bm25 — indexing, incremental updates, tombstoning."""
import pytest

from liverag.bm25 import BM25

DOCS = [
    "the cat sat on the mat and the cat purred softly",
    "dogs chase cats around the garden every morning",
    "obsidian glass forms when volcanic lava cools rapidly",
    "the stock market rallied after the interest rate cut",
    "volcanic eruptions can disrupt global air travel routes",
    "a quiet morning in the garden with coffee and birdsong",
]


# ─── RELEVANCE ORDERING ──────────────────────────────────────────────────────


def test_search_relevance_ordering():
    bm25 = BM25()
    bm25.index(DOCS)
    results = bm25.search("volcanic lava obsidian", top_k=3)
    assert results, "expected matches for indexed terms"
    # Doc 2 contains all three query terms — it must rank first.
    assert results[0][0] == 2
    # Scores are sorted descending.
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_top_k():
    bm25 = BM25()
    bm25.index(DOCS)
    results = bm25.search("the garden morning cat", top_k=2)
    assert len(results) <= 2


# ─── INCREMENTAL ADD == FULL REINDEX ─────────────────────────────────────────


def test_add_documents_matches_full_reindex():
    full = BM25()
    full.index(DOCS)

    inc = BM25()
    inc.index(DOCS[:3])
    inc.add_documents(DOCS[3:])

    assert inc.n_docs == full.n_docs
    assert inc.doc_lens == full.doc_lens
    assert inc.avg_dl == pytest.approx(full.avg_dl)
    assert inc.doc_freqs == full.doc_freqs
    assert {t: set(p) for t, p in inc._postings.items()} == {
        t: set(p) for t, p in full._postings.items()
    }

    for query in ("volcanic lava", "cat garden morning", "interest rate"):
        full_res = full.search(query, top_k=5)
        inc_res = inc.search(query, top_k=5)
        assert [i for i, _ in inc_res] == [i for i, _ in full_res]
        for (_, s_inc), (_, s_full) in zip(inc_res, full_res):
            assert s_inc == pytest.approx(s_full)


def test_add_documents_empty_noop():
    bm25 = BM25()
    bm25.index(DOCS)
    before = dict(bm25.doc_freqs)
    bm25.add_documents([])
    assert bm25.doc_freqs == before
    assert bm25.n_docs == len(DOCS)


# ─── UPDATE / TOMBSTONE ──────────────────────────────────────────────────────


def test_update_documents_tombstone_removes_from_results():
    bm25 = BM25()
    bm25.index(DOCS)
    assert bm25.search("obsidian")  # present before tombstone

    bm25.update_documents({2: ""})

    assert bm25.search("obsidian") == []
    # Postings and doc frequencies are cleaned up for terms unique to doc 2.
    assert "obsidian" not in bm25.doc_freqs
    assert "obsidian" not in bm25._postings
    # Shared terms keep their other postings ("volcanic" also in doc 4).
    assert bm25.doc_freqs.get("volcanic") == 1
    assert bm25._postings["volcanic"] == {4}
    assert bm25.corpus[2] == ""
    assert bm25.doc_lens[2] == 0


def test_update_documents_replaces_content():
    bm25 = BM25()
    bm25.index(DOCS)
    bm25.update_documents({0: "spaceships travel through interstellar space"})
    assert bm25.search("interstellar spaceships")[0][0] == 0
    assert bm25.search("purred") == []
    # n_docs unchanged — replacement, not append.
    assert bm25.n_docs == len(DOCS)


def test_update_documents_ignores_out_of_range():
    bm25 = BM25()
    bm25.index(DOCS)
    bm25.update_documents({99: "nothing", -1: "nothing"})
    assert bm25.n_docs == len(DOCS)


# ─── EDGE CASES ──────────────────────────────────────────────────────────────


def test_empty_query_returns_empty():
    bm25 = BM25()
    bm25.index(DOCS)
    assert bm25.search("") == []
    assert bm25.search("   ") == []


def test_no_matching_terms_returns_empty():
    bm25 = BM25()
    bm25.index(DOCS)
    assert bm25.search("xylophone zeitgeist") == []


def test_empty_corpus_search():
    bm25 = BM25()
    bm25.index([])
    assert bm25.avg_dl == 0
    assert bm25.search("anything") == []


def test_avg_dl_zero_guard():
    """avg_dl == 0 must not cause a ZeroDivisionError during scoring."""
    bm25 = BM25()
    bm25.index(DOCS)
    bm25.avg_dl = 0  # simulate degenerate state
    results = bm25.search("volcanic lava")  # must not raise ZeroDivisionError
    assert results
    assert {idx for idx, _ in results} <= {2, 4}  # only docs with query terms
