"""Tests for liverag.vector_store — sbert backend, incremental ops, cache."""
import numpy as np
import pytest

from liverag.vector_store import VectorStore, _instruction_prefixes


def test_instruction_prefixes_per_model_family():
    # Symmetric models: no prefix.
    assert _instruction_prefixes("all-MiniLM-L6-v2") == ("", "")
    assert _instruction_prefixes("thenlper/gte-base") == ("", "")
    # Asymmetric retrieval models: family-specific query/passage instructions.
    assert _instruction_prefixes("BAAI/bge-base-en-v1.5")[0].startswith(
        "Represent this sentence")
    assert _instruction_prefixes("BAAI/bge-base-en-v1.5")[1] == ""
    assert _instruction_prefixes("intfloat/e5-base-v2") == ("query: ", "passage: ")
    assert _instruction_prefixes("nomic-ai/nomic-embed-text-v1") == (
        "search_query: ", "search_document: ")

DOCS = [
    "The chef cooked a delicious pasta dinner with garlic and basil.",
    "Quantum computers use qubits to perform parallel computation.",
    "The football team won the championship after a dramatic penalty shootout.",
    "Interest rates were raised by the central bank to fight inflation.",
    "A new species of frog was discovered in the rainforest canopy.",
    "The orchestra performed a moving symphony by Beethoven.",
]


@pytest.fixture
def store():
    vs = VectorStore()
    vs.index(DOCS)
    return vs


# ─── BACKEND DETECTION ───────────────────────────────────────────────────────


def test_backend_detection_sbert():
    vs = VectorStore()
    assert vs.backend == "sbert"  # sentence-transformers is installed


def test_embedding_dim_property(store):
    assert store.embedding_dim == 384  # all-MiniLM-L6-v2


# ─── SEARCH ──────────────────────────────────────────────────────────────────


def test_search_returns_relevant_doc_first(store):
    results = store.search("quantum computing with qubits", top_k=3)
    assert results and results[0][0] == 1
    results = store.search("recipe for an Italian pasta meal", top_k=3)
    assert results and results[0][0] == 0


def test_search_empty_index():
    vs = VectorStore()
    assert vs.search("anything") == []
    vs.index([])
    assert vs.search("anything") == []


# ─── INCREMENTAL ADD ─────────────────────────────────────────────────────────


def test_add_documents_matches_full_index():
    full = VectorStore()
    full.index(DOCS)

    inc = VectorStore()
    inc.index(DOCS[:3])
    inc.add_documents(DOCS[3:])

    assert inc.documents == full.documents
    assert inc._embeddings.shape == full._embeddings.shape
    assert np.allclose(inc._embeddings, full._embeddings, atol=1e-5)

    q = "who won the soccer championship"
    assert inc.search(q, top_k=1)[0][0] == full.search(q, top_k=1)[0][0]


def test_add_documents_to_empty_store():
    vs = VectorStore()
    vs.add_documents(DOCS[:2])
    assert len(vs.documents) == 2
    assert vs._embeddings is not None and len(vs._embeddings) == 2


# ─── UPDATE (RE-ENCODE ROW) ──────────────────────────────────────────────────


def test_update_documents_reencodes_row(store):
    old_row = store._embeddings[0].copy()
    new_text = "Volcanoes erupt molten lava from deep underground magma chambers."
    store.update_documents({0: new_text})

    assert store.documents[0] == new_text
    assert not np.allclose(store._embeddings[0], old_row, atol=1e-5)
    # Other rows untouched, search finds the new content at row 0.
    assert store.search("volcanic lava eruption", top_k=1)[0][0] == 0


def test_update_documents_ignores_invalid_indices(store):
    before = store._embeddings.copy()
    store.update_documents({99: "x", -3: "y"})
    assert np.allclose(store._embeddings, before)


# ─── EMBEDDING CACHE ─────────────────────────────────────────────────────────


def test_save_load_cache_roundtrip(store, tmp_path):
    cache_dir = tmp_path / "cache"
    store.save_cache(str(cache_dir))
    assert (cache_dir / "embeddings.npy").exists()
    assert (cache_dir / "embeddings.meta").exists()

    fresh = VectorStore()
    assert fresh.load_cache(str(cache_dir), DOCS) is True
    assert fresh.documents == DOCS
    assert np.allclose(fresh._embeddings, store._embeddings)
    assert fresh.search("quantum computing with qubits", top_k=1)[0][0] == 1


def test_load_cache_rejects_fingerprint_mismatch(store, tmp_path):
    cache_dir = tmp_path / "cache"
    store.save_cache(str(cache_dir))

    mutated = list(DOCS)
    mutated[0] = "This document was silently changed after caching."
    fresh = VectorStore()
    assert fresh.load_cache(str(cache_dir), mutated) is False


def test_load_cache_missing_files(tmp_path):
    fresh = VectorStore()
    assert fresh.load_cache(str(tmp_path / "nonexistent"), DOCS) is False
