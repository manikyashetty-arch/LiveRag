"""
Tests for the regex-free PhraseRank entity extractor.

Model-free: a deterministic fake embedder exercises the full PhraseRank path
(candidate spans -> salience -> canonicalization -> contract structures) without
loading sentence-transformers, so the suite stays fast and offline. Real-model
behavior is exercised by the benchmark no-regression gate, not here.
"""
import hashlib

import numpy as np

from liverag.entity_extractor import EntityExtractor, _FUNCTION_WORDS


def _fake_embed(texts):
    """Deterministic char-trigram bag vectors — real-ish cosine geometry."""
    vecs = []
    for t in texts:
        v = np.zeros(64)
        s = (t or "").lower()
        for i in range(len(s)):
            tri = s[max(0, i - 2):i + 1]
            v[int(hashlib.md5(tri.encode()).hexdigest(), 16) % 64] += 1.0
        vecs.append(v)
    return vecs


def test_mode_defaults(monkeypatch):
    # Clear the conftest's LIVERAG_EXTRACTOR pin to test the bare default logic.
    monkeypatch.delenv("LIVERAG_EXTRACTOR", raising=False)
    assert EntityExtractor()._mode == "regex"                       # no embedder
    assert EntityExtractor(embed_fn=_fake_embed)._mode == "phraserank"
    assert EntityExtractor(embed_fn=_fake_embed, mode="regex")._mode == "regex"


def test_word_tokenizer_is_regex_free_and_sees_lowercase():
    ex = EntityExtractor(mode="regex")
    toks = ex._word_tokens("brca1 mutations affect the p53 pathway.")
    assert toks == ["brca1", "mutations", "affect", "the", "p53", "pathway"]
    cands = ex._candidate_spans("brca1 affects p53 in breast cancer")
    # lowercase + single-token entities the capitalization regex cannot see
    assert any(c.lower() == "brca1" for c in cands)
    # never bounded by function words
    for c in cands:
        parts = c.split()
        assert parts[0].lower() not in _FUNCTION_WORDS
        assert parts[-1].lower() not in _FUNCTION_WORDS


def test_phraserank_populates_public_contract():
    ex = EntityExtractor(embed_fn=_fake_embed, mode="phraserank")
    out = ex.extract_all("Christopher Nolan directed Inception in 2010.", 0)
    assert out["entities"]
    # entity_doc_map + _chunk_entity_map (written directly by liverag.py)
    for e in out["entities"]:
        assert 0 in ex.entity_doc_map[e]
    assert ex._chunk_entity_map[0]
    # relationships are EXACTLY (e1, relation, e2, chunk_id) 4-tuples
    for r in ex.relationships:
        assert len(r) == 4 and r[3] == 0
    # contexts recorded with aligned provenance sets
    for e in out["entities"]:
        assert len(ex.entity_contexts[e]) == len(ex.entity_context_chunks[e])


def test_canonicalization_merges_identical_surface_forms():
    ex = EntityExtractor(embed_fn=_fake_embed, mode="phraserank")
    ex.extract_all("Acme Corporation builds rockets.", 0)
    ex.extract_all("Acme Corporation hires engineers.", 1)
    # the repeated surface form is ONE canonical node spanning both chunks
    multi = ex.get_multi_doc_entities()
    assert any("acme" in m.lower() for m in multi)


def test_remove_chunk_tombstone_survives_phraserank():
    ex = EntityExtractor(embed_fn=_fake_embed, mode="phraserank")
    ex.extract_all("Acme Corporation builds rockets.", 0)
    ex.extract_all("Acme Corporation hires engineers.", 1)
    ex.remove_chunk(0)
    assert any(1 in v for v in ex.entity_doc_map.values())   # still asserted by chunk 1
    ex.remove_chunk(1)
    assert all(0 not in v and 1 not in v for v in ex.entity_doc_map.values())


def test_export_import_roundtrip_phraserank():
    ex = EntityExtractor(embed_fn=_fake_embed, mode="phraserank")
    ex.extract_all("Marie Curie won the Nobel Prize in Physics.", 0)
    state = ex.export_state()
    ex2 = EntityExtractor(embed_fn=_fake_embed, mode="phraserank")
    ex2.import_state(state)
    assert ex2.relationships == ex.relationships
    assert dict(ex2.entity_contexts) == dict(ex.entity_contexts)
