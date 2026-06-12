"""
Tests for liverag.reasoning_memory — the quality-gated experience memory.

Uses a deterministic fake embedder (vector keyed by the query's first word) so
similarity is controllable without loading a real model, and a fake distiller.
"""
import numpy as np
import pytest

from liverag.reasoning_memory import ReasoningMemory


def fake_embed(texts):
    """First word → axis; same first word = identical vec, else near-orthogonal."""
    vocab = ["when", "who", "where", "what", "compare", "how"]
    out = []
    for t in texts:
        first = t.lower().split()[0] if t.split() else ""
        v = np.zeros(len(vocab) + 1)
        v[vocab.index(first)] = 1.0 if first in vocab else 0.0
        if first not in vocab:
            v[-1] = 1.0
        out.append(v)
    return np.array(out)


def fake_distill(system, user):
    return "Find the entity's overview passage and extract the asked attribute."


@pytest.fixture
def mem(tmp_path):
    return ReasoningMemory(
        str(tmp_path / "rm"), embed_fn=fake_embed, llm_call=fake_distill,
        similarity_threshold=0.8, min_faithfulness=0.75, min_grounding=0.5,
    )


# ─── WRITE GATE (the safety mechanism) ───────────────────────────────────────

def test_low_faithfulness_is_gated_out(mem):
    stored = mem.maybe_record("when was X founded", "1990", faithfulness=0.4,
                              grounding=0.9, entities=["X"])
    assert stored is False
    assert mem.stats()["lessons"] == 0
    assert mem.stats()["gated_out"] == 1


def test_low_grounding_is_gated_out(mem):
    assert mem.maybe_record("when was X founded", "1990", faithfulness=0.9,
                            grounding=0.2, entities=["X"]) is False
    assert mem.stats()["lessons"] == 0


def test_high_quality_answer_is_recorded(mem):
    assert mem.maybe_record("when was X founded", "1990", faithfulness=0.9,
                            grounding=0.9, entities=["X"]) is True
    assert mem.stats()["lessons"] == 1


def test_dedup_skips_near_identical_query(mem):
    mem.maybe_record("when was X founded", "1990", 0.9, 0.9, ["X"])
    # Same first word → identical fake embedding → deduped.
    stored = mem.maybe_record("when was Y founded", "2000", 0.9, 0.9, ["Y"])
    assert stored is False
    assert mem.stats()["lessons"] == 1


# ─── RETRIEVE / INJECT ───────────────────────────────────────────────────────

def test_retrieve_returns_lesson_for_similar_query(mem):
    mem.maybe_record("when was X founded", "1990", 0.9, 0.9, ["X"])
    lessons = mem.retrieve("when did Z get founded")  # same 'when' axis
    assert lessons and "overview" in lessons[0].lower()


def test_retrieve_empty_for_dissimilar_query(mem):
    mem.maybe_record("when was X founded", "1990", 0.9, 0.9, ["X"])
    assert mem.retrieve("compare A and B") == []  # different axis


def test_lessons_prompt_is_guidance_labeled(mem):
    mem.maybe_record("when was X founded", "1990", 0.9, 0.9, ["X"])
    block = mem.lessons_prompt("when was Q founded")
    assert "GUIDANCE" in block and "not evidence" in block.lower()
    assert mem.lessons_prompt("where is Q") == ""  # no match → empty


# ─── INVALIDATION / PERSISTENCE / INERT ──────────────────────────────────────

def test_invalidate_entities_drops_tied_lessons(mem):
    mem.maybe_record("when was Acme founded", "1990", 0.9, 0.9, ["Acme"])
    assert mem.invalidate_entities({"acme"}) == 1  # case-insensitive
    assert mem.stats()["lessons"] == 0


def test_persistence_roundtrip(tmp_path):
    m1 = ReasoningMemory(str(tmp_path / "rm"), embed_fn=fake_embed, llm_call=fake_distill)
    m1.maybe_record("when was X founded", "1990", 0.9, 0.9, ["X"])
    m1.save()
    m2 = ReasoningMemory(str(tmp_path / "rm"), embed_fn=fake_embed, llm_call=fake_distill)
    assert m2.stats()["lessons"] == 1
    assert m2.retrieve("when did Y start")  # restored + usable


def test_inert_without_embedder(tmp_path):
    m = ReasoningMemory(str(tmp_path / "rm"), embed_fn=None, llm_call=fake_distill)
    assert m.maybe_record("when was X founded", "1990", 0.9, 0.9, ["X"]) is False
    assert m.retrieve("when was Y founded") == []


def test_deep_tier_injects_guidance_into_final_answer(tmp_path, monkeypatch):
    """
    Regression for the audit finding: guidance must reach the deep tier's
    user-facing LLM answer (not only an internal candidate pass), exactly once.
    """
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LIVERAG_REASONING_MEMORY", "1")
    from liverag import LiveRAG

    rag = LiveRAG(storage_dir=str(tmp_path / "rag"), chunk_size=70, chunk_overlap=10)
    rag.ingest("Helia Robotics builds the Atlas Arm.", doc_id="d1")
    rag.ingest("The Atlas Arm uses the Pulsar Controller.", doc_id="d2")
    rag.ingest("The Pulsar Controller was designed by the Cygnus Lab.", doc_id="d3")

    # Pretend an LLM exists and capture every prompt + which system prompt.
    from liverag import liverag as L
    prompts = []

    def fake_llm(system, user, **kw):
        prompts.append((system, user))
        return "Cygnus Lab"

    rag._llm_client = object()  # make llm_enabled True
    rag._llm_model = "fake"
    monkeypatch.setattr(rag, "_llm_call", fake_llm)

    deep = rag._deep_reasoning("What links Helia Robotics and the Cygnus Lab?",
                               ["Helia Robotics", "Cygnus Lab"],
                               guidance="LESSON_SENTINEL: follow the entity chain")

    deep_prompts = [u for s, u in prompts if s == L._DEEP_SYSTEM_PROMPT]
    other_prompts = [u for s, u in prompts if s != L._DEEP_SYSTEM_PROMPT]
    assert deep_prompts, "deep tier should issue a deep-system-prompt synthesis call"
    # Guidance reaches the user-facing deep answer...
    assert any("LESSON_SENTINEL" in u for u in deep_prompts)
    # ...and exactly once (not duplicated within the deep prompt).
    assert all(u.count("LESSON_SENTINEL") <= 1 for u in deep_prompts)
    # ...and NOT injected into the internal candidate-building standard pass.
    assert all("LESSON_SENTINEL" not in u for u in other_prompts)


def test_lru_eviction(tmp_path):
    m = ReasoningMemory(str(tmp_path / "rm"), embed_fn=fake_embed, llm_call=fake_distill,
                        max_entries=2, dedup_threshold=1.01)  # disable dedup
    for w in ("when", "who", "where", "what"):
        m.maybe_record(f"{w} is the thing", "ans", 0.9, 0.9, [])
    assert m.stats()["lessons"] == 2  # capped
