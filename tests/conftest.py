"""
Shared pytest fixtures for the LiveRAG test suite.

Key concerns:
  - Tests must run fully offline / LLM-free (extractive fallback mode).
  - sbert / cross-encoder models are expensive to load — share the loaded
    model objects across all VectorStore / Reranker instances for the
    whole session (per-test tmp dirs still isolate all mutable state).
"""
import os

# Set the env guard at import time too, so nothing accidentally reads a key
# while fixtures are being assembled.
os.environ.pop("OPENAI_API_KEY", None)
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import pytest

# ─── ENV GUARD ────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _env_guard(monkeypatch):
    """Force extractive (no-LLM) mode and disable .env loading for every test."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    # Keep timings deterministic: tests call evolve() explicitly.
    monkeypatch.setenv("LIVERAG_AUTO_EVOLVE_EVERY", "0")
    # Keep the suite fast and dependency-light: exercise the regex-free
    # PhraseRank extractor, not GLiNER (which would download a model and ~12x
    # index time). Production still defaults to GLiNER when [extract] is present.
    monkeypatch.setenv("LIVERAG_EXTRACTOR", "phraserank")
    # Server-related env must not leak in from the host shell.
    monkeypatch.delenv("LIVERAG_API_KEY", raising=False)
    monkeypatch.delenv("LIVERAG_STORAGE_DIR", raising=False)


# ─── SHARED MODEL OBJECTS (session-scoped, big speedup) ──────────────────────


@pytest.fixture(scope="session", autouse=True)
def shared_models():
    """
    Memoize the SentenceTransformer / CrossEncoder constructors so every
    VectorStore / Reranker created during the session reuses the same loaded
    model objects. Models are stateless for encode/predict, so sharing is safe.
    """
    import liverag.vector_store as vs_mod
    import liverag.reranker as rr_mod

    cache = {}
    patched = []

    if getattr(vs_mod, "_SBERT_AVAILABLE", False):
        real_st = vs_mod.SentenceTransformer

        def cached_st(name, *args, **kwargs):
            key = ("st", name)
            if key not in cache:
                cache[key] = real_st(name, *args, **kwargs)
            return cache[key]

        vs_mod.SentenceTransformer = cached_st
        patched.append((vs_mod, "SentenceTransformer", real_st))

    if getattr(rr_mod, "_CROSS_ENCODER_AVAILABLE", False):
        real_ce = rr_mod.CrossEncoder

        def cached_ce(name, *args, **kwargs):
            key = ("ce", name)
            if key not in cache:
                cache[key] = real_ce(name, *args, **kwargs)
            return cache[key]

        rr_mod.CrossEncoder = cached_ce
        patched.append((rr_mod, "CrossEncoder", real_ce))

    yield

    for mod, attr, original in patched:
        setattr(mod, attr, original)


# ─── STORAGE ─────────────────────────────────────────────────────────────────


@pytest.fixture
def storage_dir(tmp_path):
    """A fresh storage directory for components that persist state."""
    path = tmp_path / "storage"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ─── SMALL CORPUS ────────────────────────────────────────────────────────────
# Fictional companies whose names match the fallback entity extractor patterns
# (Core/Flow/Forge/Net suffixes and capitalized multi-word names).

_CORPUS = {
    "doc-nexcore": (
        "NexCore is a cloud analytics company founded in 2019 in Berlin. "
        "NexCore builds the Pulse engine for real-time dashboards using "
        "zephyrium alloy racks. NexCore raised forty million dollars in funding."
    ),
    "doc-dataflow": (
        "DataFlow is a data pipeline startup founded in 2020 in Austin. "
        "DataFlow develops streaming connectors for warehouses. "
        "DataFlow employs eighty five engineers."
    ),
    "doc-ironforge": (
        "IronForge is a security company founded in 2018 in Toronto. "
        "IronForge sells firewall appliances to banks. "
        "IronForge partners with DataFlow on encrypted pipelines."
    ),
    "doc-quantumnet": (
        "QuantumNet is a networking research lab founded in 2021 in Zurich. "
        "QuantumNet studies quantum key distribution. "
        "QuantumNet published twelve papers last year."
    ),
    "doc-aurora": (
        "Aurora Robotics is a robotics manufacturer founded in 2017 in Osaka. "
        "Aurora Robotics produces warehouse robots. "
        "Aurora Robotics shipped five thousand units in 2024."
    ),
}


@pytest.fixture(scope="session")
def small_corpus():
    """doc_id -> text for 5 short docs about distinct fictional companies."""
    return dict(_CORPUS)


# ─── LIVERAG FACTORY ─────────────────────────────────────────────────────────


@pytest.fixture
def rag_factory(tmp_path):
    """
    Factory for LiveRAG instances rooted in per-test tmp dirs.

    Usage:
        rag = rag_factory()                          # empty system
        rag = rag_factory(corpus=small_corpus)       # pre-ingested corpus
        rag = rag_factory(subdir="shared")           # named dir (persistence tests)
    """
    import itertools
    from liverag import LiveRAG

    counter = itertools.count()

    def make(subdir=None, corpus=None, **kwargs):
        sub = subdir if subdir is not None else f"rag{next(counter)}"
        rag = LiveRAG(storage_dir=str(tmp_path / sub), **kwargs)
        if corpus:
            for doc_id, text in corpus.items():
                rag.ingest(text, doc_id=doc_id)
        return rag

    return make
