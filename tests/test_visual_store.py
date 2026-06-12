"""
Light tests for the visual retrieval modality — structural/integration only.
Real backends (ColPali/CLIP) download large models, so those are exercised by
benchmarks/visual_rag_bench.py, not the unit suite.
"""
from liverag.visual_store import VisualStore, _pick_device


def test_pick_device_returns_valid():
    assert _pick_device() in ("cuda", "mps", "cpu")


def test_unavailable_backend_degrades_to_none():
    vs = VisualStore(backend="definitely-not-a-backend")
    assert vs.backend == "none"
    assert vs.n_pages == 0
    assert vs.search("anything", top_k=3) == []  # no crash when unavailable


def test_liverag_visual_is_lazy_and_optional(tmp_path):
    from liverag import LiveRAG
    rag = LiveRAG(storage_dir=str(tmp_path / "rag"))
    # Not constructed until used — text core is unaffected.
    assert rag._visual_store is None
    rag.ingest("Acme builds rockets.", doc_id="a")
    assert rag.query("Who builds rockets?").answer  # text path works without visual
    assert rag._visual_store is None
