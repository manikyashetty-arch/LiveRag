"""Tests for liverag.euu — EUU construction, summaries, store persistence."""
import json
import logging

import pytest

from liverag.euu import EUU, EUUStore

CONTEXTS = [
    "NexCore is a cloud analytics company founded in 2019 in Berlin",
    "NexCore builds the Pulse engine for real-time dashboards",
    "NexCore raised forty million dollars in funding",
]
RELATIONSHIPS = [
    ("NexCore", "causes", "dashboard adoption", 1),
    ("NexCore", "partners_with", "DataFlow", 2),
]


# ─── CREATE ──────────────────────────────────────────────────────────────────


def test_create_euu_builds_facts_from_contexts(tmp_path):
    store = EUUStore(str(tmp_path / "euus"))
    euu = store.create_euu("NexCore", CONTEXTS, [0, 1, 2], RELATIONSHIPS)

    assert euu.entity == "NexCore"
    assert len(euu.facts) == 3
    assert euu.facts[0]["fact"] == CONTEXTS[0]
    assert euu.facts[0]["source_chunk"] == 0
    assert euu.facts[0]["confidence"] == pytest.approx(0.9)
    # 'causes' → causal chain; anything else → cross-doc bridge.
    assert len(euu.causal_chains) == 1
    assert euu.causal_chains[0]["effect"] == "dashboard adoption"
    assert len(euu.cross_doc_bridges) == 1
    assert euu.cross_doc_bridges[0]["related_entity"] == "DataFlow"
    # Summary built without LLM via the structured fallback.
    assert "Key facts about NexCore" in euu.summary
    assert "2019" in euu.summary
    # EUU persisted on creation.
    assert len(list((tmp_path / "euus").glob("*.json"))) == 1


def test_create_euu_skips_blank_contexts(tmp_path):
    store = EUUStore(str(tmp_path / "euus"))
    euu = store.create_euu("SparseCo", ["  ", "Only real fact here"], [0, 1])
    assert len(euu.facts) == 1


# ─── SUMMARY FALLBACK (NO LLM) ───────────────────────────────────────────────


def test_build_summary_fallback_no_facts():
    euu = EUU("EmptyCo")
    summary = euu.build_summary()
    assert summary == "No structured information available for EmptyCo."


def test_build_summary_fallback_with_facts():
    euu = EUU("TestCo")
    euu.add_fact("TestCo was founded in 2010", source_chunk=0)
    euu.add_causal_chain("price increases", "customer churn", [1])
    summary = euu.build_summary()
    assert "Key facts about TestCo" in summary
    assert "founded in 2010" in summary
    assert "price increases leads to customer churn" in summary


# ─── SERIALIZATION ───────────────────────────────────────────────────────────


def test_to_dict_from_dict_roundtrip():
    euu = EUU("RoundCo")
    euu.add_fact("RoundCo makes circles", 3, confidence=0.7)
    euu.add_causal_chain("cause", "effect", [3])
    euu.add_cross_doc_bridge("OtherCo", "supplier", [4])
    euu.build_summary()
    euu.record_query(was_accurate=True)

    restored = EUU.from_dict(euu.to_dict())
    assert restored.to_dict() == euu.to_dict()
    assert restored.entity == "RoundCo"
    assert restored.facts == euu.facts
    assert restored.query_count == 1
    assert restored.accuracy_score == pytest.approx(euu.accuracy_score)


# ─── ACCURACY TRACKING ───────────────────────────────────────────────────────


def test_record_query_inaccurate_lowers_accuracy():
    euu = EUU("AccCo")
    assert euu.accuracy_score == pytest.approx(1.0)
    euu.record_query(was_accurate=False)
    assert euu.accuracy_score == pytest.approx(0.9)
    assert euu.query_count == 1
    before = euu.accuracy_score
    euu.record_query(was_accurate=True)
    assert euu.accuracy_score > before  # accurate answers recover the score


# ─── STORE PERSISTENCE ───────────────────────────────────────────────────────


def test_store_save_load_all_roundtrip(tmp_path):
    store_dir = str(tmp_path / "euus")
    store = EUUStore(store_dir)
    store.create_euu("NexCore", CONTEXTS, [0, 1, 2], RELATIONSHIPS)
    store.create_euu("DataFlow", ["DataFlow is a data pipeline startup"], [5])
    store.save_all()

    fresh = EUUStore(store_dir)
    assert fresh.euus == {}
    fresh.load_all()
    assert set(fresh.euus) == {"NexCore", "DataFlow"}
    assert fresh.get_euu("NexCore").to_dict() == store.get_euu("NexCore").to_dict()
    assert fresh.has_euu("DataFlow")


def test_load_all_skips_corrupt_json(tmp_path, caplog):
    store_dir = tmp_path / "euus"
    store = EUUStore(str(store_dir))
    store.create_euu("GoodCo", ["GoodCo is fine"], [0])
    (store_dir / "corrupt.json").write_text("{this is not json")
    (store_dir / "missing_key.json").write_text(json.dumps({"no_entity": True}))

    fresh = EUUStore(str(store_dir))
    with caplog.at_level(logging.WARNING, logger="liverag.euu"):
        fresh.load_all()  # must not raise

    assert set(fresh.euus) == {"GoodCo"}
    assert "Skipping corrupt EUU file" in caplog.text


def test_remove_euu_deletes_file(tmp_path):
    store_dir = tmp_path / "euus"
    store = EUUStore(str(store_dir))
    store.create_euu("DoomedCo", ["DoomedCo will be removed"], [0])
    assert len(list(store_dir.glob("*.json"))) == 1

    store.remove_euu("DoomedCo")
    assert not store.has_euu("DoomedCo")
    assert list(store_dir.glob("*.json")) == []

    # Removing again is a no-op, not an error.
    store.remove_euu("DoomedCo")


def test_store_stats(tmp_path):
    store = EUUStore(str(tmp_path / "euus"))
    store.create_euu("NexCore", CONTEXTS, [0, 1, 2])
    stats = store.get_stats()
    assert stats["total_euus"] == 1
    assert stats["entities"] == ["NexCore"]
    assert stats["total_facts"] == 3
    assert stats["avg_accuracy"] == pytest.approx(1.0)
