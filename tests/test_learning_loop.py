"""Tests for liverag.learning_loop — stats, promotion gates, holdout, state."""
import json
import time

import pytest

from liverag.learning_loop import LearningLoop, QueryRecord


def _record(loop, query, entity, *, latency=900.0, corrected=False,
            relevance=1.0, tier="standard", ts=None):
    loop.record_query(QueryRecord(
        query=query,
        timestamp=ts if ts is not None else time.time(),
        entities_hit=[entity],
        tier_used=tier,
        latency_ms=latency,
        answer_accepted=not corrected,
        user_corrected=corrected,
        relevance_score=relevance,
    ))


DIVERSE_QUERIES = [
    "What is {e}?",
    "Who founded {e}?",
    "Where is {e} located?",
    "{e} funding history",
    "Give an overview of {e}",
    "{e} products list",
]


def _record_diverse(loop, entity, n=6, **kwargs):
    for template in DIVERSE_QUERIES[:n]:
        _record(loop, template.format(e=entity), entity, **kwargs)


# ─── RECORD QUERY / STATS ────────────────────────────────────────────────────


def test_record_query_updates_stats(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    _record_diverse(loop, "NexCore", n=3, latency=600.0, relevance=0.8)

    stats = loop.entity_stats["NexCore"]
    assert stats.entity == "NexCore"
    assert stats.query_count == 3
    assert stats.total_latency_ms == pytest.approx(1800.0)
    assert stats.avg_latency_ms == pytest.approx(600.0)
    assert stats.decayed_count == pytest.approx(3.0)
    assert len(stats.distinct_query_sigs) == 3
    assert stats.relevance_n == 3
    assert stats.avg_relevance == pytest.approx(0.8)
    assert stats.first_queried > 0 and stats.last_queried > 0


def test_same_query_phrasing_yields_one_signature(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    for _ in range(5):
        _record(loop, "What is NexCore?", "NexCore")
    # Normalization collapses punctuation/case variants too.
    _record(loop, "what is NEXCORE??", "NexCore")
    assert len(loop.entity_stats["NexCore"].distinct_query_sigs) == 1


def test_failed_queries_tracked(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    _record(loop, "What is BadCo?", "BadCo", corrected=True)
    assert len(loop.failed_queries) == 1
    assert loop.failed_queries[0]["query"] == "What is BadCo?"


# ─── PROMOTION GATES ─────────────────────────────────────────────────────────


def test_spammed_single_phrasing_does_not_promote(tmp_path):
    """Popularity-poisoning defense: 10x the same query = 1 signature = no promotion."""
    loop = LearningLoop(str(tmp_path / "logs"))
    loop.holdout_pct = 0
    for _ in range(10):
        _record(loop, "What is PoisonCo?", "PoisonCo")

    decisions = loop.get_promotion_decisions()
    stats = loop.entity_stats["PoisonCo"]

    # Hot enough to be score-eligible — blocked purely by signature diversity.
    assert stats.promotion_score >= loop.promote_score_threshold
    assert stats.query_count >= loop.promote_query_count
    assert len(stats.distinct_query_sigs) == 1
    assert "PoisonCo" not in decisions["promote"]
    assert "PoisonCo" not in decisions["holdout"]


def test_quality_gate_flags_instead_of_promoting(tmp_path):
    """High-correction entities are flagged for review, never promoted."""
    loop = LearningLoop(str(tmp_path / "logs"))
    loop.holdout_pct = 0
    _record_diverse(loop, "FlakyCo", n=6, corrected=True, relevance=0.2)

    stats = loop.entity_stats["FlakyCo"]
    assert stats.quality < loop.min_promotion_quality

    decisions = loop.get_promotion_decisions()
    assert "FlakyCo" not in decisions["promote"]
    assert "FlakyCo" in decisions["flag_for_review"]


def test_diverse_hot_entity_promotes(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    loop.holdout_pct = 0
    _record_diverse(loop, "HotCo", n=6)

    decisions = loop.get_promotion_decisions()
    assert "HotCo" in decisions["promote"]
    assert decisions["holdout"] == []


def test_auto_demote_on_quality_drop(tmp_path):
    """An instant-tier entity whose quality collapses is demoted + flagged."""
    loop = LearningLoop(str(tmp_path / "logs"))
    stats = loop.entity_stats["StaleCo"]
    stats.entity = "StaleCo"
    stats.tier = "instant"
    stats.query_count = 10
    stats.corrections = 8           # accuracy_rate = 0.2
    stats.relevance_sum = 2.0
    stats.relevance_n = 10          # avg_relevance = 0.2 → quality = 0.2
    stats.queries_since_promotion = 5
    stats.last_queried = time.time()

    assert stats.quality < loop.demote_accuracy_threshold
    decisions = loop.get_promotion_decisions()
    assert "StaleCo" in decisions["demote"]
    assert "StaleCo" in decisions["flag_for_review"]


def test_demote_on_inactivity(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    stats = loop.entity_stats["GhostCo"]
    stats.entity = "GhostCo"
    stats.tier = "instant"
    stats.query_count = 5
    stats.last_queried = time.time() - 45 * 86400  # 45 days ago

    decisions = loop.get_promotion_decisions()
    assert "GhostCo" in decisions["demote"]


# ─── HOLDOUT ─────────────────────────────────────────────────────────────────


def test_holdout_assignment_deterministic():
    results = {LearningLoop._holdout_assignment("NexCore", 37) for _ in range(50)}
    assert len(results) == 1
    for entity in ("NexCore", "DataFlow", "IronForge"):
        assert LearningLoop._holdout_assignment(entity, 100) is True
        assert LearningLoop._holdout_assignment(entity, 0) is False


def test_holdout_pct_100_routes_eligible_to_holdout(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    loop.holdout_pct = 100
    _record_diverse(loop, "ControlCo", n=6)

    decisions = loop.get_promotion_decisions()
    assert "ControlCo" in decisions["holdout"]
    assert "ControlCo" not in decisions["promote"]
    assert loop.entity_stats["ControlCo"].holdout is True


def test_holdout_pct_0_promotes(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    loop.holdout_pct = 0
    _record_diverse(loop, "TreatCo", n=6)

    decisions = loop.get_promotion_decisions()
    assert "TreatCo" in decisions["promote"]
    assert loop.entity_stats["TreatCo"].holdout is False


# ─── PERSISTENCE ─────────────────────────────────────────────────────────────


def test_save_load_state_roundtrip(tmp_path):
    logs = str(tmp_path / "logs")
    loop = LearningLoop(logs)
    _record_diverse(loop, "NexCore", n=4)
    loop.apply_promotion("NexCore", "instant")
    loop.promote_score_threshold = 0.42
    loop.promote_query_count = 5
    loop.demote_days_inactive = 14
    loop.demote_accuracy_threshold = 0.55
    loop.score_weights["quality"] = 0.5
    loop.calibration_history.append({
        "timestamp": time.time(), "avg_accuracy": 0.9,
        "old_threshold": 0.6, "new_threshold": 0.55,
        "new_weights": dict(loop.score_weights),
        "n_promotions_evaluated": 2,
    })
    loop.save_state()

    restored = LearningLoop(logs)
    assert restored.entity_stats["NexCore"].tier == "instant"
    assert restored.entity_stats["NexCore"].query_count == 4
    assert len(restored.entity_stats["NexCore"].distinct_query_sigs) == 4
    assert restored.promote_score_threshold == pytest.approx(0.42)
    assert restored.promote_query_count == 5
    assert restored.demote_days_inactive == pytest.approx(14)
    assert restored.demote_accuracy_threshold == pytest.approx(0.55)
    assert restored.score_weights["quality"] == pytest.approx(0.5)
    assert len(restored.promotion_history) == 1
    assert len(restored.calibration_history) == 1
    # Restored sessions count previous queries via _historical_queries.
    assert restored.total_queries == loop.total_queries


def test_legacy_correction_weight_maps_to_quality(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    state = {
        "entity_stats": {},
        "score_weights": {
            "frequency": 0.40, "latency": 0.15,
            "correction": 0.37, "recency": 0.08,
        },
    }
    (logs / "learning_state.json").write_text(json.dumps(state))

    loop = LearningLoop(str(logs))
    assert loop.score_weights["quality"] == pytest.approx(0.37)
    assert "correction" not in loop.score_weights


def test_corrupt_state_file_starts_fresh(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "learning_state.json").write_text("{broken json!!")
    loop = LearningLoop(str(logs))  # must not raise
    assert loop.total_queries == 0


# ─── POST-PROMOTION ACCURACY + CALIBRATION ───────────────────────────────────


def test_fill_post_promotion_accuracy_and_calibrate(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    for entity in ("HotA", "HotB"):
        _record_diverse(loop, entity, n=3)
        loop.apply_promotion(entity, "instant")
        # accuracy_after stays unfilled until >=2 post-promotion queries land.
        loop._fill_post_promotion_accuracy()
        promo = [p for p in loop.promotion_history if p["entity"] == entity][-1]
        assert promo["accuracy_after"] is None

        _record(loop, f"latest news on {entity}", entity, tier="instant")
        _record(loop, f"recent updates about {entity}", entity, tier="instant")

    loop._fill_post_promotion_accuracy()
    for promo in loop.promotion_history:
        assert promo["accuracy_after"] is not None
        assert 0.0 <= promo["accuracy_after"] <= 1.0

    assert loop.calibration_history == []
    loop.calibrate()
    assert len(loop.calibration_history) == 1
    entry = loop.calibration_history[0]
    assert {"avg_accuracy", "old_threshold", "new_threshold",
            "new_weights", "n_promotions_evaluated"} <= set(entry)
    # Weights remain normalized-ish and positive after calibration.
    assert all(w > 0 for w in loop.score_weights.values())


def test_calibrate_noop_without_matured_promotions(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    _record_diverse(loop, "OnlyCo", n=3)
    loop.apply_promotion("OnlyCo", "instant")
    loop.calibrate()  # only one promotion, no post-promo data → no calibration
    assert loop.calibration_history == []


# ─── TOTAL QUERIES ───────────────────────────────────────────────────────────


def test_total_queries_includes_historical(tmp_path):
    loop = LearningLoop(str(tmp_path / "logs"))
    loop._historical_queries = 7
    _record_diverse(loop, "NexCore", n=3)
    assert loop.total_queries == 10
    assert loop.get_stats()["total_queries"] == 10
