"""Tests for liverag.policy — profiler, quality judge, corrections, trust, cost."""
import pytest

from liverag.policy import (
    CorrectionEngine,
    CostEstimator,
    QueryProfiler,
    RetrievalQualityJudge,
    TrustLayer,
)

# ─── QUERY PROFILER ──────────────────────────────────────────────────────────


def test_profiler_customer_support_intent():
    profile = QueryProfiler().classify("I need a refund for my subscription billing error")
    assert profile.intent == "customer_support"
    assert profile.risk == "normal"
    assert profile.complexity == "low"
    assert profile.latency_budget_ms == pytest.approx(90.0)


def test_profiler_research_analytics_high_complexity():
    profile = QueryProfiler().classify("Compare the revenue trend versus last year")
    assert profile.intent == "research_analytics"
    assert profile.complexity == "high"
    assert profile.latency_budget_ms == pytest.approx(250.0)


def test_profiler_medium_complexity_budget():
    query = ("please give me a detailed plain summary describing everything "
             "regarding the company roadmap today")
    profile = QueryProfiler().classify(query)
    assert profile.intent == "general_qa"
    assert profile.complexity == "medium"
    assert profile.latency_budget_ms == pytest.approx(140.0)


def test_profiler_high_risk_detection():
    profile = QueryProfiler().classify("Give me the exact citation as compliance evidence")
    assert profile.risk == "high"
    profile = QueryProfiler().classify("What color is the logo?")
    assert profile.risk == "normal"
    assert profile.intent == "general_qa"


# ─── RETRIEVAL QUALITY JUDGE ─────────────────────────────────────────────────


def test_judge_good_band():
    score, band = RetrievalQualityJudge().score(5, 1.0, 1.0)
    assert score == pytest.approx(1.0)
    assert band == "good"


def test_judge_ambiguous_band():
    # 0.35*1.0 + 0.30*0.5 + 0.35*0.2 = 0.57
    score, band = RetrievalQualityJudge().score(5, 0.5, 0.2)
    assert score == pytest.approx(0.57)
    assert band == "ambiguous"


def test_judge_bad_band():
    score, band = RetrievalQualityJudge().score(0, 0.0, 0.0)
    assert score == pytest.approx(0.0)
    assert band == "bad"


def test_judge_clamps_out_of_range_confidence():
    score, _ = RetrievalQualityJudge().score(10, 5.0, -2.0)
    # source signal capped at 1.0, confidences clamped to [0, 1]
    assert score == pytest.approx(0.35 + 0.30 + 0.0)


# ─── CORRECTION ENGINE ───────────────────────────────────────────────────────


def test_correction_plans():
    engine = CorrectionEngine()
    assert engine.plan("good", "instant", "high") == "none"
    assert engine.plan("bad", "instant", "low") == "retry_standard"
    assert engine.plan("bad", "standard", "low") == "retry_deep"
    assert engine.plan("bad", "deep", "high") == "retry_standard"
    assert engine.plan("ambiguous", "standard", "high") == "retry_deep"
    assert engine.plan("ambiguous", "deep", "high") == "none"
    assert engine.plan("ambiguous", "standard", "low") == "none"


# ─── TRUST LAYER ─────────────────────────────────────────────────────────────

_SOURCES = [
    "NexCore was founded in 2019 in Berlin and builds analytics dashboards.",
    "DataFlow develops streaming connectors for cloud warehouses.",
]


def test_trust_grounded_answer_no_abstain():
    trust = TrustLayer().validate(
        "NexCore was founded in 2019 in Berlin.", _SOURCES, 0.9
    )
    assert trust["grounding_score"] >= 0.9
    assert trust["citation_count"] >= 1
    assert trust["should_abstain"] is False
    assert 0.0 <= trust["final_confidence"] <= 1.0
    assert trust["final_confidence"] > 0.7
    assert all("source_idx" in c and "overlap_ratio" in c for c in trust["citations"])


def test_trust_low_confidence_abstains():
    trust = TrustLayer().validate(
        "NexCore was founded in 2019 in Berlin.", _SOURCES, 0.1
    )
    assert trust["should_abstain"] is True


def test_trust_ungrounded_answer_abstains():
    trust = TrustLayer().validate(
        "Purple elephants juggle flaming bananas underwater.", _SOURCES, 0.4
    )
    assert trust["grounding_score"] < 0.20
    assert trust["should_abstain"] is True


def test_trust_citations_and_grounding_edge_cases():
    layer = TrustLayer()
    assert layer.extract_citations("", _SOURCES) == []
    assert layer.extract_citations("an answer", []) == []
    assert layer.score_grounding("", _SOURCES) == 0.0
    assert layer.score_grounding("answer text", []) == 0.0
    # Unrelated answer → no citation passes the 10% overlap threshold.
    assert layer.extract_citations("zebra xylophone quartz", _SOURCES) == []


def test_trust_final_confidence_blend():
    layer = TrustLayer()
    answer = "NexCore was founded in 2019 in Berlin."
    trust = layer.validate(answer, _SOURCES, 0.8)
    grounding = layer.score_grounding(answer, _SOURCES)
    coverage = len(layer.extract_citations(answer, _SOURCES)) / len(_SOURCES)
    expected = round(0.50 * 0.8 + 0.30 * grounding + 0.20 * coverage, 3)
    assert trust["final_confidence"] == pytest.approx(expected)


# ─── COST ESTIMATOR ──────────────────────────────────────────────────────────


def test_cost_estimator_tokens():
    assert CostEstimator.estimate_tokens("abcd" * 100) == 100
    assert CostEstimator.estimate_tokens("") == 1  # floor at 1 token


def test_cost_estimator_cost():
    est = CostEstimator(input_per_million=0.15, output_per_million=0.60)
    cost = est.estimate_cost_usd("a" * 400, "b" * 800)  # 100 in, 200 out tokens
    expected = (100 / 1_000_000) * 0.15 + (200 / 1_000_000) * 0.60
    assert cost == pytest.approx(expected)


def test_cost_estimator_custom_pricing():
    est = CostEstimator(input_per_million=1.0, output_per_million=2.0)
    cost = est.estimate_cost_usd("a" * 4_000_000, "b" * 4_000_000)
    assert cost == pytest.approx(1.0 + 2.0)
