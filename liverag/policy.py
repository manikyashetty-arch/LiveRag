"""
Policy modules for LiveRAG runtime decisions.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass
class QueryProfile:
    intent: str
    complexity: str
    risk: str
    latency_budget_ms: float


class QueryProfiler:
    """Classify query intent and complexity for policy control."""

    _SUPPORT_WORDS = {"refund", "policy", "billing", "subscription", "ticket", "error", "support"}
    _ANALYTICS_WORDS = {"compare", "trend", "impact", "versus", "relationship", "analysis"}
    _RISK_WORDS = {"exact", "citation", "proof", "evidence", "compliance", "guarantee"}

    def classify(self, query: str) -> QueryProfile:
        q = query.lower()
        words = set(re.findall(r"\w+", q))

        if words & self._SUPPORT_WORDS:
            intent = "customer_support"
        elif words & self._ANALYTICS_WORDS:
            intent = "research_analytics"
        else:
            intent = "general_qa"

        if any(k in q for k in ("compare", "relationship", "affect", "versus", "impact")):
            complexity = "high"
        elif len(words) >= 10:
            complexity = "medium"
        else:
            complexity = "low"

        risk = "high" if bool(words & self._RISK_WORDS) else "normal"
        latency_budget_ms = 250.0 if complexity == "high" else (140.0 if complexity == "medium" else 90.0)
        return QueryProfile(intent=intent, complexity=complexity, risk=risk, latency_budget_ms=latency_budget_ms)


class RetrievalQualityJudge:
    """Lightweight retrieval evaluator inspired by corrective-RAG patterns."""

    def score(self, source_count: int, retrieval_confidence: float, answer_confidence: float) -> tuple[float, str]:
        source_signal = min(source_count / 5.0, 1.0)
        quality = (
            0.35 * source_signal
            + 0.30 * min(max(retrieval_confidence, 0.0), 1.0)
            + 0.35 * min(max(answer_confidence, 0.0), 1.0)
        )
        if quality >= 0.70:
            return round(quality, 3), "good"
        if quality >= 0.50:
            return round(quality, 3), "ambiguous"
        return round(quality, 3), "bad"


class CorrectionEngine:
    """Choose correction action from quality signal and current tier."""

    def plan(self, quality_band: str, tier_used: str, complexity: str) -> str:
        if quality_band == "good":
            return "none"
        if quality_band == "bad":
            if tier_used == "instant":
                return "retry_standard"
            if tier_used == "standard":
                return "retry_deep"
            return "retry_standard"
        # ambiguous
        if complexity == "high" and tier_used != "deep":
            return "retry_deep"
        return "none"


class CostEstimator:
    """Simple OpenAI-style cost estimator using token heuristics."""

    def __init__(self, input_per_million: float = 0.15, output_per_million: float = 0.60):
        self.input_per_million = input_per_million
        self.output_per_million = output_per_million

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    def estimate_cost_usd(self, input_text: str, output_text: str) -> float:
        in_tokens = self.estimate_tokens(input_text)
        out_tokens = self.estimate_tokens(output_text)
        return (
            (in_tokens / 1_000_000) * self.input_per_million
            + (out_tokens / 1_000_000) * self.output_per_million
        )


@dataclass
class ExecutionPlan:
    """How much compute a single query gets."""
    rerank_pool: int
    top_k: int
    use_llm: bool
    max_tokens: int
    difficulty: float
    reason: str


class AdaptiveExecutionController:
    """
    Turns the fixed retrieve→rerank→synthesize pipeline into a budget-aware,
    difficulty-adaptive one. This is what keeps LiveRAG *fast and cheap*: the
    most expensive step (LLM synthesis) is skipped whenever a query is easy and
    the extractive answer is already well-grounded, and the candidate pool is
    sized to the query instead of a fixed constant.

    Nothing here is static: the grounding bar at which it is safe to skip the
    LLM is *learned* from observed outcomes. Each time the LLM IS used, the
    controller measures how much it actually improved grounding over the
    cheap extractive answer; if the lift is consistently small, it lowers the
    bar and skips more often (saving cost/latency); if the lift is large, it
    raises the bar and spends more readily.
    """

    def __init__(
        self,
        base_pool: int = 30,
        min_pool: int = 8,
        max_pool: int = 80,
        skip_llm_grounding_threshold: float = 0.80,
        alpha: float = 0.1,
    ):
        self.base_pool = base_pool
        self.min_pool = min_pool
        self.max_pool = max_pool
        # Learned: extractive answers grounded above this skip the LLM.
        self.skip_llm_grounding_threshold = skip_llm_grounding_threshold
        self.alpha = alpha  # EWMA rate for learning

        # Running estimate of how much the LLM lifts grounding over extractive.
        self._llm_lift_ewma = 0.15
        self._calls_saved = 0
        self._calls_spent = 0

    def estimate_difficulty(
        self,
        query: str,
        complexity: str,
        entity_count: int,
        retrieval_top_score: float,
    ) -> float:
        """
        Cheap 0..1 difficulty estimate from structural + retrieval signals.
        Higher = harder = worth more compute. No hand-tuned keyword lists.
        """
        words = max(len(query.split()), 1)
        length_signal = min(words / 30.0, 1.0)
        complexity_signal = {"high": 1.0, "medium": 0.5, "low": 0.1}.get(complexity, 0.3)
        entity_signal = min(entity_count / 3.0, 1.0)
        # A weak top retrieval score means the answer isn't sitting in one
        # obvious passage — harder.
        retrieval_signal = 1.0 - min(max(retrieval_top_score, 0.0), 1.0)
        difficulty = (
            0.30 * complexity_signal
            + 0.25 * retrieval_signal
            + 0.25 * entity_signal
            + 0.20 * length_signal
        )
        return round(min(1.0, max(0.0, difficulty)), 3)

    def plan_retrieval(self, difficulty: float) -> int:
        """Candidate-pool width scaled to difficulty (easy → small → fast)."""
        pool = int(self.min_pool + (self.max_pool - self.min_pool) * difficulty)
        return max(self.min_pool, min(self.max_pool, pool))

    def plan_top_k(self, difficulty: float, base: int = 5, hard: int = 15) -> int:
        """
        How many reranked passages to actually answer from. Multi-hop / hard
        queries need MORE evidence in context (their answer doc is often the
        2nd-3rd ranked, not the 1st), so breadth scales with difficulty. Easy
        factoids stay narrow (cheaper, less distraction). Dataset-agnostic —
        keyed to the query's difficulty, not to any dataset.
        """
        k = int(round(base + (hard - base) * difficulty))
        return max(base, min(hard, k))

    def should_use_llm(self, difficulty: float, extractive_grounding: float,
                       llm_available: bool) -> tuple[bool, str]:
        """
        Decide whether to spend an LLM call. Skips when the extractive answer is
        already grounded above the *learned* bar and the query is not hard.
        """
        if not llm_available:
            return False, "no LLM configured"
        # Hard queries always get the LLM — synthesis across passages matters most there.
        if difficulty >= 0.6:
            return True, f"hard query (difficulty={difficulty})"
        if extractive_grounding >= self.skip_llm_grounding_threshold:
            self._calls_saved += 1
            return False, (
                f"extractive already grounded {extractive_grounding:.2f} "
                f">= learned bar {self.skip_llm_grounding_threshold:.2f} — LLM skipped"
            )
        return True, f"extractive grounding {extractive_grounding:.2f} below bar"

    def record_llm_outcome(self, extractive_grounding: float, llm_grounding: float):
        """
        Learn from a query where the LLM WAS used: how much did it lift
        grounding over the cheap extractive answer? Adapt the skip bar so we
        spend tokens only where they pay off.
        """
        self._calls_spent += 1
        lift = max(0.0, llm_grounding - extractive_grounding)
        self._llm_lift_ewma = (
            (1 - self.alpha) * self._llm_lift_ewma + self.alpha * lift
        )
        # Small average lift → trust extractive more often → lower the bar.
        # Large average lift → the LLM earns its cost → raise the bar.
        target = 0.70 + min(self._llm_lift_ewma, 0.20)  # in [0.70, 0.90]
        self.skip_llm_grounding_threshold = round(
            (1 - self.alpha) * self.skip_llm_grounding_threshold + self.alpha * target,
            3,
        )

    def stats(self) -> dict:
        total = self._calls_saved + self._calls_spent
        return {
            "llm_calls_saved": self._calls_saved,
            "llm_calls_spent": self._calls_spent,
            "llm_skip_rate": round(self._calls_saved / total, 3) if total else 0.0,
            "learned_skip_grounding_threshold": self.skip_llm_grounding_threshold,
            "observed_llm_grounding_lift": round(self._llm_lift_ewma, 3),
        }


class TrustLayer:
    """
    Evidence-grounding and abstain logic for production trust.
    Extracts citations from answer text, scores grounding coverage,
    and decides whether to abstain when evidence is too weak.
    """

    def __init__(self, abstain_threshold: float = 0.35, min_citation_coverage: float = 0.3):
        self.abstain_threshold = abstain_threshold
        self.min_citation_coverage = min_citation_coverage

    def extract_citations(self, answer: str, source_texts: list[str]) -> list[dict]:
        """Find which source passages are actually reflected in the answer."""
        if not answer or not source_texts:
            return []
        answer_lower = answer.lower()
        answer_words = set(re.findall(r"\w+", answer_lower)) - {
            "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "or",
        }
        citations = []
        for idx, src in enumerate(source_texts):
            src_words = set(re.findall(r"\w+", src.lower())) - {
                "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "or",
            }
            if not src_words:
                continue
            overlap = len(answer_words & src_words)
            coverage = overlap / len(src_words)
            if coverage >= 0.10:
                citations.append({"source_idx": idx, "overlap_ratio": round(coverage, 3)})
        return citations

    def score_grounding(self, answer: str, source_texts: list[str]) -> float:
        """Fraction of answer content words traceable to at least one source."""
        if not answer or not source_texts:
            return 0.0
        answer_words = set(re.findall(r"\w+", answer.lower())) - {
            "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "or",
        }
        if not answer_words:
            return 0.0
        all_source_words = set()
        for src in source_texts:
            all_source_words |= set(re.findall(r"\w+", src.lower()))
        grounded = len(answer_words & all_source_words)
        return round(grounded / len(answer_words), 3)

    def validate(
        self,
        answer: str,
        source_texts: list[str],
        self_eval_confidence: float,
    ) -> dict:
        """
        Full trust validation.
        Returns dict with grounding_score, citation_count, should_abstain, final_confidence.
        """
        citations = self.extract_citations(answer, source_texts)
        grounding = self.score_grounding(answer, source_texts)
        citation_coverage = len(citations) / max(len(source_texts), 1)

        should_abstain = (
            self_eval_confidence < self.abstain_threshold
            or (grounding < 0.20 and self_eval_confidence < 0.50)
        )

        final_confidence = round(
            0.50 * self_eval_confidence + 0.30 * grounding + 0.20 * citation_coverage,
            3,
        )

        return {
            "grounding_score": grounding,
            "citation_count": len(citations),
            "citation_coverage": round(citation_coverage, 3),
            "citations": citations,
            "should_abstain": should_abstain,
            "final_confidence": final_confidence,
        }
