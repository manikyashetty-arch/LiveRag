"""
Learning Loop for LiveRAG.
Tracks query patterns, answer quality, and makes promotion/demotion decisions.
This is the core innovation: the system learns what to precompute from actual usage.

Inspired by OpenClaw's self-improving memory written as human-readable markdown.
"""
import hashlib
import json
import logging
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field, fields, asdict

logger = logging.getLogger(__name__)

# Bounds on in-memory history so long-running processes don't grow unbounded.
_MAX_QUERY_LOG = 5000
_MAX_FAILED_QUERIES = 500
_MAX_PROMOTION_HISTORY = 1000


@dataclass
class QueryRecord:
    query: str
    timestamp: float
    entities_hit: list[str]
    tier_used: str  # 'instant', 'standard', 'deep'
    latency_ms: float
    answer_accepted: bool = True
    user_corrected: bool = False
    follow_up_asked: bool = False
    relevance_score: float = 1.0


@dataclass
class EntityStats:
    entity: str
    query_count: int = 0
    total_latency_ms: float = 0.0
    corrections: int = 0
    follow_ups: int = 0
    last_queried: float = 0.0
    first_queried: float = 0.0
    tier: str = 'standard'  # 'instant', 'standard', 'deep'
    promotion_score: float = 0.0
    relevance_sum: float = 0.0      # accumulated self-eval relevance
    relevance_n: int = 0
    latency_n: int = 0              # latency samples (excludes ~0ms cache hits)
    queries_since_promotion: int = 0
    # Exponentially-decayed query count: an absolute, stationary popularity
    # signal (unlike max-normalization, which makes scores relative and O(n²)).
    decayed_count: float = 0.0
    decay_updated_at: float = 0.0
    # Distinct query signatures seen for this entity (capped). Promotion
    # requires diversity here — defends against popularity poisoning, where
    # an attacker spams one query to force-promote a poisoned entity.
    distinct_query_sigs: list = field(default_factory=list)
    # Deterministic holdout: control-group entities are never promoted, so the
    # promoted-vs-control delta is a measured causal lift, not marketing.
    holdout: bool = False
    # Post-promotion outcome tracking (for honest lift measurement)
    post_promo_latency_sum: float = 0.0
    post_promo_latency_n: int = 0
    post_promo_relevance_sum: float = 0.0
    post_promo_relevance_n: int = 0

    @property
    def avg_latency_ms(self) -> float:
        # Divide by latency samples, not query_count — cache hits count as
        # demand (query_count) but contribute no latency sample, so using
        # query_count here would deflate the average toward zero.
        denom = self.latency_n if self.latency_n else self.query_count
        return self.total_latency_ms / max(denom, 1)

    @property
    def accuracy_rate(self) -> float:
        if self.query_count == 0:
            return 1.0
        return 1.0 - (self.corrections / self.query_count)

    @property
    def avg_relevance(self) -> float:
        if self.relevance_n == 0:
            return 1.0
        return self.relevance_sum / self.relevance_n

    @property
    def quality(self) -> float:
        """Blended answer-quality signal: corrections + self-eval relevance."""
        return 0.5 * self.accuracy_rate + 0.5 * self.avg_relevance

    def update_decayed_count(self, now: float, half_life_days: float = 7.0):
        """Apply exponential decay to the popularity counter, then add 1."""
        if self.decay_updated_at > 0 and now > self.decay_updated_at:
            elapsed_days = (now - self.decay_updated_at) / 86400
            self.decayed_count *= 0.5 ** (elapsed_days / half_life_days)
        self.decayed_count += 1.0
        self.decay_updated_at = now

    @property
    def days_since_last_query(self) -> float:
        if self.last_queried == 0:
            return float('inf')
        return (time.time() - self.last_queried) / 86400


class LearningLoop:
    """
    Tracks usage patterns and makes promotion/demotion decisions.
    Writes state as human-readable markdown (OpenClaw-inspired).

    Thresholds and weights are now adaptive — they start with sensible defaults
    and are calibrated over time based on whether promotions actually improved
    answer quality (measured via self-eval scores).
    """

    # Class-level defaults kept for reference / backwards compatibility
    PROMOTE_QUERY_COUNT = 3       # Queries needed before considering promotion
    PROMOTE_SCORE_THRESHOLD = 0.6  # Score needed for promotion to instant
    DEMOTE_DAYS_INACTIVE = 30     # Days without queries before demotion
    DEMOTE_ACCURACY_THRESHOLD = 0.5  # Below this accuracy, demote

    def __init__(self, storage_dir: str = "./learning_logs"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.query_log: list[QueryRecord] = []
        self.entity_stats: dict[str, EntityStats] = defaultdict(
            lambda: EntityStats(entity="unknown")
        )
        self.failed_queries: list[dict] = []
        self.promotion_history: list[dict] = []

        # ── Adaptive thresholds (start with defaults, calibrate over time) ──
        self.promote_query_count = 3
        self.promote_score_threshold = 0.6
        self.demote_days_inactive = 30
        self.demote_accuracy_threshold = 0.5

        # Popularity decay half-life (days) for the frequency signal.
        self.promotion_half_life_days = 7.0
        # Minimum number of DISTINCT query phrasings before an entity can be
        # promoted (popularity-poisoning defense).
        self.min_distinct_queries = 2
        # Fraction (percent) of promotion-eligible entities deterministically
        # held out as a control group. 0 disables the experiment.
        self.holdout_pct = 10
        # Minimum promotion-time quality — never cache known-bad entities
        # into the trusted instant tier.
        self.min_promotion_quality = 0.5
        # Per-install secret salt for holdout assignment. Without a secret,
        # md5(entity) is offline-predictable and an attacker who controls
        # ingested entity names could choose which arm an entity lands in.
        # Generated once and persisted with the learning state.
        self.holdout_seed = os.urandom(16).hex()

        # ── Adaptive weights (start equal-ish, calibrate from data) ──────────
        # NOTE: "quality" replaced the old "correction" weight. Corrections used
        # to RAISE promotion score, which promoted frequently-wrong entities
        # into the trusted fast path. Quality rewards entities whose answers
        # are accepted and relevant.
        self.score_weights = {
            "frequency": 0.40,
            "latency": 0.15,
            "quality": 0.25,
            "recency": 0.20,
        }

        # ── Calibration history ───────────────────────────────────────────────
        self.calibration_history: list[dict] = []

        # Queries recorded in previous sessions (restored from disk).
        self._historical_queries = 0

        # ── Restore persisted learning state from previous sessions ──────────
        self.load_state()

    @staticmethod
    def _query_signature(query: str) -> str:
        """Stable signature for one query phrasing (for diversity gating)."""
        normalized = re.sub(r"\W+", " ", query.lower()).strip()
        normalized = re.sub(r"\s+", " ", normalized)
        return hashlib.md5(normalized.encode()).hexdigest()[:12]

    @staticmethod
    def _holdout_assignment(entity: str, holdout_pct: int, seed: str = "") -> bool:
        """
        Deterministic control-group assignment: stable across restarts and
        reproducible in experiments (no RNG at decision time). The optional
        `seed` is a per-install secret salt — without it the bucket is
        offline-predictable, letting an attacker who controls ingested entity
        names choose which arm an entity lands in.
        """
        if holdout_pct <= 0:
            return False
        digest = hashlib.md5((seed + "\x00" + entity).encode()).hexdigest()
        bucket = int(digest[:8], 16) % 100
        return bucket < holdout_pct

    def record_query(self, record: QueryRecord):
        """Record a query and update entity stats."""
        self.query_log.append(record)
        if len(self.query_log) > _MAX_QUERY_LOG:
            dropped = len(self.query_log) - _MAX_QUERY_LOG
            self.query_log = self.query_log[dropped:]
            self._historical_queries += dropped

        query_sig = self._query_signature(record.query)

        for entity in record.entities_hit:
            stats = self.entity_stats[entity]
            if stats.entity == "unknown":
                stats.entity = entity
                stats.first_queried = record.timestamp

            # Cached hits count as DEMAND (frequency/recency/distinct
            # phrasings) so they can still drive promotion, but their ~0ms
            # latency and replayed confidence must NOT pollute the
            # latency/quality signals or the holdout lift measurement.
            is_cached = record.tier_used == 'cached'

            stats.query_count += 1
            stats.last_queried = record.timestamp
            stats.update_decayed_count(
                record.timestamp, self.promotion_half_life_days
            )
            if query_sig not in stats.distinct_query_sigs:
                stats.distinct_query_sigs.append(query_sig)
                if len(stats.distinct_query_sigs) > 50:
                    stats.distinct_query_sigs = stats.distinct_query_sigs[-50:]

            if not is_cached:
                stats.total_latency_ms += record.latency_ms
                stats.latency_n += 1
                stats.relevance_sum += record.relevance_score
                stats.relevance_n += 1
                if stats.tier == 'instant':
                    stats.queries_since_promotion += 1
                    stats.post_promo_latency_sum += record.latency_ms
                    stats.post_promo_latency_n += 1
                    stats.post_promo_relevance_sum += record.relevance_score
                    stats.post_promo_relevance_n += 1

            if record.user_corrected:
                stats.corrections += 1
            if record.follow_up_asked:
                stats.follow_ups += 1

        # Track failed queries
        if record.user_corrected or not record.answer_accepted:
            self.failed_queries.append({
                'query': record.query,
                'timestamp': record.timestamp,
                'tier': record.tier_used,
            })
            if len(self.failed_queries) > _MAX_FAILED_QUERIES:
                self.failed_queries = self.failed_queries[-_MAX_FAILED_QUERIES:]

    def compute_promotion_scores(self) -> dict[str, float]:
        """
        Compute a promotion score for each entity.
        Higher score = stronger case for precomputation.

        Factors (weights are adaptive — see calibrate()):
        - Frequency: exponentially-decayed absolute query rate. Absolute (not
          max-normalized) so thresholds are stationary and one ultra-hot
          entity can't suppress every other entity's score.
        - Latency: slow queries benefit most from precomputation.
        - Quality: accepted + relevant answers are safe to cache; frequently
          corrected entities must NOT be promoted into the trusted fast path.
        - Recency: recent traffic matters more.
        """
        scores = {}
        now = time.time()

        for entity, stats in self.entity_stats.items():
            if stats.query_count == 0:
                scores[entity] = 0.0
                continue

            # Frequency (0-1): saturating function of the decayed query count.
            # Reaches ~0.63 at promote_query_count queries, ~0.95 at 3x that.
            freq_score = 1.0 - math.exp(
                -stats.decayed_count / max(self.promote_query_count, 1)
            )

            # Latency score (0-1): high latency = more value in precomputing
            latency_score = min(stats.avg_latency_ms / 1000.0, 1.0)

            # Quality score (0-1): blend of correction-based accuracy and
            # self-eval relevance.
            quality_score = stats.quality

            # Recency score (0-1): recent queries matter more
            days_old = (now - stats.last_queried) / 86400
            recency_score = max(0, 1.0 - days_old / 30)

            # Composite score using adaptive weights
            score = (
                self.score_weights["frequency"] * freq_score +
                self.score_weights["latency"] * latency_score +
                self.score_weights["quality"] * quality_score +
                self.score_weights["recency"] * recency_score
            )

            scores[entity] = round(score, 4)
            stats.promotion_score = score

        return scores

    def get_promotion_decisions(self) -> dict[str, list[str]]:
        """
        Decide which entities to promote, demote, hold out, or flag.
        Uses adaptive thresholds (self.promote_score_threshold etc).
        Returns dict with keys: 'promote', 'demote', 'holdout', 'flag_for_review'.

        Promotion gates (all must pass):
          - score >= threshold and query_count >= promote_query_count
          - distinct query phrasings >= min_distinct_queries
            (popularity-poisoning defense: one spammed query can't promote)
          - quality >= min_promotion_quality
            (never cache known-bad entities into the trusted fast path)
          - not in the deterministic holdout control group
        """
        scores = self.compute_promotion_scores()
        decisions = {
            'promote': [],     # Should be precomputed (moved to instant tier)
            'demote': [],      # Should be demoted back to standard RAG
            'holdout': [],     # Eligible but kept as control group
            'flag_for_review': [],  # Need human review
        }

        for entity, score in scores.items():
            stats = self.entity_stats[entity]

            eligible = (
                score >= self.promote_score_threshold
                and stats.query_count >= self.promote_query_count
                and stats.tier != 'instant'
            )

            if eligible:
                if len(stats.distinct_query_sigs) < self.min_distinct_queries:
                    # Hot but monotonous traffic — likely spam/poisoning attempt
                    pass
                elif stats.quality < self.min_promotion_quality:
                    decisions['flag_for_review'].append(entity)
                elif self._holdout_assignment(entity, self.holdout_pct, self.holdout_seed):
                    stats.holdout = True
                    decisions['holdout'].append(entity)
                else:
                    decisions['promote'].append(entity)

            # Demote: inactive or low accuracy + currently instant
            elif stats.tier == 'instant':
                if stats.days_since_last_query > self.demote_days_inactive:
                    decisions['demote'].append(entity)
                elif (stats.queries_since_promotion >= 3
                        and stats.quality < self.demote_accuracy_threshold):
                    # Auto-demote: a low-quality EUU must not keep serving the
                    # fast path while waiting for a human to read a flag.
                    decisions['demote'].append(entity)
                    if entity not in decisions['flag_for_review']:
                        decisions['flag_for_review'].append(entity)

            # Flag: many corrections regardless of tier
            if stats.corrections >= 3 and entity not in decisions['flag_for_review']:
                decisions['flag_for_review'].append(entity)

        return decisions

    def get_learning_lift(self) -> dict:
        """
        Measured causal lift of promotion: promoted entities vs the
        deterministic holdout control group. This is the falsifiable number
        behind any "self-improving" claim.
        """
        promoted = [
            s for s in self.entity_stats.values()
            if s.tier == 'instant' and s.post_promo_latency_n > 0
        ]
        control = [
            s for s in self.entity_stats.values()
            if s.holdout and s.query_count > 0
        ]

        def _group_metrics(group: list) -> dict:
            n_queries = sum(s.post_promo_latency_n for s in group)
            if group and n_queries:
                latency = sum(s.post_promo_latency_sum for s in group) / n_queries
                relevance = (
                    sum(s.post_promo_relevance_sum for s in group)
                    / max(sum(s.post_promo_relevance_n for s in group), 1)
                )
                return {'entities': len(group), 'queries': n_queries,
                        'avg_latency_ms': round(latency, 2),
                        'avg_relevance': round(relevance, 3)}
            # Control entities never promote, so use their overall stats.
            if group:
                latency = (
                    sum(s.total_latency_ms for s in group)
                    / max(sum(s.query_count for s in group), 1)
                )
                relevance = (
                    sum(s.relevance_sum for s in group)
                    / max(sum(s.relevance_n for s in group), 1)
                )
                return {'entities': len(group),
                        'queries': sum(s.query_count for s in group),
                        'avg_latency_ms': round(latency, 2),
                        'avg_relevance': round(relevance, 3)}
            return {'entities': 0, 'queries': 0,
                    'avg_latency_ms': None, 'avg_relevance': None}

        promoted_m = _group_metrics(promoted)
        control_m = _group_metrics(control)

        lift = {}
        if promoted_m['avg_latency_ms'] is not None and control_m['avg_latency_ms']:
            lift['latency_reduction_pct'] = round(
                100 * (1 - promoted_m['avg_latency_ms'] / control_m['avg_latency_ms']), 1
            )
        if promoted_m['avg_relevance'] is not None and control_m['avg_relevance']:
            lift['relevance_delta'] = round(
                promoted_m['avg_relevance'] - control_m['avg_relevance'], 3
            )

        return {
            'promoted': promoted_m,
            'control': control_m,
            'lift': lift,
            'holdout_pct': self.holdout_pct,
            'note': (
                'Lift compares post-promotion queries of promoted entities '
                'against promotion-eligible holdout entities that stayed on '
                'the standard path.'
            ),
        }

    def apply_promotion(self, entity: str, new_tier: str):
        """Record a promotion/demotion."""
        stats = self.entity_stats[entity]
        if stats.entity == "unknown":
            stats.entity = entity
        old_tier = stats.tier
        stats.tier = new_tier
        if new_tier == 'instant':
            stats.queries_since_promotion = 0
        self.promotion_history.append({
            'entity': entity,
            'from_tier': old_tier,
            'to_tier': new_tier,
            'timestamp': time.time(),
            'query_count_at_change': stats.query_count,
            'promotion_score': stats.promotion_score,
            'accuracy_after': None,  # Filled in by calibrate() once post-promotion data exists
        })
        if len(self.promotion_history) > _MAX_PROMOTION_HISTORY:
            self.promotion_history = self.promotion_history[-_MAX_PROMOTION_HISTORY:]

    def _fill_post_promotion_accuracy(self):
        """
        Backfill `accuracy_after` on promotion events once the promoted entity
        has accumulated enough post-promotion queries to judge the outcome.
        Blends correction-based accuracy with self-eval relevance.
        """
        for promo in self.promotion_history:
            if promo.get('accuracy_after') is not None:
                continue
            if promo.get('to_tier') != 'instant':
                continue
            stats = self.entity_stats.get(promo.get('entity'))
            if stats is None or stats.queries_since_promotion < 2:
                continue
            promo['accuracy_after'] = round(
                0.5 * stats.accuracy_rate + 0.5 * stats.avg_relevance, 3
            )

    def calibrate(self):
        """
        Adjust thresholds and weights based on whether previous
        promotion decisions actually improved answer quality.

        Called automatically after each evolve() cycle.
        """
        # First, backfill outcome data for promotions that have matured.
        self._fill_post_promotion_accuracy()

        # Look at entities promoted in recent cycles
        recent_promotions = [p for p in self.promotion_history
                             if p.get('accuracy_after') is not None]

        if len(recent_promotions) < 2:
            return  # Not enough data to calibrate

        # Evaluate: did promoted entities get better?
        accuracy_scores = []
        for promo in recent_promotions[-10:]:  # last 10 promotions
            entity = promo['entity']
            if entity in self.entity_stats:
                accuracy_scores.append(self.entity_stats[entity].accuracy_rate)

        if not accuracy_scores:
            return

        avg_accuracy = sum(accuracy_scores) / len(accuracy_scores)

        # Adjust promotion threshold
        old_threshold = self.promote_score_threshold
        if avg_accuracy > 0.85:
            # Promotions working well → be more aggressive
            self.promote_score_threshold = max(0.3, self.promote_score_threshold - 0.05)
        elif avg_accuracy < 0.6:
            # Promotions not helping → be more conservative
            self.promote_score_threshold = min(0.9, self.promote_score_threshold + 0.05)

        # Adjust score weights based on which factors correlate with successful promotions
        # Simple approach: compute correlation between each factor and post-promotion accuracy
        factor_correlations = {"frequency": 0, "latency": 0, "quality": 0, "recency": 0}

        for promo in recent_promotions[-10:]:
            entity = promo['entity']
            if entity not in self.entity_stats:
                continue
            stats = self.entity_stats[entity]
            accuracy = stats.accuracy_rate

            # Higher accuracy after promotion = this factor predicted well
            freq = 1.0 - math.exp(
                -stats.decayed_count / max(self.promote_query_count, 1)
            )
            factor_correlations["frequency"] += freq * accuracy
            factor_correlations["latency"] += min(stats.avg_latency_ms / 1000, 1.0) * accuracy
            factor_correlations["quality"] += stats.quality * accuracy
            days_old = (time.time() - stats.last_queried) / 86400 if stats.last_queried else 30
            factor_correlations["recency"] += max(0, 1.0 - days_old / 30) * accuracy

        # Normalize correlations to weights (sum to 1.0)
        total = sum(abs(v) for v in factor_correlations.values())
        if total > 0:
            new_weights = {k: max(0.05, abs(v) / total) for k, v in factor_correlations.items()}
            # Normalize to sum to 1.0
            weight_sum = sum(new_weights.values())
            new_weights = {k: round(v / weight_sum, 3) for k, v in new_weights.items()}

            # Smooth transition: 70% old weights + 30% new weights (avoid wild swings)
            for k in self.score_weights:
                self.score_weights[k] = round(
                    0.7 * self.score_weights[k] + 0.3 * new_weights.get(k, 0.25), 3
                )

        # Log calibration
        self.calibration_history.append({
            "timestamp": time.time(),
            "avg_accuracy": round(avg_accuracy, 3),
            "old_threshold": old_threshold,
            "new_threshold": self.promote_score_threshold,
            "new_weights": dict(self.score_weights),
            "n_promotions_evaluated": len(accuracy_scores),
        })

    def write_markdown_log(self) -> str:
        """
        Write the learning state as human-readable markdown.
        OpenClaw-inspired: memory should be readable by humans, not just machines.
        """
        lines = [
            "# LiveRAG Learning Log",
            f"\n**Generated**: {datetime.now().isoformat()}",
            f"**Total queries**: {self.total_queries}",
            f"**Tracked entities**: {len(self.entity_stats)}",
            "",
            "## Adaptive Thresholds",
            "",
            f"- **Promote score threshold**: {self.promote_score_threshold:.3f}",
            f"- **Promote query count**: {self.promote_query_count}",
            f"- **Demote days inactive**: {self.demote_days_inactive}",
            f"- **Demote accuracy threshold**: {self.demote_accuracy_threshold:.3f}",
            "",
            "## Score Weights",
            "",
        ]
        for k, v in self.score_weights.items():
            lines.append(f"- **{k}**: {v:.3f}")
        lines.append("")

        # Measured lift (promoted vs holdout control group)
        lift = self.get_learning_lift()
        lines.append("## Measured Learning Lift (promoted vs holdout control)")
        lines.append("")
        lines.append(
            f"- **Promoted**: {lift['promoted']['entities']} entities, "
            f"{lift['promoted']['queries']} queries, "
            f"avg latency {lift['promoted']['avg_latency_ms']}ms, "
            f"avg relevance {lift['promoted']['avg_relevance']}"
        )
        lines.append(
            f"- **Control (holdout {lift['holdout_pct']}%)**: "
            f"{lift['control']['entities']} entities, "
            f"{lift['control']['queries']} queries, "
            f"avg latency {lift['control']['avg_latency_ms']}ms, "
            f"avg relevance {lift['control']['avg_relevance']}"
        )
        if lift['lift']:
            lines.append(f"- **Lift**: {lift['lift']}")
        lines.append("")

        # Calibration history
        if self.calibration_history:
            lines.append("## Calibration History")
            lines.append("")
            for cal in self.calibration_history[-5:]:
                ts = datetime.fromtimestamp(cal['timestamp']).isoformat()
                lines.append(
                    f"- {ts}: avg_accuracy={cal['avg_accuracy']:.3f}, "
                    f"threshold {cal['old_threshold']:.3f} → {cal['new_threshold']:.3f}, "
                    f"n={cal['n_promotions_evaluated']}"
                )
            lines.append("")

        lines += [
            "## Entity Tiers",
            "",
        ]

        # Group by tier
        tiers = defaultdict(list)
        for entity, stats in self.entity_stats.items():
            tiers[stats.tier].append((entity, stats))

        for tier_name in ['instant', 'standard', 'deep']:
            entities = tiers.get(tier_name, [])
            lines.append(f"### {tier_name.title()} Tier ({len(entities)} entities)")
            for entity, stats in sorted(entities, key=lambda x: -x[1].query_count):
                lines.append(
                    f"- **{entity}**: {stats.query_count} queries, "
                    f"avg latency {stats.avg_latency_ms:.0f}ms, "
                    f"accuracy {stats.accuracy_rate:.0%}, "
                    f"score {stats.promotion_score:.3f}"
                )
            lines.append("")

        # Promotion history
        if self.promotion_history:
            lines.append("## Promotion History")
            for event in self.promotion_history[-20:]:
                lines.append(
                    f"- {event['entity']}: {event['from_tier']} → {event['to_tier']} "
                    f"(queries: {event['query_count_at_change']}, "
                    f"score: {event['promotion_score']:.3f})"
                )
            lines.append("")

        # Failed queries
        if self.failed_queries:
            lines.append("## Failed/Corrected Queries (for review)")
            for fq in self.failed_queries[-10:]:
                lines.append(f"- \"{fq['query']}\" (tier: {fq['tier']})")
            lines.append("")

        md = "\n".join(lines)

        # Save to file
        filepath = self.storage_dir / "learning_log.md"
        with open(filepath, 'w') as f:
            f.write(md)

        return md

    def write_failed_query_evolution_report(self) -> str:
        """
        Write a focused report mapping failed/corrected queries to later entity evolution.
        This is generated automatically during save_state().
        """
        lines = [
            "# Failed Query Evolution Report",
            f"\n**Generated**: {datetime.now().isoformat()}",
            f"**Failed/corrected queries**: {len(self.failed_queries)}",
            f"**Promotion events**: {len(self.promotion_history)}",
            "",
        ]

        if not self.failed_queries:
            lines.append("No failed/corrected queries tracked yet.")
            report = "\n".join(lines)
            filepath = self.storage_dir / "failed_query_evolution.md"
            with open(filepath, "w") as f:
                f.write(report)
            return report

        lines.append("## Current Promotion Criteria")
        lines.append(
            f"- score >= {self.promote_score_threshold:.3f} and queries >= {self.promote_query_count}"
        )
        lines.append(
            "- weights: " + ", ".join(f"{k}={v:.3f}" for k, v in self.score_weights.items())
        )
        lines.append("")
        lines.append("## Failed Query Breakdown")
        lines.append("")

        entity_names = set(self.entity_stats.keys())

        for idx, fq in enumerate(self.failed_queries, start=1):
            query = fq.get("query", "")
            failed_ts = float(fq.get("timestamp", 0) or 0)
            failed_tier = fq.get("tier", "unknown")
            lines.append(f"### {idx}. {query}")
            lines.append(f"- failed tier: `{failed_tier}`")
            lines.append(f"- failed at: `{datetime.fromtimestamp(failed_ts).isoformat() if failed_ts else 'n/a'}`")

            related = sorted(
                [e for e in entity_names if e.lower() in query.lower()],
                key=lambda x: (-len(x), x.lower()),
            )
            if not related:
                lines.append("- related entities: none detected in tracked entity stats")
                lines.append("")
                continue

            lines.append(f"- related entities ({len(related)}):")
            for entity in related[:8]:
                stats = self.entity_stats[entity]
                promotions_after = [
                    p
                    for p in self.promotion_history
                    if p.get("entity") == entity and float(p.get("timestamp", 0) or 0) >= failed_ts
                ]
                lines.append(
                    f"  - `{entity}` | tier={stats.tier} | queries={stats.query_count} "
                    f"| corrections={stats.corrections} | score={stats.promotion_score:.3f} "
                    f"| promoted_after_failure={len(promotions_after)}"
                )
            if len(related) > 8:
                lines.append(f"  - ... {len(related) - 8} more")
            lines.append("")

        report = "\n".join(lines)
        filepath = self.storage_dir / "failed_query_evolution.md"
        with open(filepath, "w") as f:
            f.write(report)
        return report

    def load_state(self):
        """
        Restore learning state persisted by a previous session.
        Without this, every restart silently resets entity tiers, promotion
        history, and calibrated thresholds.
        """
        filepath = self.storage_dir / "learning_state.json"
        if not filepath.exists():
            return
        try:
            with open(filepath) as f:
                state = json.load(f)
        except Exception as exc:  # noqa: BLE001 — corrupt state must not block startup
            logger.warning("Failed to load learning state: %s — starting fresh", exc)
            return

        known_fields = {f.name for f in fields(EntityStats)}
        for entity, raw in state.get('entity_stats', {}).items():
            data = {k: v for k, v in raw.items() if k in known_fields}
            data['entity'] = entity
            try:
                self.entity_stats[entity] = EntityStats(**data)
            except TypeError:
                continue

        self.promotion_history = state.get('promotion_history', [])
        self.failed_queries = state.get('failed_queries', [])
        self._historical_queries = int(state.get('total_queries', 0) or 0)
        # Restore the per-install holdout salt so control-group assignment is
        # stable across restarts.
        if state.get('holdout_seed'):
            self.holdout_seed = state['holdout_seed']

        thresholds = state.get('adaptive_thresholds', {})
        self.promote_query_count = int(
            thresholds.get('promote_query_count', self.promote_query_count))
        self.promote_score_threshold = float(
            thresholds.get('promote_score_threshold', self.promote_score_threshold))
        self.demote_days_inactive = float(
            thresholds.get('demote_days_inactive', self.demote_days_inactive))
        self.demote_accuracy_threshold = float(
            thresholds.get('demote_accuracy_threshold', self.demote_accuracy_threshold))

        saved_weights = dict(state.get('score_weights', {}))
        # Legacy state used a "correction" weight (replaced by "quality").
        if 'correction' in saved_weights and 'quality' not in saved_weights:
            saved_weights['quality'] = saved_weights.pop('correction')
        for k in self.score_weights:
            if k in saved_weights:
                self.score_weights[k] = float(saved_weights[k])
        self.calibration_history = state.get('calibration_history', [])

    @property
    def total_queries(self) -> int:
        """All-time query count, including queries from previous sessions."""
        return self._historical_queries + len(self.query_log)

    def save_state(self):
        """Save full state as JSON, including adaptive threshold state."""
        state = {
            'entity_stats': {
                k: asdict(v) for k, v in self.entity_stats.items()
            },
            'promotion_history': self.promotion_history,
            'failed_queries': self.failed_queries,
            'total_queries': self.total_queries,
            # Adaptive threshold state
            'adaptive_thresholds': {
                'promote_query_count': self.promote_query_count,
                'promote_score_threshold': self.promote_score_threshold,
                'demote_days_inactive': self.demote_days_inactive,
                'demote_accuracy_threshold': self.demote_accuracy_threshold,
            },
            'score_weights': dict(self.score_weights),
            'calibration_history': self.calibration_history,
            'holdout_seed': self.holdout_seed,
        }
        filepath = self.storage_dir / "learning_state.json"
        tmp_path = filepath.with_suffix(".json.tmp")
        # Write-then-rename so a crash mid-write can't truncate the state file
        # and silently reset all learning.
        with open(tmp_path, 'w') as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_path, filepath)

        # Auto-generate human-readable logs every save.
        self.write_markdown_log()
        self.write_failed_query_evolution_report()

    def get_stats(self) -> dict:
        """Summary statistics, including current adaptive thresholds and weights."""
        tier_counts = defaultdict(int)
        for stats in self.entity_stats.values():
            tier_counts[stats.tier] += 1

        return {
            'total_queries': self.total_queries,
            'tracked_entities': len(self.entity_stats),
            'tier_distribution': dict(tier_counts),
            'promotions': len(self.promotion_history),
            'failed_queries': len(self.failed_queries),
            # Adaptive threshold info
            'adaptive_thresholds': {
                'promote_query_count': self.promote_query_count,
                'promote_score_threshold': self.promote_score_threshold,
                'demote_days_inactive': self.demote_days_inactive,
                'demote_accuracy_threshold': self.demote_accuracy_threshold,
            },
            'score_weights': dict(self.score_weights),
            'calibration_cycles': len(self.calibration_history),
            'learning_lift': self.get_learning_lift(),
        }
