"""
Reasoning experience memory for LiveRAG.

The retrieval stack already puts the right evidence in front of the model; the
remaining lever on answer quality is the model's *reasoning* over that
evidence. This module makes that reasoning improve over time from usage —
WITHOUT any weight updates — by accumulating distilled, reusable *lessons*
from past high-quality answers and injecting the most relevant ones into the
synthesis prompt for recurring query types.

Design is grounded in the 2023-2025 experience-memory literature
(Reflexion, ExpeL, Agent Workflow Memory) and its single most important
empirical lesson:

  * Store DISTILLED, GENERALIZED lessons — never raw answers. Replaying raw
    answers goes stale and propagates errors; a generalized strategy
    ("for 'when was X founded' questions the year is in the entity's overview
    sentence") transfers without carrying a specific (possibly outdated) value.
  * WRITE-GATE on a calibrated quality signal. Storing unverified experience is
    the dominant failure mode (error propagation / misaligned replay can
    *degrade* performance). We gate on faithfulness/grounding — the signals the
    literature found reliable — not on answer-relevance (which is not).
  * Keep it additive, bounded (LRU), persisted, and reversible, so it can be
    measured against a holdout control group and turned off with no residue.

The lessons are GUIDANCE, not evidence: the answer must still be grounded in
the retrieved passages.
"""
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_DISTILL_SYSTEM_PROMPT = (
    "You turn a successfully-answered question into ONE short, reusable lesson "
    "for answering SIMILAR future questions. Generalize the strategy — where "
    "the answer type is typically found and how to derive it — and do NOT "
    "include the specific answer value, names, dates, or numbers from this "
    "instance. One sentence, imperative, no preamble."
)

_DISTILL_USER_TEMPLATE = (
    "Question: {query}\n"
    "(It was answered correctly and the answer was well-grounded in the sources.)\n\n"
    "Write one generalized, reusable lesson for answering questions of this "
    "kind (no specific values):"
)


class ReasoningMemory:
    """Quality-gated, in-context experience memory of reusable reasoning lessons."""

    def __init__(
        self,
        storage_dir: str,
        embed_fn: Optional[Callable[[list], object]] = None,
        llm_call: Optional[Callable[[str, str], str]] = None,
        max_entries: int = 1000,
        similarity_threshold: float = 0.80,
        top_k: int = 3,
        min_faithfulness: float = 0.75,
        min_grounding: float = 0.50,
        dedup_threshold: float = 0.95,
        clock: Optional[Callable[[], float]] = None,
    ):
        """
        Args:
            embed_fn: callable(list[str]) -> embedding matrix (e.g. sbert).
                      Required for similarity; without it the memory is inert.
            llm_call: callable(system, user) -> str, used to distill lessons.
                      Without it, a cheap heuristic lesson is stored instead.
            min_faithfulness / min_grounding: write gate (the safety mechanism).
            dedup_threshold: don't store a lesson whose query is ~identical to
                             an existing one (avoids redundant distill calls).
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn
        self.llm_call = llm_call
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.min_faithfulness = min_faithfulness
        self.min_grounding = min_grounding
        self.dedup_threshold = dedup_threshold
        self._clock = clock if clock is not None else time.time

        self._lock = threading.RLock()
        # signature -> entry {lesson, query, entities, embedding(list), created_at, hits}
        self._entries: "OrderedDict[str, dict]" = OrderedDict()

        self._writes = 0
        self._gated_out = 0
        self._retrievals = 0
        self._injections = 0

        self._load()

    # ─── NORMALIZATION ──────────────────────────────────────────────────────

    @staticmethod
    def _sig(query: str) -> str:
        norm = re.sub(r"\W+", " ", query.lower()).strip()
        norm = re.sub(r"\s+", " ", norm)
        return hashlib.md5(norm.encode()).hexdigest()[:16]

    # ─── WRITE (gated) ──────────────────────────────────────────────────────

    def maybe_record(self, query: str, answer: str, faithfulness: float,
                     grounding: float, entities: list) -> bool:
        """
        Record a reusable lesson IFF the answer cleared the quality gate. Returns
        True if a lesson was stored. This gate is the safety mechanism — never
        store experience from a low-quality answer.
        """
        if self.embed_fn is None:
            return False
        if faithfulness < self.min_faithfulness or grounding < self.min_grounding:
            self._gated_out += 1
            return False

        vec = self._embed_one(query)
        if vec is None:
            return False

        with self._lock:
            # Dedup: skip if near-identical to an existing lesson's query.
            if self._best_match(vec, self.dedup_threshold) is not None:
                return False

        # Distill outside the lock (it may be a slow LLM call).
        lesson = self._distill(query, answer)
        if not lesson:
            return False

        entry = {
            "lesson": lesson,
            "query": query,
            "entities": list(entities or []),
            "embedding": [float(x) for x in vec],
            "created_at": self._clock(),
            "hits": 0,
        }
        with self._lock:
            # Re-check dedup: a concurrent writer may have added a near-duplicate
            # while we were distilling (the two lock sections are not atomic).
            if self._best_match(vec, self.dedup_threshold) is not None:
                return False
            self._entries[self._sig(query)] = entry
            self._writes += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)  # LRU
        return True

    # ─── READ ───────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> list:
        """Top-k reusable lessons whose query is similar to this one."""
        if self.embed_fn is None or not self._entries:
            return []
        vec = self._embed_one(query)
        if vec is None:
            return []
        with self._lock:
            self._retrievals += 1
            scored = self._rank(vec)
            out = []
            for sig, sim in scored[: self.top_k]:
                if sim < self.similarity_threshold:
                    break
                entry = self._entries[sig]
                entry["hits"] += 1
                self._entries.move_to_end(sig)
                out.append(entry["lesson"])
            return out

    def lessons_prompt(self, query: str) -> str:
        """Formatted guidance block for prompt injection ('' if none)."""
        lessons = self.retrieve(query)
        if not lessons:
            return ""
        with self._lock:
            self._injections += 1
        body = "\n".join(f"- {l}" for l in lessons)
        return (
            "Lessons learned from similar past questions (GUIDANCE on how to "
            "approach this — not evidence; the answer must still come from the "
            "passages):\n" + body
        )

    # ─── INVALIDATION ───────────────────────────────────────────────────────

    def invalidate_entities(self, entities) -> int:
        """Drop lessons tied to entities whose documents changed."""
        targets = {str(e).casefold() for e in entities}
        if not targets:
            return 0
        with self._lock:
            doomed = [
                sig for sig, e in self._entries.items()
                if targets & {str(x).casefold() for x in e.get("entities", [])}
            ]
            for sig in doomed:
                del self._entries[sig]
            return len(doomed)

    def stats(self) -> dict:
        with self._lock:
            return {
                "lessons": len(self._entries),
                "writes": self._writes,
                "gated_out": self._gated_out,
                "retrievals": self._retrievals,
                "injections": self._injections,
            }

    # ─── PERSISTENCE ────────────────────────────────────────────────────────

    def save(self):
        path = self.storage_dir / "reasoning_memory.json"
        tmp = path.with_suffix(".json.tmp")
        with self._lock:
            data = {"entries": list(self._entries.values()),
                    "counters": {"writes": self._writes, "gated_out": self._gated_out,
                                 "retrievals": self._retrievals, "injections": self._injections}}
        try:
            with open(tmp, "w") as f:
                json.dump(data, f)
            tmp.replace(path)
        except OSError as exc:
            logger.warning("Failed to save reasoning memory: %s", exc)

    def _load(self):
        path = self.storage_dir / "reasoning_memory.json"
        if not path.exists():
            return
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Reasoning memory load failed: %s — starting fresh", exc)
            return
        for e in data.get("entries", []):
            if e.get("query") and e.get("lesson") and e.get("embedding"):
                self._entries[self._sig(e["query"])] = e
        c = data.get("counters", {})
        self._writes = int(c.get("writes", 0))
        self._gated_out = int(c.get("gated_out", 0))
        self._retrievals = int(c.get("retrievals", 0))
        self._injections = int(c.get("injections", 0))

    # ─── INTERNALS ──────────────────────────────────────────────────────────

    def _distill(self, query: str, answer: str) -> str:
        if self.llm_call is not None:
            try:
                lesson = self.llm_call(
                    _DISTILL_SYSTEM_PROMPT,
                    _DISTILL_USER_TEMPLATE.format(query=query),
                ).strip()
                # Keep it short; one line.
                return lesson.split("\n")[0][:300] if lesson else ""
            except Exception as exc:  # noqa: BLE001
                logger.warning("Lesson distillation failed: %s", exc)
        # Heuristic fallback: a generic structural hint from the question stem.
        stem = query.strip().split()[:1]
        return (f"For {stem[0].lower() if stem else 'such'} questions, identify the "
                f"key entity, find the passage about it, and extract the asked-for "
                f"attribute directly.")

    def _embed_one(self, text: str):
        try:
            import numpy as np
            vec = np.asarray(self.embed_fn([text]), dtype=np.float64).reshape(-1)
            n = np.linalg.norm(vec)
            if n == 0 or not np.isfinite(n):
                return None
            return vec / n
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reasoning-memory embed failed: %s", exc)
            return None

    def _rank(self, query_vec):
        """(sig, cosine) sorted desc. Caller holds the lock."""
        import numpy as np
        sigs = list(self._entries.keys())
        if not sigs:
            return []
        mat = np.vstack([np.asarray(self._entries[s]["embedding"]) for s in sigs])
        sims = mat @ query_vec
        order = np.argsort(sims)[::-1]
        return [(sigs[int(i)], float(sims[int(i)])) for i in order]

    def _best_match(self, query_vec, threshold):
        ranked = self._rank(query_vec)
        if ranked and ranked[0][1] >= threshold:
            return ranked[0][0]
        return None
