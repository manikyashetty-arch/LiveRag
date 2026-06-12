"""
Entity Understanding Units (EUUs) for LiveRAG.
Precomputed, structured knowledge about frequently-queried entities.
Inspired by CortexRAG's approach but only built for entities that earn it.

When an LLM is available, build_summary generates a rich natural language
synthesis. Otherwise, it falls back to a structured concatenation of facts.
"""
import json
import logging
import hashlib
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# ─── LLM PROMPT ───────────────────────────────────────────────────────────────

_SUMMARY_SYSTEM_PROMPT = (
    "You are a knowledge synthesis expert. "
    "Your task is to produce a dense, accurate, and queryable summary of an entity "
    "based on structured facts and relationships. "
    "Write in clear prose that directly answers likely questions. "
    "Include all key facts: founding dates, metrics, relationships, products, and context. "
    "Do not invent information. Only use what is provided."
)

_SUMMARY_USER_TEMPLATE = (
    "Synthesize a comprehensive, query-ready summary for the entity: {entity}\n\n"
    "Structured data:\n"
    "{structured_context}\n\n"
    "Write 3-6 sentences that cover:\n"
    "1. What this entity is (type, category, domain)\n"
    "2. Key quantitative facts (dates, numbers, metrics)\n"
    "3. Key relationships and connections\n"
    "4. Any causal or functional information\n\n"
    "The summary should directly answer questions like "
    "'What is {entity}?', 'When was {entity} founded?', "
    "'How does {entity} relate to X?'\n\n"
    "Write only the summary paragraph — no headers, no bullet points, no JSON."
)


class EUU:
    """A single Entity Understanding Unit — precomputed knowledge about one entity."""

    def __init__(self, entity: str):
        self.entity = entity
        self.facts = []              # Verified atomic facts
        self.causal_chains = []      # If X then Y relationships
        self.cross_doc_bridges = []  # Connections found across documents
        self.summary = ""            # Synthesized understanding
        self.source_chunks = []      # Which chunks contributed
        self.created_at = datetime.now().isoformat()
        self.last_updated = datetime.now().isoformat()
        self.query_count = 0         # How many queries hit this EUU
        self.accuracy_score = 1.0   # Running accuracy (1.0 = perfect)

    def add_fact(self, fact: str, source_chunk: int, confidence: float = 1.0):
        self.facts.append({
            'fact': fact,
            'source_chunk': source_chunk,
            'confidence': confidence,
            'added_at': datetime.now().isoformat(),
        })
        self.last_updated = datetime.now().isoformat()

    def add_causal_chain(self, cause: str, effect: str, source_chunks: list):
        self.causal_chains.append({
            'cause': cause,
            'effect': effect,
            'source_chunks': source_chunks,
            'added_at': datetime.now().isoformat(),
        })
        self.last_updated = datetime.now().isoformat()

    def add_cross_doc_bridge(self, related_entity: str, relationship: str, doc_ids: list):
        self.cross_doc_bridges.append({
            'related_entity': related_entity,
            'relationship': relationship,
            'doc_ids': doc_ids,
            'added_at': datetime.now().isoformat(),
        })
        self.last_updated = datetime.now().isoformat()

    def build_summary(self, llm_call=None) -> str:
        """
        Synthesize all facts into a queryable summary.

        When llm_call is provided, uses the LLM to generate a rich natural
        language paragraph. Falls back to structured concatenation otherwise.

        Args:
            llm_call: Optional callable(system_prompt, user_prompt) -> str
        """
        if llm_call is not None and (self.facts or self.causal_chains or self.cross_doc_bridges):
            try:
                structured_ctx = self._build_structured_context()
                user_prompt = _SUMMARY_USER_TEMPLATE.format(
                    entity=self.entity,
                    structured_context=structured_ctx,
                )
                summary = llm_call(_SUMMARY_SYSTEM_PROMPT, user_prompt)
                summary = summary.strip()
                if summary:
                    self.summary = summary
                    return self.summary
            except Exception as exc:
                logger.warning("LLM summary generation failed for '%s': %s — using fallback", self.entity, exc)

        # Fallback: structured concatenation
        self.summary = self._build_fallback_summary()
        return self.summary

    def _build_structured_context(self) -> str:
        """
        Format all EUU data as structured text for LLM consumption.
        Produces a clean, readable representation of everything known about the entity.
        """
        lines = [f"Entity: {self.entity}"]

        if self.facts:
            lines.append("\nFacts:")
            for f in self.facts[:15]:
                fact_text = f['fact'].strip()
                confidence = f.get('confidence', 1.0)
                confidence_label = "" if confidence >= 0.9 else f" (confidence: {confidence:.0%})"
                lines.append(f"  - {fact_text}{confidence_label}")

        if self.causal_chains:
            lines.append("\nCausal relationships:")
            for chain in self.causal_chains[:8]:
                cause = chain['cause'].strip()
                effect = chain['effect'].strip()
                lines.append(f"  - {cause} leads to {effect}")

        if self.cross_doc_bridges:
            lines.append("\nRelated entities:")
            for bridge in self.cross_doc_bridges[:8]:
                related = bridge['related_entity'].strip()
                relationship = bridge['relationship'].strip()
                lines.append(f"  - {related} ({relationship})")

        if self.source_chunks:
            lines.append(f"\nSource chunks: {self.source_chunks[:10]}")

        return "\n".join(lines)

    def _build_fallback_summary(self) -> str:
        """
        Produce a structured summary without LLM.
        Returns clear, query-answerable text organized by information type.
        """
        parts = []

        if self.facts:
            # Include top facts as a readable paragraph
            fact_texts = [f['fact'].strip() for f in self.facts[:10] if f['fact'].strip()]
            if fact_texts:
                # Try to build a coherent paragraph from facts
                parts.append(f"Key facts about {self.entity}: " + " | ".join(fact_texts) + ".")

        if self.causal_chains:
            chain_texts = [
                f"{c['cause'].strip()} leads to {c['effect'].strip()}"
                for c in self.causal_chains[:5]
                if c['cause'].strip() and c['effect'].strip()
            ]
            if chain_texts:
                parts.append("Causal relationships: " + "; ".join(chain_texts) + ".")

        if self.cross_doc_bridges:
            bridge_texts = [
                f"connected to {b['related_entity'].strip()} via {b['relationship'].strip()}"
                for b in self.cross_doc_bridges[:5]
                if b['related_entity'].strip()
            ]
            if bridge_texts:
                parts.append("Cross-document connections: " + "; ".join(bridge_texts) + ".")

        return " ".join(parts) if parts else f"No structured information available for {self.entity}."

    def get_structured_context_for_query(self) -> str:
        """
        Return structured context formatted for use in a query-answering prompt.
        This is the preferred method for _instant_lookup in liverag.py.
        """
        return self._build_structured_context()

    def record_query(self, was_accurate: bool = True):
        """Record that this EUU was used to answer a query."""
        self.query_count += 1
        alpha = 0.1
        self.accuracy_score = (
            alpha * (1.0 if was_accurate else 0.0)
            + (1 - alpha) * self.accuracy_score
        )

    def to_dict(self) -> dict:
        return {
            'entity': self.entity,
            'facts': self.facts,
            'causal_chains': self.causal_chains,
            'cross_doc_bridges': self.cross_doc_bridges,
            'summary': self.summary,
            'source_chunks': self.source_chunks,
            'created_at': self.created_at,
            'last_updated': self.last_updated,
            'query_count': self.query_count,
            'accuracy_score': self.accuracy_score,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'EUU':
        euu = cls(data['entity'])
        euu.facts = data.get('facts', [])
        euu.causal_chains = data.get('causal_chains', [])
        euu.cross_doc_bridges = data.get('cross_doc_bridges', [])
        euu.summary = data.get('summary', '')
        euu.source_chunks = data.get('source_chunks', [])
        euu.created_at = data.get('created_at', '')
        euu.last_updated = data.get('last_updated', '')
        euu.query_count = data.get('query_count', 0)
        euu.accuracy_score = data.get('accuracy_score', 1.0)
        return euu


class EUUStore:
    """Manages all Entity Understanding Units."""

    def __init__(self, storage_dir: str = "./euu_store", llm_call=None):
        """
        Args:
            storage_dir: Directory to persist EUU JSON files.
            llm_call: Optional callable(system_prompt, user_prompt) -> str.
                      Passed to EUU.build_summary() for rich summaries.
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.euus: dict = {}
        self._llm_call = llm_call

    def create_euu(self, entity: str, contexts: list, chunk_ids: list,
                   relationships: list = None,
                   context_chunk_ids: list = None) -> EUU:
        """
        Build an EUU from entity contexts and relationships.

        context_chunk_ids, when provided, is aligned index-for-index with
        contexts and gives each fact its correct source chunk. Without it,
        per-fact provenance falls back to None rather than guessing from the
        (set-ordered, unaligned) chunk_ids list.
        """
        euu = EUU(entity)
        euu.source_chunks = list(chunk_ids)

        # Add contexts as atomic facts with aligned provenance
        for i, ctx in enumerate(contexts[:15]):
            ctx_clean = ctx.strip()
            if not ctx_clean:
                continue
            if context_chunk_ids is not None:
                # Explicit aligned provenance (the production path).
                source_chunk = context_chunk_ids[i] if i < len(context_chunk_ids) else None
            elif chunk_ids:
                # Positional fallback for callers that pass an aligned
                # chunk_ids list directly; guarded so an empty list can't
                # raise IndexError.
                source_chunk = chunk_ids[i] if i < len(chunk_ids) else chunk_ids[-1]
            else:
                source_chunk = None
            euu.add_fact(
                fact=ctx_clean,
                source_chunk=source_chunk,
                confidence=0.9,
            )

        # Add relationships as causal chains or cross-doc bridges
        if relationships:
            for rel in relationships:
                if len(rel) < 4:
                    continue
                e1, rel_type, e2, chunk_id = rel[0], rel[1], rel[2], rel[3]
                if rel_type in ('causes', 'leads_to', 'results_in'):
                    euu.add_causal_chain(e1, e2, [chunk_id])
                else:
                    euu.add_cross_doc_bridge(e2, rel_type, [chunk_id])

        # Build summary (uses LLM if available)
        euu.build_summary(llm_call=self._llm_call)

        self.euus[entity] = euu
        self._save_euu(euu)
        return euu

    def get_euu(self, entity: str):
        return self.euus.get(entity)

    def has_euu(self, entity: str) -> bool:
        return entity in self.euus

    def remove_euu(self, entity: str):
        """Demote an entity — remove its precomputed EUU."""
        if entity in self.euus:
            del self.euus[entity]
            filepath = self.storage_dir / f"{self._safe_name(entity)}.json"
            if filepath.exists():
                filepath.unlink()

    def _safe_name(self, entity: str) -> str:
        return hashlib.md5(entity.encode()).hexdigest()

    def _save_euu(self, euu: EUU):
        filepath = self.storage_dir / f"{self._safe_name(euu.entity)}.json"
        tmp_path = filepath.with_suffix(".json.tmp")
        # Write-then-rename so a crash mid-write can't leave a truncated EUU
        # that load_all would skip (silently dropping a promoted entity).
        with open(tmp_path, 'w') as f:
            json.dump(euu.to_dict(), f, indent=2)
        os.replace(tmp_path, filepath)

    def save_all(self):
        for euu in self.euus.values():
            self._save_euu(euu)

    def load_all(self):
        for filepath in self.storage_dir.glob("*.json"):
            try:
                with open(filepath) as f:
                    data = json.load(f)
                self.euus[data['entity']] = EUU.from_dict(data)
            except (json.JSONDecodeError, KeyError, OSError) as exc:
                logger.warning("Skipping corrupt EUU file %s: %s", filepath.name, exc)

    def get_stats(self) -> dict:
        return {
            'total_euus': len(self.euus),
            'entities': list(self.euus.keys()),
            'total_facts': sum(len(e.facts) for e in self.euus.values()),
            'avg_accuracy': (
                sum(e.accuracy_score for e in self.euus.values()) / len(self.euus)
                if self.euus else 0
            ),
        }
