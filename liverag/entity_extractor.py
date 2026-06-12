"""
Entity extractor for LiveRAG.
Extracts named entities and relationships from document chunks.

When an LLM is configured (OPENAI_API_KEY + optional LIVERAG_LLM_BASE_URL),
extraction uses the LLM for accurate, context-aware results.
Falls back to regex/heuristic extraction when no LLM is available.
"""
import os
import re
import json
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

# Module-level GLiNER cache: one model instance shared across ALL extractor
# instances (and threads). Without this, a per-document/per-question harness
# that builds many LiveRAGs would load a 200MB model each time and OOM.
_GLINER_CACHE = {}
import threading as _threading
_GLINER_LOCK = _threading.Lock()

# Function words excluded from / not allowed to bound candidate entity spans.
# Used by the regex-FREE PhraseRank extractor (no capitalization patterns).
_FUNCTION_WORDS = frozenset("""
a an the this that these those there here their they them then than thus
when where what which who whom whose why how while although though because
and or but nor so yet if unless until since whether either neither both each
all any some few many much more most other another such same very just also
about above after against along among around at before behind below beneath
beside between beyond by down during for from in inside into near of off on
onto out outside over past through to toward under up upon with within without
is are was were be been being am do does did has have had having will would
shall should can could may might must not no nor as it its it's he she his her
hers him we us our ours you your yours i me my mine theirs whoever whatever
""".split())

# ─── FALLBACK PATTERNS ────────────────────────────────────────────────────────
# Used when no LLM is available.

_FALLBACK_ENTITY_PATTERNS = [
    # Capitalized multi-word names (e.g., "Acme Corporation", "John Smith")
    r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b',
    # Acronyms (e.g., "NASA", "API", "NLP")
    r'\b([A-Z]{2,6})\b',
    # Technical terms with specific suffixes
    r'\b([A-Z][a-z]+(?:DB|AI|ML|API|SDK|OS|Core|Net|Forge|Flow|Former))\b',
]

_FALLBACK_RELATION_PATTERNS = [
    (r'(\b[A-Z][\w\s]+)\s+(?:is|was|are|were)\s+(?:a|an|the)\s+(.+?)\.', 'is_a'),
    (r'(\b[A-Z][\w\s]+)\s+(?:developed|created|built|founded)\s+(.+?)\.', 'created'),
    (r'(\b[A-Z][\w\s]+)\s+(?:uses?|utilizes?|employs?)\s+(.+?)\.', 'uses'),
    (r'(\b[A-Z][\w\s]+)\s+(?:causes?|leads?\s+to|results?\s+in)\s+(.+?)\.', 'causes'),
    (r'(\b[A-Z][\w\s]+)\s+(?:contains?|includes?|comprises?)\s+(.+?)\.', 'contains'),
]

_FALLBACK_STOPWORDS = {
    'The', 'This', 'That', 'These', 'Those', 'There', 'Their', 'They',
    'Then', 'When', 'Where', 'What', 'With', 'From', 'Into', 'Over',
    'Also', 'Each', 'Both', 'Such', 'More', 'Some', 'Very', 'Just',
    'About', 'After', 'Before', 'During', 'Since', 'While', 'Although',
    'Because', 'However', 'Therefore', 'Moreover', 'Furthermore',
}

# ─── LLM PROMPT ───────────────────────────────────────────────────────────────

_EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert information extraction system. "
    "Extract named entities and relationships from text with high precision. "
    "Focus on proper nouns: people, organizations, products, locations, metrics, and technical terms. "
    "Always return valid JSON only — no explanations, no markdown, no extra text."
)

_EXTRACTION_USER_TEMPLATE = (
    "Extract all named entities and relationships from this text.\n\n"
    "Text:\n{text}\n\n"
    "Return JSON in exactly this format:\n"
    '{{"entities": [{{"name": "...", "type": "person|org|product|metric|location|other"}}], '
    '"relationships": [{{"source": "...", "relation": "...", "target": "..."}}]}}\n\n'
    "Rules:\n"
    "- Include specific people, companies, products, technologies, metrics, and locations\n"
    "- Skip generic words (the, this, that) and common adjectives\n"
    "- For relationships, use verbs like: founded, leads, uses, contains, causes, is_a, produces\n"
    "- Relationships must reference entities from the entities list\n"
    "- Return ONLY the JSON object, nothing else"
)


class EntityExtractor:
    """
    Extracts named entities and relationships from text chunks.

    Uses LLM when available (via the shared _llm_call callable injected at init),
    falls back to regex heuristics otherwise.

    Data structures (unchanged from original — kept for compatibility):
        entity_doc_map:   entity -> set of chunk_ids
        entity_contexts:  entity -> list of context sentences
        relationships:    list of (entity1, relation, entity2, chunk_id)
    """

    def __init__(self, llm_call=None, embed_fn=None, mode=None):
        """
        Args:
            llm_call: Optional callable(system_prompt, user_prompt) -> str.
                      When provided AND mode=='llm', LLM-based extraction is used.
            embed_fn: Optional callable(list[str]) -> sequence of vectors. Enables
                      the regex-FREE 'phraserank' extractor (embedding-salient
                      span detection + embedding canonicalization).
            mode:     'phraserank' | 'regex' | 'llm'. Defaults to env
                      LIVERAG_EXTRACTOR, else 'phraserank' when an embedder is
                      available (regex-free by default), else 'regex'.
        """
        self._llm_call = llm_call
        self._embed_fn = embed_fn
        env_mode = (mode or os.environ.get("LIVERAG_EXTRACTOR", "")).lower().strip()
        if env_mode:
            self._mode = env_mode
        elif llm_call is not None:
            self._mode = "llm"
        elif embed_fn is not None:
            self._mode = "phraserank"   # regex-free default
        else:
            self._mode = "regex"
        # Embedding canonicalization state (phraserank): merge near-duplicate
        # surface forms into one canonical KG node. Similarity is a config knob,
        # not a decision threshold.
        self._canon_sim = float(os.environ.get("LIVERAG_CANON_SIM", "0.88"))
        self._canon_embeddings = {}   # canonical entity -> unit vector
        self._alias_map = {}          # surface form -> canonical entity
        self._max_entities_per_chunk = int(os.environ.get("LIVERAG_MAX_ENTITIES_PER_CHUNK", "12"))
        # GLiNER (trained zero-shot NER) backend — lazily loaded.
        self._gliner = None
        self._gliner_threshold = float(os.environ.get("LIVERAG_GLINER_THRESHOLD", "0.5"))

        # Core data structures — same as original for full compatibility
        self.entity_doc_map = defaultdict(set)    # entity -> set of chunk_ids
        self.entity_contexts = defaultdict(list)  # entity -> list of context strings
        self.relationships = []                   # (entity1, relation, entity2, chunk_id)

        # Provenance: the SET of source chunks each context sentence came from,
        # aligned index-for-index with entity_contexts[entity]. A set (not a
        # single id) so a sentence shared by two documents survives deletion of
        # either one — it is only dropped when all its sources are gone.
        self.entity_context_chunks = defaultdict(list)  # entity -> list[set[int]]

        # Co-occurrence tracking for implicit bridge detection
        # chunk_id -> set of entities found in that chunk
        self._chunk_entity_map = defaultdict(set)

    # ─── STATE MANAGEMENT (persistence + document updates) ───────────────────

    def export_state(self) -> dict:
        """Serialize extractor state so it can be persisted alongside the corpus."""
        return {
            'entity_contexts': {k: list(v) for k, v in self.entity_contexts.items()},
            'entity_context_chunks': {
                k: [sorted(s) for s in v]
                for k, v in self.entity_context_chunks.items()
            },
            'relationships': [list(r) for r in self.relationships],
        }

    def import_state(self, state: dict):
        """
        Restore extractor state persisted by export_state(). Accepts both the
        current per-context source-set format and the legacy single-id-per-
        context format.
        """
        for entity, contexts in state.get('entity_contexts', {}).items():
            self.entity_contexts[entity] = list(contexts)
        for entity, sources in state.get('entity_context_chunks', {}).items():
            restored = []
            for s in sources:
                if isinstance(s, (list, set, tuple)):
                    restored.append({int(x) for x in s})
                else:  # legacy: a single chunk id per context
                    restored.append({int(s)})
            self.entity_context_chunks[entity] = restored
        self.relationships = [tuple(r) for r in state.get('relationships', [])]

    def remove_chunk(self, chunk_id: int):
        """
        Forget everything extracted from one chunk. Used when a document is
        re-ingested with new content and its old chunks are tombstoned.

        A context sentence is only dropped once ALL of its source chunks are
        gone — so deleting document A never removes a fact that document B
        still asserts.
        """
        for entity in list(self._chunk_entity_map.get(chunk_id, set())):
            self.entity_doc_map[entity].discard(chunk_id)

            contexts = self.entity_contexts.get(entity, [])
            sources = self.entity_context_chunks.get(entity, [])
            if sources and len(sources) == len(contexts):
                kept_ctx, kept_src = [], []
                for ctx, src in zip(contexts, sources):
                    src.discard(chunk_id)
                    if src:  # still asserted by another chunk
                        kept_ctx.append(ctx)
                        kept_src.append(src)
                self.entity_contexts[entity] = kept_ctx
                self.entity_context_chunks[entity] = kept_src

            if not self.entity_doc_map[entity]:
                self.entity_doc_map.pop(entity, None)
                self.entity_contexts.pop(entity, None)
                self.entity_context_chunks.pop(entity, None)

        self._chunk_entity_map.pop(chunk_id, None)
        self.relationships = [r for r in self.relationships if r[3] != chunk_id]

    def _record_context(self, entity: str, text: str, chunk_id: int):
        """Store the sentence(s) where an entity appears, with provenance."""
        sentences = re.split(r'[.!?]+', text)
        for sent in sentences:
            if entity in sent and len(sent.strip()) > 10:
                ctx = sent.strip()
                contexts = self.entity_contexts[entity]
                sources = self.entity_context_chunks[entity]
                try:
                    idx = contexts.index(ctx)
                    sources[idx].add(chunk_id)  # same sentence, another source
                except ValueError:
                    contexts.append(ctx)
                    sources.append({chunk_id})

    # ─── PUBLIC API ───────────────────────────────────────────────────────────

    def _extract_entities_for_mode(self, text: str, chunk_id: int) -> list:
        if self._mode == "llm" and self._llm_call is not None:
            return self._extract_entities_llm(text, chunk_id)
        if self._mode == "gliner":
            return self._extract_entities_gliner(text, chunk_id)
        if self._mode == "phraserank" and self._embed_fn is not None:
            return self._extract_entities_phraserank(text, chunk_id)
        return self._extract_entities_fallback(text, chunk_id)

    def extract_entities(self, text: str, chunk_id: int) -> list:
        """Extract entities from a chunk; updates internal structures."""
        return self._extract_entities_for_mode(text, chunk_id)

    def extract_relationships(self, text: str, chunk_id: int) -> list:
        """Extract relationships between entities; updates self.relationships."""
        if self._mode == "llm" and self._llm_call is not None:
            return [r for r in self.relationships if r[3] == chunk_id]
        if self._mode in ("gliner", "phraserank"):
            return self._extract_relationships_cooccur(text, chunk_id)
        return self._extract_relationships_fallback(text, chunk_id)

    def extract_all(self, text: str, chunk_id: int) -> dict:
        """Extract all entities and relationships from a chunk in one pass."""
        if self._mode == "llm" and self._llm_call is not None:
            return self._extract_all_llm(text, chunk_id)
        if self._mode in ("gliner", "phraserank"):
            entities = self._extract_entities_for_mode(text, chunk_id)
            relationships = self._extract_relationships_cooccur(text, chunk_id)
            return {'entities': entities, 'relationships': relationships, 'chunk_id': chunk_id}
        entities = self._extract_entities_fallback(text, chunk_id)
        relationships = self._extract_relationships_fallback(text, chunk_id)
        return {
            'entities': entities,
            'relationships': relationships,
            'chunk_id': chunk_id,
        }

    def get_entity_info(self, entity: str) -> dict:
        """
        Get all known information about an entity.

        'chunk_ids' is the full set of chunks the entity appears in (for deep
        reasoning / EUU source_chunks). 'contexts' and 'context_chunk_ids' are
        aligned index-for-index and capped together, so each fact keeps a
        correct source chunk (one representative from its source set).
        """
        contexts = self.entity_contexts.get(entity, [])
        sources = self.entity_context_chunks.get(entity, [])
        capped_contexts = contexts[:10]
        context_chunk_ids = [
            (min(sources[i]) if i < len(sources) and sources[i] else None)
            for i in range(len(capped_contexts))
        ]
        return {
            'entity': entity,
            'chunk_ids': list(self.entity_doc_map.get(entity, set())),
            'contexts': capped_contexts,
            'context_chunk_ids': context_chunk_ids,
            'relationships': [
                r for r in self.relationships if r[0] == entity or r[2] == entity
            ],
        }

    def get_multi_doc_entities(self) -> list:
        """Find entities that span multiple documents (need cross-doc reasoning)."""
        return [
            entity for entity, chunks in self.entity_doc_map.items()
            if len(chunks) > 1
        ]

    def get_related_entities(self, entity: str) -> list:
        """
        Find entities that co-occur with the given entity in the same chunks.
        This surfaces implicit bridges — entities never explicitly linked in text
        but found discussing the same topics.

        Returns a list of (related_entity, co_occurrence_count) sorted by frequency.
        """
        entity_chunks = self.entity_doc_map.get(entity, set())
        if not entity_chunks:
            return []

        co_occurrence_counts = defaultdict(int)
        for chunk_id in entity_chunks:
            for co_entity in self._chunk_entity_map.get(chunk_id, set()):
                if co_entity != entity:
                    co_occurrence_counts[co_entity] += 1

        sorted_co = sorted(
            co_occurrence_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_co

    # ─── LLM EXTRACTION ───────────────────────────────────────────────────────

    def _extract_all_llm(self, text: str, chunk_id: int) -> dict:
        """Use LLM to extract entities and relationships in a single call."""
        # Truncate very long chunks to stay within context limits
        text_for_llm = text[:2000] if len(text) > 2000 else text

        user_prompt = _EXTRACTION_USER_TEMPLATE.format(text=text_for_llm)

        try:
            raw = self._llm_call(_EXTRACTION_SYSTEM_PROMPT, user_prompt)
            parsed = self._parse_llm_json(raw)
        except Exception as exc:
            logger.warning("LLM extraction failed (chunk %d): %s — falling back to regex", chunk_id, exc)
            return {
                'entities': self._extract_entities_fallback(text, chunk_id),
                'relationships': self._extract_relationships_fallback(text, chunk_id),
                'chunk_id': chunk_id,
            }

        # Register entities
        entity_names = []
        for ent in parsed.get('entities', []):
            name = ent.get('name', '').strip()
            if not name or len(name) < 2:
                continue
            entity_names.append(name)
            self.entity_doc_map[name].add(chunk_id)
            self._chunk_entity_map[chunk_id].add(name)
            self._record_context(name, text, chunk_id)

        # Register relationships
        rels = []
        for rel in parsed.get('relationships', []):
            src = rel.get('source', '').strip()
            relation = rel.get('relation', '').strip()
            tgt = rel.get('target', '').strip()
            if src and relation and tgt:
                entry = (src, relation, tgt, chunk_id)
                rels.append(entry)
                self.relationships.append(entry)

        return {
            'entities': entity_names,
            'relationships': rels,
            'chunk_id': chunk_id,
        }

    def _extract_entities_llm(self, text: str, chunk_id: int) -> list:
        """Extract only entities using LLM (calls extract_all internally)."""
        result = self._extract_all_llm(text, chunk_id)
        return result['entities']

    def _parse_llm_json(self, raw: str) -> dict:
        """
        Robustly parse JSON from LLM response.
        Handles markdown code fences, leading/trailing whitespace, and partial JSON.
        """
        # Strip markdown fences if present
        raw = raw.strip()
        if raw.startswith('```'):
            lines = raw.split('\n')
            # Remove first and last fence lines
            inner = []
            in_block = False
            for line in lines:
                if line.startswith('```') and not in_block:
                    in_block = True
                    continue
                if line.startswith('```') and in_block:
                    break
                if in_block:
                    inner.append(line)
            raw = '\n'.join(inner).strip()

        # Try to find JSON object in the response
        start = raw.find('{')
        end = raw.rfind('}')
        if start != -1 and end != -1 and end > start:
            raw = raw[start:end + 1]

        return json.loads(raw)

    # ─── REGEX-FREE EXTRACTION (GLiNER: trained zero-shot NER) ───────────────
    # Clean, typed entity spans from a single encoder forward pass (no LLM, no
    # regex). Handles capitalized AND lowercase/single-token/biomedical entities,
    # so it matches capitalization-regex on proper nouns while also seeing the
    # entities regex is blind to. Swap checkpoint (LIVERAG_GLINER_MODEL) for the
    # biomedical variant. The clean spans preserve the exact entity-identity the
    # graph bridge needs (unlike embedding-salience phrases).

    _GLINER_LABELS = [
        "person", "organization", "location", "country", "city", "date",
        "product", "event", "work of art", "facility", "field of study",
        "gene", "disease", "chemical", "species",
    ]

    def _ensure_gliner(self):
        if self._gliner is None:
            name = os.environ.get("LIVERAG_GLINER_MODEL", "urchade/gliner_small-v2.1")
            with _GLINER_LOCK:
                if name not in _GLINER_CACHE:
                    from gliner import GLiNER
                    _GLINER_CACHE[name] = GLiNER.from_pretrained(name)
                self._gliner = _GLINER_CACHE[name]
        return self._gliner

    def _extract_entities_gliner(self, text: str, chunk_id: int) -> list:
        try:
            model = self._ensure_gliner()
            preds = model.predict_entities(
                text[:2000], self._GLINER_LABELS, threshold=self._gliner_threshold)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLiNER extraction failed (chunk %d): %s — regex fallback", chunk_id, exc)
            return self._extract_entities_fallback(text, chunk_id)
        preds.sort(key=lambda p: p.get("score", 0.0), reverse=True)
        entities, seen = [], set()
        for p in preds:
            name = (p.get("text") or "").strip()
            if len(name) < 2 or name.isnumeric():
                continue
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            self.entity_doc_map[name].add(chunk_id)
            self._chunk_entity_map[chunk_id].add(name)
            self._record_context(name, text, chunk_id)
            entities.append(name)
            if len(entities) >= self._max_entities_per_chunk:
                break
        return entities

    # ─── REGEX-FREE EXTRACTION (PhraseRank: embedding salience) ──────────────
    # Candidate spans come from Unicode word-segmentation + a function-word
    # stoplist (NO capitalization/acronym regex — so lowercase, single-token,
    # and non-English entities are visible). Each candidate is scored by the
    # cosine of its embedding against the chunk embedding (EmbedRank/KeyBERT
    # salience), and near-duplicate surface forms are merged into one canonical
    # node by embedding cosine. Zero per-chunk LLM calls.

    @staticmethod
    def _word_tokens(text: str):
        """Unicode word-segmentation with offsets — no regex patterns."""
        toks, start, cur = [], None, []
        for i, ch in enumerate(text):
            if ch.isalnum() or ch in "-'&.":
                if start is None:
                    start = i
                cur.append(ch)
            else:
                if cur:
                    toks.append("".join(cur).strip("-'&."))
                    cur, start = [], None
        if cur:
            toks.append("".join(cur).strip("-'&."))
        return [t for t in toks if t]

    def _candidate_spans(self, text: str) -> list:
        """Contiguous 1-2 grams whose first and last token are content words.
        Capped at 2 tokens: KG entities are short (Paris, Christopher Nolan,
        BRCA1); longer salience phrases ("located in Paris") break the exact
        entity-identity matching the graph bridge depends on."""
        toks = self._word_tokens(text)
        seen, cands = set(), []
        n = len(toks)
        for i in range(n):
            for L in (1, 2):
                if i + L > n:
                    break
                gram = toks[i:i + L]
                first, last = gram[0].lower(), gram[-1].lower()
                if first in _FUNCTION_WORDS or last in _FUNCTION_WORDS:
                    continue
                phrase = " ".join(gram)
                if len(phrase) < 3 or phrase.isnumeric():
                    continue
                key = phrase.lower()
                if key in seen:
                    continue
                seen.add(key)
                cands.append(phrase)
                if len(cands) >= 80:   # cap embedding work per chunk
                    return cands
        return cands

    def _canonicalize(self, phrase: str, unit_emb):
        """Merge a surface form into an existing canonical node when their
        embeddings are >= _canon_sim similar; else register a new node."""
        if phrase in self._alias_map:
            return self._alias_map[phrase]
        key = phrase.lower()
        if key in self._alias_map:
            return self._alias_map[key]
        import numpy as np
        best, best_sim = None, -1.0
        for canon, cemb in self._canon_embeddings.items():
            sim = float(np.dot(unit_emb, cemb))
            if sim > best_sim:
                best, best_sim = canon, sim
        if best is not None and best_sim >= self._canon_sim:
            self._alias_map[phrase] = best
            self._alias_map[key] = best
            return best
        self._canon_embeddings[phrase] = unit_emb
        self._alias_map[phrase] = phrase
        self._alias_map[key] = phrase
        return phrase

    def _extract_entities_phraserank(self, text: str, chunk_id: int) -> list:
        cands = self._candidate_spans(text)
        if not cands:
            return []
        import numpy as np
        try:
            chunk_vec = np.asarray(self._embed_fn([text])[0], dtype=float)
            cand_vecs = [np.asarray(v, dtype=float) for v in self._embed_fn(cands)]
        except Exception as exc:  # noqa: BLE001
            logger.warning("PhraseRank embedding failed (chunk %d): %s — regex fallback", chunk_id, exc)
            return self._extract_entities_fallback(text, chunk_id)

        def unit(v):
            nrm = float(np.linalg.norm(v))
            return v / nrm if nrm else v
        cvec = unit(chunk_vec)
        scored = []
        for phrase, vec in zip(cands, cand_vecs):
            uv = unit(vec)
            scored.append((phrase, float(np.dot(uv, cvec)), uv))
        # Rank by salience; on ties prefer the SHORTER span (cleaner entity, so
        # "Paris" beats "located Paris" — exact identity is what the graph needs).
        scored.sort(key=lambda x: (x[1], -len(x[0].split())), reverse=True)

        entities, canon_seen, kept_tok = [], set(), []
        for phrase, _s, uv in scored[: self._max_entities_per_chunk * 3]:
            ptoks = set(phrase.lower().split())
            # Suppress token-nested spans (one's tokens ⊆ the other's) so a single
            # clean node survives — "Paris" vs "Paris Hilton": the higher-salience
            # one (seen first) wins. Token-set test avoids substring false hits.
            if any(ptoks <= k or k <= ptoks for k in kept_tok):
                continue
            canon = self._canonicalize(phrase, uv)
            if canon in canon_seen:
                continue
            canon_seen.add(canon)
            kept_tok.append(ptoks)
            self.entity_doc_map[canon].add(chunk_id)
            self._chunk_entity_map[chunk_id].add(canon)
            self._record_context(canon, text, chunk_id)
            entities.append(canon)
            if len(entities) >= self._max_entities_per_chunk:
                break
        return entities

    def _extract_relationships_cooccur(self, text: str, chunk_id: int) -> list:
        """Sentence-level co-occurrence edges among this chunk's entities — the
        graph signal PPR needs for implicit bridges. No regex relation patterns."""
        ents = sorted(self._chunk_entity_map.get(chunk_id, set()))
        rels = []
        for sent in re.split(r'[.!?]+', text):
            present = [e for e in ents if e.lower() in sent.lower()]
            for a in range(len(present)):
                for b in range(a + 1, len(present)):
                    entry = (present[a], 'co_occurs', present[b], chunk_id)
                    rels.append(entry)
                    self.relationships.append(entry)
        return rels

    # ─── FALLBACK EXTRACTION (REGEX) ──────────────────────────────────────────

    def _extract_entities_fallback(self, text: str, chunk_id: int) -> list:
        """
        Fallback entity extraction using regex patterns.
        Detects capitalized multi-word phrases, acronyms, and technical terms.
        """
        entities = set()

        for pattern in _FALLBACK_ENTITY_PATTERNS:
            matches = re.findall(pattern, text)
            for match in matches:
                entity = match.strip()
                if (len(entity) > 2
                        and entity not in _FALLBACK_STOPWORDS
                        and not entity.isnumeric()):
                    entities.add(entity)
                    self.entity_doc_map[entity].add(chunk_id)
                    self._chunk_entity_map[chunk_id].add(entity)
                    self._record_context(entity, text, chunk_id)

        return list(entities)

    def _extract_relationships_fallback(self, text: str, chunk_id: int) -> list:
        """Fallback relationship extraction using regex patterns."""
        rels = []
        for pattern, rel_type in _FALLBACK_RELATION_PATTERNS:
            matches = re.finditer(pattern, text)
            for match in matches:
                e1 = match.group(1).strip()
                e2 = match.group(2).strip()[:50]  # Cap length
                rel = (e1, rel_type, e2, chunk_id)
                rels.append(rel)
                self.relationships.append(rel)
        return rels
