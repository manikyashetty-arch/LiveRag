"""
Query Decomposer for LiveRAG.

Breaks complex multi-hop queries into atomic sub-queries that can each
be answered independently, then synthesized into a comprehensive answer.

Example:
    "Compare NexCore pricing vs the average enterprise AI budget"
    → ["What is NexCore pricing?",
       "What is the average enterprise AI budget?"]

When an LLM is available, uses it for intelligent decomposition.
Falls back to heuristic pattern matching otherwise.
"""
import re
import logging

logger = logging.getLogger(__name__)


# ─── LLM PROMPT ──────────────────────────────────────────────────────────────

_DECOMPOSE_SYSTEM_PROMPT = (
    "You are a query decomposition expert. "
    "Break complex questions into simple, self-contained sub-questions that "
    "can each be answered independently. Each sub-question should be "
    "answerable with a single piece of information. "
    "Return only a JSON array of strings. No explanations."
)

_DECOMPOSE_USER_TEMPLATE = (
    "Break this complex question into simpler sub-questions:\n\n"
    "Question: {query}\n\n"
    "Rules:\n"
    "- Each sub-question should be self-contained and answerable independently\n"
    "- Include 2-4 sub-questions (no more)\n"
    "- Keep them concise and specific\n"
    "- The sub-questions together should cover everything needed to answer the original\n\n"
    'Return JSON array only: ["sub-question 1", "sub-question 2", ...]'
)


# ─── DECOMPOSITION PATTERNS (fallback) ───────────────────────────────────────

_COMPARISON_PATTERNS = [
    # "Compare X vs Y" → split into two questions
    (r'compare\s+(.+?)\s+(?:vs\.?|versus|and|with|to)\s+(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?"]),

    # "What is the difference between X and Y" → split
    (r'(?:what is the )?difference(?:s)?\s+between\s+(.+?)\s+and\s+(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?"]),

    # "Which is X-er, A or B" → split
    (r'which\s+(?:is|was|has|had)\s+\w+(?:er|est|more|less),?\s+(.+?)\s+or\s+(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?"]),
]

_RELATIONSHIP_PATTERNS = [
    # "How does X relate to Y" → split
    (r'how\s+does\s+(.+?)\s+(?:relate|connect|link|affect|impact)\s+(?:to\s+)?(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?",
                f"What is the connection between {m.group(1).strip()} and {m.group(2).strip().rstrip('?')}?"]),

    # "What is the relationship between X and Y"
    (r'(?:what is the )?relationship\s+between\s+(.+?)\s+and\s+(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?",
                f"How are {m.group(1).strip()} and {m.group(2).strip().rstrip('?')} connected?"]),
]

_CAUSAL_PATTERNS = [
    # "Why does X cause Y" → split
    (r'why\s+does\s+(.+?)\s+(?:cause|lead\s+to|result\s+in)\s+(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?",
                f"What causes {m.group(2).strip().rstrip('?')}?"]),

    # "What is the impact of X on Y"
    (r'(?:what is the )?impact\s+of\s+(.+?)\s+on\s+(.+)',
     lambda m: [f"What is {m.group(1).strip()}?",
                f"What is {m.group(2).strip().rstrip('?')}?",
                f"How does {m.group(1).strip()} affect {m.group(2).strip().rstrip('?')}?"]),
]


class QueryDecomposer:
    """
    Decomposes complex multi-hop queries into simpler atomic sub-queries.

    Each sub-query can be answered by a single retrieval pass.
    Results from sub-queries are then synthesized for the final answer.
    """

    def __init__(self, llm_call=None):
        """
        Args:
            llm_call: Optional callable(system_prompt, user_prompt) -> str.
                      When provided, uses LLM for intelligent decomposition.
                      When None, uses regex heuristics.
        """
        self._llm_call = llm_call

    def is_decomposable(self, query: str) -> bool:
        """
        Check if a query would benefit from decomposition.
        Returns True for comparison, relationship, and causal queries.
        """
        query_lower = query.lower().strip()

        # Check patterns
        all_patterns = (
            _COMPARISON_PATTERNS
            + _RELATIONSHIP_PATTERNS
            + _CAUSAL_PATTERNS
        )
        for pattern, _ in all_patterns:
            if re.search(pattern, query_lower):
                return True

        # Additional keyword signals
        decompose_signals = [
            r'\bboth\b',
            r'\bversus\b|\bvs\.?\b',
            r'\bcompare\b',
            r'\bdifference\b',
            r'\brelat\w+\b.*\bto\b',
            r'\bimpact\b.*\bon\b',
            r'\bcause\b.*\beffect\b',
            r'\bhow\b.*\band\b.*\bconnect\b',
        ]
        for signal in decompose_signals:
            if re.search(signal, query_lower):
                return True

        return False

    def decompose(self, query: str) -> list[str]:
        """
        Decompose a complex query into sub-queries.

        Returns list of sub-queries. If query is not decomposable,
        returns [query] unchanged.
        """
        if not self.is_decomposable(query):
            return [query]

        # Try LLM decomposition first
        if self._llm_call is not None:
            result = self._decompose_llm(query)
            if result and len(result) > 1:
                return result

        # Fallback: pattern-based decomposition
        return self._decompose_heuristic(query)

    def _decompose_llm(self, query: str) -> list[str]:
        """Use LLM for intelligent query decomposition."""
        import json

        user_prompt = _DECOMPOSE_USER_TEMPLATE.format(query=query)

        try:
            raw = self._llm_call(_DECOMPOSE_SYSTEM_PROMPT, user_prompt,
                                 max_tokens=300, temperature=0.1)

            # Parse JSON array from response
            raw = raw.strip()
            if raw.startswith('```'):
                raw = re.sub(r'```[a-z]*\n?', '', raw).strip('` \n')

            # Find the JSON array
            start = raw.find('[')
            end = raw.rfind(']')
            if start != -1 and end != -1:
                raw = raw[start:end + 1]

            sub_queries = json.loads(raw)
            if isinstance(sub_queries, list) and all(isinstance(q, str) for q in sub_queries):
                return [q.strip() for q in sub_queries if q.strip()]

        except Exception as exc:
            logger.warning("LLM query decomposition failed: %s — using heuristic", exc)

        return []

    def _decompose_heuristic(self, query: str) -> list[str]:
        """Pattern-based query decomposition."""
        query_lower = query.lower().strip()

        # Try each pattern category
        all_patterns = (
            _COMPARISON_PATTERNS
            + _RELATIONSHIP_PATTERNS
            + _CAUSAL_PATTERNS
        )

        for pattern, builder in all_patterns:
            match = re.search(pattern, query_lower)
            if match:
                sub_queries = builder(match)
                # Clean up sub-queries
                result = []
                for sq in sub_queries:
                    sq = sq.strip()
                    if not sq.endswith('?'):
                        sq += '?'
                    result.append(sq)
                return result

        # If no pattern matched but is_decomposable was True (keyword signals),
        # return the original query unchanged
        return [query]
