"""
Cross-Encoder Reranker for LiveRAG.

Two-stage retrieval:
  Stage 1 (bi-encoder): Fast approximate search via VectorStore
  Stage 2 (cross-encoder): Precise rescoring of top-K candidates

When sentence-transformers is installed, uses 'cross-encoder/ms-marco-MiniLM-L-6-v2'
for high-quality query-document relevance scoring.
Falls back to a keyword-overlap heuristic when not available.
"""
import math
import re
import logging

logger = logging.getLogger(__name__)

# ─── Try to load cross-encoder ────────────────────────────────────────────────

_CROSS_ENCODER_AVAILABLE = False
_DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

try:
    from sentence_transformers import CrossEncoder
    _CROSS_ENCODER_AVAILABLE = True
except ImportError:
    pass


# ─── STOP WORDS for heuristic fallback ────────────────────────────────────────

_RERANKER_STOP_WORDS = {
    'what', 'is', 'the', 'a', 'an', 'are', 'was', 'were', 'tell', 'me',
    'about', 'how', 'does', 'do', 'did', 'who', 'when', 'where', 'which',
    'that', 'this', 'of', 'in', 'for', 'to', 'and', 'or', 'but', 'with',
    'from', 'by', 'at', 'on', 'it', 'its', 'be', 'been', 'has', 'have',
    'had', 'will', 'would', 'could', 'should', 'may', 'might', 'can',
}


class Reranker:
    """
    Cross-encoder reranker for rescoring retrieval candidates.

    Usage:
        reranker = Reranker()
        reranked = reranker.rerank(query, [(idx, text, score), ...], top_k=5)
    """

    def __init__(self, model_name: str = None):
        """
        Args:
            model_name: Cross-encoder model name.
                        Default: 'cross-encoder/ms-marco-MiniLM-L-6-v2'
        """
        self._cross_encoder = None
        self._backend = "heuristic"

        if _CROSS_ENCODER_AVAILABLE:
            model_name = model_name or _DEFAULT_RERANKER_MODEL
            try:
                self._cross_encoder = CrossEncoder(model_name)
                self._backend = "cross_encoder"
                logger.info("Reranker: using cross-encoder model '%s'", model_name)
            except Exception as exc:
                logger.warning(
                    "Failed to load cross-encoder '%s': %s — using heuristic",
                    model_name, exc,
                )
        else:
            logger.info("Reranker: cross-encoder not available, using heuristic reranking")

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, str, float]],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """
        Rerank candidate documents against the query.

        Args:
            query: The search query.
            candidates: List of (doc_index, doc_text, initial_score) tuples.
            top_k: Number of results to return.

        Returns:
            List of (doc_index, reranked_score) sorted by relevance.
        """
        if not candidates:
            return []

        if self._backend == "cross_encoder" and self._cross_encoder is not None:
            return self._rerank_cross_encoder(query, candidates, top_k)
        return self._rerank_heuristic(query, candidates, top_k)

    def _rerank_cross_encoder(
        self,
        query: str,
        candidates: list[tuple[int, str, float]],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Use cross-encoder for precise query-document scoring."""
        pairs = [(query, text) for _, text, _ in candidates]
        scores = self._cross_encoder.predict(pairs)

        # Sigmoid-normalize raw logits into [0, 1] so downstream confidence
        # calibration and failure thresholds aren't backend-dependent.
        scored = [
            (candidates[i][0], 1.0 / (1.0 + math.exp(-float(scores[i]))))
            for i in range(len(candidates))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _rerank_heuristic(
        self,
        query: str,
        candidates: list[tuple[int, str, float]],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """
        Heuristic reranking based on query-document keyword overlap
        weighted by the original retrieval score.

        Combines:
          - Term overlap ratio (content words)
          - Bigram overlap (phrase matching)
          - Original retrieval score (trust the first-stage ranker)
        """
        query_words = set(re.findall(r'\w+', query.lower())) - _RERANKER_STOP_WORDS
        query_bigrams = set()
        q_word_list = re.findall(r'\w+', query.lower())
        for i in range(len(q_word_list) - 1):
            query_bigrams.add((q_word_list[i], q_word_list[i + 1]))

        scored = []
        for idx, text, initial_score in candidates:
            doc_words = set(re.findall(r'\w+', text.lower())) - _RERANKER_STOP_WORDS
            doc_word_list = re.findall(r'\w+', text.lower())
            doc_bigrams = set()
            for i in range(len(doc_word_list) - 1):
                doc_bigrams.add((doc_word_list[i], doc_word_list[i + 1]))

            # Unigram overlap
            if query_words:
                unigram_score = len(query_words & doc_words) / len(query_words)
            else:
                unigram_score = 0.0

            # Bigram overlap (phrase matching bonus)
            if query_bigrams:
                bigram_score = len(query_bigrams & doc_bigrams) / len(query_bigrams)
            else:
                bigram_score = 0.0

            # Combined score: 40% overlap + 20% bigram + 40% original
            combined = (
                0.40 * unigram_score
                + 0.20 * bigram_score
                + 0.40 * min(initial_score, 1.0)  # normalize original score
            )
            scored.append((idx, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    @property
    def backend(self) -> str:
        """Which reranking backend is active: 'cross_encoder' or 'heuristic'."""
        return self._backend
