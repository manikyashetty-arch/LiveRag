"""
Vector store for LiveRAG's hybrid retrieval.

Uses sentence-transformers for real semantic embeddings when available.
Falls back to TF-IDF when sentence-transformers is not installed.

Two-stage retrieval:
  1. Fast bi-encoder embedding search (top-K candidates)
  2. Optional cross-encoder reranking (precise rescoring of candidates)
"""
import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ─── Optional deps: numpy is only needed for the sbert/tfidf backends ─────────

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    np = None
    _NUMPY_AVAILABLE = False

# ─── Try to load sentence-transformers ────────────────────────────────────────

_SBERT_AVAILABLE = False
_DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

try:
    from sentence_transformers import SentenceTransformer
    _SBERT_AVAILABLE = True
except ImportError:
    pass


def _instruction_prefixes(model_name: str) -> tuple[str, str]:
    """
    Return (query_prefix, doc_prefix) for retrieval-tuned embedders.

    Modern retrieval embedders are asymmetric — they expect a short
    instruction on the QUERY (and sometimes the passage) and underperform
    badly without it. Symmetric models (MiniLM, GTE) use no prefix.
    """
    name = model_name.lower()
    if "bge" in name and "-en" in name:
        # BGE v1.5 English: instruction on the query only.
        return ("Represent this sentence for searching relevant passages: ", "")
    if name.startswith("intfloat/e5") or "/e5-" in name or "e5-" in name:
        return ("query: ", "passage: ")
    if "nomic-embed" in name:
        return ("search_query: ", "search_document: ")
    return ("", "")

# ─── Fallback: TF-IDF ────────────────────────────────────────────────────────

_TFIDF_AVAILABLE = False
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _TFIDF_AVAILABLE = True
except ImportError:
    pass


class VectorStore:
    """
    Semantic vector store with graceful degradation.

    Priority:
      1. sentence-transformers (real semantic embeddings) — best quality
      2. TF-IDF (sklearn) — decent lexical similarity fallback
      3. Empty results — if neither is installed

    Supports incremental indexing: add_documents() encodes only new docs
    and appends to the existing embedding matrix.
    """

    def __init__(self, model_name: str = None):
        """
        Args:
            model_name: sentence-transformers model name.
                        Default: 'all-MiniLM-L6-v2' (fast, 384-dim, good quality).
        """
        self.documents: list[str] = []
        self._embeddings = None  # np.ndarray (n_docs, embed_dim) when indexed
        self._backend = "none"
        self._model_name = None
        self._query_prefix = ""
        self._doc_prefix = ""

        # ── Try sentence-transformers first ───────────────────────────────────
        if _SBERT_AVAILABLE and _NUMPY_AVAILABLE:
            model_name = model_name or _DEFAULT_EMBED_MODEL
            try:
                self._sbert_model = SentenceTransformer(model_name)
                self._backend = "sbert"
                self._model_name = model_name
                self._query_prefix, self._doc_prefix = _instruction_prefixes(model_name)
                logger.info(
                    "VectorStore: using sentence-transformers model '%s' "
                    "(dim=%d)",
                    model_name,
                    self._sbert_model.get_sentence_embedding_dimension(),
                )
            except Exception as exc:
                logger.warning(
                    "Failed to load sentence-transformers model '%s': %s — "
                    "falling back to TF-IDF",
                    model_name, exc,
                )
                self._sbert_model = None

        # ── Fallback: TF-IDF ─────────────────────────────────────────────────
        if self._backend == "none" and _TFIDF_AVAILABLE and _NUMPY_AVAILABLE:
            self._tfidf = TfidfVectorizer(
                max_features=5000,
                stop_words='english',
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._backend = "tfidf"
            logger.info("VectorStore: using TF-IDF fallback")

        if self._backend == "none":
            logger.warning(
                "VectorStore: no embedding backend available. "
                "Install sentence-transformers (recommended) or scikit-learn."
            )

    # ─── INDEXING ─────────────────────────────────────────────────────────────

    def _encode(self, texts: list[str], is_query: bool):
        """Encode with the model's instruction prefix (query vs passage)."""
        prefix = self._query_prefix if is_query else self._doc_prefix
        payload = [prefix + t for t in texts] if prefix else texts
        return self._sbert_model.encode(
            payload,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # enables fast cosine via dot product
        )

    def index(self, documents: list[str]):
        """Full (re)index of all documents."""
        self.documents = list(documents)
        if not documents:
            self._embeddings = None
            return

        if self._backend == "sbert":
            self._embeddings = self._encode(documents, is_query=False)
        elif self._backend == "tfidf":
            self._embeddings = self._tfidf.fit_transform(documents)
        # else: no-op

    def add_documents(self, new_docs: list[str]):
        """
        Incrementally add documents without re-encoding existing ones.

        For sentence-transformers: encodes only new docs and appends.
        For TF-IDF: must refit (TF-IDF needs global statistics).
        """
        if not new_docs:
            return

        if self._backend == "sbert":
            new_embeddings = self._encode(new_docs, is_query=False)
            self.documents.extend(new_docs)
            if self._embeddings is not None and len(self._embeddings) > 0:
                self._embeddings = np.vstack([self._embeddings, new_embeddings])
            else:
                self._embeddings = new_embeddings

        elif self._backend == "tfidf":
            # TF-IDF requires full refit for correct IDF values
            self.documents.extend(new_docs)
            self.index(self.documents)

        else:
            self.documents.extend(new_docs)

    def update_documents(self, updates: dict[int, str]):
        """
        Replace documents in place (used for tombstoning stale chunks when a
        document is re-ingested). Only re-encodes the affected rows.
        """
        if not updates:
            return

        valid = {i: t for i, t in updates.items() if 0 <= i < len(self.documents)}
        if not valid:
            return

        for idx, text in valid.items():
            self.documents[idx] = text

        if self._backend == "sbert" and self._embeddings is not None:
            indices = list(valid.keys())
            new_embeddings = self._encode([valid[i] for i in indices], is_query=False)
            for row, idx in enumerate(indices):
                self._embeddings[idx] = new_embeddings[row]
        elif self._backend == "tfidf":
            # TF-IDF requires a refit for correct global statistics
            self.index(self.documents)

    # ─── EMBEDDING CACHE (avoids re-encoding the corpus on every restart) ─────

    def _fingerprint(self, documents: list[str]) -> str:
        h = hashlib.sha256()
        h.update((self._model_name or self._backend).encode())
        for doc in documents:
            h.update(b"\x00")
            h.update(doc.encode())
        return h.hexdigest()

    def save_cache(self, cache_dir: str):
        """Persist sbert embeddings to disk alongside a corpus fingerprint."""
        if self._backend != "sbert" or self._embeddings is None:
            return
        try:
            cache_path = Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            np.save(cache_path / "embeddings.npy", self._embeddings)
            (cache_path / "embeddings.meta").write_text(
                self._fingerprint(self.documents)
            )
        except Exception as exc:  # noqa: BLE001 — cache failures must not break ingest
            logger.warning("Failed to save embedding cache: %s", exc)

    def load_cache(self, cache_dir: str, documents: list[str]) -> bool:
        """
        Load cached embeddings if they match the given corpus exactly.
        Returns True on success (index() can then be skipped).
        """
        if self._backend != "sbert":
            return False
        cache_path = Path(cache_dir)
        npy = cache_path / "embeddings.npy"
        meta = cache_path / "embeddings.meta"
        if not npy.exists() or not meta.exists():
            return False
        try:
            if meta.read_text().strip() != self._fingerprint(documents):
                return False
            embeddings = np.load(npy)
            if len(embeddings) != len(documents):
                return False
            self.documents = list(documents)
            self._embeddings = embeddings
            logger.info("VectorStore: loaded %d cached embeddings", len(embeddings))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load embedding cache: %s — re-encoding", exc)
            return False

    # ─── SEARCH ───────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """
        Search for documents similar to query.

        Returns list of (doc_index, similarity_score) sorted by relevance.
        """
        if self._embeddings is None or len(self.documents) == 0:
            return []

        if self._backend == "sbert":
            query_vec = self._encode([query], is_query=True)
            # Normalised embeddings → dot product = cosine similarity
            similarities = (self._embeddings @ query_vec.T).flatten()

        elif self._backend == "tfidf":
            query_vec = self._tfidf.transform([query])
            similarities = cosine_similarity(query_vec, self._embeddings).flatten()
        else:
            return []

        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            (int(idx), float(similarities[idx]))
            for idx in top_indices
            if similarities[idx] > 0
        ]

    # ─── INFO ─────────────────────────────────────────────────────────────────

    @property
    def backend(self) -> str:
        """Which embedding backend is active: 'sbert', 'tfidf', or 'none'."""
        return self._backend

    @property
    def embedding_dim(self) -> int | None:
        """Embedding dimension (None for TF-IDF or when no backend)."""
        if self._backend == "sbert":
            return self._sbert_model.get_sentence_embedding_dimension()
        return None
