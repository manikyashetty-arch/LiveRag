"""
BM25 search implementation for LiveRAG's hybrid retrieval.
Supports both full reindexing and incremental document addition.
"""
import math
import re
from collections import Counter, defaultdict


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = []
        self.doc_freqs = {}
        self.doc_lens = []
        self.avg_dl = 0
        self.n_docs = 0
        self.tokenized_corpus = []
        # Pre-computed term frequency maps for faster search
        self._tf_maps: list[Counter] = []
        # Inverted index: term -> set of doc indices containing it.
        # Lets search score only candidate docs instead of the whole corpus.
        self._postings: dict[str, set[int]] = defaultdict(set)

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'\w+', text.lower())

    def index(self, documents: list[str]):
        """Full (re)index of all documents."""
        self.corpus = documents
        self.n_docs = len(documents)
        self.tokenized_corpus = [self._tokenize(doc) for doc in documents]
        self.doc_lens = [len(tokens) for tokens in self.tokenized_corpus]
        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)

        # Pre-compute term frequency maps
        self._tf_maps = [Counter(tokens) for tokens in self.tokenized_corpus]

        # Compute document frequencies and inverted index
        self.doc_freqs = {}
        self._postings = defaultdict(set)
        for idx, tokens in enumerate(self.tokenized_corpus):
            seen = set(tokens)
            for token in seen:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                self._postings[token].add(idx)

    def add_documents(self, new_docs: list[str]):
        """
        Incrementally add documents without reprocessing existing ones.
        Updates doc frequencies, term frequency maps, and average doc length.
        """
        if not new_docs:
            return

        new_tokenized = [self._tokenize(doc) for doc in new_docs]
        new_tf_maps = [Counter(tokens) for tokens in new_tokenized]
        new_lengths = [len(tokens) for tokens in new_tokenized]

        # Update document frequencies and postings for new documents only
        base_idx = self.n_docs
        for offset, tokens in enumerate(new_tokenized):
            seen = set(tokens)
            for token in seen:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                self._postings[token].add(base_idx + offset)

        # Append to existing data
        self.corpus.extend(new_docs)
        self.tokenized_corpus.extend(new_tokenized)
        self._tf_maps.extend(new_tf_maps)
        self.doc_lens.extend(new_lengths)
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)

    def update_documents(self, updates: dict[int, str]):
        """
        Replace documents in place (e.g. tombstoning stale chunks when a
        document is re-ingested). Adjusts document frequencies incrementally.
        """
        for idx, new_text in updates.items():
            if not 0 <= idx < self.n_docs:
                continue
            old_tokens = set(self.tokenized_corpus[idx])
            new_tokenized = self._tokenize(new_text)
            new_tokens = set(new_tokenized)

            for token in old_tokens - new_tokens:
                remaining = self.doc_freqs.get(token, 0) - 1
                if remaining > 0:
                    self.doc_freqs[token] = remaining
                else:
                    self.doc_freqs.pop(token, None)
                self._postings[token].discard(idx)
                if not self._postings[token]:
                    self._postings.pop(token, None)
            for token in new_tokens - old_tokens:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                self._postings[token].add(idx)

            self.corpus[idx] = new_text
            self.tokenized_corpus[idx] = new_tokenized
            self._tf_maps[idx] = Counter(new_tokenized)
            self.doc_lens[idx] = len(new_tokenized)

        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        query_tokens = self._tokenize(query)
        if not query_tokens or self.n_docs == 0:
            return []

        # Only score documents that contain at least one query term.
        candidates: set[int] = set()
        for term in set(query_tokens):
            candidates |= self._postings.get(term, set())
        if not candidates:
            return []

        avg_dl = self.avg_dl or 1.0
        idf_cache = {term: self._idf(term) for term in set(query_tokens)}

        scores = []
        for idx in candidates:
            tf_map = self._tf_maps[idx]
            dl = self.doc_lens[idx]
            score = 0.0

            for term in query_tokens:
                tf = tf_map.get(term)
                if not tf:
                    continue
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / avg_dl)
                score += idf_cache[term] * numerator / denominator

            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
