"""
Visual-first page retrieval for LiveRAG — the page IMAGE is the retrieval unit.

Every text RAG system (naive, hybrid, GraphRAG, RAPTOR, PageIndex, and
LiveRAG's own text tiers) shares one blind spot: it must first turn a document
into text (OCR → chunk → embed). That pipeline loses exactly the information
that lives in *layout and pixels* — chart shapes, table cell relationships,
form structure, scanned/handwritten pages, mixed-language scans. No amount of
better text retrieval recovers what OCR never extracted.

This module makes the page image itself queryable, so LiveRAG can answer over
visual documents that the entire text-RAG field structurally cannot. It is a
new RETRIEVAL MODALITY, fully optional and isolated from the text core.

Backends (pluggable, lazily imported):
  - "colpali": ColPali / ColQwen2 — a vision-language model producing
    multi-vector page embeddings scored by ColBERT-style late interaction
    (MaxSim). SOTA visual document retrieval; needs the `colpali-engine`
    package and ideally a GPU/MPS. This is the production backend.
  - "clip":    CLIP (sentence-transformers `clip-ViT-B-32`) — a single-vector
    image/text encoder. Much lighter, CPU/MPS-friendly, always available when
    sentence-transformers is installed. Weaker than ColPali but demonstrates
    the paradigm and is a fine low-resource default.

Install: `pip install liverag[visual]` (colpali-engine) for the SOTA backend;
CLIP works with the `[ml]` extra alone.

ColPali version note: the `vidore/colqwen2-v1.0` checkpoint loads its trained LoRA
adapter only under colpali-engine 0.3.5 + transformers 4.x (Python <=3.12).
transformers >=5 renamed the Qwen2-VL submodule, so the adapter is silently
re-initialised to random weights and recall collapses to chance with no error.
The `[visual]` extra pins the working combination; see pyproject.toml.
"""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _pick_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class VisualStore:
    """Page-image retriever with a pluggable visual backend."""

    def __init__(self, backend: str = "auto", model_name: str = None,
                 device: str = None):
        self.device = device or _pick_device()
        self._pages = []        # list of {"meta": ..., "embedding": ...}
        self.backend = "none"
        self._model = None
        self._processor = None

        order = (["colpali", "clip"] if backend in ("auto", None)
                 else [backend])
        for b in order:
            try:
                if b == "colpali":
                    self._init_colpali(model_name or "vidore/colqwen2-v1.0")
                elif b == "clip":
                    self._init_clip(model_name or "clip-ViT-B-32")
                else:
                    raise ValueError(f"unknown visual backend '{b}'")
                self.backend = b
                logger.info("VisualStore backend=%s device=%s", b, self.device)
                break
            except Exception as exc:  # noqa: BLE001
                logger.info("VisualStore backend '%s' unavailable: %s", b, exc)
        if self.backend == "none":
            logger.warning("VisualStore: no visual backend available "
                           "(install colpali-engine or sentence-transformers).")

    # ─── BACKEND INIT ───────────────────────────────────────────────────────

    def _init_colpali(self, model_name):
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor
        dtype = torch.bfloat16 if self.device != "cpu" else torch.float32
        self._model = ColQwen2.from_pretrained(
            model_name, torch_dtype=dtype, device_map=self.device).eval()
        self._processor = ColQwen2Processor.from_pretrained(model_name)
        self._model_name = model_name

    def _init_clip(self, model_name):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name, device=self.device)
        self._model_name = model_name

    # ─── EMBEDDING ──────────────────────────────────────────────────────────

    def _embed_images(self, images):
        if self.backend == "clip":
            return list(self._model.encode(images, convert_to_numpy=True,
                                           normalize_embeddings=True,
                                           show_progress_bar=False))
        # colpali: returns a list of [n_patches, dim] tensors (multi-vector)
        import torch
        outs = []
        for img in images:  # one at a time keeps peak memory low
            batch = self._processor.process_images([img]).to(self.device)
            with torch.no_grad():
                emb = self._model(**batch)
            outs.append(emb[0].cpu().float())
        return outs

    def _embed_query(self, query):
        if self.backend == "clip":
            return self._model.encode([query], convert_to_numpy=True,
                                      normalize_embeddings=True,
                                      show_progress_bar=False)[0]
        import torch
        batch = self._processor.process_queries([query]).to(self.device)
        with torch.no_grad():
            emb = self._model(**batch)
        return emb[0].cpu().float()

    # ─── INDEX / SEARCH ─────────────────────────────────────────────────────

    def index(self, images, metas=None):
        """
        Index page images. `images` is a list of PIL.Image (or file paths).
        `metas` is an optional parallel list of metadata (e.g. doc/page ids).
        """
        from PIL import Image
        loaded = [Image.open(i).convert("RGB") if isinstance(i, (str, Path)) else i
                  for i in images]
        metas = metas or [{"page": i} for i in range(len(loaded))]
        embs = self._embed_images(loaded)
        self._pages = [{"meta": m, "embedding": e} for m, e in zip(metas, embs)]

    def search(self, query: str, top_k: int = 5):
        """Return [(page_index, score, meta)] sorted by relevance."""
        if not self._pages or self.backend == "none":
            return []
        q = self._embed_query(query)
        if self.backend == "clip":
            import numpy as np
            mat = np.vstack([p["embedding"] for p in self._pages])
            sims = mat @ q  # both normalized → cosine
            order = np.argsort(sims)[::-1][:top_k]
            return [(int(i), float(sims[i]), self._pages[i]["meta"]) for i in order]
        # colpali: ColBERT-style late interaction (MaxSim) via the processor
        scores = self._processor.score_multi_vector(
            [q], [p["embedding"] for p in self._pages])[0]
        import numpy as np
        s = np.asarray(scores, dtype=float)
        order = np.argsort(s)[::-1][:top_k]
        return [(int(i), float(s[i]), self._pages[i]["meta"]) for i in order]

    @property
    def n_pages(self) -> int:
        return len(self._pages)
