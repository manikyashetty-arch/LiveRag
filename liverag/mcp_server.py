"""
MCP server for LiveRAG — exposes the three retrieval tiers as agent tools.

Agentic RAG pattern: instead of an agent burning 20 retrieval turns on a
hot topic, a promoted EUU answers in ONE ``instant_lookup`` call. The
``search`` tool runs the full adaptive pipeline (and feeds the learning
loop that promotes those EUUs); ``deep_research`` forces the multi-hop tier.

Tools:
    instant_lookup(query)        — Tier 1: O(1) precomputed-EUU fast path
    search(query)                — adaptive pipeline (hybrid BM25+vector+rerank default)
    deep_research(query)         — Tier 3: multi-hop decomposition + reasoning
    ingest_text(text, doc_id)    — add a document to the index
    system_status()              — index / EUU / learning-loop stats

The module imports cleanly without the ``mcp`` package; the SDK is imported
lazily inside ``create_mcp_server()`` (install with: pip install liverag[mcp]).

Run via ``liverag mcp`` (stdio transport).
"""
from __future__ import annotations

import json
import logging
import os
import threading

from .liverag import LiveRAG, QueryResult

logger = logging.getLogger(__name__)


# ─── SHARED LIVERAG INSTANCE ─────────────────────────────────────────────────

_rag: LiveRAG | None = None
_rag_init_lock = threading.Lock()


def _get_rag() -> LiveRAG:
    """Lazily create the shared LiveRAG instance (storage dir from env)."""
    global _rag
    with _rag_init_lock:
        if _rag is None:
            storage = os.environ.get("LIVERAG_STORAGE_DIR", "./liverag_data")
            logger.info("Initializing LiveRAG for MCP server (storage_dir=%s)", storage)
            _rag = LiveRAG(storage_dir=storage)
        return _rag


# ─── RESULT SHAPING ──────────────────────────────────────────────────────────


def _source_details(rag: LiveRAG, chunk_ids: list, limit: int = 8) -> list[dict]:
    """Resolve chunk IDs to doc IDs + snippets (skips tombstoned chunks)."""
    details = []
    for cid in chunk_ids[:limit]:
        if isinstance(cid, int) and 0 <= cid < len(rag.chunks) and rag.chunks[cid].text:
            chunk = rag.chunks[cid]
            details.append({
                "chunk_id": cid,
                "doc_id": chunk.doc_id,
                "snippet": chunk.text[:240],
            })
    return details


def _result_payload(rag: LiveRAG, result: QueryResult) -> dict:
    """QueryResult -> JSON-safe dict shared by search/deep_research."""
    trust = result.trust_validation or {}
    self_eval = result.self_eval or {}
    return {
        "answer": result.answer,
        "tier_used": result.tier_used,
        "confidence": round(float(result.confidence), 3),
        "sources": _source_details(rag, result.sources),
        "entities": list(result.entities_involved or []),
        "grounding_score": trust.get("grounding_score"),
        "faithfulness": self_eval.get("faithfulness"),
        "latency_ms": round(float(result.latency_ms), 1),
        "routing": result.routing_reasoning,
    }


def _json_safe(obj) -> dict:
    """Round-trip through JSON so Paths/datetimes never break serialization."""
    return json.loads(json.dumps(obj, default=str))


# ─── SERVER FACTORY ──────────────────────────────────────────────────────────


def create_mcp_server():
    """
    Build the FastMCP server with LiveRAG's tools registered.

    Raises ImportError with install instructions if the 'mcp' SDK is missing.
    """
    try:
        from mcp.server.fastmcp import FastMCP  # lazy optional import
    except ImportError as exc:
        raise ImportError(
            "The MCP server requires the 'mcp' package — "
            "install it with: pip install liverag[mcp]"
        ) from exc

    server = FastMCP("liverag")

    @server.tool()
    def instant_lookup(query: str) -> str:
        """Answer from precomputed Entity Understanding Units in O(1) — the
        cheapest, fastest path. Try this FIRST for entity-centric questions;
        if no EUU matches, it says so and you should fall back to search()."""
        rag = _get_rag()
        # _instant_lookup is normally invoked under the instance lock inside
        # query(); hold it here too since we call the tier directly.
        with rag._lock:
            _tier, entities, _reasoning = rag.query_router.route(query)
            result = rag._instant_lookup(query, entities)
        if result.confidence == 0.0:
            checked = ", ".join(entities) if entities else "none recognized"
            return (
                f"No precomputed EUU matched this query (entities checked: "
                f"{checked}). Use search() for hybrid retrieval or "
                f"deep_research() for multi-hop questions."
            )
        return (
            f"{result.answer}\n\n"
            f"[instant tier — confidence {result.confidence:.2f}, "
            f"{len(result.sources)} source chunks, {result.latency_ms:.0f}ms]"
        )

    @server.tool()
    def search(query: str) -> dict:
        """Full adaptive RAG query: routes across tiers (hybrid BM25 + vector
        + cross-encoder rerank by default), self-evaluates, and validates
        citation grounding. Returns answer, sources, and confidence. Each call
        also feeds the learning loop that promotes hot entities into EUUs."""
        rag = _get_rag()
        result = rag.query(query)
        return _result_payload(rag, result)

    @server.tool()
    def deep_research(query: str) -> dict:
        """Force the multi-hop deep tier: decomposes the question into
        sub-queries, retrieves per hop, and synthesizes across them. Use for
        comparison / bridging questions spanning multiple entities."""
        rag = _get_rag()
        with rag._lock:
            _tier, entities, _reasoning = rag.query_router.route(query)
            result = rag._deep_reasoning(query, entities)
        return _result_payload(rag, result)

    @server.tool()
    def ingest_text(text: str, doc_id: str | None = None) -> dict:
        """Add a document to the LiveRAG index. Returns chunk and entity
        counts; duplicate content is detected and skipped."""
        rag = _get_rag()
        result = rag.ingest(text, doc_id=doc_id)
        return _json_safe(result)

    @server.tool()
    def system_status() -> dict:
        """LiveRAG system status: document/chunk counts, EUU stats,
        learning-loop progress, routing stats, and backend info."""
        rag = _get_rag()
        return _json_safe(rag.get_status())

    return server


# ─── ENTRYPOINT ──────────────────────────────────────────────────────────────


def run_mcp_server():
    """Run the MCP server over stdio (blocking)."""
    server = create_mcp_server()
    logger.info("Starting LiveRAG MCP server (stdio transport)")
    server.run(transport="stdio")


if __name__ == "__main__":
    run_mcp_server()
