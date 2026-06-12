"""
LiveRAG API Server — zero-config REST + streaming + built-in UI.

    liverag serve              # start on port 8000
    liverag serve --port 9000  # custom port

Endpoints:
    POST /query        — run a query (supports streaming)
    POST /ingest       — ingest a document
    POST /evolve       — trigger learning evolution
    GET  /status       — system health & stats
    GET  /kpi          — segment KPI report
    GET  /cost         — cost analysis report
    GET  /             — built-in web UI
"""
import json
import time
import logging
import os
import secrets
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_rag = None
_rag_lock = threading.Lock()

# Request limits (overridable via environment)
_MAX_QUERY_CHARS = int(os.environ.get("LIVERAG_MAX_QUERY_CHARS", "8000"))
_MAX_INGEST_BYTES = int(os.environ.get("LIVERAG_MAX_INGEST_BYTES", str(10 * 1024 * 1024)))
_MAX_DOC_ID_CHARS = 256


def _get_rag():
    global _rag
    if _rag is None:
        with _rag_lock:
            if _rag is None:
                from .liverag import LiveRAG
                storage = os.environ.get("LIVERAG_STORAGE_DIR", "./liverag_data")
                _rag = LiveRAG(storage_dir=storage)
                logger.info("LiveRAG initialized: storage=%s", storage)
    return _rag


def create_app():
    """
    Build the FastAPI application.

    Security model:
      - If LIVERAG_API_KEY is set, every endpoint (except / and /healthz)
        requires it via `X-API-Key` or `Authorization: Bearer` header.
      - CORS is same-origin by default; set LIVERAG_CORS_ORIGINS to a
        comma-separated list to allow cross-origin browser access.
      - Query/ingest payload sizes are bounded (LIVERAG_MAX_QUERY_CHARS,
        LIVERAG_MAX_INGEST_BYTES).

    All endpoints are sync `def` functions: FastAPI executes them in its
    threadpool, so blocking retrieval/LLM work never stalls the event loop.
    """
    try:
        from fastapi import FastAPI, Request, Depends, HTTPException
        from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
        from pydantic import BaseModel, Field
    except ImportError:
        raise ImportError(
            "FastAPI is required for the server. Install with:\n"
            "  pip install liverag[serve]\n"
            "  # or: pip install fastapi uvicorn[standard]"
        )

    class QueryRequest(BaseModel):
        query: str = Field(min_length=1, max_length=_MAX_QUERY_CHARS)
        stream: bool = False

    class IngestRequest(BaseModel):
        text: str = Field(min_length=1)
        doc_id: Optional[str] = Field(default=None, max_length=_MAX_DOC_ID_CHARS)

    api_key = os.environ.get("LIVERAG_API_KEY", "").strip()

    def require_auth(request: Request):
        if not api_key:
            return
        provided = request.headers.get("x-api-key", "")
        if not provided:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        # compare_digest raises TypeError on non-ASCII; treat any such input
        # as an auth failure (401), never a 500.
        try:
            ok = bool(provided) and secrets.compare_digest(provided, api_key)
        except TypeError:
            ok = False
        if not ok:
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    from . import __version__

    app = FastAPI(
        title="LiveRAG",
        description="Self-learning Retrieval-Augmented Generation API",
        version=__version__,
    )

    cors_origins = [
        o.strip()
        for o in os.environ.get("LIVERAG_CORS_ORIGINS", "").split(",")
        if o.strip()
    ]
    if cors_origins:
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key", "Authorization"],
        )

    # ── POST /query ──────────────────────────────────────────────────────────

    @app.post("/query", dependencies=[Depends(require_auth)])
    def query_endpoint(req: QueryRequest):
        q = req.query.strip()
        if not q:
            return JSONResponse({"error": "query is required"}, status_code=400)

        rag = _get_rag()

        if req.stream:
            return StreamingResponse(
                _stream_query(rag, q),
                media_type="text/event-stream",
            )

        t0 = time.time()
        result = rag.query(q)
        elapsed = time.time() - t0

        return {
            "answer": result.answer,
            "tier": result.tier_used,
            "confidence": result.confidence,
            "latency_ms": round(elapsed * 1000, 1),
            "sources": result.sources,
            "entities": result.entities_involved,
            "self_eval": result.self_eval,
            "trust": result.trust_validation,
            "routing": result.routing_reasoning,
        }

    def _stream_query(rag, query: str):
        """Server-sent events stream for query execution (sync generator —
        runs in the threadpool, never blocks the event loop)."""
        yield f"data: {json.dumps({'event': 'routing', 'status': 'Routing query...'})}\n\n"

        t0 = time.time()
        result = rag.query(query)
        elapsed = time.time() - t0

        yield f"data: {json.dumps({'event': 'tier', 'tier': result.tier_used})}\n\n"

        words = result.answer.split()
        chunk_size = max(1, len(words) // 8)
        for i in range(0, len(words), chunk_size):
            token_chunk = " ".join(words[i:i + chunk_size])
            yield f"data: {json.dumps({'event': 'token', 'text': token_chunk})}\n\n"

        yield f"data: {json.dumps({'event': 'done', 'latency_ms': round(elapsed * 1000, 1), 'confidence': result.confidence, 'tier': result.tier_used, 'trust': result.trust_validation, 'self_eval': result.self_eval, 'sources': result.sources, 'entities': result.entities_involved})}\n\n"

    # ── POST /ingest ─────────────────────────────────────────────────────────

    @app.post("/ingest", dependencies=[Depends(require_auth)])
    def ingest_endpoint(req: IngestRequest):
        text = req.text.strip()
        if not text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        if len(text.encode("utf-8", errors="ignore")) > _MAX_INGEST_BYTES:
            return JSONResponse(
                {"error": f"document exceeds max ingest size ({_MAX_INGEST_BYTES} bytes)"},
                status_code=413,
            )

        rag = _get_rag()
        result = rag.ingest(text, doc_id=req.doc_id)
        return result

    # ── DELETE /documents/{doc_id} ───────────────────────────────────────────

    @app.delete("/documents/{doc_id}", dependencies=[Depends(require_auth)])
    def delete_document_endpoint(doc_id: str):
        rag = _get_rag()
        result = rag.delete_document(doc_id)
        if not result.get("deleted"):
            return JSONResponse(result, status_code=404)
        return result

    # ── GET /lift — measured learning lift (promoted vs holdout control) ─────

    @app.get("/lift", dependencies=[Depends(require_auth)])
    def lift_endpoint():
        rag = _get_rag()
        return rag.get_learning_lift()

    # ── POST /evolve ─────────────────────────────────────────────────────────

    @app.post("/evolve", dependencies=[Depends(require_auth)])
    def evolve_endpoint():
        rag = _get_rag()
        actions = rag.evolve()
        return {
            "promoted": [p["entity"] for p in actions.get("promoted", [])],
            "demoted": actions.get("demoted", []),
            "flagged": actions.get("flagged", []),
            "euus": rag.euu_store.get_stats()["total_euus"],
        }

    # ── GET /status ──────────────────────────────────────────────────────────

    @app.get("/status", dependencies=[Depends(require_auth)])
    def status_endpoint():
        rag = _get_rag()
        return rag.get_status()

    # ── GET /healthz — liveness probe (no auth, no RAG init) ────────────────

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    # ── GET /kpi ─────────────────────────────────────────────────────────────

    @app.get("/kpi", dependencies=[Depends(require_auth)])
    def kpi_endpoint():
        rag = _get_rag()
        return rag.get_segment_kpi_report()

    # ── GET /cost ────────────────────────────────────────────────────────────

    @app.get("/cost", dependencies=[Depends(require_auth)])
    def cost_endpoint():
        rag = _get_rag()
        return rag.get_cost_report()

    # ── GET / — Built-in Web UI ──────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    def ui():
        return _BUILT_IN_UI

    return app


# ─── BUILT-IN WEB UI ─────────────────────────────────────────────────────────

_BUILT_IN_UI = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LiveRAG</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--bg:#0a0a0f;--surface:#12121a;--surface2:#1a1a26;--border:#2a2a3a;
--text:#e4e4f0;--muted:#8888a0;--accent:#6c5ce7;--accent2:#a29bfe;
--green:#00b894;--orange:#fdcb6e;--red:#e17055;--radius:12px}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif;
background:var(--bg);color:var(--text);min-height:100vh;display:flex;flex-direction:column}
header{padding:20px 32px;border-bottom:1px solid var(--border);display:flex;
align-items:center;gap:16px;background:var(--surface)}
header h1{font-size:22px;font-weight:700;background:linear-gradient(135deg,var(--accent),var(--accent2));
-webkit-background-clip:text;-webkit-text-fill-color:transparent}
header .badge{font-size:11px;padding:3px 10px;border-radius:20px;
background:var(--surface2);border:1px solid var(--border);color:var(--muted)}
.container{flex:1;max-width:900px;width:100%;margin:0 auto;padding:24px 16px;display:flex;flex-direction:column;gap:16px}
.input-area{display:flex;gap:10px}
.input-area input{flex:1;padding:14px 18px;border-radius:var(--radius);border:1px solid var(--border);
background:var(--surface);color:var(--text);font-size:15px;outline:none;transition:border .2s}
.input-area input:focus{border-color:var(--accent)}
.input-area button{padding:14px 28px;border-radius:var(--radius);border:none;
background:var(--accent);color:#fff;font-size:15px;font-weight:600;cursor:pointer;
transition:opacity .2s;white-space:nowrap}
.input-area button:hover{opacity:.85}
.input-area button:disabled{opacity:.4;cursor:not-allowed}
.result-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden}
.result-header{padding:14px 18px;display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--border)}
.tier-badge{font-size:12px;font-weight:700;padding:4px 12px;border-radius:20px;text-transform:uppercase}
.tier-instant{background:#6c5ce722;color:var(--accent2)}
.tier-standard{background:#00b89422;color:var(--green)}
.tier-deep{background:#fdcb6e22;color:var(--orange)}
.confidence-bar{height:6px;border-radius:3px;background:var(--surface2);flex:1;overflow:hidden}
.confidence-fill{height:100%;border-radius:3px;transition:width .5s}
.result-body{padding:18px;line-height:1.7;font-size:15px;white-space:pre-wrap}
.meta-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;padding:14px 18px;border-top:1px solid var(--border)}
.meta-item{text-align:center}
.meta-item .label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
.meta-item .value{font-size:18px;font-weight:700;margin-top:2px}
.ingest-area{display:flex;gap:10px;align-items:flex-start}
.ingest-area textarea{flex:1;padding:12px 16px;border-radius:var(--radius);border:1px solid var(--border);
background:var(--surface);color:var(--text);font-size:14px;min-height:80px;resize:vertical;outline:none;font-family:inherit}
.ingest-area textarea:focus{border-color:var(--accent)}
.ingest-area button{padding:12px 20px;border-radius:var(--radius);border:none;
background:var(--green);color:#fff;font-weight:600;cursor:pointer;white-space:nowrap}
.status-bar{display:flex;gap:16px;padding:12px 18px;background:var(--surface);
border-radius:var(--radius);border:1px solid var(--border);font-size:13px;color:var(--muted);flex-wrap:wrap}
.status-bar span{display:flex;align-items:center;gap:4px}
.tabs{display:flex;gap:0;border-bottom:1px solid var(--border)}
.tab{padding:10px 20px;cursor:pointer;color:var(--muted);font-size:14px;font-weight:500;
border-bottom:2px solid transparent;transition:all .2s}
.tab.active{color:var(--accent2);border-bottom-color:var(--accent)}
.tab-panel{display:none}.tab-panel.active{display:block}
.stream-cursor{display:inline-block;width:2px;height:18px;background:var(--accent2);
animation:blink 1s infinite;vertical-align:text-bottom;margin-left:2px}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
.toast{position:fixed;bottom:24px;right:24px;padding:12px 20px;border-radius:var(--radius);
background:var(--green);color:#fff;font-weight:600;font-size:14px;opacity:0;transition:opacity .3s;pointer-events:none}
.toast.show{opacity:1}
</style>
</head>
<body>
<header>
  <h1>LiveRAG</h1>
  <span class="badge" id="llm-badge">loading...</span>
  <span class="badge" id="docs-badge">—</span>
</header>
<div class="container">
  <div class="tabs">
    <div class="tab active" data-tab="query">Query</div>
    <div class="tab" data-tab="ingest">Ingest</div>
  </div>

  <div class="tab-panel active" id="tab-query">
    <div class="input-area">
      <input id="q" type="text" placeholder="Ask anything..." autocomplete="off">
      <button id="ask-btn" onclick="doQuery()">Ask</button>
    </div>
    <div id="result" style="display:none"></div>
  </div>

  <div class="tab-panel" id="tab-ingest">
    <div class="ingest-area">
      <textarea id="doc-text" placeholder="Paste document text here..."></textarea>
      <button onclick="doIngest()">Ingest</button>
    </div>
  </div>

  <div class="status-bar" id="status-bar"></div>
</div>
<div class="toast" id="toast"></div>

<script>
const $=s=>document.querySelector(s);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// Optional API key: set via localStorage.setItem('liverag_api_key','...')
const hdrs=()=>{const h={'Content-Type':'application/json'};
  const k=localStorage.getItem('liverag_api_key');if(k)h['X-API-Key']=k;return h};

document.querySelectorAll('.tab').forEach(t=>t.onclick=()=>{
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(x=>x.classList.remove('active'));
  t.classList.add('active');
  $('#tab-'+t.dataset.tab).classList.add('active');
});

$('#q').addEventListener('keydown',e=>{if(e.key==='Enter')doQuery()});

async function loadStatus(){
  try{
    const r=await fetch('/status',{headers:hdrs()});const d=await r.json();
    $('#llm-badge').textContent=d.llm_enabled?'LLM: '+d.llm_model:'No LLM (extractive)';
    $('#docs-badge').textContent=d.documents+' docs / '+d.chunks+' chunks';
    const s=$('#status-bar');
    s.innerHTML=`<span>Entities: ${esc(d.entities_tracked)}</span>`
      +`<span>EUUs: ${esc(d.euus?.total_euus||0)}</span>`
      +`<span>Vector: ${esc(d.vector_backend)}</span>`
      +`<span>Reranker: ${esc(d.reranker_backend)}</span>`
      +`<span>Queries: ${esc(d.learning?.total_queries||0)}</span>`;
  }catch(e){$('#status-bar').textContent='Server connecting...'}
}
loadStatus();setInterval(loadStatus,10000);

function toast(msg){const t=$('#toast');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2500)}

function confColor(c){return c>=.7?'var(--green)':c>=.5?'var(--orange)':'var(--red)'}

async function doQuery(){
  const q=$('#q').value.trim();if(!q)return;
  const btn=$('#ask-btn');btn.disabled=true;
  const box=$('#result');box.style.display='block';
  box.innerHTML='<div class="result-card"><div class="result-body"><span class="stream-cursor"></span></div></div>';
  const body=box.querySelector('.result-body');
  body.textContent='';

  try{
    const res=await fetch('/query',{method:'POST',headers:hdrs(),
      body:JSON.stringify({query:q,stream:true})});
    if(!res.ok)throw new Error('HTTP '+res.status+(res.status===401?' — set localStorage.liverag_api_key':''));
    const reader=res.body.getReader();const dec=new TextDecoder();
    let buf='',meta={};
    while(true){
      const{done,value}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split('\\n');buf=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data: '))continue;
        const d=JSON.parse(line.slice(6));
        if(d.event==='token'){body.textContent+=d.text+' '}
        else if(d.event==='done'){meta=d}
      }
    }
    const trust=meta.trust||{};const se=meta.self_eval||{};
    const conf=trust.final_confidence||meta.confidence||0;
    const tier=meta.tier||'standard';
    box.innerHTML=`<div class="result-card">
      <div class="result-header">
        <span class="tier-badge tier-${esc(tier)}">${esc(tier)}</span>
        <div class="confidence-bar"><div class="confidence-fill" style="width:${conf*100}%;background:${confColor(conf)}"></div></div>
        <span style="font-size:13px;color:var(--muted)">${(conf*100).toFixed(0)}% trust</span>
        <span style="font-size:13px;color:var(--muted)">${meta.latency_ms||0}ms</span>
      </div>
      <div class="result-body">${esc(body.textContent)}</div>
      <div class="meta-grid">
        <div class="meta-item"><div class="label">Grounding</div><div class="value" style="color:${confColor(trust.grounding_score||0)}">${((trust.grounding_score||0)*100).toFixed(0)}%</div></div>
        <div class="meta-item"><div class="label">Citations</div><div class="value">${trust.citation_count||0}</div></div>
        <div class="meta-item"><div class="label">Faithfulness</div><div class="value">${((se.faithfulness||0)*100).toFixed(0)}%</div></div>
        <div class="meta-item"><div class="label">Relevance</div><div class="value">${((se.relevance||0)*100).toFixed(0)}%</div></div>
        <div class="meta-item"><div class="label">Sources</div><div class="value">${(meta.sources||[]).length}</div></div>
        <div class="meta-item"><div class="label">Entities</div><div class="value">${(meta.entities||[]).length}</div></div>
      </div>
    </div>`;
  }catch(e){box.innerHTML='<div class="result-card"><div class="result-body" style="color:var(--red)">Error: '+esc(e.message)+'</div></div>'}
  btn.disabled=false;loadStatus();
}

async function doIngest(){
  const text=$('#doc-text').value.trim();if(!text)return;
  try{
    const r=await fetch('/ingest',{method:'POST',headers:hdrs(),
      body:JSON.stringify({text})});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const d=await r.json();
    toast('Ingested: '+d.chunks_created+' chunks, '+d.entities_found?.length+' entities');
    $('#doc-text').value='';loadStatus();
  }catch(e){toast('Error: '+e.message)}
}
</script>
</body>
</html>
"""


def _is_loopback(host: str) -> bool:
    h = (host or "").strip().lower()
    return h in ("127.0.0.1", "localhost", "::1", "")


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """Start the LiveRAG server."""
    try:
        import uvicorn
    except ImportError:
        raise ImportError(
            "uvicorn is required. Install with:\n"
            "  pip install liverag[serve]\n"
            "  # or: pip install uvicorn[standard]"
        )

    # Exposing a non-loopback bind with no API key publishes every
    # state-changing endpoint (ingest, delete, evolve) to the network
    # unauthenticated. Refuse unless the operator explicitly opts in.
    has_key = bool(os.environ.get("LIVERAG_API_KEY", "").strip())
    if not _is_loopback(host) and not has_key:
        if os.environ.get("LIVERAG_ALLOW_INSECURE", "") == "1":
            logger.warning(
                "SECURITY: binding %s with NO LIVERAG_API_KEY set — all "
                "endpoints (including DELETE /documents and POST /ingest) are "
                "exposed unauthenticated. Proceeding because "
                "LIVERAG_ALLOW_INSECURE=1.", host,
            )
        else:
            raise SystemExit(
                f"Refusing to bind {host} without authentication.\n"
                f"  Set LIVERAG_API_KEY to require an API key (recommended), or\n"
                f"  set LIVERAG_ALLOW_INSECURE=1 to bind anyway (NOT recommended),\n"
                f"  or bind loopback with --host 127.0.0.1.\n"
                f"(Inside a container the published port is the trust boundary; "
                f"set LIVERAG_ALLOW_INSECURE=1 there if that is intended.)"
            )

    app = create_app()
    print(f"\n  LiveRAG server starting on http://{host}:{port}")
    print(f"  Open http://localhost:{port} for the web UI\n")
    uvicorn.run(app, host=host, port=port, log_level="info")
