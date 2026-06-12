"""
FinanceBench for LiveRAG — financial-document QA (the domain PageIndex reports
on), as a 4th, very different benchmark from the Wikipedia multi-hop sets.

IMPORTANT — honest framing of the setup:
  PageIndex's headline FinanceBench number is measured by building a tree over
  the FULL 10-K/10-Q filing and navigating it. This harness does NOT reproduce
  that: it builds a SHARED retrieval corpus from every question's gold evidence
  snippets (cross-company distractors included), and each question must retrieve
  its own evidence among the rest, then answer. That is a real financial RAG
  retrieval+reasoning task, but it is EASIER than the full-document setting
  (the corpus is evidence snippets, not entire filings). So a high score here
  is NOT a claim of parity with PageIndex's full-document number — it is a
  LiveRAG financial-domain accuracy data point with the setup stated plainly.

Scoring: an LLM judge (standard FinanceBench practice — answers are financial
values/statements where formatting varies), plus a numeric-tolerant check.

Usage:  python benchmarks/financebench.py --n 80
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import re
import sys
import time
import tempfile
import shutil
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except Exception:
    pass


def _memoize_models():
    import threading
    import liverag.vector_store as vs, liverag.reranker as rr
    cache, lock = {}, threading.Lock()

    def memo(real, tag):
        def make(n, *a, **k):
            key = (tag, n)
            with lock:
                if key not in cache:
                    cache[key] = real(n, *a, **k)
                return cache[key]
        return make
    if getattr(vs, "_SBERT_AVAILABLE", False):
        vs.SentenceTransformer = memo(vs.SentenceTransformer, "st")
    if getattr(rr, "_CROSS_ENCODER_AVAILABLE", False):
        rr.CrossEncoder = memo(rr.CrossEncoder, "ce")


def _num(s: str):
    """Extract the first numeric value (handles $ , % and parens-negatives)."""
    s = s.replace(",", "")
    neg = "(" in s and ")" in s
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m.group())
    return -v if neg else v


def numeric_match(pred: str, gold: str, tol=0.02) -> bool:
    p, g = _num(pred), _num(gold)
    if p is None or g is None:
        return False
    if g == 0:
        return abs(p) < 1e-6
    return abs(p - g) / abs(g) <= tol


def make_judge():
    """Cheap LLM judge for answer correctness; None if no API key."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=os.environ.get("LIVERAG_LLM_BASE_URL", "https://api.openai.com/v1"))
    model = os.environ.get("LIVERAG_JUDGE_MODEL", os.environ.get("LIVERAG_LLM_MODEL", "gpt-4o-mini"))

    def judge(question, gold, pred):
        try:
            r = client.chat.completions.create(
                model=model, temperature=0, max_tokens=3,
                messages=[
                    {"role": "system", "content": "You grade financial QA. Reply ONLY 'yes' or 'no'."},
                    {"role": "user", "content": (
                        f"Question: {question}\nReference answer: {gold}\n"
                        f"Model answer: {pred}\n\nDoes the model answer convey the same "
                        f"value/fact as the reference (ignore formatting, units phrasing, "
                        f"rounding within ~2%)? Reply yes or no.")},
                ])
            return r.choices[0].message.content.strip().lower().startswith("y")
        except Exception:
            return None
    return judge


def load_financebench(n, seed):
    from datasets import load_dataset
    import random
    ds = load_dataset("PatronusAI/financebench", split="train")
    rows = [r for r in ds if r.get("answer")]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    _memoize_models()
    from liverag import LiveRAG

    rows = load_financebench(args.n, args.seed)
    print(f"\nLiveRAG on FinanceBench — shared-evidence-corpus setting "
          f"(NOT full-document; see header). n={len(rows)}\n")

    # Build ONE shared corpus from every question's gold evidence snippets.
    storage = tempfile.mkdtemp(prefix="liverag_fb_")
    rag = LiveRAG(storage_dir=storage, chunk_size=220, chunk_overlap=30)
    rag.auto_evolve_every_n_queries = 0
    rag.answer_cache = None
    gold_docs = {}  # financebench_id -> set(doc_id)
    try:
        for r in rows:
            fid = r["financebench_id"]
            ids = set()
            ev = r.get("evidence") or []
            for j, e in enumerate(ev):
                text = (e.get("evidence_text") or "").strip() if isinstance(e, dict) else str(e)
                if len(text) < 20:
                    continue
                doc_id = f"{fid}__{j}"
                rag.ingest(f"[{r.get('company','')} {r.get('doc_name','')}]\n{text}", doc_id=doc_id)
                ids.add(doc_id)
            gold_docs[fid] = ids
        print(f"  corpus: {len(rag.chunks)} evidence chunks from {len(rows)} questions\n")

        judge = make_judge()

        def answer_one(r):
            fid = r["financebench_id"]
            res = rag.query(r["question"])
            return fid, r["question"], r["answer"], res.answer or "", res.sources, res.tier_used, dict(rag._llm_usage)

        # Queries are read-only over the shared (already-built) corpus → safe to parallelize.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            outs = list(pool.map(answer_one, rows))

        n = len(outs)
        num_correct = judge_correct = supp_hit = 0
        judged = 0
        for fid, q, gold, pred, sources, tier, _u in outs:
            if numeric_match(pred, gold):
                num_correct += 1
            if judge is not None:
                v = judge(q, gold, pred)
                if v is not None:
                    judged += 1
                    judge_correct += 1 if v else 0
            # A hit = any retrieved chunk belongs to this question's evidence doc(s).
            got_doc_ids = {rag.chunks[s].doc_id for s in sources if s < len(rag.chunks)}
            if gold_docs.get(fid) and gold_docs[fid] & got_doc_ids:
                supp_hit += 1

        cost = rag._llm_usage["estimated_cost_usd"]
        model = rag._llm_model or "(no LLM)"
        print("=" * 60)
        print(f"FinanceBench (shared-evidence corpus, model={model}), n={n}")
        print(f"  LLM-judge accuracy : {judge_correct/judged:.3f}" if judged else "  (no judge)")
        print(f"  numeric-tolerant EM: {num_correct/n:.3f}")
        print(f"  evidence retrieved : {supp_hit/n:.3f}")
        print(f"  total LLM cost     : ${cost:.4f}  (~${cost/max(n,1):.5f}/q)")
        print("=" * 60)
        os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
        with open(os.path.join(os.path.dirname(__file__), "results", "financebench.json"), "w") as f:
            json.dump({"n": n, "judge_accuracy": (judge_correct/judged if judged else None),
                       "numeric_em": num_correct/n, "evidence_recall": supp_hit/n,
                       "cost_total_usd": cost}, f, indent=2)
    finally:
        shutil.rmtree(storage, ignore_errors=True)


if __name__ == "__main__":
    main()
