"""
Real multi-dataset QA benchmark for LiveRAG.

Evaluates END-TO-END answer accuracy (Exact Match, token-F1) and multi-hop
RETRIEVAL quality (supporting-document recall) on three real, published
multi-hop datasets, under the standard per-question distractor protocol
(each question is answered against its own gold+distractor paragraph set):

  - HotpotQA (distractor)        — 2-hop bridge + comparison
  - 2WikiMultihopQA              — 2-hop, comparison, compositional, inference
  - MuSiQue (answerable)         — 2-4 hop compositional (the hardest)

Why multiple datasets: a real architecture must be CONSISTENT across
distributions, not tuned to one. We report per-dataset and aggregate numbers,
and the spread across datasets as a consistency signal.

A/B conditions (same code, same models, same questions):
  - full   : graph-PPR deep tier + adaptive cost controller (LIVERAG_ENABLE_DEEP=1)
  - hybrid : deep tier disabled (LIVERAG_ENABLE_DEEP=0) — multi-hop falls back
             to plain BM25+vector+rerank

Answer scoring needs an LLM (set OPENAI_API_KEY); without one the harness still
runs and reports retrieval recall (EM/F1 are meaningless for extractive long
answers and are flagged as such). Cost/latency per query are always reported.

Usage:
    python benchmarks/real_qa_bench.py --n 40                  # 40 q/dataset, full
    python benchmarks/real_qa_bench.py --n 40 --condition hybrid
    python benchmarks/real_qa_bench.py --datasets hotpotqa musique --n 50
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import random
import re
import sys
import time
import tempfile
import shutil
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except Exception:
    pass


def _memoize_models():
    """
    Reuse one SentenceTransformer / CrossEncoder across every per-question
    LiveRAG (each question uses a fresh corpus). Models are stateless for
    encode/predict, so sharing is safe — and it removes ~5s of model reload
    per question, the dominant cost of the benchmark wall-clock.
    """
    import threading
    import liverag.vector_store as vs, liverag.reranker as rr
    cache, lock = {}, threading.Lock()
    # MPS is not thread-safe: concurrent forward passes of one shared model from
    # the worker pool segfault (SIGSEGV). Pin the shared models to CPU for the
    # benchmark — CPU inference IS safe under threads. On by default here; set
    # LIVERAG_BENCH_CPU=0 to use the accelerator (only safe single-threaded).
    force_cpu = os.environ.get("LIVERAG_BENCH_CPU", "1") == "1"

    def _memo(real, tag):
        def make(n, *a, **k):
            if force_cpu and "device" not in k:
                k["device"] = "cpu"
            key = (tag, n)
            with lock:
                if key not in cache:  # NB: not setdefault — must not reload
                    cache[key] = real(n, *a, **k)
                return cache[key]
        return make

    if getattr(vs, "_SBERT_AVAILABLE", False):
        vs.SentenceTransformer = _memo(vs.SentenceTransformer, "st")
    if getattr(rr, "_CROSS_ENCODER_AVAILABLE", False):
        rr.CrossEncoder = _memo(rr.CrossEncoder, "ce")

# ─── SCORING ──────────────────────────────────────────────────────────────────

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = _ARTICLES.sub(" ", s)
    s = "".join(c for c in s if c.isalnum() or c.isspace())
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def answer_contains_gold(pred: str, gold: str) -> int:
    """Lenient: gold answer appears as a substring of the prediction (LLM
    answers are often full sentences containing the correct span)."""
    return int(normalize(gold) in normalize(pred)) if normalize(gold) else 0


# ─── DATASET ADAPTERS → common schema ────────────────────────────────────────
# common: {"question", "answer", "contexts": [(title, text)], "gold_titles": set}

def _safe_id(title: str, idx: int) -> str:
    base = re.sub(r"\W+", "_", title)[:60].strip("_") or "doc"
    return f"{base}__{idx}"


def load_hotpotqa(n, seed):
    from datasets import load_dataset
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    idxs = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    out = []
    for i in idxs:
        ex = ds[i]
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        contexts = [(t, " ".join(s)) for t, s in zip(titles, sents)]
        gold = set(ex["supporting_facts"]["title"])
        out.append({"question": ex["question"], "answer": ex["answer"],
                    "contexts": contexts, "gold_titles": gold})
    return out


def load_2wiki(n, seed):
    from datasets import load_dataset
    ds = load_dataset("voidful/2WikiMultihopQA", split="validation")
    idxs = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    out = []
    for i in idxs:
        ex = ds[i]
        ctx = ex["context"]  # list of [title, [sentences]]
        contexts = [(c[0], " ".join(c[1])) for c in ctx]
        sf = ex["supporting_facts"]  # list of [title, sent_idx]
        gold = {s[0] for s in sf}
        out.append({"question": ex["question"], "answer": ex["answer"],
                    "contexts": contexts, "gold_titles": gold})
    return out


def load_musique(n, seed):
    from datasets import load_dataset
    ds = load_dataset("dgslibisey/MuSiQue", split="validation")
    # Only answerable questions have a gold answer.
    answerable = [i for i in range(len(ds)) if ds[i]["answerable"]]
    idxs = random.Random(seed).sample(answerable, min(n, len(answerable)))
    out = []
    for i in idxs:
        ex = ds[i]
        contexts, gold = [], set()
        for p in ex["paragraphs"]:
            title = p.get("title", "") or f"p{p.get('idx', 0)}"
            contexts.append((title, p.get("paragraph_text", "")))
            if p.get("is_supporting"):
                gold.add(title)
        out.append({"question": ex["question"], "answer": ex["answer"],
                    "contexts": contexts, "gold_titles": gold})
    return out


LOADERS = {"hotpotqa": load_hotpotqa, "2wiki": load_2wiki, "musique": load_musique}


# ─── RUN ──────────────────────────────────────────────────────────────────────

def _retrieved_titles(rag, sources, title_by_doc):
    out, seen = [], set()
    for cid in sources:
        if cid < len(rag.chunks) and rag.chunks[cid].text:
            t = title_by_doc.get(rag.chunks[cid].doc_id)
            if t and t not in seen:
                seen.add(t)
                out.append(t)
    return out


# "Naive RAG" baseline: dense top-k retrieval only — no BM25, no RRF fusion, no
# cross-encoder rerank, no adaptive breadth, no tiers/graph. To make the matrix
# isolate the RETRIEVAL+REASONING architecture (not prompt engineering), it uses
# LiveRAG's same concise synthesis, so the ONLY variable vs hybrid/full is the
# retrieval stack. (A fully-textbook variant with a plain verbose prompt scores
# far lower on EM/F1 purely due to answer length — reported separately.)
_NAIVE_TOP_K = 5
_NAIVE_SYSTEM = "You are a question-answering assistant. Answer from the context."
_NAIVE_USER = ("Context:\n{context}\n\nQuestion: {query}\n\n"
               "Answer the question using the context above.")


def _naive_answer(rag, query):
    """Dense-retrieval-only answer + retrieved chunk ids."""
    hits = rag.vector_store.search(query, top_k=_NAIVE_TOP_K)
    ids = [i for i, _ in hits if i < len(rag.chunks) and rag.chunks[i].text]
    if os.environ.get("LIVERAG_BENCH_NAIVE_VERBOSE") == "1":
        # Fully-textbook: plain prompt, verbose answer (format-penalized).
        ctx = "\n\n".join(rag.chunks[i].text for i in ids)
        if rag.llm_enabled and ctx:
            try:
                ans = rag._llm_call(_NAIVE_SYSTEM, _NAIVE_USER.format(context=ctx, query=query))
            except Exception:
                ans = ctx[:300]
        else:
            ans = rag._build_extractive_answer_from_context(query, ctx)
        return ans, ids
    # Retrieval-isolated: same concise synthesis as LiveRAG, only retrieval differs.
    ctx_parts = [rag.chunks[i].text for i in ids]
    ans = rag._synthesize_answer(query, ctx_parts)
    return ans, ids


def _eval_one(item):
    """Answer one question against its own fresh corpus; return metrics.
    `item` is (example, arm) where arm ∈ {None, 'control', 'treatment'}."""
    ex, arm = item
    from liverag import LiveRAG
    naive = os.environ.get("LIVERAG_BENCH_NAIVE") == "1"
    storage = tempfile.mkdtemp(prefix="liverag_qa_")
    try:
        rag = LiveRAG(storage_dir=storage, chunk_size=180, chunk_overlap=30)
        rag.auto_evolve_every_n_queries = 0  # clean per-question read
        rag.answer_cache = None
        # A/B feature flag set per-INSTANCE (never global os.environ) so the
        # control/treatment arms can't race under the ThreadPoolExecutor.
        if arm is not None:
            on = (arm == "treatment")
            feature = os.environ.get("LIVERAG_BENCH_AB_FEATURE", "revise")
            if feature == "multihop":
                rag._enable_multihop = on
            else:
                rag._enable_revise = on
        title_by_doc = {}
        for j, (title, text) in enumerate(ex["contexts"]):
            if not text.strip():
                continue
            doc_id = _safe_id(title, j)
            title_by_doc[doc_id] = title
            rag.ingest(text, doc_id=doc_id)
        t0 = time.time()
        revised = 0
        if naive:
            pred, src_ids = _naive_answer(rag, ex["question"])
            tier = "naive"
        else:
            result = rag.query(ex["question"])
            pred, src_ids, tier = result.answer or "", result.sources, result.tier_used
            revised = 1 if "| revised" in (result.routing_reasoning or "") else 0
        latency = (time.time() - t0) * 1000
        gold_titles = ex["gold_titles"]
        sr = fs = None
        if gold_titles:
            got = set(_retrieved_titles(rag, src_ids, title_by_doc))
            sr = len(gold_titles & got) / len(gold_titles)
            fs = 1.0 if gold_titles <= got else 0.0
        return {
            "em": exact_match(pred, ex["answer"]),
            "f1": token_f1(pred, ex["answer"]),
            "contains": answer_contains_gold(pred, ex["answer"]),
            "support_recall": sr, "full_support": fs,
            "latency": latency, "cost": rag._llm_usage["estimated_cost_usd"],
            "deep": 1 if tier == "deep" else 0,
            "arm": arm,
            "revise_fired": rag._llm_usage.get("revise_calls", 0),
            "revised_accepted": revised,
            "multihop_fired": 1 if rag._llm_usage.get("multihop_calls", 0) else 0,
            "multihop_hops": rag._llm_usage.get("multihop_calls", 0),
        }
    finally:
        shutil.rmtree(storage, ignore_errors=True)


def _agg_metrics(results):
    """Aggregate one list of per-question result dicts into a metrics row."""
    n = max(len(results), 1)
    srs = [r["support_recall"] for r in results if r["support_recall"] is not None]
    fss = [r["full_support"] for r in results if r["full_support"] is not None]
    n_sup = max(len(srs), 1)
    return {
        "n": len(results),
        "EM": round(sum(r["em"] for r in results) / n, 4),
        "F1": round(sum(r["f1"] for r in results) / n, 4),
        "answer_contains_gold": round(sum(r["contains"] for r in results) / n, 4),
        "support_recall": round(sum(srs) / n_sup, 4),
        "full_support_rate": round(sum(fss) / n_sup, 4),
        "avg_latency_ms": round(sum(r["latency"] for r in results) / n, 1),
        "avg_cost_usd": round(sum(r["cost"] for r in results) / n, 6),
        "deep_tier_used": sum(r["deep"] for r in results),
    }


_PAIRED_CONDITIONS = {"revise", "multihop"}


def run_dataset(name, examples, condition, workers=6):
    from concurrent.futures import ThreadPoolExecutor
    n = len(examples)
    # Paired conditions ('revise', 'multihop') evaluate every question BOTH ways
    # — control (feature OFF) and treatment (feature ON) — on its own fresh,
    # isolated rag. PAIRED on purpose: these features fire on a minority, so a
    # between-subjects (hash) split would drown the effect in question-difficulty
    # noise. With the same questions in both arms, unaffected questions cancel and
    # the delta is purely the feature's effect.
    if condition in _PAIRED_CONDITIONS:
        items = []
        for ex in examples:
            items.append((ex, "control"))
            items.append((ex, "treatment"))
    else:
        items = [(ex, None) for ex in examples]
    # Independent per-question corpora → safe to run concurrently; the wall
    # clock is dominated by LLM round-trips, so threading gives a big speedup.
    with ThreadPoolExecutor(max_workers=workers) as ex_pool:
        results = list(ex_pool.map(_eval_one, items))

    if condition in _PAIRED_CONDITIONS:
        ctrl = results[0::2]   # paired by question with treat[i]
        treat = results[1::2]
        nt = max(len(treat), 1)
        # "Changed" = the feature altered the SCORE on that question (works for
        # any feature). Isolates the questions the feature actually affected.
        changed = [(c, t) for c, t in zip(ctrl, treat)
                   if c["em"] != t["em"] or abs(c["f1"] - t["f1"]) > 1e-9]
        if condition == "multihop":
            fire_rate = round(sum(r["multihop_fired"] for r in treat) / nt, 3)
            extra_rate = round(sum(r["multihop_hops"] for r in treat) / nt, 3)
        else:  # revise
            fire_rate = round(sum(1 for r in treat if r["revise_fired"]) / nt, 3)
            extra_rate = round(sum(r["revised_accepted"] for r in treat) / nt, 3)
        return {
            "dataset": name, "condition": condition, "n": n,
            "control": _agg_metrics(ctrl),
            "treatment": _agg_metrics(treat),
            "fire_rate": fire_rate,
            "extra_rate": extra_rate,  # accept-rate (revise) | avg follow-up hops (multihop)
            "n_changed": len(changed),
            "f1_delta_on_changed": round(
                sum(t["f1"] - c["f1"] for c, t in changed) / max(len(changed), 1), 4),
            "em_delta_on_changed": round(
                sum(t["em"] - c["em"] for c, t in changed) / max(len(changed), 1), 4),
        }

    row = _agg_metrics(results)
    row.update({"dataset": name, "condition": condition})
    return row


def _report_ab(rows, args, condition):
    """Control-vs-treatment summary for a paired feature holdout (revise|multihop)."""
    def avg(arm, k):
        return sum(r[arm][k] for r in rows) / len(rows)

    feat = "Verify-and-Revise" if condition == "revise" else "Iterative multi-hop retrieval"
    extra_label = "accept" if condition == "revise" else "hops"
    print("\n" + "=" * 92)
    print(f"{feat} holdout — control (OFF) vs treatment (ON)")
    print(f"{'dataset':10} {'arm':>10} {'EM':>7} {'F1':>7} {'contains':>9} "
          f"{'supp_rec':>9} {'cost/q':>9}")
    print("-" * 92)
    for r in rows:
        for arm, label in (("control", "control"), ("treatment", "treat")):
            m = r[arm]
            print(f"{r['dataset']:10} {label:>10} {m['EM']:>7.3f} {m['F1']:>7.3f} "
                  f"{m['answer_contains_gold']:>9.3f} {m['support_recall']:>9.3f} "
                  f"${m['avg_cost_usd']:>8.5f}")
        dF1 = r["treatment"]["F1"] - r["control"]["F1"]
        dEM = r["treatment"]["EM"] - r["control"]["EM"]
        dSR = r["treatment"]["support_recall"] - r["control"]["support_recall"]
        print(f"{r['dataset']:10} {'Δ':>10} {dEM:>+7.3f} {dF1:>+7.3f} "
              f"{'':>9} {dSR:>+9.3f}   fire={r['fire_rate']:.2f} "
              f"{extra_label}={r['extra_rate']:.2f}")
        print("-" * 92)
    for arm, label in (("control", "control"), ("treatment", "treat")):
        print(f"{'AVERAGE':10} {label:>10} {avg(arm,'EM'):>7.3f} {avg(arm,'F1'):>7.3f} "
              f"{avg(arm,'answer_contains_gold'):>9.3f} {avg(arm,'support_recall'):>9.3f} "
              f"${avg(arm,'avg_cost_usd'):>8.5f}")
    dEM = avg("treatment", "EM") - avg("control", "EM")
    dF1 = avg("treatment", "F1") - avg("control", "F1")
    dSR = avg("treatment", "support_recall") - avg("control", "support_recall")
    print(f"{'AVERAGE':10} {'Δ':>10} {dEM:>+7.3f} {dF1:>+7.3f} {'':>9} {dSR:>+9.3f}")

    total_changed = sum(r["n_changed"] for r in rows)
    if total_changed:
        wF1 = sum(r["f1_delta_on_changed"] * r["n_changed"] for r in rows) / total_changed
        wEM = sum(r["em_delta_on_changed"] * r["n_changed"] for r in rows) / total_changed
        print(f"\nOn the {total_changed} question(s) the feature changed: "
              f"ΔF1={wF1:+.3f}  ΔEM={wEM:+.3f}  (isolated effect — paired, "
              f"unaffected questions cancel)")
    else:
        print("\nFeature changed 0 questions in this run — "
              "ΔF1/ΔEM above is residual paired noise, not a treatment effect.")
    note = ("support_recall should RISE (multihop adds the missing later hops)"
            if condition == "multihop"
            else "support_recall IDENTICAL (revise never touches retrieval)")
    print(f"\nMeasured-lift gate: promote to default-on ONLY if treatment EM/F1 > "
          f"control (esp. 2wiki/musique),\nwith {note} and cost within ~$0.0004/q.")

    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results", f"real_qa_{condition}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"condition": condition, "n": args.n, "seed": args.seed,
                   "rows": rows}, f, indent=2)
    print(f"\nSaved → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wiki", "musique"])
    ap.add_argument("--n", type=int, default=40, help="questions per dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--condition",
                    choices=["full", "hybrid", "naive", "revise", "multihop"],
                    default="full",
                    help="'revise'/'multihop' run a paired control/treatment "
                         "holdout for that feature on the full pipeline")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ["LIVERAG_ENABLE_DEEP"] = "0" if args.condition == "hybrid" else "1"
    os.environ["LIVERAG_BENCH_NAIVE"] = "1" if args.condition == "naive" else "0"
    if args.condition in _PAIRED_CONDITIONS:
        os.environ["LIVERAG_BENCH_AB_FEATURE"] = args.condition
    _memoize_models()
    llm = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    print(f"\nLiveRAG real QA benchmark | condition={args.condition} | "
          f"LLM={'on' if llm else 'OFF (EM/F1 not meaningful — retrieval only)'} | "
          f"n={args.n}/dataset seed={args.seed}\n")

    rows = []
    for name in args.datasets:
        if name not in LOADERS:
            print(f"  skip unknown dataset {name}")
            continue
        print(f"  loading {name} …", flush=True)
        examples = LOADERS[name](args.n, args.seed)
        print(f"  running {name} ({len(examples)} q) …", flush=True)
        row = run_dataset(name, examples, args.condition)
        rows.append(row)
        if args.condition in _PAIRED_CONDITIONS:
            c, t = row["control"], row["treatment"]
            extra_label = "accept" if args.condition == "revise" else "hops"
            print(f"    control  : F1={c['F1']:.3f} EM={c['EM']:.3f} "
                  f"supp={c['support_recall']:.3f} cost=${c['avg_cost_usd']:.5f}")
            print(f"    treatment: F1={t['F1']:.3f} EM={t['EM']:.3f} "
                  f"supp={t['support_recall']:.3f} cost=${t['avg_cost_usd']:.5f} "
                  f"| ΔF1={t['F1']-c['F1']:+.3f} ΔEM={t['EM']-c['EM']:+.3f} "
                  f"fire={row['fire_rate']:.2f} {extra_label}={row['extra_rate']:.2f}")
            print(f"    changed {row['n_changed']}/{t['n']} q: "
                  f"ΔF1_on_changed={row['f1_delta_on_changed']:+.3f} "
                  f"ΔEM_on_changed={row['em_delta_on_changed']:+.3f}")
        else:
            print(f"    EM={row['EM']:.3f} F1={row['F1']:.3f} "
                  f"contains={row['answer_contains_gold']:.3f} "
                  f"support_recall={row['support_recall']:.3f} "
                  f"deep={row['deep_tier_used']}/{row['n']} "
                  f"lat={row['avg_latency_ms']:.0f}ms cost=${row['avg_cost_usd']:.5f}")

    if rows and args.condition in _PAIRED_CONDITIONS:
        _report_ab(rows, args, args.condition)
        return

    if rows:
        def _agg(k):
            return sum(r[k] for r in rows) / len(rows)
        def _spread(k):
            vals = [r[k] for r in rows]
            return max(vals) - min(vals)

        print("\n" + "=" * 78)
        print(f"{'dataset':12} {'EM':>7} {'F1':>7} {'contains':>9} "
              f"{'supp_rec':>9} {'cost/q':>9}")
        print("-" * 78)
        for r in rows:
            print(f"{r['dataset']:12} {r['EM']:>7.3f} {r['F1']:>7.3f} "
                  f"{r['answer_contains_gold']:>9.3f} {r['support_recall']:>9.3f} "
                  f"${r['avg_cost_usd']:>8.5f}")
        print("-" * 78)
        print(f"{'AVERAGE':12} {_agg('EM'):>7.3f} {_agg('F1'):>7.3f} "
              f"{_agg('answer_contains_gold'):>9.3f} {_agg('support_recall'):>9.3f} "
              f"${_agg('avg_cost_usd'):>8.5f}")
        print(f"\nConsistency (max-min spread across datasets): "
              f"F1={_spread('F1'):.3f}  contains={_spread('answer_contains_gold'):.3f}  "
              f"support_recall={_spread('support_recall'):.3f}  (lower = more consistent)")

        out = args.out or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "results", f"real_qa_{args.condition}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump({"condition": args.condition, "n": args.n, "seed": args.seed,
                       "llm": llm, "rows": rows}, f, indent=2)
        print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
