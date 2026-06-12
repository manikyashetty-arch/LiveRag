"""
LLM-free embedder A/B: retrieval recall@k across the three real multi-hop
datasets for different embedding models. No OpenAI cost — isolates exactly what
the embedder changes (does the gold supporting doc get retrieved?).

Usage:
    python benchmarks/embedder_recall.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ.pop("OPENAI_API_KEY", None)  # retrieval only, no synthesis
import sys
import random
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load(name, n, seed):
    from datasets import load_dataset
    if name == "hotpotqa":
        ds = load_dataset("hotpot_qa", "distractor", split="validation")
        idxs = random.Random(seed).sample(range(len(ds)), n)
        for i in idxs:
            ex = ds[i]
            ctx = [(t, " ".join(s)) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
            yield ex["question"], ctx, set(ex["supporting_facts"]["title"])
    elif name == "2wiki":
        ds = load_dataset("voidful/2WikiMultihopQA", split="validation")
        idxs = random.Random(seed).sample(range(len(ds)), n)
        for i in idxs:
            ex = ds[i]
            ctx = [(c[0], " ".join(c[1])) for c in ex["context"]]
            yield ex["question"], ctx, {s[0] for s in ex["supporting_facts"]}
    elif name == "musique":
        ds = load_dataset("dgslibisey/MuSiQue", split="validation")
        ans = [i for i in range(len(ds)) if ds[i]["answerable"]]
        idxs = random.Random(seed).sample(ans, n)
        for i in idxs:
            ex = ds[i]
            ctx, gold = [], set()
            for j, p in enumerate(ex["paragraphs"]):
                title = p.get("title") or f"p{j}"
                ctx.append((title, p.get("paragraph_text", "")))
                if p.get("is_supporting"):
                    gold.add(title)
            yield ex["question"], ctx, gold


def recall_for_model(model_name, datasets, n, seed, ks=(5, 8, 12)):
    os.environ["LIVERAG_EMBED_MODEL"] = model_name
    # Fresh import each model so VectorStore picks up the env model.
    from liverag import LiveRAG
    import re as _re
    out = {}
    for dname in datasets:
        per_k = {k: [] for k in ks}
        for question, ctx, gold in _load(dname, n, seed):
            if not gold:
                continue
            tmp = tempfile.mkdtemp()
            rag = LiveRAG(storage_dir=tmp, chunk_size=180, chunk_overlap=30)
            rag.auto_evolve_every_n_queries = 0
            rag.answer_cache = None
            t2d = {}
            for j, (title, text) in enumerate(ctx):
                if not text.strip():
                    continue
                did = f"d{j}"
                t2d[did] = title
                rag.ingest(text, doc_id=did)
            for k in ks:
                res = rag._standard_retrieval(question, top_k=k)
                got = {t2d.get(rag.chunks[s].doc_id) for s in res.sources if s < len(rag.chunks)}
                per_k[k].append(len(gold & got) / len(gold))
            shutil.rmtree(tmp, ignore_errors=True)
        out[dname] = {k: round(sum(v) / len(v), 3) if v else 0.0 for k, v in per_k.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"])
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "2wiki", "musique"])
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"\nEmbedder retrieval-recall A/B (n={args.n}/dataset, no LLM)\n")
    results = {}
    for m in args.models:
        print(f"  embedding with {m} …", flush=True)
        results[m] = recall_for_model(m, args.datasets, args.n, args.seed)

    ks = (5, 8, 12)
    for dname in args.datasets:
        print(f"\n{dname}  (recall@k)")
        print(f"  {'model':32} " + "  ".join(f"@{k}" for k in ks))
        for m in args.models:
            r = results[m][dname]
            print(f"  {m:32} " + "  ".join(f"{r[k]:.3f}" for k in ks))

    # Aggregate recall@8 across datasets per model (consistency view).
    print("\nAverage recall@8 across datasets:")
    for m in args.models:
        avg = sum(results[m][d][8] for d in args.datasets) / len(args.datasets)
        print(f"  {m:32} {avg:.3f}")


if __name__ == "__main__":
    main()
