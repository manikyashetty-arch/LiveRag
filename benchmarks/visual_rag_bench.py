"""
Visual-RAG vs Text-RAG — the axis the text-RAG field structurally cannot win.

Controlled design: the corpus contains PAIRS of chart pages that share
IDENTICAL printed text but differ only VISUALLY (an up-trend vs a down-trend
line; a bar chart where category A is tallest vs one where D is tallest). Each
query asks about the *visual* property ("which chart shows X increasing?").

  * Text-RAG indexes the page's PERFECT printed text (a strictly-better-than-OCR
    upper bound). Within a pair the text is identical, so text retrieval cannot
    tell the two apart — it is at chance on the discriminating queries.
  * Visual-RAG indexes the page IMAGE (ColPali multi-vector late interaction, or
    CLIP single-vector) and can see the trend/shape, so it can disambiguate.

Metric: recall@1 / recall@3 / MRR of the target page. This isolates the claim
that visual content (chart shape, layout) is retrievable by image but invisible
to even perfect text extraction.

Render once, then score with any backend:
  python benchmarks/visual_rag_bench.py --render
  python benchmarks/visual_rag_bench.py --backend clip --text-baseline

ColPali NOTE: the `vidore/colqwen2-v1.0` checkpoint only loads correctly under
colpali-engine 0.3.5 + transformers 4.x on Python <=3.12 (see the [visual] extra
in pyproject.toml for why — transformers >=5 silently drops the LoRA adapter and
recall collapses to chance). Run it from such an environment, e.g.:
  python3.12 -m venv /tmp/colpali312 && /tmp/colpali312/bin/pip install \
      torch 'colpali-engine==0.3.5' sentence-transformers pillow
  /tmp/colpali312/bin/python benchmarks/visual_rag_bench.py --backend colpali
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = Path("/tmp/visual_rag_pages")
SPEC_PATH = PAGES_DIR / "spec.json"


def _load_visual_store():
    """Import VisualStore from its file WITHOUT triggering liverag/__init__
    (so it runs in a minimal venv that lacks the full liverag dep stack)."""
    spec = importlib.util.spec_from_file_location(
        "liverag_visual_store", str(ROOT / "liverag" / "visual_store.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VisualStore


# ─── PAGE RENDERING (PIL only — deterministic synthetic documents) ───────────

def _font(size=18):
    from PIL import ImageFont
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _line_chart(title, direction):
    from PIL import Image, ImageDraw
    W, H = 640, 480
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 20), title, fill="black", font=_font(22))
    d.text((30, 50), "Annual figures 2019 2020 2021 2022 2023", fill="black", font=_font(16))
    # axes
    d.line((80, 420, 600, 420), fill="black", width=2)
    d.line((80, 80, 80, 420), fill="black", width=2)
    xs = [80, 210, 340, 470, 600]
    if direction == "up":
        ys = [400, 330, 270, 180, 110]
    else:  # down
        ys = [110, 180, 270, 330, 400]
    pts = list(zip(xs, ys))
    d.line(pts, fill=(30, 90, 200), width=5)
    for x, y in pts:
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(30, 90, 200))
    return img, "Annual figures 2019 2020 2021 2022 2023"


def _bar_chart(title, tallest_idx):
    from PIL import Image, ImageDraw
    W, H = 640, 480
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 20), title, fill="black", font=_font(22))
    cats = ["North", "South", "East", "West"]
    d.line((80, 420, 600, 420), fill="black", width=2)
    base_heights = [120, 120, 120, 120]
    base_heights[tallest_idx] = 300
    # make the rest varied but clearly shorter
    for i in range(4):
        if i != tallest_idx:
            base_heights[i] = 90 + 30 * ((i + tallest_idx) % 3)
    x = 120
    for i, (c, h) in enumerate(zip(cats, base_heights)):
        d.rectangle((x, 420 - h, x + 80, 420), fill=(200, 120, 40) if i == tallest_idx else (120, 150, 200))
        d.text((x + 20, 425), c, fill="black", font=_font(16))
        x += 120
    return img, f"{title} North South East West"


def _text_page(title, body):
    from PIL import Image, ImageDraw
    import textwrap
    W, H = 640, 480
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 20), title, fill="black", font=_font(22))
    y = 70
    for line in textwrap.wrap(body, width=64):
        d.text((30, y), line, fill="black", font=_font(16))
        y += 26
    return img, f"{title}. {body}"


def render():
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    pages, queries = [], []
    metrics = ["Revenue", "Active Users", "Server Latency", "Support Tickets",
               "Carbon Emissions", "Market Share"]
    cats = ["North", "South", "East", "West"]
    pid = 0

    def add(img, ocr, kind):
        nonlocal pid
        path = PAGES_DIR / f"page_{pid:03d}.png"
        img.save(path)
        pages.append({"id": pid, "path": str(path), "ocr": ocr, "kind": kind})
        pid += 1
        return pid - 1

    # Trend pairs: identical printed text, opposite visual direction.
    for m in metrics:
        up = add(*_line_chart(f"{m} over time", "up"), "line")
        down = add(*_line_chart(f"{m} over time", "down"), "line")
        queries.append({"q": f"Which figure shows {m} increasing over the years?", "target": up})
        queries.append({"q": f"Which figure shows {m} declining over the years?", "target": down})

    # Bar pairs: identical title/text, different tallest category.
    for topic, (a, b) in [("Sales", (0, 3)), ("Complaints", (1, 2))]:
        pa = add(*_bar_chart(f"{topic} by region", a), "bar")
        pb = add(*_bar_chart(f"{topic} by region", b), "bar")
        queries.append({"q": f"Which {topic} chart has {cats[a]} as the tallest bar?", "target": pa})
        queries.append({"q": f"Which {topic} chart has {cats[b]} as the tallest bar?", "target": pb})

    # Text distractors (real extractable text, unrelated).
    for i, (t, body) in enumerate([
        ("Remote Work Policy", "Employees may work remotely up to three days per week with manager approval."),
        ("Data Retention", "Logs are retained for ninety days and then permanently deleted from all systems."),
        ("Onboarding", "New hires complete security training within the first week of employment."),
        ("Expense Rules", "Travel expenses above five hundred dollars require prior written approval."),
        ("Incident Process", "Severity one incidents page the on-call engineer within five minutes."),
        ("Vendor Review", "All vendors undergo an annual security and compliance assessment."),
    ]):
        add(*_text_page(t, body), "text")

    SPEC_PATH.write_text(json.dumps({"pages": pages, "queries": queries}, indent=2))
    print(f"Rendered {len(pages)} pages, {len(queries)} queries → {PAGES_DIR}")


# ─── SCORING ─────────────────────────────────────────────────────────────────

def _recall_mrr(ranked_targets):
    """ranked_targets: list of (target_id, ranked_list_of_ids)."""
    r1 = r3 = mrr = 0.0
    n = len(ranked_targets)
    for tgt, ranked in ranked_targets:
        r1 += 1.0 if ranked[:1] == [tgt] else 0.0
        r3 += 1.0 if tgt in ranked[:3] else 0.0
        mrr += (1.0 / (ranked.index(tgt) + 1)) if tgt in ranked else 0.0
    return r1 / n, r3 / n, mrr / n


def run(backend, do_text_baseline):
    spec = json.loads(SPEC_PATH.read_text())
    pages, queries = spec["pages"], spec["queries"]
    page_ids = [p["id"] for p in pages]

    # ── Visual-RAG ──
    VisualStore = _load_visual_store()
    vs = VisualStore(backend=backend)
    print(f"  visual backend = {vs.backend} (device {vs.device}), {len(pages)} pages")
    vs.index([p["path"] for p in pages], metas=[{"id": p["id"]} for p in pages])
    vis_ranked = []
    for qd in queries:
        hits = vs.search(qd["q"], top_k=len(pages))
        ranked = [page_ids[i] for i, _, _ in hits]  # vs returns store indices == page order
        vis_ranked.append((qd["target"], ranked))
    vr1, vr3, vmrr = _recall_mrr(vis_ranked)

    # ── Text-RAG (perfect-OCR upper bound) ──
    txt = None
    if do_text_baseline:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        enc = SentenceTransformer("all-MiniLM-L6-v2")
        doc_emb = enc.encode([p["ocr"] for p in pages], normalize_embeddings=True,
                             show_progress_bar=False)
        txt_ranked = []
        for qd in queries:
            qe = enc.encode([qd["q"]], normalize_embeddings=True, show_progress_bar=False)[0]
            sims = doc_emb @ qe
            order = list(np.argsort(sims)[::-1])
            txt_ranked.append((qd["target"], [pages[i]["id"] for i in order]))
        txt = _recall_mrr(txt_ranked)

    print("\n" + "=" * 60)
    print(f"Visual-RAG vs Text-RAG ({len(queries)} visual-discrimination queries)")
    print("-" * 60)
    print(f"{'system':28} {'R@1':>6} {'R@3':>6} {'MRR':>6}")
    if txt:
        print(f"{'Text-RAG (perfect OCR)':28} {txt[0]:>6.2f} {txt[1]:>6.2f} {txt[2]:>6.2f}")
    print(f"{'Visual-RAG ('+vs.backend+')':28} {vr1:>6.2f} {vr3:>6.2f} {vmrr:>6.2f}")
    print("=" * 60)

    out = PAGES_DIR / f"result_{vs.backend}.json"
    res = {"backend": vs.backend, "visual": {"r1": vr1, "r3": vr3, "mrr": vmrr}}
    if txt:
        res["text"] = {"r1": txt[0], "r3": txt[1], "mrr": txt[2]}
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--backend", default="clip")
    ap.add_argument("--text-baseline", action="store_true")
    args = ap.parse_args()
    if args.render or not SPEC_PATH.exists():
        render()
    if not args.render:
        run(args.backend, args.text_baseline)


if __name__ == "__main__":
    main()
