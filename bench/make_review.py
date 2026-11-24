"""IndoSmish-Bench v1 — step 2a: build the blind review page from generated candidates.

- exact + near-duplicate removal within each subset (char 4-gram Jaccard >= 0.6, on dedup_key)
- drops anything that near-duplicates an IndoSmish v0 train/val/test message (keeps the bench independent)
- deterministic shuffle per subset so classes are interleaved (blind labelling is meaningless otherwise)

Re-runnable as generation progresses: review decisions are keyed by candidate id and live in the
browser (localStorage) / the exported JSON, so rebuilding never loses work.

Run: .venv/Scripts/python.exe bench/make_review.py   -> open bench/review/review.html in Chrome/Edge
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from indosmish.data.schema import dedup_key, normalize_text  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import accept  # noqa: E402  (re-screen: filters may have tightened since generation)

CAND = ROOT / "bench" / "data" / "candidates.jsonl"
POOL = ROOT / "bench" / "data" / "review_pool.jsonl"
TEMPLATE = ROOT / "bench" / "review" / "template.html"
PAGE = ROOT / "bench" / "review" / "review.html"
NEAR_DUP = 0.6


def shingles(s: str, k: int = 4) -> set[str]:
    return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / (len(a | b) or 1)


def main() -> None:
    import pandas as pd

    rows = [json.loads(l) for l in CAND.read_text(encoding="utf-8").splitlines() if l.strip()]
    v0 = pd.concat(pd.read_csv(ROOT / "data/processed/splits" / f"{s}.csv") for s in ("train", "val", "test"))
    v0_keys = {dedup_key(t) for t in v0.text.astype(str)}
    v0_sh = [shingles(k) for k in v0_keys if len(k) > 20]

    kept, dropped = [], {"filter": 0, "exact": 0, "near": 0, "v0-overlap": 0}
    by_subset: dict[str, list[tuple[str, set[str]]]] = {}
    for r in rows:
        r["text"] = normalize_text(r["text"])
        if accept(r["text"], r["subset"]):
            dropped["filter"] += 1
            continue
        key = dedup_key(r["text"])
        sh = shingles(key)
        seen = by_subset.setdefault(r["subset"], [])
        if any(key == k for k, _ in seen):
            dropped["exact"] += 1
            continue
        if any(jaccard(sh, s) >= NEAR_DUP for _, s in seen):
            dropped["near"] += 1
            continue
        if key in v0_keys or (r["subset"].endswith("Latn") and any(jaccard(sh, s) >= NEAR_DUP for s in v0_sh)):
            dropped["v0-overlap"] += 1
            continue
        seen.append((key, sh))
        kept.append(r)

    # Hold back subsets still being generated: blind review is meaningless if only one class is present.
    ready = [s for s in sorted({r["subset"] for r in kept})
             if all(sum(1 for r in kept if r["subset"] == s and r["label"] == l) >= 100
                    for l in ("ham", "spam", "smishing"))]
    held = sorted({r["subset"] for r in kept} - set(ready))
    if held:
        print(f"held back (generation incomplete): {held}")

    rng = random.Random(42)
    order = []
    for sub in ready:
        part = [r for r in kept if r["subset"] == sub]
        part.sort(key=lambda r: r["id"])  # stable base order, then seeded shuffle
        rng.shuffle(part)
        order += part

    POOL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in order), encoding="utf-8")
    payload = json.dumps([{k: r[k] for k in ("id", "subset", "label", "text", "scenario")} for r in order],
                         ensure_ascii=False).replace("</", "<\\/")
    PAGE.write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/[]", payload), encoding="utf-8")

    print(f"candidates {len(rows)} -> review pool {len(order)}  dropped {dropped}")
    for sub in sorted({r['subset'] for r in order}):
        c = {l: sum(1 for r in order if r['subset'] == sub and r['label'] == l) for l in ("ham", "spam", "smishing")}
        print(f"  {sub}: {c}")
    print(f"open: {PAGE}")


if __name__ == "__main__":
    main()
