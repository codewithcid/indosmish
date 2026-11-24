"""IndoSmish-Bench v1 — step 3: reviewed decisions -> final train/test splits (+ optional HF push).

Inputs
  bench/data/review_pool.jsonl        candidates shown in the review UI (from make_review.py)
  bench/data/review_decisions.json    exported from the review UI (human labels / rejects / edits)
  data/raw/gold_hi_smishing.csv       author-written Hindi smishing (test-only)
  data/raw/sms_phishing.csv           Mishra & Soni 2022 English tri-class SMS (found, CC BY 4.0)

Rules
  - The label is the HUMAN label from blind review; the generator's intended label is kept only as metadata.
  - Rejected candidates are dropped. Edited text replaces the generated text (flagged `edited`).
  - Gold rows naming real brands are excluded (would create a brand -> smishing shortcut, since generated
    data is fictional-only). Gold rows are test-only.
  - Per subset and class: up to TRAIN_PER_CLASS rows go to train (MTEB's classifier draws 8/label per
    experiment from train), everything else to test.

Run
  .venv/Scripts/python.exe bench/build_bench.py --simulate     # dry run: generator labels stand in for review
  .venv/Scripts/python.exe bench/build_bench.py                # real build from review_decisions.json
  .venv/Scripts/python.exe bench/build_bench.py --push cidcodes/IndoSmish-Bench   # + upload (needs HF_TOKEN)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from indosmish.data.schema import dedup_key, normalize_text  # noqa: E402
from generate import REAL_BRANDS  # noqa: E402

DATA = ROOT / "bench" / "data"
LABEL2ID = {"ham": 0, "spam": 1, "smishing": 2}
SUBSETS = ["eng-Latn", "mal-Latn", "mal-Mlym", "hin-Latn", "hin-Deva"]
TRAIN_PER_CLASS = 32
ENG_PER_CLASS = 125
SEED = 42


def row(text, label, subset, source, **meta):
    return {"id": meta.pop("id"), "text": text, "label": LABEL2ID[label], "label_text": label,
            "subset": subset, "source": source, "generator": meta.get("generator", ""),
            "generator_label": meta.get("generator_label", ""), "scenario": meta.get("scenario", ""),
            "persuasion": meta.get("persuasion", ""), "edited": bool(meta.get("edited", False)),
            "split_hint": meta.get("split_hint", "")}


def reviewed_rows(simulate: bool) -> tuple[list[dict], dict]:
    pool = [json.loads(l) for l in (DATA / "review_pool.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if simulate:
        decisions = {r["id"]: {"label": r["label"], "reject": False} for r in pool}
    else:
        decisions = json.loads((DATA / "review_decisions.json").read_text(encoding="utf-8"))["decisions"]
    out, stats = [], Counter()
    for r in pool:
        d = decisions.get(r["id"])
        if not d:
            stats["unreviewed"] += 1
            continue
        if d.get("reject"):
            stats["rejected"] += 1
            continue
        text = normalize_text(d.get("text") or r["text"])
        stats["kept"] += 1
        stats["agree" if d["label"] == r["label"] else "disagree"] += 1
        out.append(row(text, d["label"], r["subset"], "generated+reviewed", id=r["id"],
                       generator=r["generator"], generator_label=r["label"], scenario=r.get("scenario", ""),
                       persuasion=r.get("persuasion", ""), edited=bool(d.get("text"))))
    return out, dict(stats)


def gold_rows() -> tuple[list[dict], int]:
    g = pd.read_csv(ROOT / "data/raw/gold_hi_smishing.csv")
    out, excluded = [], 0
    for i, (t, lab) in enumerate(zip(g.text, g.label)):
        t = normalize_text(t)
        if REAL_BRANDS.search(t):
            excluded += 1
            continue
        sub = "hin-Deva" if any("ऀ" <= c <= "ॿ" for c in t) else "hin-Latn"
        out.append(row(t, lab, sub, "author-written", id=f"gold-hi-{i:03d}", split_hint="test"))
    return out, excluded


def english_rows() -> list[dict]:
    m = pd.read_csv(ROOT / "data/raw/sms_phishing.csv", encoding="utf-8")
    m["label"] = m.LABEL.str.lower()
    m["text"] = m.TEXT.astype(str).map(normalize_text)
    m = m[~m.text.str.contains("�|ï¿½|Ã|â€", regex=True)]          # drop mojibake rows
    m = m[m.text.str.len() >= 8]
    m["k"] = m.text.map(dedup_key)
    m = m.drop_duplicates("k")
    m = m[m.k.map(m.k.value_counts()) == 1]
    rng = random.Random(SEED)
    out = []
    for lab in LABEL2ID:
        part = m[m.label == lab].sort_values("k")
        idx = list(range(len(part)))
        rng.shuffle(idx)
        for j in idx[:ENG_PER_CLASS]:
            t = part.iloc[j].text
            out.append(row(t, lab, "eng-Latn", "mishra_soni_2022", id=f"en-{dedup_key(t)[:12]}-{j}"))
    return out


def split(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    rng = random.Random(SEED)
    res = {s: {"train": [], "test": []} for s in SUBSETS}
    for sub in SUBSETS:
        for lab in LABEL2ID:
            cell = sorted([r for r in rows if r["subset"] == sub and r["label_text"] == lab], key=lambda r: r["id"])
            forced = [r for r in cell if r["split_hint"] == "test"]
            free = [r for r in cell if r["split_hint"] != "test"]
            rng.shuffle(free)
            n_train = min(TRAIN_PER_CLASS, len(free) // 3)
            res[sub]["train"] += free[:n_train]
            res[sub]["test"] += free[n_train:] + forced
    return res


SCRIPT_NAMES = {"eng-Latn": "English", "mal-Latn": "Malayalam-English code-mix, romanized (Manglish)",
                "mal-Mlym": "Malayalam, Malayalam script", "hin-Latn": "Hindi-English code-mix, romanized (Hinglish)",
                "hin-Deva": "Hindi, Devanagari"}


def write_card(out_dir: Path, summary: dict) -> None:
    tpl = (Path(__file__).resolve().parent / "card_template.md").read_text(encoding="utf-8")
    nl = "\n"
    configs = nl.join(
        f"- config_name: {s}{nl}  data_files:{nl}  - split: train{nl}    path: {s}/train.jsonl{nl}"
        f"  - split: test{nl}    path: {s}/test.jsonl" for s in SUBSETS)
    fmt = lambda d: " / ".join(str(d.get(l, 0)) for l in LABEL2ID)  # noqa: E731
    table = nl.join(f"| `{s}` | {SCRIPT_NAMES[s]} | {fmt(summary['subsets'][s]['train'])} | "
                    f"{fmt(summary['subsets'][s]['test'])} |" for s in SUBSETS)
    r = summary["review"]
    agree = (f"{100 * r.get('agree', 0) / max(r.get('kept', 1), 1):.1f}% of kept rows "
             f"({r.get('rejected', 0)} candidates rejected)")
    probe_tbl = nl.join(f"| `{s}` | {v[0]:.3f} | {v[1]:.3f} |" for s, v in summary["probe_macro_f1"].items())
    card = (tpl.replace("{{CONFIGS}}", configs).replace("{{TABLE}}", table).replace("{{AGREEMENT}}", agree)
            .replace("{{GOLD}}", str(summary["gold_kept"])).replace("{{PROBE}}", probe_tbl))
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--push", metavar="REPO_ID")
    args = ap.parse_args()

    rev, rstats = reviewed_rows(args.simulate)
    gold, gold_excl = gold_rows()
    eng = english_rows()
    splits = split(rev + gold + eng)

    out_dir = DATA / ("release_SIMULATED" if args.simulate else "release")
    summary = {"simulated": args.simulate, "review": rstats, "gold_kept": len(gold),
               "gold_excluded_real_brand": gold_excl, "subsets": {}}
    for sub, parts in splits.items():
        summary["subsets"][sub] = {}
        for name, rows in parts.items():
            p = out_dir / sub / f"{name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            rows = sorted(rows, key=lambda r: r["id"])
            p.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "split_hint"},
                                            ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            summary["subsets"][sub][name] = dict(Counter(r["label_text"] for r in rows))
    from probe_shortcuts import probe
    summary["probe_macro_f1"] = probe(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_card(out_dir, summary)
    print(json.dumps(summary, indent=2))

    if args.push:
        if args.simulate:
            raise SystemExit("refusing to push a SIMULATED build")
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", exist_ok=True)
        info = api.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(out_dir),
                                 allow_patterns=["*/train.jsonl", "*/test.jsonl", "README.md"],
                                 commit_message="IndoSmish-Bench v1")
        print("pushed:", info.commit_url)
        print("revision to pin in MTEB:", info.oid)


if __name__ == "__main__":
    main()
