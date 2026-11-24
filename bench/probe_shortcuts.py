"""Benchmark-validity probe: can surface cues alone solve IndoSmish-Bench?

For each subset, trains on train / scores macro-F1 on test with
  (a) SURFACE-ONLY features (has URL, phone number, digits, currency, length, exclamation, uppercase ratio)
  (b) char 2-5gram TF-IDF + logistic regression (a reasonable lexical baseline)
using the full train pool (not MTEB's 8/label) so it is an UPPER bound on how exploitable the cues are.
A healthy benchmark has (a) well below (b), and (b) well below 1.0.

Run: .venv/Scripts/python.exe bench/probe_shortcuts.py [--release bench/data/release_SIMULATED]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]


def surface(t: str) -> list[float]:
    letters = [c for c in t if c.isalpha()]
    return [
        bool(re.search(r"https?://|www\.|\b\w+\.(in|com|co|net|org|xyz|link|app|shop|info)\b", t)),
        bool(re.search(r"\b\d{10}\b|\d{5}\s\d{5}|1800", t)),
        bool(re.search(r"₹|rs\.?\s?\d|inr", t, re.I)),
        sum(c.isdigit() for c in t) / max(len(t), 1),
        min(len(t), 400) / 400,
        t.count("!") > 0,
        sum(c.isupper() for c in letters) / max(len(letters), 1),
        bool(re.search(r"\botp\b", t, re.I)),
        bool(re.search(r"upi|@\w+", t, re.I)),
    ]


def load(p: Path):
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def probe(rel: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for sub in sorted(p.name for p in rel.iterdir() if p.is_dir()):
        if not (rel / sub / "train.jsonl").exists():
            continue
        Xtr, ytr = load(rel / sub / "train.jsonl")
        Xte, yte = load(rel / sub / "test.jsonl")
        if len(set(ytr)) < 3:
            continue
        s = LogisticRegression(max_iter=2000, class_weight="balanced").fit([surface(t) for t in Xtr], ytr)
        f_s = f1_score(yte, s.predict([surface(t) for t in Xte]), average="macro")
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        c = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.fit_transform(Xtr), ytr)
        f_c = f1_score(yte, c.predict(vec.transform(Xte)), average="macro")
        out[sub] = (round(f_s, 3), round(f_c, 3))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(ROOT / "bench/data/release_SIMULATED"))
    args = ap.parse_args()
    print(f"{'subset':10} {'surface-only':>13} {'char-tfidf':>11}")
    for sub, (f_s, f_c) in probe(Path(args.release)).items():
        print(f"{sub:10} {f_s:>13.3f} {f_c:>11.3f}")


if __name__ == "__main__":
    main()
