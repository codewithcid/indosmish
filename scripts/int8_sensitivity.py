"""Which weights make dynamic int8 collapse IndicBERT's smishing recall? (paper G5 follow-up)

IndicBERT is ALBERT: one transformer layer's weights are shared and applied 12 times, so int8 rounding error
in a shared weight is re-applied at every depth. Hypothesis: excluding a small shared group from quantization
recovers most of the fp32 smishing recall at close to int8 size.

Method: onnxruntime.quantization.quantize_dynamic (QInt8 weights, per-tensor; the same backend Optimum's
ORTQuantizer uses for dynamic quantization) with nodes_to_exclude = one weight group at a time.
Evaluated on the frozen v0 test split (all languages).

Run:  .venv/Scripts/python.exe scripts/int8_sensitivity.py   -> results/int8_sensitivity.json
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from indosmish.data.schema import LABELS  # noqa: E402
from indosmish.eval.metrics import compute_metrics  # noqa: E402
from indosmish.models.data_utils import load_split  # noqa: E402

FP32 = ROOT / "app/backend/model/onnx/model.onnx"
OUT = ROOT / "results/int8_sensitivity.json"

tok = Tokenizer.from_file(str(FP32.parent / "tokenizer.json"))
tok.enable_truncation(max_length=128)
tok.enable_padding()
test = load_split("test")
texts, gold = test["text"].astype(str).tolist(), test["label"].tolist()

graph = onnx.load(str(FP32), load_external_data=False).graph
matmuls = [n.name for n in graph.node if n.op_type == "MatMul"]
GROUPS = {
    "embedding_projection": [n for n in matmuls if "embedding_hidden_mapping_in" in n],
    "query": [n for n in matmuls if "/query" in n],
    "key": [n for n in matmuls if "/key" in n],
    "value": [n for n in matmuls if "/value" in n],
    "attention_output": [n for n in matmuls if "/dense" in n and "attention" in n],
    "ffn_in": [n for n in matmuls if "/ffn/" in n or "/ffn_" in n and "ffn_output" not in n],
    "ffn_out": [n for n in matmuls if "ffn_output" in n],
    "pooler": [n for n in matmuls if "pooler" in n],
    "classifier": [n for n in matmuls if "classifier" in n],
}


def run(path: Path) -> dict:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    preds = []
    for i in range(0, len(texts), 32):
        enc = tok.encode_batch(texts[i:i + 32])
        feed = {"input_ids": np.array([e.ids for e in enc], np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], np.int64)}
        logits = sess.run(None, {k: v for k, v in feed.items() if k in names})[0]
        preds += [LABELS[int(j)] for j in logits.argmax(-1)]
    m = compute_metrics(gold, preds)
    langs = {}
    for lang in sorted(test["lang"].unique()):
        idx = [k for k, l in enumerate(test["lang"]) if l == lang]
        langs[lang] = round(compute_metrics([gold[k] for k in idx], [preds[k] for k in idx])["macro_f1"], 3)
    return {"macro_f1": round(m["macro_f1"], 3), "smishing_recall": round(m["smishing_recall"], 3),
            "size_mb": round(path.stat().st_size / 1e6, 1), "macro_f1_by_lang": langs}


def quantize(exclude: list[str], tmp: Path, tag: str) -> Path:
    out = tmp / f"{tag}.onnx"
    quantize_dynamic(str(FP32), str(out), weight_type=QuantType.QInt8, nodes_to_exclude=exclude,
                     op_types_to_quantize=["MatMul"], per_channel=False)
    return out


def main() -> None:
    print({g: len(v) for g, v in GROUPS.items()})
    res = {"fp32": run(FP32)}
    print("fp32", res["fp32"], flush=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        t = time.time()
        res["int8_all"] = run(quantize([], tmp, "all"))
        print("int8_all", res["int8_all"], f"{time.time() - t:.0f}s", flush=True)
        for g, nodes in GROUPS.items():
            if not nodes:
                continue
            res[f"int8_except_{g}"] = run(quantize(nodes, tmp, g))
            print(f"int8_except_{g}", res[f"int8_except_{g}"], flush=True)
        for g, nodes in GROUPS.items():  # the inverse view: quantize ONLY this group
            if not nodes:
                continue
            others = [n for n in matmuls if n not in nodes]
            res[f"int8_only_{g}"] = run(quantize(others, tmp, f"only_{g}"))
            print(f"int8_only_{g}", res[f"int8_only_{g}"], flush=True)
    OUT.write_text(json.dumps({"groups": {g: len(v) for g, v in GROUPS.items()}, "results": res}, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
