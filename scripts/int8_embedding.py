"""Follow-up to int8_sensitivity.py: is the EMBEDDING quantization what collapses smishing recall?

int8_sensitivity.py (MatMul-only dynamic int8) showed only a ~4-pt recall drop and NO size reduction:
IndicBERT's 200k x 128 word-embedding table (a Gather) holds most of the weights. The original collapse
came from Optimum's ORTQuantizer recipe, which (via onnxruntime defaults) also quantizes Gather.

Configs, all dynamic int8, evaluated on the frozen v0 test split:
  matmul_only         op_types=[MatMul]
  gather_only         op_types=[Gather]                (embeddings only)
  matmul_gather       op_types=[MatMul, Gather]
  ort_default         op_types=None                    (onnxruntime's default dynamic op set)
  optimum_avx2_pc     Optimum AutoQuantizationConfig.avx2(is_static=False, per_channel=True)  (original recipe)
  optimum_avx512_pc   Optimum AutoQuantizationConfig.avx512(is_static=False, per_channel=True)

Run:  .venv/Scripts/python.exe scripts/int8_embedding.py   -> results/int8_embedding.json
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

import int8_sensitivity as base  # reuses tokenizer, test split and run()

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/int8_embedding.json"


def ort_quant(tmp: Path, tag: str, op_types, per_channel=False) -> Path:
    out = tmp / f"{tag}.onnx"
    kw = {"op_types_to_quantize": op_types} if op_types else {}
    quantize_dynamic(str(base.FP32), str(out), weight_type=QuantType.QInt8, per_channel=per_channel, **kw)
    return out


def optimum_quant(tmp: Path, tag: str, cfg) -> Path:
    from optimum.onnxruntime import ORTQuantizer

    src = tmp / "src"
    if not src.exists():
        src.mkdir()
        for f in ("model.onnx", "config.json"):
            shutil.copy(base.FP32.parent / f, src / f)
    ORTQuantizer.from_pretrained(src, file_name="model.onnx").quantize(save_dir=tmp / tag, quantization_config=cfg)
    return next((tmp / tag).glob("*.onnx"))


def main() -> None:
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    res = {"fp32": base.run(base.FP32)}
    print("fp32", res["fp32"], flush=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        plan = {
            "matmul_only": lambda: ort_quant(tmp, "mm", ["MatMul"]),
            "gather_only": lambda: ort_quant(tmp, "ga", ["Gather"]),
            "matmul_gather": lambda: ort_quant(tmp, "mmga", ["MatMul", "Gather"]),
            "ort_default": lambda: ort_quant(tmp, "def", None),
            "optimum_avx2_pc": lambda: optimum_quant(tmp, "opt2", AutoQuantizationConfig.avx2(is_static=False, per_channel=True)),
            "optimum_avx512_pc": lambda: optimum_quant(tmp, "opt5", AutoQuantizationConfig.avx512(is_static=False, per_channel=True)),
        }
        for name, make in plan.items():
            try:
                res[name] = base.run(make())
            except Exception as e:  # noqa: BLE001
                res[name] = {"error": str(e)[:300]}
            print(name, res[name], flush=True)
    OUT.write_text(json.dumps(res, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
