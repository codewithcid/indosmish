"""Which Optimum preset setting collapses smishing recall? (follow-up to int8_embedding.py)

Optimum's avx512 dynamic preset differs from onnxruntime's default mainly by per_channel=True; avx2 also
uses QUInt8 weights. Isolate each factor with raw quantize_dynamic, and per op type.

Run (from scripts/):  ../.venv/Scripts/python.exe int8_preset_ablation.py  -> ../results/int8_preset_ablation.json
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

import int8_sensitivity as base

OUT = Path(__file__).resolve().parents[1] / "results/int8_preset_ablation.json"

PLAN = {
    #  name                      op types              per_channel  weight dtype
    "pertensor_s8_mm+gather": (["MatMul", "Gather"], False, QuantType.QInt8),
    "perchannel_s8_mm+gather": (["MatMul", "Gather"], True, QuantType.QInt8),
    "perchannel_s8_matmul": (["MatMul"], True, QuantType.QInt8),
    "perchannel_s8_gather": (["Gather"], True, QuantType.QInt8),
    "pertensor_u8_mm+gather": (["MatMul", "Gather"], False, QuantType.QUInt8),
    "perchannel_u8_mm+gather": (["MatMul", "Gather"], True, QuantType.QUInt8),
}


def main() -> None:
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for name, (ops, pc, wt) in PLAN.items():
            out = Path(td) / f"{name}.onnx"
            try:
                quantize_dynamic(str(base.FP32), str(out), op_types_to_quantize=ops, per_channel=pc, weight_type=wt)
                res[name] = base.run(out)
            except Exception as e:  # noqa: BLE001
                res[name] = {"error": str(e)[:300]}
            print(name, res[name], flush=True)
    OUT.write_text(json.dumps(res, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
