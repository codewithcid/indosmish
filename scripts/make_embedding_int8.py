"""Build the browser model: dynamic int8 on the embedding table only (Gather), everything else fp32.

int8_embedding.py showed this is the only int8 variant with no accuracy loss: 134 MB -> 57 MB,
macro-F1 0.895 / smishing recall 0.806 vs fp32 0.895 / 0.796 on the frozen test split. Per-channel and
MatMul int8 are avoided on purpose (see int8_preset_ablation.py).

Writes <staging>/onnx/model_quantized.onnx, which transformers.js loads with `dtype: "q8"`.
Run: .venv/Scripts/python.exe scripts/make_embedding_int8.py <staging dir>
"""
import shutil
import sys
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import int8_sensitivity as base  # noqa: E402  (tokenizer + frozen test split + run())

SRC = base.FP32.parent
dst = Path(sys.argv[1])
(dst / "onnx").mkdir(parents=True, exist_ok=True)
for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    shutil.copy(SRC / f, dst / f)
shutil.copy(SRC / "model.onnx", dst / "onnx" / "model.onnx")

out = dst / "onnx" / "model_quantized.onnx"
quantize_dynamic(str(SRC / "model.onnx"), str(out), op_types_to_quantize=["Gather"],
                 weight_type=QuantType.QInt8, per_channel=False)
print("fp32 ", base.run(dst / "onnx" / "model.onnx"))
print("int8e", base.run(out))
