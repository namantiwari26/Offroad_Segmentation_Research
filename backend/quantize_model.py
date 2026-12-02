import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(REPO_ROOT))


def do_quantization(
    model_fp32: Path,
    model_int8: Path,
    img_h: int = 224,
    img_w: int = 448,
    op_types: list[str] | None = None,
) -> dict:
    if not model_fp32.exists():
        raise FileNotFoundError(f"FP32 ONNX model not found: {model_fp32}")

    if op_types is None:
        op_types = ["MatMul", "Gemm"]

    print("⚡ Starting INT8 Dynamic Quantization...")
    print(f"📥 Input: {model_fp32} | Quantizing op_types={op_types}...")

    quantize_dynamic(
        model_input=str(model_fp32),
        model_output=str(model_int8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=op_types,
    )

    # Validate runtime loading and numerical parity on CPUExecutionProvider
    sess_fp32 = ort.InferenceSession(str(model_fp32), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(model_int8), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)
    dummy = rng.standard_normal((1, 3, img_h, img_w), dtype=np.float32)
    out_fp32 = sess_fp32.run(None, {"input": dummy})[0]
    out_int8 = sess_int8.run(None, {"input": dummy})[0]

    max_abs_diff = float(np.max(np.abs(out_fp32 - out_int8)))
    mean_abs_diff = float(np.mean(np.abs(out_fp32 - out_int8)))
    argmax_agree = float(np.mean(np.argmax(out_fp32, axis=1) == np.argmax(out_int8, axis=1)) * 100.0)

    fp32_data = Path(str(model_fp32) + ".data")
    fp32_total_mb = (
        model_fp32.stat().st_size + (fp32_data.stat().st_size if fp32_data.exists() else 0)
    ) / (1024 * 1024)
    size_int8_mb = model_int8.stat().st_size / (1024 * 1024)
    compression_pct = ((fp32_total_mb - size_int8_mb) / fp32_total_mb) * 100.0 if fp32_total_mb else 0.0

    print(f"🎉 Quantized model saved & verified: {model_int8}")
    print(f"📊 FP32 Size: {fp32_total_mb:.2f} MB | INT8 Size: {size_int8_mb:.2f} MB (Compression: {compression_pct:.1f}%)")
    print(f"✅ INT8 Parity vs FP32 | max_abs_diff={max_abs_diff:.4f} | mean_abs_diff={mean_abs_diff:.4f} | argmax_agree={argmax_agree:.2f}%")

    stats = {
        "fp32_total_mb": round(fp32_total_mb, 4),
        "int8_mb": round(size_int8_mb, 4),
        "total_compression_pct": round(compression_pct, 2),
        "ort_load_verified": True,
        "parity_max_abs_diff": round(max_abs_diff, 4),
        "parity_mean_abs_diff": round(mean_abs_diff, 4),
        "parity_argmax_agree_pct": round(argmax_agree, 3),
    }

    try:
        from research_paper_hub.tracker import record_event

        record_event(
            event_type="onnx_quantization",
            source_script="backend/quantize_model.py",
            config={
                "model_fp32": model_fp32.relative_to(REPO_ROOT).as_posix(),
                "model_int8": model_int8.relative_to(REPO_ROOT).as_posix(),
                "weight_type": "QUInt8",
                "op_types_to_quantize": op_types,
            },
            metrics=stats,
            notes="Dynamic INT8 quantization verified to load and run cleanly on CPUExecutionProvider.",
        )
    except Exception as track_err:
        print(f"⚠️ Tracker hook skipped: {track_err}")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize ONNX FP32 model to dynamic INT8.")
    parser.add_argument("--input", default=str(BACKEND_DIR / "weights" / "offroad_pipeline.onnx"))
    parser.add_argument("--output", default=str(BACKEND_DIR / "weights" / "offroad_pipeline_int8.onnx"))
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=448)
    args = parser.parse_args()
    do_quantization(Path(args.input), Path(args.output), args.height, args.width)
