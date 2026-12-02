import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(REPO_ROOT))

from model import UNetDecoder  # noqa: E402


def _load_dinov2_vits14() -> nn.Module:
    local_hub = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
    if local_hub.exists():
        return torch.hub.load(str(local_hub), "dinov2_vits14", source="local")
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")


class FullOffroadPipeline(nn.Module):
    """DINOv2 ViT-S/14 + UNetDecoder wrapped with pre-baked positional embeddings for ONNX/INT8 portability."""

    def __init__(self, decoder_weights_path: str | Path, img_h: int = 224, img_w: int = 448):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.patch_h = img_h // 14
        self.patch_w = img_w // 14

        print("📥 Loading DINOv2 Backbone...")
        self.backbone = _load_dinov2_vits14()

        print("📥 Loading U-Net Decoder...")
        self.decoder = UNetDecoder(in_channels=384, out_channels=10)
        self.decoder.load_state_dict(torch.load(decoder_weights_path, map_location="cpu"))

        self.backbone.eval()
        self.decoder.eval()

        # Pre-compute the bicubic-interpolated pos_embed for (img_h, img_w) so the
        # exported ONNX graph avoids unsupported <1.0-scale Cubic Resize nodes under INT8 ORT.
        with torch.no_grad():
            dummy_x = torch.zeros(1, 1 + self.patch_h * self.patch_w, 384)
            baked_pos_embed = self.backbone.interpolate_pos_encoding(dummy_x, img_h, img_w).detach().clone()
        self.register_buffer("_baked_pos_embed", baked_pos_embed, persistent=False)

        def _static_pos_encoding(_x: torch.Tensor, _w: int, _h: int) -> torch.Tensor:
            return self._baked_pos_embed

        self.backbone.interpolate_pos_encoding = _static_pos_encoding  # type: ignore[method-assign]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(x)["x_norm_patchtokens"]
        return self.decoder(features, self.patch_h, self.patch_w)


def export_model(
    weights_path: Path,
    output_onnx_path: Path,
    img_h: int = 224,
    img_w: int = 448,
    opset_version: int = 17,
) -> dict:
    if not weights_path.exists():
        raise FileNotFoundError(f"Decoder weights not found: {weights_path}")

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    stale_data = Path(str(output_onnx_path) + ".data")
    if stale_data.exists():
        stale_data.unlink()

    pipeline = FullOffroadPipeline(weights_path, img_h=img_h, img_w=img_w)
    pipeline.eval()

    dummy_input = torch.randn(1, 3, img_h, img_w)
    print(f"⚡ Exporting PyTorch -> ONNX FP32 ({img_w}x{img_h}, opset={opset_version}, dynamo=False)...")

    torch.onnx.export(
        pipeline,
        dummy_input,
        str(output_onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    # Verify numerical parity right after export
    with torch.no_grad():
        pt_out = pipeline(dummy_input).numpy()
    sess = ort.InferenceSession(str(output_onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": dummy_input.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(pt_out - onnx_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_out - onnx_out)))
    argmax_agree = float(np.mean(np.argmax(pt_out, axis=1) == np.argmax(onnx_out, axis=1)) * 100.0)

    onnx_bytes = output_onnx_path.stat().st_size
    data_bytes = stale_data.stat().st_size if stale_data.exists() else 0
    total_mb = round((onnx_bytes + data_bytes) / (1024 * 1024), 4)

    print(f"🎉 Saved ONNX FP32: {output_onnx_path} ({total_mb:.2f} MB)")
    print(f"✅ Parity Check | max_abs_diff={max_abs_diff:.6f} | mean_abs_diff={mean_abs_diff:.6f} | argmax_agree={argmax_agree:.2f}%")

    stats = {
        "onnx_graph_bytes": onnx_bytes,
        "onnx_external_data_bytes": data_bytes,
        "total_mb": total_mb,
        "parity_max_abs_diff": round(max_abs_diff, 6),
        "parity_mean_abs_diff": round(mean_abs_diff, 6),
        "parity_argmax_agree_pct": round(argmax_agree, 3),
    }

    try:
        from research_paper_hub.tracker import record_event

        record_event(
            event_type="onnx_export",
            source_script="backend/export_onnx.py",
            config={
                "weights_path": weights_path.relative_to(REPO_ROOT).as_posix(),
                "output_onnx_path": output_onnx_path.relative_to(REPO_ROOT).as_posix(),
                "input_shape": [1, 3, img_h, img_w],
                "opset_version": opset_version,
                "pos_embed_baked": True,
            },
            metrics=stats,
            notes="Re-exported ONNX FP32 from active unet_model.pth with baked pos_embed and verified parity.",
        )
    except Exception as track_err:
        print(f"⚠️ Tracker hook skipped: {track_err}")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export DINOv2 + UNetDecoder to ONNX FP32.")
    parser.add_argument("--weights", default=str(BACKEND_DIR / "weights" / "unet_model.pth"))
    parser.add_argument("--output", default=str(BACKEND_DIR / "weights" / "offroad_pipeline.onnx"))
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export_model(Path(args.weights), Path(args.output), args.height, args.width, args.opset)
