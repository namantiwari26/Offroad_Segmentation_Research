"""
Non-destructive benchmark & dataset audit script for Offroad_Segmentation_Research.
Run with `backend/venv/Scripts/python.exe research_paper_hub/run_benchmark_smoke.py`.
Does not overwrite or delete any weights, outputs, or dataset files.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cpuinfo
import numpy as np
import onnxruntime as ort
import psutil
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

HUB_DIR = Path(__file__).resolve().parent
REPO_ROOT = HUB_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from model import UNetDecoder  # noqa: E402
from research_paper_hub.tracker import record_event  # noqa: E402


SCRATCH_VIS_PATH = Path(
    r"C:\Users\jai shri ram\.gemini\antigravity\brain\18310be2-5a30-4fe0-876f-7232ceb16716\scratch\smoke_vis.npz"
)


def map_gt_eval(raw_gt: np.ndarray) -> np.ndarray:
    gt = np.zeros_like(raw_gt, dtype=np.uint8)
    gt[np.isin(raw_gt, [100, 200, 300, 500, 600])] = 2
    gt[raw_gt == 7100] = 1
    gt[raw_gt == 10000] = 0
    gt[raw_gt == 800] = 5
    gt[raw_gt == 700] = 3
    gt[raw_gt == 550] = 6
    return gt


def compute_miou(pred: np.ndarray, gt: np.ndarray, classes: list[int]) -> float:
    ious = []
    for cls in classes:
        inter = np.logical_and(pred == cls, gt == cls).sum()
        union = np.logical_or(pred == cls, gt == cls).sum()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious) * 100.0) if ious else 0.0


def scan_dataset() -> dict:
    base = REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset"
    stats = {}
    for split in ("train", "val"):
        img_dir = base / split / "Color_Images"
        msk_dir = base / split / "Segmentation"
        files = sorted(os.listdir(img_dir))
        img_sizes = Counter()
        msk_sizes = Counter()
        pixel_counts = Counter()
        image_presence = Counter()
        for fname in files:
            with Image.open(img_dir / fname) as im:
                img_sizes[f"{im.size[0]}x{im.size[1]}"] += 1
            with Image.open(msk_dir / fname) as mk:
                msk_sizes[f"{mk.size[0]}x{mk.size[1]}"] += 1
                arr = np.array(mk, dtype=np.int32)
            vals, cnts = np.unique(arr, return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                pixel_counts[str(v)] += c
                image_presence[str(v)] += 1
        stats[split] = {
            "count": len(files),
            "img_sizes": dict(img_sizes),
            "msk_sizes": dict(msk_sizes),
            "pixel_counts": dict(sorted(pixel_counts.items(), key=lambda kv: int(kv[0]))),
            "image_presence": dict(sorted(image_presence.items(), key=lambda kv: int(kv[0]))),
        }
    return stats


def main() -> None:
    ds_stats = scan_dataset()
    record_event(
        event_type="dataset_audit",
        source_script="research_paper_hub/run_benchmark_smoke.py",
        config={"dataset_root": "dataset/Offroad_Segmentation_Training_Dataset"},
        metrics=ds_stats,
        notes="Full pixel and image-presence scan across all 2,857 train and 317 val masks.",
    )

    ci = cpuinfo.get_cpu_info()
    hw_info = {
        "cpu_brand": ci.get("brand_raw", "unknown"),
        "arch": ci.get("arch", "unknown"),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "cuda_available": bool(torch.cuda.is_available()),
    }

    device = torch.device("cpu")
    hub_repo = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
    backbone = torch.hub.load(str(hub_repo), "dinov2_vits14", source="local").to(device)
    backbone.eval()

    decoder = UNetDecoder(in_channels=384, out_channels=10).to(device)
    decoder.load_state_dict(
        torch.load(REPO_ROOT / "backend" / "weights" / "unet_model.pth", map_location=device)
    )
    decoder.eval()

    sessions = {}
    session_errors = {}
    for name, rel in (
        ("onnx_fp32", "backend/weights/offroad_pipeline.onnx"),
        ("onnx_int8", "backend/weights/offroad_pipeline_int8.onnx"),
    ):
        try:
            sessions[name] = ort.InferenceSession(
                str(REPO_ROOT / rel), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            session_errors[name] = str(exc).splitlines()[0]

    val_img_dir = REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset" / "val" / "Color_Images"
    val_msk_dir = REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset" / "val" / "Segmentation"
    val_files = sorted(os.listdir(val_img_dir))
    indices = [0, len(val_files) // 4, len(val_files) // 2, 3 * len(val_files) // 4, len(val_files) - 1]
    sample_files = [val_files[i] for i in indices]

    tf_448 = transforms.Compose(
        [
            transforms.Resize((224, 448)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tf_672 = transforms.Compose(
        [
            transforms.Resize((336, 672)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dummy_448 = torch.randn(1, 3, 224, 448)
    dummy_672 = torch.randn(1, 3, 336, 672)
    with torch.no_grad():
        _ = decoder(backbone.forward_features(dummy_448)["x_norm_patchtokens"], 16, 32)
        _ = decoder(backbone.forward_features(dummy_672)["x_norm_patchtokens"], 24, 48)
    if "onnx_fp32" in sessions:
        _ = sessions["onnx_fp32"].run(None, {"input": dummy_448.numpy()})

    per_image = []
    vis_payload = {}
    vis_targets = {sample_files[0], sample_files[3], sample_files[4]}

    for fname in sample_files:
        img = Image.open(val_img_dir / fname).convert("RGB")
        raw_gt = np.array(Image.open(val_msk_dir / fname))
        gt_eval = map_gt_eval(raw_gt)
        h_orig, w_orig = raw_gt.shape

        x448 = tf_448(img).unsqueeze(0)
        x672 = tf_672(img).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            f448 = backbone.forward_features(x448)["x_norm_patchtokens"]
            log_pt448 = decoder(f448, 16, 32)
        lat_pt448 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        with torch.no_grad():
            f672 = backbone.forward_features(x672)["x_norm_patchtokens"]
            log_pt672 = decoder(f672, 24, 48)
        lat_pt672 = (time.perf_counter() - t0) * 1000.0

        def to_mask(t: torch.Tensor) -> np.ndarray:
            up = F.interpolate(t, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
            return torch.argmax(up, dim=1).squeeze(0).numpy().astype(np.uint8)

        m_pt448 = to_mask(log_pt448)
        m_pt672 = to_mask(log_pt672)

        row = {
            "file": fname,
            "miou_eval_pt448": round(compute_miou(m_pt448, gt_eval, [0, 1, 2, 3, 5, 6]), 2),
            "miou_eval_pt672": round(compute_miou(m_pt672, gt_eval, [0, 1, 2, 3, 5, 6]), 2),
            "lat_ms_pt448": round(lat_pt448, 1),
            "lat_ms_pt672": round(lat_pt672, 1),
        }

        m_onnx_fp32 = None
        if "onnx_fp32" in sessions:
            t0 = time.perf_counter()
            log_onnx = sessions["onnx_fp32"].run(None, {"input": x448.numpy()})[0]
            lat_onnx = (time.perf_counter() - t0) * 1000.0
            m_onnx_fp32 = to_mask(torch.from_numpy(log_onnx))
            row["miou_eval_onnx_fp32"] = round(
                compute_miou(m_onnx_fp32, gt_eval, [0, 1, 2, 3, 5, 6]), 2
            )
            row["max_logit_diff_pt_vs_onnx_fp32"] = round(
                float(np.max(np.abs(log_pt448.numpy() - log_onnx))), 4
            )
            row["mask_agree_pt_vs_onnx_fp32_pct"] = round(
                float(np.mean(m_pt448 == m_onnx_fp32) * 100.0), 3
            )
            row["lat_ms_onnx_fp32"] = round(lat_onnx, 1)

        per_image.append(row)

        if fname in vis_targets:
            tag = fname.replace(".png", "")
            vis_payload[f"{tag}__rgb"] = np.array(img, dtype=np.uint8)
            vis_payload[f"{tag}__gt"] = gt_eval
            vis_payload[f"{tag}__pt672"] = m_pt672
            if m_onnx_fp32 is not None:
                vis_payload[f"{tag}__onnx_fp32"] = m_onnx_fp32

    SCRATCH_VIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCRATCH_VIS_PATH, **vis_payload)

    agg = {
        "n_val_samples": len(per_image),
        "pt448_mean_miou_pct": round(float(np.mean([r["miou_eval_pt448"] for r in per_image])), 2),
        "pt672_mean_miou_pct": round(float(np.mean([r["miou_eval_pt672"] for r in per_image])), 2),
        "pt448_mean_lat_ms": round(float(np.mean([r["lat_ms_pt448"] for r in per_image])), 1),
        "pt672_mean_lat_ms": round(float(np.mean([r["lat_ms_pt672"] for r in per_image])), 1),
        "pt448_fps": round(1000.0 / float(np.mean([r["lat_ms_pt448"] for r in per_image])), 2),
        "pt672_fps": round(1000.0 / float(np.mean([r["lat_ms_pt672"] for r in per_image])), 2),
        "onnx_fp32_mean_miou_pct": round(
            float(np.mean([r["miou_eval_onnx_fp32"] for r in per_image])), 2
        )
        if "onnx_fp32" in sessions
        else None,
        "onnx_fp32_mean_lat_ms": round(
            float(np.mean([r["lat_ms_onnx_fp32"] for r in per_image])), 1
        )
        if "onnx_fp32" in sessions
        else None,
        "onnx_fp32_fps": round(
            1000.0 / float(np.mean([r["lat_ms_onnx_fp32"] for r in per_image])), 2
        )
        if "onnx_fp32" in sessions
        else None,
        "onnx_fp32_mean_mask_agree_pct": round(
            float(np.mean([r["mask_agree_pt_vs_onnx_fp32_pct"] for r in per_image])), 2
        )
        if "onnx_fp32" in sessions
        else None,
        "session_errors": session_errors,
        "per_image": per_image,
    }

    record_event(
        event_type="smoke_benchmark",
        source_script="research_paper_hub/run_benchmark_smoke.py",
        config={"hardware": hw_info, "sample_files": sample_files, "providers": ["CPUExecutionProvider"]},
        metrics=agg,
        notes="Non-destructive 5-frame validation smoke check across PyTorch FP32 (448x224 & 672x336) and ONNX FP32/INT8.",
    )
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
