import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(REPO_ROOT))

from model import UNetDecoder  # noqa: E402

VALID_CLASSES = [0, 1, 2, 3, 5, 6]
CLASS_NAMES = {
    0: "Sky",
    1: "Ground/Dirt",
    2: "Vegetation",
    3: "Severe Obstacles",
    5: "Rocks/Gravel",
    6: "Debris/Sand",
}


def map_gt_eval(raw_gt: np.ndarray) -> np.ndarray:
    """Map raw uint16 dataset mask IDs to semantic classes (0-6)."""
    gt = np.zeros_like(raw_gt, dtype=np.uint8)
    gt[np.isin(raw_gt, [100, 200, 300, 500, 600])] = 2
    gt[raw_gt == 7100] = 1
    gt[raw_gt == 10000] = 0
    gt[raw_gt == 800] = 5
    gt[raw_gt == 700] = 3
    gt[raw_gt == 550] = 6
    return gt


def calculate_miou(pred_folder: str, gt_folder: str) -> float:
    miou_scores = []
    pred_files = sorted([f for f in os.listdir(pred_folder) if f.endswith(".png")])
    print(f"🔍 Found {len(pred_files)} images...")

    for filename in pred_files:
        pred_path = os.path.join(pred_folder, filename)
        gt_path = os.path.join(gt_folder, filename)
        if not os.path.exists(gt_path):
            continue

        pred = np.array(Image.open(pred_path).convert("L"))
        raw_gt = np.array(Image.open(gt_path))
        gt = map_gt_eval(raw_gt)

        iou_per_image = []
        for cls in VALID_CLASSES:
            intersection = np.logical_and(pred == cls, gt == cls).sum()
            union = np.logical_or(pred == cls, gt == cls).sum()
            if union == 0:
                continue
            iou_per_image.append(intersection / union)

        if iou_per_image:
            score = float(np.mean(iou_per_image) * 100)
            miou_scores.append(score)
            print(f"   [{filename}] -> Image Accuracy: {score:.2f}%")

    return float(np.mean(miou_scores)) if miou_scores else 0.0


def _load_pytorch_pipeline(weights_path: Path, device: torch.device):
    local_hub = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
    if local_hub.exists():
        backbone = torch.hub.load(str(local_hub), "dinov2_vits14", source="local").to(device)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    backbone.eval()

    decoder = UNetDecoder(in_channels=384, out_channels=10).to(device)
    decoder.load_state_dict(torch.load(weights_path, map_location=device))
    decoder.eval()
    return backbone, decoder


def _upsample_argmax(logits: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    t = torch.from_numpy(logits)
    up = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return torch.argmax(up, dim=1).squeeze(0).numpy().astype(np.uint8)


def evaluate_val_split(
    val_dir: Path,
    weights_path: Path,
    onnx_fp32_path: Path,
    onnx_int8_path: Path,
    runtimes: list[str],
    limit: int | None = None,
) -> dict:
    img_dir = val_dir / "Color_Images"
    msk_dir = val_dir / "Segmentation"
    files = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    if limit is not None and limit > 0:
        files = files[:limit]

    print(f"📊 Evaluating {len(files)} validation images across runtimes: {runtimes}")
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

    device = torch.device("cpu")
    backbone = decoder = None
    if any(r in runtimes for r in ("pytorch_448", "pytorch_672")):
        backbone, decoder = _load_pytorch_pipeline(weights_path, device)

    ort_sessions = {}
    if "onnx_fp32" in runtimes:
        ort_sessions["onnx_fp32"] = ort.InferenceSession(
            str(onnx_fp32_path), providers=["CPUExecutionProvider"]
        )
    if "onnx_int8" in runtimes:
        ort_sessions["onnx_int8"] = ort.InferenceSession(
            str(onnx_int8_path), providers=["CPUExecutionProvider"]
        )

    # Warmup
    dummy_448 = torch.randn(1, 3, 224, 448)
    if "pytorch_448" in runtimes:
        with torch.no_grad():
            _ = decoder(backbone.forward_features(dummy_448)["x_norm_patchtokens"], 16, 32)
    if "pytorch_672" in runtimes:
        dummy_672 = torch.randn(1, 3, 336, 672)
        with torch.no_grad():
            _ = decoder(backbone.forward_features(dummy_672)["x_norm_patchtokens"], 24, 48)
    for sess in ort_sessions.values():
        _ = sess.run(None, {"input": dummy_448.numpy()})

    # Accumulators per runtime
    acc = {}
    for rt in runtimes:
        acc[rt] = {
            "inter": {c: 0 for c in VALID_CLASSES},
            "union": {c: 0 for c in VALID_CLASSES},
            "image_mious": [],
            "correct_px": 0,
            "total_px": 0,
            "latencies_ms": [],
        }

    parity = {
        "onnx_fp32_vs_pytorch_448_mask_agree_pct": [],
        "onnx_fp32_vs_pytorch_448_max_abs_diff": [],
        "onnx_int8_vs_onnx_fp32_mask_agree_pct": [],
        "onnx_int8_vs_onnx_fp32_max_abs_diff": [],
    }

    proc = psutil.Process(os.getpid())
    t_start = time.perf_counter()

    for idx, fname in enumerate(files, 1):
        img = Image.open(img_dir / fname).convert("RGB")
        raw_gt = np.array(Image.open(msk_dir / fname))
        gt = map_gt_eval(raw_gt)
        hw = raw_gt.shape

        x448 = tf_448(img).unsqueeze(0)
        x448_np = x448.numpy()

        logits_cache = {}
        masks_cache = {}

        if "pytorch_448" in runtimes:
            t0 = time.perf_counter()
            with torch.no_grad():
                feat = backbone.forward_features(x448)["x_norm_patchtokens"]
                log_pt = decoder(feat, 16, 32).numpy()
            acc["pytorch_448"]["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
            logits_cache["pytorch_448"] = log_pt
            masks_cache["pytorch_448"] = _upsample_argmax(log_pt, hw)

        if "pytorch_672" in runtimes:
            x672 = tf_672(img).unsqueeze(0)
            t0 = time.perf_counter()
            with torch.no_grad():
                feat = backbone.forward_features(x672)["x_norm_patchtokens"]
                log_pt672 = decoder(feat, 24, 48).numpy()
            acc["pytorch_672"]["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
            masks_cache["pytorch_672"] = _upsample_argmax(log_pt672, hw)

        for ort_name, sess in ort_sessions.items():
            t0 = time.perf_counter()
            log_ort = sess.run(None, {"input": x448_np})[0]
            acc[ort_name]["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
            logits_cache[ort_name] = log_ort
            masks_cache[ort_name] = _upsample_argmax(log_ort, hw)

        for rt in runtimes:
            pred = masks_cache[rt]
            img_ious = []
            for c in VALID_CLASSES:
                inter = int(np.logical_and(pred == c, gt == c).sum())
                union = int(np.logical_or(pred == c, gt == c).sum())
                acc[rt]["inter"][c] += inter
                acc[rt]["union"][c] += union
                if union > 0:
                    img_ious.append(inter / union)
            if img_ious:
                acc[rt]["image_mious"].append(float(np.mean(img_ious) * 100.0))
            valid_mask = np.isin(gt, VALID_CLASSES)
            acc[rt]["correct_px"] += int(np.logical_and(pred == gt, valid_mask).sum())
            acc[rt]["total_px"] += int(valid_mask.sum())

        if "pytorch_448" in logits_cache and "onnx_fp32" in logits_cache:
            parity["onnx_fp32_vs_pytorch_448_mask_agree_pct"].append(
                float(np.mean(masks_cache["pytorch_448"] == masks_cache["onnx_fp32"]) * 100.0)
            )
            parity["onnx_fp32_vs_pytorch_448_max_abs_diff"].append(
                float(np.max(np.abs(logits_cache["pytorch_448"] - logits_cache["onnx_fp32"])))
            )

        if "onnx_fp32" in logits_cache and "onnx_int8" in logits_cache:
            parity["onnx_int8_vs_onnx_fp32_mask_agree_pct"].append(
                float(np.mean(masks_cache["onnx_fp32"] == masks_cache["onnx_int8"]) * 100.0)
            )
            parity["onnx_int8_vs_onnx_fp32_max_abs_diff"].append(
                float(np.max(np.abs(logits_cache["onnx_fp32"] - logits_cache["onnx_int8"])))
            )

        if idx % 25 == 0 or idx == len(files):
            elapsed = time.perf_counter() - t_start
            print(f"   [{idx}/{len(files)}] elapsed={elapsed:.1f}s")

    summary_runtimes = {}
    for rt in runtimes:
        d = acc[rt]
        per_class_iou = {}
        for c in VALID_CLASSES:
            u = d["union"][c]
            per_class_iou[CLASS_NAMES[c]] = round((d["inter"][c] / u) * 100.0, 2) if u > 0 else 0.0
        global_miou = float(np.mean(list(per_class_iou.values())))
        lats = np.array(d["latencies_ms"], dtype=np.float64)
        summary_runtimes[rt] = {
            "global_miou_pct": round(global_miou, 2),
            "mean_image_miou_pct": round(float(np.mean(d["image_mious"])), 2),
            "pixel_acc_pct": round(100.0 * d["correct_px"] / max(1, d["total_px"]), 2),
            "per_class_iou_pct": per_class_iou,
            "lat_mean_ms": round(float(np.mean(lats)), 1),
            "lat_p50_ms": round(float(np.median(lats)), 1),
            "lat_p95_ms": round(float(np.percentile(lats, 95)), 1),
            "fps_mean": round(1000.0 / float(np.mean(lats)), 2),
        }

    parity_summary = {}
    for k, vals in parity.items():
        if vals:
            parity_summary[k] = round(float(np.mean(vals)), 4)

    result = {
        "n_val_images": len(files),
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "runtimes": summary_runtimes,
        "parity": parity_summary,
    }

    try:
        from research_paper_hub.tracker import record_event

        record_event(
            event_type="val_evaluation",
            source_script="backend/evaluate.py",
            config={
                "mode": "val",
                "val_dir": val_dir.relative_to(REPO_ROOT).as_posix(),
                "runtimes": runtimes,
                "valid_classes": VALID_CLASSES,
            },
            metrics=result,
            notes=f"Full validation evaluation across {len(files)} images.",
        )
    except Exception as track_err:
        print(f"⚠️ Tracker hook skipped: {track_err}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Offroad Segmentation models.")
    parser.add_argument("--mode", choices=["folder", "val"], default="folder")
    parser.add_argument(
        "--pred-dir",
        default=str(BACKEND_DIR / "test_preds"),
    )
    parser.add_argument(
        "--gt-dir",
        default=str(REPO_ROOT / "dataset" / "ground_truth_masks"),
    )
    parser.add_argument(
        "--val-dir",
        default=str(REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset" / "val"),
    )
    parser.add_argument(
        "--runtimes",
        nargs="+",
        default=["pytorch_448", "onnx_fp32", "onnx_int8"],
        choices=["pytorch_448", "pytorch_672", "onnx_fp32", "onnx_int8"],
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on validation images for quick tests.")
    args = parser.parse_args()

    if args.mode == "folder":
        miou = calculate_miou(args.pred_dir, args.gt_dir)
        print(f"🏆 FINAL MODEL ACCURACY (mIoU): {miou:.2f}%")
        try:
            from research_paper_hub.tracker import record_event

            pred_count = (
                len([f for f in os.listdir(args.pred_dir) if f.endswith(".png")])
                if os.path.exists(args.pred_dir)
                else 0
            )
            record_event(
                event_type="evaluation",
                source_script="backend/evaluate.py",
                config={
                    "mode": "folder",
                    "pred_dir": args.pred_dir,
                    "gt_dir": args.gt_dir,
                    "valid_classes": VALID_CLASSES,
                },
                metrics={"mean_iou_pct": round(float(miou), 4), "num_pred_files": pred_count},
                notes="Automated log from backend/evaluate.py --mode folder",
            )
        except Exception as track_err:
            print(f"⚠️ Tracker hook skipped: {track_err}")
    else:
        res = evaluate_val_split(
            val_dir=Path(args.val_dir),
            weights_path=BACKEND_DIR / "weights" / "unet_model.pth",
            onnx_fp32_path=BACKEND_DIR / "weights" / "offroad_pipeline.onnx",
            onnx_int8_path=BACKEND_DIR / "weights" / "offroad_pipeline_int8.onnx",
            runtimes=args.runtimes,
            limit=args.limit,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
