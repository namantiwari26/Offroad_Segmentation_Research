"""
Segmentation Training Script: DINOv2 ViT-S/14 (Frozen) + U-Net Decoder
Aligned with backend/evaluate.py semantic mapping, NEAREST mask resizing,
local dataset paths, deterministic seeding, and automatic logging to
train_stats/ and research_paper_hub/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from model import UNetDecoder  # noqa: E402

VALID_CLASSES = [0, 1, 2, 3, 5, 6]
N_CLASSES = 10


def convert_mask(mask: Image.Image) -> Image.Image:
    """Map raw uint16 dataset mask IDs to semantic class IDs matching backend/evaluate.py."""
    arr = np.array(mask)
    gt = np.zeros_like(arr, dtype=np.uint8)
    gt[np.isin(arr, [100, 200, 300, 500, 600])] = 2  # Vegetation
    gt[arr == 7100] = 1                               # Ground / Dirt
    gt[arr == 10000] = 0                              # Sky
    gt[arr == 800] = 5                                # Rocks / Gravel
    gt[arr == 700] = 3                                # Severe Obstacles
    gt[arr == 550] = 6                                # Debris / Loose Sand
    return Image.fromarray(gt, mode="L")


class MaskDataset(Dataset):
    def __init__(self, data_dir: Path, img_h: int, img_w: int, max_samples: int | None = None):
        self.image_dir = data_dir / "Color_Images"
        self.masks_dir = data_dir / "Segmentation"
        self.data_ids = sorted(f for f in os.listdir(self.image_dir) if f.endswith(".png"))
        if max_samples is not None and max_samples > 0:
            self.data_ids = self.data_ids[:max_samples]

        self.img_transform = transforms.Compose(
            [
                transforms.Resize((img_h, img_w), interpolation=InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.mask_resize = transforms.Resize((img_h, img_w), interpolation=InterpolationMode.NEAREST)

    def __len__(self) -> int:
        return len(self.data_ids)

    def __getitem__(self, idx: int):
        data_id = self.data_ids[idx]
        img = Image.open(self.image_dir / data_id).convert("RGB")
        mask = convert_mask(Image.open(self.masks_dir / data_id))
        img_t = self.img_transform(img)
        mask_resized = self.mask_resize(mask)
        mask_t = torch.from_numpy(np.array(mask_resized, dtype=np.int64))
        return img_t, mask_t


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_backbone(device: torch.device) -> nn.Module:
    local_hub = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
    if local_hub.exists():
        backbone = torch.hub.load(str(local_hub), "dinov2_vits14", source="local").to(device)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DINOv2 + UNetDecoder with aligned labels.")
    parser.add_argument(
        "--dataset-root",
        default=str(REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--stats-dir", default=str(REPO_ROOT / "train_stats"))
    parser.add_argument(
        "--save-weights",
        default=str(REPO_ROOT / "train_stats" / "unet_decoder_repro.pth"),
    )
    parser.add_argument("--init-weights", default=None, help="Optional checkpoint for fine-tuning.")
    args = parser.parse_args()

    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = Path(args.dataset_root)
    stats_dir = Path(args.stats_dir)
    stats_dir.mkdir(parents=True, exist_ok=True)
    save_weights_path = Path(args.save_weights)
    save_weights_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = MaskDataset(ds_root / "train", args.height, args.width, args.max_train)
    val_ds = MaskDataset(ds_root / "val", args.height, args.width, args.max_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    print(f"🚀 Device: {device} | Train: {len(train_ds)} | Val: {len(val_ds)} | Res: {args.width}x{args.height}")
    backbone = _load_backbone(device)
    classifier = UNetDecoder(in_channels=384, out_channels=N_CLASSES).to(device)
    if args.init_weights and Path(args.init_weights).exists():
        classifier.load_state_dict(torch.load(args.init_weights, map_location=device))
        print(f"📥 Loaded init weights from: {args.init_weights}")

    optimizer = optim.Adam(classifier.parameters(), lr=args.lr)
    loss_fct = nn.CrossEntropyLoss()

    history = []
    best_miou = -1.0
    patch_h, patch_w = args.height // 14, args.width // 14

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        classifier.train()
        train_losses = []
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.no_grad():
                features = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = classifier(features, patch_h, patch_w)
            outputs = F.interpolate(logits, size=(args.height, args.width), mode="bilinear", align_corners=False)
            loss = loss_fct(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        classifier.eval()
        val_losses = []
        inter = {c: 0 for c in VALID_CLASSES}
        union = {c: 0 for c in VALID_CLASSES}
        correct_px = 0
        total_px = 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                imgs, labels = imgs.to(device), labels.to(device)
                features = backbone.forward_features(imgs)["x_norm_patchtokens"]
                logits = classifier(features, patch_h, patch_w)
                outputs = F.interpolate(
                    logits, size=(args.height, args.width), mode="bilinear", align_corners=False
                )
                vloss = loss_fct(outputs, labels)
                val_losses.append(float(vloss.item()))
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                gts = labels.cpu().numpy()
                for c in VALID_CLASSES:
                    inter[c] += int(np.logical_and(preds == c, gts == c).sum())
                    union[c] += int(np.logical_or(preds == c, gts == c).sum())
                valid_mask = np.isin(gts, VALID_CLASSES)
                correct_px += int(np.logical_and(preds == gts, valid_mask).sum())
                total_px += int(valid_mask.sum())

        val_miou = float(
            np.mean([inter[c] / union[c] * 100.0 for c in VALID_CLASSES if union[c] > 0])
        )
        val_px_acc = 100.0 * correct_px / max(1, total_px)
        epoch_sec = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_losses)), 4),
            "val_loss": round(float(np.mean(val_losses)), 4),
            "val_global_miou_pct": round(val_miou, 2),
            "val_pixel_acc_pct": round(val_px_acc, 2),
            "epoch_sec": round(epoch_sec, 1),
        }
        history.append(row)
        print(f"📈 Epoch {epoch}: {row}")

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(classifier.state_dict(), save_weights_path)

    csv_path = stats_dir / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary_payload = {
        "config": vars(args),
        "device": str(device),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "best_val_global_miou_pct": round(best_miou, 2),
        "history": history,
        "saved_weights": save_weights_path.relative_to(REPO_ROOT).as_posix(),
    }
    json_path = stats_dir / "training_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    try:
        from research_paper_hub.tracker import record_event

        record_event(
            event_type="training_run",
            source_script="train_segmentation.py",
            config={
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "resolution": f"{args.width}x{args.height}",
                "seed": args.seed,
                "n_train": len(train_ds),
                "n_val": len(val_ds),
                "init_weights": args.init_weights,
            },
            metrics={
                "best_val_global_miou_pct": round(best_miou, 2),
                "final_epoch": history[-1],
                "saved_weights": save_weights_path.relative_to(REPO_ROOT).as_posix(),
            },
            notes="Aligned label-map training/validation run with NEAREST mask resize and train_stats logging.",
        )
    except Exception as track_err:
        print(f"⚠️ Tracker hook skipped: {track_err}")


if __name__ == "__main__":
    main()
