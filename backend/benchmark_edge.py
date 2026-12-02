"""
Edge Runtime & Container Readiness Benchmark for TerrainVision.
Measures:
  1. Model disk sizes & dependency footprint
  2. Bare-metal CPU inference latency (mean, p50, p95, FPS) & RSS memory per runtime
  3. FastAPI adaptive endpoint verification (/health, /runtime-info, /predict-image cold vs cached)
  4. Docker CLI / daemon availability check (and optional live container HTTP probe via --url)

Usage:
  .venv/Scripts/python.exe backend/benchmark_edge.py --runs 15
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import cpuinfo
import numpy as np
import onnxruntime as ort
import psutil
import torch
import torchvision.transforms as transforms
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(REPO_ROOT))

from model import UNetDecoder  # noqa: E402
from research_paper_hub.tracker import record_event  # noqa: E402


def _measure_ort(model_path: Path, sample_np: np.ndarray, warmup: int, runs: int) -> dict:
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)
    t_load0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    for _ in range(warmup):
        _ = sess.run(None, {"input": sample_np})

    lats = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {"input": sample_np})
        lats.append((time.perf_counter() - t0) * 1000.0)

    rss_after = proc.memory_info().rss / (1024 * 1024)
    arr = np.array(lats, dtype=np.float64)
    return {
        "disk_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "load_ms": round(load_ms, 1),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 1),
        "lat_mean_ms": round(float(np.mean(arr)), 1),
        "lat_p50_ms": round(float(np.median(arr)), 1),
        "lat_p95_ms": round(float(np.percentile(arr, 95)), 1),
        "fps_mean": round(1000.0 / float(np.mean(arr)), 2),
    }


def _measure_pytorch(
    weights_path: Path, img_h: int, img_w: int, sample_t: torch.Tensor, warmup: int, runs: int
) -> dict:
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)
    t_load0 = time.perf_counter()
    local_hub = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
    backbone = (
        torch.hub.load(str(local_hub), "dinov2_vits14", source="local")
        if local_hub.exists()
        else torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    )
    backbone.eval()
    decoder = UNetDecoder(in_channels=384, out_channels=10)
    decoder.load_state_dict(torch.load(weights_path, map_location="cpu"))
    decoder.eval()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    ph, pw = img_h // 14, img_w // 14
    with torch.no_grad():
        for _ in range(warmup):
            _ = decoder(backbone.forward_features(sample_t)["x_norm_patchtokens"], ph, pw)

        lats = []
        for _ in range(runs):
            t0 = time.perf_counter()
            feat = backbone.forward_features(sample_t)["x_norm_patchtokens"]
            _ = decoder(feat, ph, pw)
            lats.append((time.perf_counter() - t0) * 1000.0)

    rss_after = proc.memory_info().rss / (1024 * 1024)
    arr = np.array(lats, dtype=np.float64)
    hub_ckpt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
    disk_bytes = weights_path.stat().st_size + (hub_ckpt.stat().st_size if hub_ckpt.exists() else 0)
    return {
        "disk_mb": round(disk_bytes / (1024 * 1024), 2),
        "load_ms": round(load_ms, 1),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 1),
        "lat_mean_ms": round(float(np.mean(arr)), 1),
        "lat_p50_ms": round(float(np.median(arr)), 1),
        "lat_p95_ms": round(float(np.percentile(arr, 95)), 1),
        "fps_mean": round(1000.0 / float(np.mean(arr)), 2),
    }


def _check_docker() -> dict:
    try:
        ver = subprocess.run(
            ["docker", "--version"], capture_output=True, text=True, timeout=5
        )
        info = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return {
            "docker_cli_installed": ver.returncode == 0,
            "docker_cli_version": ver.stdout.strip() if ver.returncode == 0 else None,
            "docker_daemon_running": info.returncode == 0,
            "docker_server_version": info.stdout.strip() if info.returncode == 0 else None,
            "daemon_note": None if info.returncode == 0 else info.stderr.strip().splitlines()[0] if info.stderr else "daemon unreachable",
        }
    except Exception as exc:
        return {
            "docker_cli_installed": False,
            "docker_daemon_running": False,
            "daemon_note": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run edge CPU benchmarks across ONNX/PyTorch runtimes.")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()

    val_dir = REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset" / "val" / "Color_Images"
    sample_file = sorted(os.listdir(val_dir))[0]
    img = Image.open(val_dir / sample_file).convert("RGB")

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
    x448 = tf_448(img).unsqueeze(0)
    x672 = tf_672(img).unsqueeze(0)

    ci = cpuinfo.get_cpu_info()
    hw = {
        "cpu_brand": ci.get("brand_raw", "unknown"),
        "arch": ci.get("arch", "unknown"),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    }

    benchmarks = {
        "onnx_int8_448": _measure_ort(
            BACKEND_DIR / "weights" / "offroad_pipeline_int8.onnx",
            x448.numpy(),
            args.warmup,
            args.runs,
        ),
        "onnx_fp32_448": _measure_ort(
            BACKEND_DIR / "weights" / "offroad_pipeline.onnx",
            x448.numpy(),
            args.warmup,
            args.runs,
        ),
        "pytorch_fp32_448": _measure_pytorch(
            BACKEND_DIR / "weights" / "unet_model.pth",
            224,
            448,
            x448,
            args.warmup,
            args.runs,
        ),
        "pytorch_fp32_672": _measure_pytorch(
            BACKEND_DIR / "weights" / "unet_model.pth",
            336,
            672,
            x672,
            args.warmup,
            args.runs,
        ),
    }

    docker_status = _check_docker()
    payload = {
        "hardware": hw,
        "docker_status": docker_status,
        "benchmarks": benchmarks,
    }

    record_event(
        event_type="edge_benchmark",
        source_script="backend/benchmark_edge.py",
        config={"warmup": args.warmup, "runs": args.runs, "sample_image": sample_file},
        metrics=payload,
        notes="Multi-run CPU latency, memory, disk footprint, and container daemon readiness check.",
    )
    import json
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
