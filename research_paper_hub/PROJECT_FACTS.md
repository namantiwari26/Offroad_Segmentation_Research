# PROJECT FACTS — Offroad_Segmentation_Research (Verified Repository Ground Truth)

> **Purpose:** Strictly factual, code- and disk-verified evidence base for the research paper:
> **"Hardware-Agnostic Edge AI: A Review of Adaptive Containerization for Vision Model Deployment Across Heterogeneous Edge Devices"**
>
> Everything below was directly inspected in workspace files or measured via non-destructive tool runs. Any external edge hardware or live Docker daemon metrics not yet run on this host are explicitly marked **UNMEASURED**.

---

## 1. Repository & Codebase Inventory

| Component | File Path | Status | Verified Implementation Details |
| :--- | :--- | :--- | :--- |
| Setup Smoke Script | `check_setup.py` | Implemented | Prints PyTorch version, `cuda` vs `cpu` device selection, and creates a `1x3x512x512` random tensor. |
| Training Script | `train_segmentation.py` | Implemented & Verified | Local dataset paths, `NEAREST` mask resizing, semantic mapping aligned with `backend/evaluate.py`, deterministic `--seed`, validation mIoU/pixel-acc loop, writes `train_stats/training_history.csv`, `training_summary.json`, and `unet_decoder_repro.pth`, plus `research_paper_hub` logging. |
| Decoder Definition | `backend/model.py` | Implemented | `UNetDecoder(in_channels, out_channels)` (`384 -> 256 -> 128 -> 64 -> 10`), **943,434** `float32` parameters. |
| FastAPI Adaptive Backend | `backend/main.py` | Implemented & Verified | FastAPI v4.1 (`uvicorn`, CORS `*`, static `/static`). Adaptive `RUNTIME_BACKEND=auto\|pytorch\|onnx_fp32\|onnx_int8` (ONNX modes run without PyTorch via PIL + NumPy + OpenCV). Exposes `GET /health`, `GET /runtime-info`, `POST /predict-image` (SHA-256 cache + `5x5` morph), `POST /predict-video` (`896x504`, `frame_skip=3`, bottom-half ROI centroid steering, `DIVX`). |
| ONNX Exporter | `backend/export_onnx.py` | Implemented & Verified | Pre-bakes DINOv2 `pos_embed` for `(224, 448)` to eliminate `<1.0`-scale `Cubic` `Resize` nodes; exports self-contained `offroad_pipeline.onnx` (`86.61 MB`, `opset=17`, `dynamo=False`) with immediate PyTorch parity check (`max_abs_diff=0.000086`, `100.0%` argmax). |
| INT8 Quantizer | `backend/quantize_model.py` | Implemented & Verified | `quantize_dynamic(..., weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"])` -> `offroad_pipeline_int8.onnx` (`25.97 MB`, `70.0%` compression). Verified to load and run cleanly on `CPUExecutionProvider`. |
| Evaluation Suite | `backend/evaluate.py` | Implemented & Verified | Supports `--mode folder` (backward-compatible `test_preds/`) and `--mode val` (full 317-image multi-runtime evaluation across `pytorch_448`, `pytorch_672`, `onnx_fp32`, `onnx_int8`), logging per-class IoU, global/mean-image mIoU, pixel accuracy, parity, and latency percentiles. |
| Edge Benchmark Runner | `backend/benchmark_edge.py` | Implemented & Verified | Benchmarks model load latency, RSS memory delta, mean/p50/p95 latency, FPS, disk footprint, and checks Docker CLI/daemon readiness. |
| Container Packaging | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `backend/requirements-edge.txt` | Built & Verified (`edge` variant) | Built `terrainvision-edge:onnx` (**871.96 MB** / `914,312,817 B`, `python:3.12-slim` + ONNX Runtime `1.32.0`, PyTorch-free). Tested live under `--cpus=2.0 --memory=2g` on Docker Engine `29.8.1` (`linux/x86_64`, `2.78 GB` WSL2 VM): `onnx_int8` ready in `5.49 s` (`204.96 MB` RSS, `151.6 MiB` cgroup, `0.00 ms` cached repeat); `onnx_fp32` ready in `8.14 s` (`295.64 MB` RSS, `242.3 MiB` cgroup, `0.01 ms` cached repeat). **Caveats:** initial BuildKit pull hit `auth.docker.io` x509 error (resolved by pre-pulling `python:3.12-slim` via Docker Engine); `DOCKER_BUILDKIT=0` + 3-stage `pip install` needed on this `2.78 GB` WSL2 / `5.89 GB` host (`0.50 GB` free RAM); Compose `edge-pytorch-fp32` (`mem_limit: 3g`) exceeds WSL2 `MemTotal` (`2.78 GB`). |
| Frontend UI | `frontend/src/App.jsx` | Verified (`lint` + `build` pass) | React `19.2.6` + Vite `8.0.12` + Tailwind CSS `4.3.1` + Lucide React `1.18.0`. Fixed unused `React` import in `App.jsx`; `npm run lint` (`0` errors) and `npm run build` (`4.93 s`, `dist/` bundle) both pass. |

---

## 2. Dataset Audit & Canonical Class Palette (`dataset/Offroad_Segmentation_Training_Dataset/`)
- **Splits:** `2,857` train pairs + `317` val pairs (`100%` `960x540` RGB PNG + `I;16` `uint16` PNG masks), `0` filename overlap. No `test/` split directory exists inside `Offroad_Segmentation_Training_Dataset/`; standalone reference `0000060.png` (`43.74%` mIoU via `evaluate.py --mode folder`) is outside `train/` and `val/`.
- **Raw IDs Across All 3,174 Masks:** `[100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]` (zero pixels have raw ID `0`).

### 2.1 Canonical 10-Class ID, Raw Mask ID, RGB/Hex Palette & Role Reference
Reconciled across `backend/main.py`, `backend/process_video.py`, `backend/evaluate.py`, `train_segmentation.py`, `frontend/src/App.jsx`, and `research_paper_hub/generate_figures.py`:

| Class ID | Canonical Label (`main.py` / `App.jsx` / `process_video.py`) | `evaluate.py` Short Name | Raw Dataset IDs (`uint16`) | RGB Tuple | Hex | Eval GT Status | Video Steering Role (`main.py`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | Sky | `Sky` | `10000` | `(135, 206, 235)` | `#87CEEB` | Evaluated (`VALID_CLASSES`) | Non-hazard |
| `1` | Ground/Dirt | `Ground/Dirt` | `7100` | `(139, 69, 19)` | `#8B4513` | Evaluated (`VALID_CLASSES`) | Non-hazard (drivable) |
| `2` | Vegetation | `Vegetation` | `100, 200, 300, 500, 600` | `(34, 139, 34)` | `#228B22` | Evaluated (`VALID_CLASSES`) | **Hazard** (`[2,3,4,5]`) |
| `3` | Severe Obstacles | `Severe Obstacles` | `700` | `(255, 0, 0)` | `#FF0000` | Evaluated (`VALID_CLASSES`) | **Hazard** (`[2,3,4,5]`) |
| `4` | Fixed Boulders | _(unmapped)_ | _(none)_ | `(128, 128, 128)` | `#808080` | Reserved (10-ch head) | **Hazard** (`[2,3,4,5]`) |
| `5` | Rocks / Rough Gravel | `Rocks/Gravel` | `800` | `(255, 255, 0)` | `#FFFF00` | Evaluated (`VALID_CLASSES`) | **Hazard** (`[2,3,4,5]`) |
| `6` | Debris / Loose Sand | `Debris/Sand` | `550` | `(255, 165, 0)` | `#FFA500` | Evaluated (`VALID_CLASSES`) | Non-hazard in ROI mask |
| `7` | Safe Main Driving Path | _(unmapped)_ | _(none)_ | `(255, 20, 147)` | `#FF1493` | Reserved (10-ch head) | Non-hazard |
| `8` | Unclassified / Shadows | _(unmapped)_ | _(none)_ | `(0, 0, 0)` | `#000000` | Reserved (10-ch head) | Non-hazard |
| `9` | Reserved Boundary | _(unmapped)_ | _(none)_ | `(255, 255, 255)` | `#FFFFFF` | Reserved (10-ch head) | Non-hazard |

---

## 3. Full 317-Image Validation Evaluation (`backend/evaluate.py --mode val`)
Evaluated on `AMD Ryzen 3 3250U with Radeon Graphics` (`X86_64`, `2` physical / `4` logical cores, `5.89 GB` RAM, CPU-only, `.venv` Python `3.14.0`, PyTorch `2.15.0+cpu`, ONNX Runtime `1.32.0`):

| Runtime (`448x224`) | Global mIoU | Mean Img mIoU | Pixel Acc | Mean Lat | P50 | P95 | FPS | Disk Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | `49.50%` | `44.41%` | `85.97%` | `1,069.0 ms` | `999.4 ms` | `1,294.4 ms` | `0.94` | `87.79 MB` (`84.19 + 3.60`) |
| **ONNX FP32** | `49.50%` | `44.41%` | `85.97%` | `890.8 ms` | `861.7 ms` | `1,092.3 ms` | `1.12` | `86.61 MB` |
| **ONNX INT8** | `48.88%` | `44.04%` | `85.83%` | `808.1 ms` | `772.8 ms` | `1,014.9 ms` | `1.24` | `25.97 MB` (`-70.0%`) |

- **317-Image Cross-Runtime Parity:**
  - ONNX FP32 vs PyTorch FP32: **`99.9999%`** pixel mask agreement (`0.0001` mean max-abs-logit diff).
  - ONNX INT8 vs ONNX FP32: **`97.7311%`** pixel mask agreement (`-0.62%` global mIoU delta, `-0.14%` pixel accuracy delta).
- **Per-Class IoU (PyTorch FP32 / ONNX FP32 -> ONNX INT8):**
  - `Sky`: `96.64%` -> `96.60%`
  - `Vegetation`: `73.93%` -> `73.49%`
  - `Ground/Dirt`: `62.97%` -> `62.88%`
  - `Rocks/Gravel`: `30.94%` -> `30.30%`
  - `Severe Obstacles`: `23.73%` -> `21.81%`
  - `Debris/Sand`: `8.76%` -> `8.20%`

---

## 4. Focused Reproducibility Training Run (`train_stats/`, `seed=42`)
2-epoch training/validation pass on `160` train / `50` val images (`448x224`, `batch_size=4`, `lr=5e-4`, `backend/weights/unet_model.pth` left untouched):
- **Epoch 1:** `train_loss=1.0308`, `val_loss=0.5294`, `val_global_miou_pct=39.68%`, `val_pixel_acc_pct=80.20%` (`252.3s`)
- **Epoch 2:** `train_loss=0.5892`, `val_loss=0.4332`, `val_global_miou_pct=43.13%`, `val_pixel_acc_pct=83.59%` (`269.9s`)

---

## 5. Remaining Unmeasured / Needed Items (Do Not Fabricate)
- **Warmed multi-run containerized latency & `full` (PyTorch) container build** — we measured container image size (`871.96 MB`), startup time, RSS/cgroup memory, and cold single-request latency (`3,520.38 ms` INT8 / `1,206.34 ms` FP32) for `terrainvision-edge:onnx`, while steady-state multi-run container vs. bare-metal latency and the `full` PyTorch container (`mem_limit: 3g`, exceeding this host's `2.78 GB` WSL2 VM) remain unmeasured.
- **External heterogeneous edge hardware benchmarks** (Jetson Orin/Nano CUDA/TensorRT EP, Raspberry Pi 4/5 ARM64, Intel OpenVINO/NPU).
- **End-to-end `/predict-video` temporal frame-skipping throughput & steering vector trajectory error** (plus browser codec compatibility: `main.py` currently writes `DIVX` `.mp4` rather than H.264/`mp4v` for HTML5 `<video>`).
- **Frontend runtime URL parameterization (`VITE_API_URL`) and live `/runtime-info` UI integration** (`frontend/src/App.jsx` still hardcodes `http://localhost:8000` and does not display `/runtime-info` yet).

---

## 6. Auto-Tracked Live Inventory & Benchmark Summary

<!-- AUTO-TRACKER:START -->
_Last auto-synced: `2026-12-02T23:04:35+05:30` | Total logged events: `23`_

### Auto-Synced Model Artifacts (`backend/weights/`)
| Artifact | Size | Last Modified |
| :--- | :--- | :--- |
| `backend/weights/offroad_pipeline.onnx` | 86.61 MB (90,817,911 B) | `2026-12-02T00:31:06+05:30` |
| `backend/weights/offroad_pipeline_int8.onnx` | 25.97 MB (27,230,070 B) | `2026-12-02T00:31:29+05:30` |
| `backend/weights/unet_model.pth` | 3.60 MB (3,779,317 B) | `2026-06-16T12:56:43+05:30` |

### Auto-Synced Dataset Split Counts
- `train/Color_Images`: **2857** | `train/Segmentation`: **2857**
- `val/Color_Images`: **317** | `val/Segmentation`: **317**

### Auto-Synced Latest Logged Runs (by `event_type`)
- **`container_check`** (`2026-12-02T21:59:03+05:30`, via `scratch/container_smoke.py`): `{"docker_daemon": {"server_version": "29.8.1", "os_type": "linux", "arch": "x86_64", "ncpu": 4, "mem_total_gb": 2.78}, "image": {"tag": "terrainvision-edge:onnx", "id": "sha256:b4a35a914fff", "size_bytes": 914312817, "size_mb": 871.96, "variant": "edge (PyT...`
- **`dataset_audit`** (`2026-12-02T01:06:04+05:30`, via `research_paper_hub/run_benchmark_smoke.py`): `{"train": {"count": 2857, "img_sizes": {"960x540": 2857}, "msk_sizes": {"960x540": 2857}, "pixel_counts": {"100": 52331525, "200": 87892776, "300": 279430843, "500": 16268713, "550": 65082995, "600": 41585811, "700": 1153995, "800": 17743187, "7100": 362120...`
- **`edge_benchmark`** (`2026-12-02T00:55:10+05:30`, via `backend/benchmark_edge.py`): `{"hardware": {"cpu_brand": "AMD Ryzen 3 3250U with Radeon Graphics", "arch": "X86_64", "physical_cores": 2, "logical_cores": 4, "ram_gb": 5.89}, "docker_status": {"docker_cli_installed": true, "docker_cli_version": "Docker version 29.8.1, build 4a63305", "d...`
- **`evaluation`** (`2026-12-02T00:09:22+05:30`, via `backend/evaluate.py`): `{"mean_iou_pct": 43.7406, "num_pred_files": 1}`
- **`figures_generated`** (`2026-12-02T23:04:35+05:30`, via `research_paper_hub/generate_figures.py`): `{"generated_figures": ["research_paper_hub/figures/fig1_system_architecture.png", "research_paper_hub/figures/fig2_dataset_overview.png", "research_paper_hub/figures/fig3_model_artifacts_and_smoke_benchmark.png", "research_paper_hub/figures/fig4_qualitative...`
- **`onnx_export`** (`2026-12-02T00:31:08+05:30`, via `backend/export_onnx.py`): `{"onnx_graph_bytes": 90817911, "onnx_external_data_bytes": 0, "total_mb": 86.6107, "parity_max_abs_diff": 8.6e-05, "parity_mean_abs_diff": 9e-06, "parity_argmax_agree_pct": 100.0}`
- **`onnx_quantization`** (`2026-12-02T00:31:32+05:30`, via `backend/quantize_model.py`): `{"fp32_total_mb": 86.6107, "int8_mb": 25.9686, "total_compression_pct": 70.02, "ort_load_verified": true, "parity_max_abs_diff": 2.8659, "parity_mean_abs_diff": 0.5177, "parity_argmax_agree_pct": 77.71}`
- **`smoke_benchmark`** (`2026-12-02T01:06:46+05:30`, via `research_paper_hub/run_benchmark_smoke.py`): `{"n_val_samples": 5, "pt448_mean_miou_pct": 43.42, "pt672_mean_miou_pct": 44.87, "pt448_mean_lat_ms": 1222.2, "pt672_mean_lat_ms": 3032.2, "pt448_fps": 0.82, "pt672_fps": 0.33, "onnx_fp32_mean_miou_pct": 43.42, "onnx_fp32_mean_lat_ms": 938.5, "onnx_fp32_fps...`
- **`training_run`** (`2026-12-02T01:04:44+05:30`, via `train_segmentation.py`): `{"best_val_global_miou_pct": 43.13, "final_epoch": {"epoch": 2, "train_loss": 0.5892, "val_loss": 0.4332, "val_global_miou_pct": 43.13, "val_pixel_acc_pct": 83.59, "epoch_sec": 269.9}, "saved_weights": "train_stats/unet_decoder_repro.pth"}`
- **`val_evaluation`** (`2026-12-02T00:53:19+05:30`, via `backend/evaluate.py`): `{"n_val_images": 317, "peak_rss_mb": 331.3, "runtimes": {"pytorch_448": {"global_miou_pct": 49.5, "mean_image_miou_pct": 44.41, "pixel_acc_pct": 85.97, "per_class_iou_pct": {"Sky": 96.64, "Ground/Dirt": 62.97, "Vegetation": 73.93, "Severe Obstacles": 23.73,...`

### Auto-Synced Generated Figures (`research_paper_hub/figures/`)
- `research_paper_hub/figures/fig1_system_architecture.png` (547.91 KB (561,064 B), `2026-12-02T23:04:24+05:30`)
- `research_paper_hub/figures/fig2_dataset_overview.png` (289.62 KB (296,568 B), `2026-12-02T23:04:26+05:30`)
- `research_paper_hub/figures/fig3_model_artifacts_and_smoke_benchmark.png` (224.10 KB (229,481 B), `2026-12-02T23:04:28+05:30`)
- `research_paper_hub/figures/fig4_qualitative_smoke_panel.png` (2.22 MB (2,324,824 B), `2026-12-02T23:04:34+05:30`)
- `research_paper_hub/figures/fig5_per_class_iou_full_val.png` (148.88 KB (152,448 B), `2026-12-02T23:04:35+05:30`)
<!-- AUTO-TRACKER:END -->
