# CLAUDE HANDOFF BRIEF — Evidence & Artifact Summary

Use this file as the **single factual ground-truth brief** when drafting or revising sections of the paper:
**"Hardware-Agnostic Edge AI: A Review of Adaptive Containerization for Vision Model Deployment Across Heterogeneous Edge Devices"**

## Strict Evidence Rules for Paper Drafting
1. Only cite numbers, file paths, architectures, and benchmarks listed below or in `research_paper_hub/PROJECT_FACTS.md` / `research_paper_hub/latest_summary.json`.
2. Explicitly separate **Verified Bare-Metal Host Measurements (x86_64 CPU)** and **Verified `edge` Container Runs (`terrainvision-edge:onnx` on WSL2)** from **Unmeasured Items** (`full` PyTorch container build exceeding the `2.78 GB` WSL2 VM limit, warmed multi-run container vs. bare-metal latency, and external ARM64/Jetson hardware runs).

## Verified Key Findings (Ready for Paper Tables & Text)
- **Model & Dataset:** Frozen `dinov2_vits14` (`384`-d patch tokens, `84.19 MB`) + `UNetDecoder` (`943,434` params, `3.60 MB` `unet_model.pth`). Dataset: `2,857` train + `317` val (`960x540`, `0` overlap, 10 raw `uint16` IDs `[100..10000]`).
- **Portability Fix (ONNX + INT8):** Pre-baking DINOv2 `pos_embed` in `backend/export_onnx.py` removed `<1.0`-scale `Cubic` `Resize` ops that previously broke INT8 `InferenceSession` initialization in ONNX Runtime. Dynamic `QUInt8` quantization on `["MatMul", "Gemm"]` in `backend/quantize_model.py` yields a `25.97 MB` self-contained model (`70.0%` smaller than `86.61 MB` FP32 ONNX).
- **Full 317-Image Validation Benchmark (AMD Ryzen 3 3250U, 2C/4T, 5.89 GB RAM, `448x224`):**
  - `PyTorch FP32`: `49.50%` global mIoU (`44.41%` mean-img mIoU, `85.97%` px acc), `1,069.0 ms` mean (`0.94 FPS`), `87.79 MB` disk.
  - `ONNX FP32`: `49.50%` global mIoU (`44.41%` mean-img mIoU, `85.97%` px acc), `890.8 ms` mean (`1.12 FPS`), `99.9999%` mask agreement vs PyTorch, `86.61 MB` disk.
  - `ONNX INT8`: `48.88%` global mIoU (`44.04%` mean-img mIoU, `85.83%` px acc), `808.1 ms` mean (`1.24 FPS`, `-24.4%` latency vs PyTorch), `97.7311%` mask agreement vs ONNX FP32, `25.97 MB` disk (`-70.0%`).
- **Focused Reproducibility Run (`train_stats/`, `160` train / `50` val, `seed=42`):** Epoch 1 `val_global_miou=39.68%` (`val_loss=0.5294`) -> Epoch 2 `val_global_miou=43.13%` (`val_loss=0.4332`).
- **Adaptive Serving & Verified Containerization:** `backend/main.py` v4.1 supports `RUNTIME_BACKEND=auto|pytorch|onnx_fp32|onnx_int8` (PyTorch-free in ONNX modes) + `/health` & `/runtime-info` (verified live over HTTP across all 3 modes: `onnx_int8` `842.46 ms` cold / `0.01 ms` cached, `onnx_fp32` `807.56 ms` / `0.01 ms`, `pytorch` `672x336` `2,313.84 ms` / `0.01 ms`). Built `terrainvision-edge:onnx` (**871.96 MB**, `python:3.12-slim` + ONNX Runtime `1.32.0`) on Docker Engine `29.8.1` (`2.78 GB` WSL2 VM) and verified live containers under `--cpus=2.0 --memory=2g`: `onnx_int8` (`5.49 s` ready, `204.96 MB` RSS, `151.6 MiB` cgroup) vs `onnx_fp32` (`8.14 s` ready, `295.64 MB` RSS, `242.3 MiB` cgroup). `frontend/` ESLint (`0` errors) and Vite production build (`4.93 s`) both pass.
- **Observed Windows/Edge Caveats (Honest Limitations):** BuildKit hit an `auth.docker.io` x509 error until `python:3.12-slim` was pre-pulled; single-RUN `pip install` hit WSL2 daemon EOF under `0.50 GB` free host RAM until staged into 3 `RUN` layers with `DOCKER_BUILDKIT=0`; `edge-pytorch-fp32` (`mem_limit: 3g`) exceeds the host's `2.78 GB` WSL2 VM limit; external ARM64/Jetson benchmarks, warmed multi-run container vs. bare-metal latency comparisons, and browser-native H.264 video encoding (`DIVX` currently used) remain open work.

## Canonical Class ID, Label & Color Reference Table
| ID | Canonical Label | `evaluate.py` Name | Raw Dataset IDs | RGB | Hex | GT Eval | Steering Role |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | Sky | `Sky` | `10000` | `(135,206,235)` | `#87CEEB` | Active | Non-hazard |
| `1` | Ground/Dirt | `Ground/Dirt` | `7100` | `(139,69,19)` | `#8B4513` | Active | Non-hazard |
| `2` | Vegetation | `Vegetation` | `100,200,300,500,600` | `(34,139,34)` | `#228B22` | Active | Hazard |
| `3` | Severe Obstacles | `Severe Obstacles` | `700` | `(255,0,0)` | `#FF0000` | Active | Hazard |
| `4` | Fixed Boulders | _(unmapped)_ | _(none)_ | `(128,128,128)` | `#808080` | Reserved | Hazard |
| `5` | Rocks / Rough Gravel | `Rocks/Gravel` | `800` | `(255,255,0)` | `#FFFF00` | Active | Hazard |
| `6` | Debris / Loose Sand | `Debris/Sand` | `550` | `(255,165,0)` | `#FFA500` | Active | Non-hazard |
| `7` | Safe Main Driving Path | _(unmapped)_ | _(none)_ | `(255,20,147)` | `#FF1493` | Reserved | Non-hazard |
| `8` | Unclassified / Shadows | _(unmapped)_ | _(none)_ | `(0,0,0)` | `#000000` | Reserved | Non-hazard |
| `9` | Reserved Boundary | _(unmapped)_ | _(none)_ | `(255,255,255)` | `#FFFFFF` | Reserved | Non-hazard |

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
