# TerrainVision: Adaptive Hardware-Agnostic Offroad Semantic Segmentation

An end-to-end semantic segmentation and drivable-path estimation pipeline for unstructured offroad environments—built on a frozen **DINOv2 (`dinov2_vits14`, ViT-S/14)** Vision Transformer backbone coupled with a custom **U-Net Decoder (`UNetDecoder`, 943,434 parameters)**, **adaptive PyTorch / ONNX FP32 / ONNX INT8 runtime selection**, **SHA-256 temporal caching**, and **PyTorch-free containerized edge serving**.

> **Research Evidence Hub:** Verified metrics, audit logs, and publication figures for *"Hardware-Agnostic Edge AI: A Review of Adaptive Containerization for Vision Model Deployment Across Heterogeneous Edge Devices"* live in [research_paper_hub/](research_paper_hub/PROJECT_FACTS.md).

---

## Interactive Architecture Diagrams (Pan & Zoom in GitHub)

### 1. End-to-End Adaptive Edge Serving Architecture
```mermaid
flowchart LR
    UI["React 19 + Vite 8 Dashboard<br/>(frontend/src/App.jsx)<br/>VITE_API_URL"]
    API["Adaptive FastAPI v4.1<br/>(backend/main.py)<br/>/health · /runtime-info · /predict-image · /predict-video"]
    CACHE{"SHA-256 Frame Cache<br/>(last_image_hash)"}
    ROUTER{"RUNTIME_BACKEND<br/>auto | onnx_int8 | onnx_fp32 | pytorch"}

    I8["ONNX INT8 (25.97 MB)<br/>CPUExecutionProvider<br/>448x224 · 808.1 ms mean"]
    FP["ONNX FP32 (86.61 MB)<br/>CPUExecutionProvider<br/>448x224 · 890.8 ms mean"]
    PT["PyTorch FP32 (87.79 MB)<br/>DINOv2 + unet_model.pth<br/>672x336 API / 448x224"]

    POST["Post-Processing<br/>5x5 Morph Close+Open<br/>RGB Palette + ROI Centroid Steering"]
    DOCKER["Docker Edge Container<br/>terrainvision-edge:onnx (871.96 MB)<br/>python:3.12-slim · PyTorch-free"]

    UI -- "HTTPS / Multipart Upload" --> API
    API --> CACHE
    CACHE -- "Cache Hit (~0.01 ms)" --> POST
    CACHE -- "Cache Miss" --> ROUTER
    ROUTER -- "Default on CPU" --> I8
    ROUTER --> FP
    ROUTER --> PT
    I8 --> POST
    FP --> POST
    PT --> POST
    POST -- "Segmented PNG + X-Inference-Ms" --> UI
    API -. "Packaged in" .-> DOCKER
```

### 2. Model Portability & Quantization Pipeline (Problem -> Fix)
```mermaid
flowchart TD
    DINO["Frozen DINOv2 ViT-S/14<br/>(384-d patch tokens, 84.19 MB)"] --> DEC["UNetDecoder (backend/model.py)<br/>943,434 params (3.60 MB)"]
    DEC --> BAKE["Pre-Bake pos_embed for 224x448<br/>(backend/export_onnx.py)<br/>Eliminates <1.0-scale Cubic Resize"]
    BAKE --> ONNX["Self-Contained ONNX FP32<br/>offroad_pipeline.onnx (86.61 MB)<br/>99.9999% 317-val mask parity"]
    ONNX --> QUANT["Dynamic QUInt8 Quantization<br/>MatMul + Gemm (backend/quantize_model.py)"]
    QUANT --> INT8["Portable ONNX INT8<br/>offroad_pipeline_int8.onnx (25.97 MB)<br/>-70.0% size · 97.73% mask parity · 48.88% mIoU"]
```

---

## Problems Found & Engineering Solutions

| Original Issue Found During Audit | Root Cause | Verified Solution Applied |
| :--- | :--- | :--- |
| **ONNX INT8 crashed on startup** (`ScalesValidation 'Cubic' mode... in Resize`) | DINOv2 `interpolate_pos_encoding()` emitted a `<1.0`-scale `Cubic` `Resize` op that ONNX Runtime rejected after quantization | Pre-computed and baked the `224x448` positional embedding inside [backend/export_onnx.py](backend/export_onnx.py) (`dynamo=False`, `opset=17`), eliminating the `Resize` op completely |
| **Stale ONNX artifacts out of sync with PyTorch weights** (`3.37%` mIoU) | `offroad_pipeline.onnx` (`2026-06-15`) was exported from an older checkpoint using a different `value_map` than `unet_model.pth` (`2026-06-16`) | Re-exported directly from `unet_model.pth`, achieving **`99.9999%`** pixel mask agreement (`0.0001` max abs logit diff) across all 317 validation images |
| **Label mismatch & bilinear mask corruption in training script** | `train_segmentation.py` omitted raw ID `600` (`2.81%` of train pixels), used Colab paths, and resized masks with bilinear interpolation | Aligned `convert_mask()` in [train_segmentation.py](train_segmentation.py) with [backend/evaluate.py](backend/evaluate.py), switched mask resize to `InterpolationMode.NEAREST`, and logged runs to `train_stats/` |
| **Backend locked to PyTorch FP32 & frontend hardcoded to `localhost:8000`** | `backend/main.py` only loaded `torch.hub` + `.pth`; `frontend/src/App.jsx` hardcoded `http://localhost:8000` and had an unused `React` import | Added `RUNTIME_BACKEND=auto\|onnx_int8\|onnx_fp32\|pytorch` + `/health` + `/runtime-info` in [backend/main.py](backend/main.py); added `VITE_API_URL`, live status pill, and error banner in [frontend/src/App.jsx](frontend/src/App.jsx) |
| **BuildKit / WSL2 OOM & TLS pull errors during Docker build** | Single-`RUN` `pip install` overflowed the `2.78 GB` WSL2 VM (`unexpected EOF`), and `.gitignore` ignored `backend/weights/` | Split `edge` `pip install` into 3 cached `RUN` layers in [Dockerfile](Dockerfile), honored `${PORT:-8000}`, and un-ignored `backend/weights/offroad_pipeline_int8.onnx` (`25.97 MB`) for cloud deployment |

---

## Verified Benchmarks & Dataset Audit

### Dataset (`dataset/Offroad_Segmentation_Training_Dataset/`)
- **Train Split:** `2,857` RGB PNGs + `2,857` `uint16` masks (`100%` `960x540`)
- **Validation Split:** `317` RGB PNGs + `317` `uint16` masks (`100%` `960x540`), `0` filename overlap with train
- **Raw Mask IDs:** `[100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]`

### Canonical 10-Class Palette & Steering Mapping
| Model ID | Canonical Label | Raw Dataset IDs (`uint16`) | RGB | Hex | Evaluated in GT | Video Steering Role |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| `0` | Sky | `10000` | `(135, 206, 235)` | `#87CEEB` | Yes | Non-hazard |
| `1` | Ground/Dirt | `7100` | `(139, 69, 19)` | `#8B4513` | Yes | Non-hazard (drivable) |
| `2` | Vegetation | `100, 200, 300, 500, 600` | `(34, 139, 34)` | `#228B22` | Yes | **Hazard** (`[2,3,4,5]`) |
| `3` | Severe Obstacles | `700` | `(255, 0, 0)` | `#FF0000` | Yes | **Hazard** (`[2,3,4,5]`) |
| `4` | Fixed Boulders | _(reserved)_ | `(128, 128, 128)` | `#808080` | No | **Hazard** (`[2,3,4,5]`) |
| `5` | Rocks / Rough Gravel | `800` | `(255, 255, 0)` | `#FFFF00` | Yes | **Hazard** (`[2,3,4,5]`) |
| `6` | Debris / Loose Sand | `550` | `(255, 165, 0)` | `#FFA500` | Yes | Non-hazard in ROI |
| `7` | Safe Main Driving Path | _(reserved)_ | `(255, 20, 147)` | `#FF1493` | No | Non-hazard |
| `8` | Unclassified / Shadows | _(reserved)_ | `(0, 0, 0)` | `#000000` | No | Non-hazard |
| `9` | Reserved Boundary | _(reserved)_ | `(255, 255, 255)` | `#FFFFFF` | No | Non-hazard |

### Full 317-Image Validation Results (`AMD Ryzen 3 3250U`, 2C/4T, `5.89 GB` RAM, CPU-Only)
| Runtime (`448x224`) | Global mIoU | Mean Img mIoU | Pixel Acc | Mean Latency (P50 / P95) | FPS | Disk Footprint | Parity vs. Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PyTorch FP32** | `49.50%` | `44.41%` | `85.97%` | `1,069.0 ms` (`999.4 / 1,294.4`) | `0.94` | `87.79 MB` | Reference |
| **ONNX FP32** | `49.50%` | `44.41%` | `85.97%` | `890.8 ms` (`861.7 / 1,092.3`) | `1.12` | `86.61 MB` | `99.9999%` agree vs. PyTorch |
| **ONNX INT8** | `48.88%` | `44.04%` | `85.83%` | `808.1 ms` (`772.8 / 1,014.9`) | `1.24` | `25.97 MB` (`-70.0%`) | `97.7311%` agree vs. FP32 |

### Live Container Verification (`terrainvision-edge:onnx`, `871.96 MB`, `--cpus=2.0 --memory=2g`)
| Container Runtime | Startup to `/health` | Process RSS | Docker `stats` Mem | Cold Request | SHA-256 Cached Repeat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`onnx_int8`** | `5,486.9 ms` | `204.96 MB` | `151.6 MiB / 2 GiB` | `3,520.38 ms` | `0.00 ms` |
| **`onnx_fp32`** | `8,137.0 ms` | `295.64 MB` | `242.3 MiB / 2 GiB` | `1,206.34 ms` | `0.01 ms` |

<details>
<summary>View Generated Architecture, Dataset, Benchmark & Qualitative Figures</summary>

- [Figure 1: Adaptive Runtime & Containerized Edge Architecture](research_paper_hub/figures/fig1_system_architecture.png)
- [Figure 2: Full Dataset Pixel & Presence Audit](research_paper_hub/figures/fig2_dataset_overview.png)
- [Figure 3: Runtime Footprint, CPU Latency & Validation mIoU](research_paper_hub/figures/fig3_model_artifacts_and_smoke_benchmark.png)
- [Figure 4: Qualitative PyTorch vs. ONNX FP32 Segmentation Panel](research_paper_hub/figures/fig4_qualitative_smoke_panel.png)
- [Figure 5: Per-Class IoU Across All 317 Validation Images](research_paper_hub/figures/fig5_per_class_iou_full_val.png)

</details>

---

## Repository Structure

```text
Offroad_Segmentation_Research/
├── backend/
│   ├── main.py                  # FastAPI v4.1 adaptive server (ONNX INT8/FP32 + PyTorch)
│   ├── model.py                 # UNetDecoder (943,434 params)
│   ├── export_onnx.py           # Pre-baked pos_embed ONNX FP32 exporter + parity check
│   ├── quantize_model.py        # Dynamic QUInt8 quantizer + ORT verification
│   ├── evaluate.py              # Folder & full 317-val multi-runtime evaluator
│   ├── benchmark_edge.py        # CPU latency, RSS, disk footprint & Docker probe
│   ├── process_video.py         # Standalone temporal frame-skipping video script
│   ├── requirements.txt         # Full backend dependencies (PyTorch + ONNX)
│   ├── requirements-edge.txt    # Lightweight ONNX-only container dependencies
│   └── weights/                 # Tracks offroad_pipeline_int8.onnx (25.97 MB) for deploy
├── frontend/
│   ├── src/App.jsx              # React 19 + Tailwind v4 Bento dashboard (VITE_API_URL)
│   ├── .env.example             # Frontend API URL template
│   └── vercel.json              # Vercel SPA routing config
├── research_paper_hub/          # Automated paper evidence hub, tracker.py & figures/
├── train_segmentation.py        # Aligned local/Colab trainer logging to train_stats/
├── Dockerfile                   # Multi-variant edge/full image honoring ${PORT:-8000}
└── docker-compose.yml           # Local CPU/memory-constrained container profiles
```

---

## Local Setup & Execution

### 1. Backend + Research Tools (`.venv`)
```powershell
# From repository root (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt matplotlib

# Start adaptive FastAPI server (defaults to onnx_int8 when INT8 ONNX is present)
$env:RUNTIME_BACKEND="onnx_int8"
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend (`frontend/`)
```powershell
cd frontend
npm install
copy .env.example .env.local
npm run dev
```
Open `http://localhost:5173`. The navbar badge dynamically reads `/runtime-info` and displays the active backend and execution provider.

### 3. Local Docker Edge Container
```powershell
# Pre-pull slim Python base if BuildKit encounters proxy CA issues, then build:
docker pull python:3.12-slim
$env:DOCKER_BUILDKIT=0
docker build --pull=false --build-arg RUNTIME_VARIANT=edge -t terrainvision-edge:onnx .

# Run ONNX INT8 container (2 vCPU, 2 GB RAM limit)
docker run -d --name terrainvision-edge -p 8000:8000 --cpus=2.0 --memory=2g -e RUNTIME_BACKEND=onnx_int8 terrainvision-edge:onnx
```

### 4. Re-Export, Quantize, Evaluate & Benchmark
```powershell
# Re-export ONNX FP32 & quantize INT8 (requires backend/weights/unet_model.pth)
python backend\export_onnx.py
python backend\quantize_model.py

# Full 317-image validation benchmark (auto-logs to research_paper_hub/)
python backend\evaluate.py --mode val --runtimes pytorch_448 onnx_fp32 onnx_int8

# Regenerate all 5 figures
python research_paper_hub\generate_figures.py
```

---

## Live Deployment & Free Cloud Guide (Frontend + Backend Connected)

- **Live Frontend UI (Hugging Face Static Space):** [https://namantiwari2603-terrainvision.static.hf.space](https://namantiwari2603-terrainvision.static.hf.space) ([Space page](https://huggingface.co/spaces/NamanTiwari2603/terrainvision))
- **Live Inference Backend (Render Free Docker Web Service):** [https://terrainvision-api.onrender.com](https://terrainvision-api.onrender.com) ([`/health`](https://terrainvision-api.onrender.com/health) · [`/runtime-info`](https://terrainvision-api.onrender.com/runtime-info) · [`/docs`](https://terrainvision-api.onrender.com/docs))

Because [backend/weights/offroad_pipeline_int8.onnx](backend/weights/offroad_pipeline_int8.onnx) (**25.97 MB**) is tracked in Git and [Dockerfile](Dockerfile) runs **PyTorch-free** on `${PORT:-8000}` using **`140.27 MB` RSS** on Render (`27%` of Render's `512 MB` free tier), the entire stack runs for **$0/month**:

### Step A: Deploy Backend (Free Docker Web Service via `render.yaml`)
1. Go to [Render](https://render.com) -> **New +** -> **Blueprint** (or **Web Service** -> Docker) and connect `namantiwari26/Offroad_Segmentation_Research` (`master` branch).
2. Render automatically detects [render.yaml](render.yaml) (`plan: free`, `512 MB RAM`, `healthCheckPath: /health`, `RUNTIME_BACKEND: onnx_int8`) and builds [Dockerfile](Dockerfile).
3. Verify `/health` returns:
   ```json
   {"status":"ok","runtime_backend":"onnx_int8","provider":"CPUExecutionProvider"}
   ```
*(Note: Hugging Face Static Spaces are free for everyone, whereas Hugging Face Docker/Gradio `cpu-basic` Spaces currently require an HF PRO subscription — so Render Free Docker is the zero-cost backend host.)*

### Step B: Deploy Frontend (Free on Hugging Face Static Space or Vercel)
- **Hugging Face Static Space:** Built with `VITE_API_URL=https://terrainvision-api.onrender.com` and hosted at [https://namantiwari2603-terrainvision.static.hf.space](https://namantiwari2603-terrainvision.static.hf.space).
- **Or Deploy on Vercel (`*.vercel.app`):** Import `namantiwari26/Offroad_Segmentation_Research` in **Vercel** (`Root Directory: frontend`, `Framework Preset: Vite`), set `VITE_API_URL=https://terrainvision-api.onrender.com`, and deploy ([frontend/vercel.json](frontend/vercel.json) handles SPA routing).
