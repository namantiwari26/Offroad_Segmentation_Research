# TerrainVision: Offroad Semantic Segmentation System

An advanced End-to-End (E2E) computer vision pipeline designed for unstructured offroad environments. This project leverages a powerful Vision Transformer backbone (**DINOv2**) coupled with a custom **U-Net Decoder** to deliver high-precision terrain classification (Sky, Ground, Vegetation, Obstacles, Rocks, etc.). Optimized for resource-constrained edge tracking and testing environments.

---

## 🚀 Key Features

* **Premium Bento Box UI:** A modern, minimalist dashboard built with React and Tailwind CSS, featuring subtle animations and precise telemetry mapping.
* **DINOv2 + U-Net Hybrid Architecture:** Deep feature representation capable of identifying complex offroad textures that traditional shallow CNNs miss.
* **Engineered Optimization Nodes:** Includes ONNX Graph Compilation and INT8 Dynamic Quantization frameworks for analyzing performance benchmarks on standard CPUs.
* **Temporal Mask Control:** Built-in caching logic to prevent redundant backbone compute on consecutive static test frames.

---

## 🛠️ Project Architecture & Tech Stack

* **Frontend:** React (Vite), Tailwind CSS, Lucide Icons
* **Backend:** FastAPI (Uvicorn), PyTorch, ONNX Runtime, OpenCV
* **Model Core:** Facebook Research DINOv2 (ViT-S/14) + Custom Decoder

---

## 📦 Local Installation & Setup

### 1. Backend Setup (FastAPI)
```bash
# Navigate to backend directory
cd backend

# Activate your virtual environment (Windows)
venv\Scripts\activate

# Run the local development server
uvicorn main:app --reload

The API server will spin up on http://localhost:8000.

2. Frontend Setup (React)

# Open a new terminal window and navigate to frontend directory
cd frontend

# Install UI dependencies
npm install

# Run the local Vite dev server
npm run dev

The dashboard will be active on http://localhost:5173.

📊 Pipeline Optimization Workflow
During research phases, the architecture explores the following execution channels to optimize heavy vision transformer floating-point math:

Vanilla PyTorch Node: High-precision feature generation.

ONNX Engine Tracing: Compiling graph structures specifically for target OS instruction sets.

INT8 Quantization: Compressing model layers to standard 8-bit integer structures for accelerated CPU calculation matrices.

⏳ Future Milestones
[ ] Full integration of the Offline Video Inference Engine (/predict-video) utilizing temporal frame-skipping optimizations.

