"""
Generate publication-quality architecture diagrams and empirical charts in
`research_paper_hub/figures/` strictly from verified repository facts and
`research_paper_hub/latest_summary.json`.

Run with the workspace virtual environment (`.venv`):
  .venv/Scripts/python.exe research_paper_hub/generate_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HUB_DIR = Path(__file__).resolve().parent
REPO_ROOT = HUB_DIR.parent
FIGURES_DIR = HUB_DIR / "figures"
SUMMARY_PATH = HUB_DIR / "latest_summary.json"
SCRATCH_VIS_PATH = Path(
    r"C:\Users\jai shri ram\.gemini\antigravity\brain\18310be2-5a30-4fe0-876f-7232ceb16716\scratch\smoke_vis.npz"
)

sys.path.insert(0, str(REPO_ROOT))
from research_paper_hub.tracker import record_event  # noqa: E402


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    }
)


def _draw_box(ax, x, y, w, h, title, body, edge, fill, ls="-", title_color="#0f172a"):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.8,
        linestyle=ls,
        edgecolor=edge,
        facecolor=fill,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.015,
        y + h - 0.028,
        title,
        fontsize=9.5,
        fontweight="bold",
        color=title_color,
        va="top",
        ha="left",
    )
    ax.text(
        x + 0.015,
        y + h - 0.062,
        body,
        fontsize=7.8,
        color="#334155",
        va="top",
        ha="left",
        linespacing=1.35,
    )


def _arrow(ax, x1, y1, x2, y2, color="#475569", ls="-", label=""):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=1.6, ls=ls),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my + 0.015,
            label,
            fontsize=7.3,
            color=color,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.88),
        )


def make_fig1_architecture(summary: dict) -> Path:
    latest = summary.get("latest_by_type", {})
    val_ev = latest.get("val_evaluation", {}).get("metrics", {})
    pt_miou = val_ev.get("runtimes", {}).get("pytorch_448", {}).get("mean_image_miou_pct")
    ox_fp_miou = val_ev.get("runtimes", {}).get("onnx_fp32", {}).get("mean_image_miou_pct")
    ox_i8_miou = val_ev.get("runtimes", {}).get("onnx_int8", {}).get("mean_image_miou_pct")
    n_val = val_ev.get("n_val_images", 317)

    fig, ax = plt.subplots(figsize=(14.5, 8.8), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.02,
        0.975,
        "TerrainVision Adaptive Runtime & Containerized Edge Architecture",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.02,
        0.945,
        "Strictly grounded in verified repo files (solid = implemented & verified; dashed amber = unmeasured external edge targets)",
        fontsize=9.0,
        color="#475569",
    )

    legend_items = [
        mpatches.Patch(facecolor="#eff6ff", edgecolor="#2563eb", lw=1.6, label="Implemented & Verified in Repo"),
        mpatches.Patch(facecolor="#ecfdf5", edgecolor="#059669", lw=1.6, label="Containerized & Verified (Docker)"),
        mpatches.Patch(facecolor="#fffbeb", edgecolor="#d97706", lw=1.6, ls="--", label="Target Hardware (Unmeasured on Device)"),
    ]
    ax.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(0.015, 0.93), frameon=True, fontsize=8.4, ncol=3)

    # Row 1: Client UI & Adaptive FastAPI Core
    _draw_box(
        ax,
        0.02,
        0.63,
        0.23,
        0.22,
        "Frontend UI (frontend/src/App.jsx)",
        "• React 19 + Vite 8 + Tailwind v4\n"
        "• Hardcoded http://localhost:8000\n"
        "• Image & Video upload tabs\n"
        "• Mask opacity slider (0–100%)\n"
        "• Client round-trip latency / FPS",
        edge="#2563eb",
        fill="#eff6ff",
    )

    _draw_box(
        ax,
        0.30,
        0.63,
        0.31,
        0.22,
        "Adaptive FastAPI Server (backend/main.py)",
        "• RUNTIME_BACKEND=auto|pytorch|onnx_fp32|onnx_int8\n"
        "• GET /health & GET /runtime-info telemetry\n"
        "• POST /predict-image (SHA-256 cache, 5x5 morph)\n"
        "• POST /predict-video (896x504, frame_skip=3,\n"
        "  bottom-half ROI centroid steering, DIVX MP4)",
        edge="#2563eb",
        fill="#eff6ff",
    )

    pt_line = f"• PyTorch FP32 ({n_val}-val mIoU: {pt_miou:.2f}%)" if pt_miou else "• PyTorch FP32 (unet_model.pth: 3.60 MB)"
    _draw_box(
        ax,
        0.66,
        0.63,
        0.32,
        0.22,
        "Vision Model Core (PyTorch FP32)",
        "• Backbone: dinov2_vits14 (ViT-S/14, frozen,\n"
        "  384-d patch tokens, 84.19 MB cached)\n"
        "• Decoder: UNetDecoder (backend/model.py)\n"
        "  943,434 params | unet_model.pth (3.60 MB)\n"
        f"{pt_line}",
        edge="#2563eb",
        fill="#eff6ff",
    )

    _arrow(ax, 0.25, 0.74, 0.30, 0.74, color="#2563eb", label="HTTP")
    _arrow(ax, 0.61, 0.74, 0.66, 0.74, color="#2563eb", label="Torch")

    # Row 2: Dataset, Verified ONNX FP32, Verified ONNX INT8
    _draw_box(
        ax,
        0.02,
        0.34,
        0.27,
        0.21,
        "Dataset & Eval (dataset/, evaluate.py)",
        "• Train: 2,857 | Val: 317 (960x540 PNG)\n"
        "• 10 raw uint16 IDs [100..10000]\n"
        "• evaluate.py --mode val: full 317-val\n"
        "  eval across PyTorch, ONNX FP32 & INT8\n"
        "• Auto-logged to research_paper_hub/",
        edge="#2563eb",
        fill="#eff6ff",
    )

    ox_fp_line = f"• {n_val}-val mIoU: {ox_fp_miou:.2f}% (100% mask parity)" if ox_fp_miou else "• Verified 100.0% argmax parity vs PyTorch"
    _draw_box(
        ax,
        0.34,
        0.34,
        0.30,
        0.21,
        "ONNX FP32 Export (export_onnx.py)",
        "• Baked pos_embed -> zero Cubic Resize ops\n"
        "• Self-contained offroad_pipeline.onnx (86.61 MB)\n"
        "• Input [B, 3, 224, 448] -> [B, 10, 64, 128]\n"
        f"{ox_fp_line}\n"
        "• Runs on CPUExecutionProvider w/o PyTorch",
        edge="#2563eb",
        fill="#eff6ff",
    )

    ox_i8_line = f"• {n_val}-val mIoU: {ox_i8_miou:.2f}%" if ox_i8_miou else "• Verified ORT CPUExecutionProvider load"
    _draw_box(
        ax,
        0.69,
        0.34,
        0.29,
        0.21,
        "ONNX INT8 Quant (quantize_model.py)",
        "• Dynamic QUInt8 on ['MatMul', 'Gemm']\n"
        "• offroad_pipeline_int8.onnx (25.97 MB)\n"
        "• 70.0% size reduction vs FP32 ONNX\n"
        f"{ox_i8_line}\n"
        "• Zero Cubic Resize init errors",
        edge="#2563eb",
        fill="#eff6ff",
    )

    _arrow(ax, 0.29, 0.445, 0.34, 0.445, color="#2563eb", label="eval")
    _arrow(ax, 0.64, 0.445, 0.69, 0.445, color="#2563eb", label="QUInt8")
    _arrow(ax, 0.78, 0.63, 0.52, 0.55, color="#2563eb", label="export (opset 17)")

    # Row 3: Adaptive Containerization & Target Heterogeneous Edge Hardware
    _draw_box(
        ax,
        0.02,
        0.015,
        0.33,
        0.265,
        "Containerized Edge Runtime (Docker)",
        "• terrainvision-edge:onnx (871.96 MB, PyTorch-free\n"
        "  python:3.12-slim + ORT 1.32.0 + FastAPI + weights)\n"
        "• Live (--cpus=2.0 --memory=2g, 2.78 GB WSL2 VM):\n"
        "  INT8: 204.96 MB RSS | 5,486.9 ms startup |\n"
        "    3,520.38 ms cold / 0.00 ms SHA-256 cached\n"
        "  FP32: 295.64 MB RSS | 8,137.0 ms startup |\n"
        "    1,206.34 ms cold / 0.01 ms SHA-256 cached\n"
        "• edge-pytorch-fp32 (3g) not built on 2.78 GB VM",
        edge="#059669",
        fill="#ecfdf5",
        title_color="#065f46",
    )

    _draw_box(
        ax,
        0.38,
        0.015,
        0.29,
        0.265,
        "Measured Edge Baseline (Host CPU)",
        "• Host: AMD Ryzen 3 3250U (2C/4T, 5.89 GB)\n"
        "• Benchmarked bare-metal via benchmark_edge.py\n"
        "• Tracks mean / p50 / p95 ms, FPS, RSS MB,\n"
        "  and disk footprint across all 3 runtimes\n"
        "• Logged to metrics_log.jsonl",
        edge="#2563eb",
        fill="#eff6ff",
    )

    _draw_box(
        ax,
        0.70,
        0.015,
        0.28,
        0.265,
        "UNMEASURED: External Edge Devices",
        "• Target ARM64 / CUDA edge nodes:\n"
        "  Jetson Orin/Nano (TensorRT/CUDA EP),\n"
        "  Raspberry Pi 4/5 (ARM64 CPU), Edge IPC\n"
        "• Warmed multi-run container vs. bare-metal\n"
        "  latency & 3g PyTorch image unmeasured",
        edge="#d97706",
        fill="#fffbeb",
        ls="--",
        title_color="#92400e",
    )

    _arrow(ax, 0.45, 0.63, 0.18, 0.28, color="#059669")
    ax.text(
        0.39,
        0.58,
        "packaged in",
        fontsize=7.3,
        color="#059669",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.9),
    )
    _arrow(ax, 0.35, 0.15, 0.38, 0.15, color="#059669")
    _arrow(ax, 0.67, 0.15, 0.70, 0.15, color="#d97706", ls="--")

    out_path = FIGURES_DIR / "fig1_system_architecture.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return out_path


def make_fig2_dataset_overview(ds_stats: dict) -> Path:
    raw_ids = ["10000", "7100", "300", "200", "550", "100", "600", "800", "500", "700"]
    labels = [
        "10000 -> 0: Sky",
        "7100 -> 1: Ground/Dirt",
        "300 -> 2: Vegetation",
        "200 -> 2: Vegetation",
        "550 -> 6: Debris/Loose Sand",
        "100 -> 2: Vegetation",
        "600 -> 2: Vegetation*",
        "800 -> 5: Rocks/Rough Gravel",
        "500 -> 2: Vegetation",
        "700 -> 3: Severe Obstacles",
    ]

    tr_tot = sum(ds_stats["train"]["pixel_counts"].values())
    va_tot = sum(ds_stats["val"]["pixel_counts"].values())
    tr_pix_pct = [100.0 * ds_stats["train"]["pixel_counts"][k] / tr_tot for k in raw_ids]
    va_pix_pct = [100.0 * ds_stats["val"]["pixel_counts"][k] / va_tot for k in raw_ids]

    tr_pres_pct = [100.0 * ds_stats["train"]["image_presence"][k] / ds_stats["train"]["count"] for k in raw_ids]
    va_pres_pct = [100.0 * ds_stats["val"]["image_presence"][k] / ds_stats["val"]["count"] for k in raw_ids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=220, sharey=True)
    y = np.arange(len(raw_ids))
    h = 0.36

    ax1.barh(y - h / 2, tr_pix_pct, height=h, color="#2563eb", label=f"Train (n={ds_stats['train']['count']:,})")
    ax1.barh(y + h / 2, va_pix_pct, height=h, color="#0ea5e9", label=f"Val (n={ds_stats['val']['count']:,})")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of Total Pixels (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Pixel Class Distribution (All 960x540 Masks)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.set_xlim(0, 44)
    for idx, (tv, vv) in enumerate(zip(tr_pix_pct, va_pix_pct)):
        ax1.text(tv + 0.5, idx - h / 2, f"{tv:.2f}%", va="center", fontsize=7.5, color="#1e3a8a")
        ax1.text(vv + 0.5, idx + h / 2, f"{vv:.2f}%", va="center", fontsize=7.5, color="#0369a1")
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.barh(y - h / 2, tr_pres_pct, height=h, color="#059669", label="Train Image Presence")
    ax2.barh(y + h / 2, va_pres_pct, height=h, color="#34d399", label="Val Image Presence")
    ax2.set_xlabel("Images Containing Class (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Per-Image Class Presence Rate", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.6)
    ax2.set_xlim(0, 114)
    for idx, (tv, vv) in enumerate(zip(tr_pres_pct, va_pres_pct)):
        ax2.text(tv + 1.0, idx - h / 2, f"{tv:.1f}%", va="center", fontsize=7.5, color="#065f46")
        ax2.text(vv + 1.0, idx + h / 2, f"{vv:.1f}%", va="center", fontsize=7.5, color="#047857")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Offroad_Segmentation_Training_Dataset Audit: 2,857 Train + 317 Val Masks (0 Overlap)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "*Raw IDs [100, 200, 300, 500, 600] all map to class 2 (Vegetation) in backend/evaluate.py and updated train_segmentation.py (legacy Colab draft omitted 600).",
        ha="center",
        fontsize=8.2,
        color="#64748b",
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig2_dataset_overview.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return out_path


def make_fig3_benchmark(summary: dict) -> Path:
    latest = summary["latest_by_type"]
    val_ev = latest.get("val_evaluation", {}).get("metrics")
    edge_ev = latest.get("edge_benchmark", {}).get("metrics")
    weights = {w["name"]: w["mb"] for w in summary["workspace_inventory"]["weights"]}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=220)

    # Panel 1: Disk footprint
    art_names = [
        "PyTorch FP32\n(DINOv2 + UNet)",
        "ONNX FP32\n(self-contained)",
        "ONNX INT8\n(MatMul+Gemm)",
    ]
    art_sizes = [
        84.19 + weights.get("unet_model.pth", 3.60),
        weights.get("offroad_pipeline.onnx", 86.61),
        weights.get("offroad_pipeline_int8.onnx", 25.97),
    ]
    bars1 = ax1.bar(art_names, art_sizes, color=["#2563eb", "#0ea5e9", "#059669"], width=0.55)
    ax1.set_ylabel("Model Footprint (MB)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Model Artifact Sizes on Disk", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.tick_params(axis="x", labelsize=8)
    for b, val in zip(bars1, art_sizes):
        ax1.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.2f} MB", ha="center", fontsize=8.5, fontweight="bold")

    # Panel 2: Latency
    if edge_ev:
        b = edge_ev["benchmarks"]
        lat_names = ["ONNX INT8\n(448x224)", "ONNX FP32\n(448x224)", "PyTorch FP32\n(448x224)", "PyTorch FP32\n(672x336)"]
        lat_vals = [
            b["onnx_int8_448"]["lat_mean_ms"],
            b["onnx_fp32_448"]["lat_mean_ms"],
            b["pytorch_fp32_448"]["lat_mean_ms"],
            b["pytorch_fp32_672"]["lat_mean_ms"],
        ]
        lat_title = f"CPU Latency (mean over {latest['edge_benchmark']['config']['runs']} runs)"
    elif val_ev:
        r = val_ev["runtimes"]
        lat_names = ["ONNX INT8\n(448x224)", "ONNX FP32\n(448x224)", "PyTorch FP32\n(448x224)"]
        lat_vals = [r["onnx_int8"]["lat_mean_ms"], r["onnx_fp32"]["lat_mean_ms"], r["pytorch_448"]["lat_mean_ms"]]
        lat_title = f"CPU Latency (mean over {val_ev['n_val_images']} val images)"
    else:
        sm = latest["smoke_benchmark"]["metrics"]
        lat_names = ["ONNX FP32\n(448x224)", "PyTorch FP32\n(448x224)", "PyTorch FP32\n(672x336)"]
        lat_vals = [sm["onnx_fp32_mean_lat_ms"], sm["pt448_mean_lat_ms"], sm["pt672_mean_lat_ms"]]
        lat_title = "CPU Latency (5-image smoke)"

    colors2 = ["#059669", "#0ea5e9", "#2563eb", "#6366f1"][: len(lat_names)]
    bars2 = ax2.bar(lat_names, lat_vals, color=colors2, width=0.55)
    ax2.set_ylabel("Mean CPU Latency (ms)", fontsize=9.5, fontweight="bold")
    ax2.set_title(lat_title, fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(lat_vals) * 1.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.tick_params(axis="x", labelsize=8)
    for b_bar, val in zip(bars2, lat_vals):
        fps = 1000.0 / val
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, val + max(lat_vals) * 0.025, f"{val:.0f} ms\n({fps:.2f} FPS)", ha="center", fontsize=8, fontweight="bold")

    # Panel 3: Accuracy across runtimes
    if val_ev:
        r = val_ev["runtimes"]
        acc_names = ["PyTorch FP32\n(448x224)", "ONNX FP32\n(448x224)", "ONNX INT8\n(448x224)"]
        acc_vals = [
            r["pytorch_448"]["mean_image_miou_pct"],
            r["onnx_fp32"]["mean_image_miou_pct"],
            r["onnx_int8"]["mean_image_miou_pct"],
        ]
        acc_title = f"Full {val_ev['n_val_images']}-Val Mean Image mIoU (%)"
    else:
        sm = latest["smoke_benchmark"]["metrics"]
        acc_names = ["PyTorch FP32\n(672x336)", "PyTorch FP32\n(448x224)", "ONNX FP32\n(448x224)"]
        acc_vals = [sm["pt672_mean_miou_pct"], sm["pt448_mean_miou_pct"], sm["onnx_fp32_mean_miou_pct"]]
        acc_title = "5-Sample Val Mean mIoU (%)"

    bars3 = ax3.bar(acc_names, acc_vals, color=["#2563eb", "#0ea5e9", "#059669"], width=0.55)
    ax3.set_ylabel("Mean mIoU (%)", fontsize=9.5, fontweight="bold")
    ax3.set_title(acc_title, fontsize=10.5, fontweight="bold")
    ax3.set_ylim(0, max(60, max(acc_vals) * 1.25))
    ax3.grid(axis="y", linestyle=":", alpha=0.6)
    ax3.tick_params(axis="x", labelsize=8)
    for b_bar, val in zip(bars3, acc_vals):
        ax3.text(b_bar.get_x() + b_bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Portability & Performance Comparison Across Runtimes (AMD Ryzen 3 3250U 2C/4T, 5.89 GB RAM, CPU)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig3_model_artifacts_and_smoke_benchmark.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return out_path


def make_fig4_qualitative() -> Path:
    data = np.load(SCRATCH_VIS_PATH)
    color_map = np.array(
        [
            [135, 206, 235],
            [139, 69, 19],
            [34, 139, 34],
            [255, 0, 0],
            [128, 128, 128],
            [255, 255, 0],
            [255, 165, 0],
            [255, 20, 147],
            [0, 0, 0],
            [255, 255, 255],
        ],
        dtype=np.uint8,
    )

    tags = ["cc0000016", "w0000308", "ww10000673"]
    fig, axes = plt.subplots(len(tags), 4, figsize=(15, 8.2), dpi=200)
    col_titles = [
        "Input Val RGB (960x540)",
        "Ground Truth (evaluate.py Map)",
        "PyTorch FP32 (672x336)",
        "Synced ONNX FP32 (448x224)",
    ]
    for r, tag in enumerate(tags):
        rgb = data[f"{tag}__rgb"]
        gt = color_map[data[f"{tag}__gt"]]
        pt = color_map[data[f"{tag}__pt672"]]
        ox = color_map[data[f"{tag}__onnx_fp32"]]
        for c, img_arr in enumerate([rgb, gt, pt, ox]):
            ax = axes[r, c]
            ax.imshow(img_arr)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.8, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(f"{tag}.png", fontsize=9, fontweight="bold")

    legend_specs = [
        ("0: Sky", "#87CEEB"),
        ("1: Ground/Dirt", "#8B4513"),
        ("2: Vegetation", "#228B22"),
        ("3: Severe Obstacles", "#FF0000"),
        ("4: Fixed Boulders*", "#808080"),
        ("5: Rocks / Rough Gravel", "#FFFF00"),
        ("6: Debris / Loose Sand", "#FFA500"),
        ("7: Safe Driving Path*", "#FF1493"),
        ("8: Unclassified / Shadows*", "#000000"),
        ("9: Reserved Boundary*", "#FFFFFF"),
    ]
    patches = [mpatches.Patch(facecolor=hx, edgecolor="#334155", label=lbl) for lbl, hx in legend_specs]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.text(
        0.5,
        -0.045,
        "*Classes 4, 7, 8, 9 exist in the 10-channel UNetDecoder output & UI palette but have no mapped raw IDs in the 6-class GT evaluation.",
        ha="center",
        fontsize=8.0,
        color="#64748b",
    )
    fig.suptitle(
        "Qualitative Validation Comparison: PyTorch FP32 vs. Re-Exported Synced ONNX FP32",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    out_path = FIGURES_DIR / "fig4_qualitative_smoke_panel.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out_path


def make_fig5_per_class_iou(summary: dict) -> Path | None:
    val_ev = summary.get("latest_by_type", {}).get("val_evaluation", {}).get("metrics")
    if not val_ev:
        return None

    r = val_ev["runtimes"]
    classes = list(r["pytorch_448"]["per_class_iou_pct"].keys())
    pt_vals = [r["pytorch_448"]["per_class_iou_pct"][c] for c in classes]
    fp32_vals = [r["onnx_fp32"]["per_class_iou_pct"][c] for c in classes]
    int8_vals = [r["onnx_int8"]["per_class_iou_pct"][c] for c in classes]

    x = np.arange(len(classes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=220)
    b1 = ax.bar(x - w, pt_vals, width=w, color="#2563eb", label=f"PyTorch FP32 (Global mIoU {r['pytorch_448']['global_miou_pct']:.2f}%)")
    b2 = ax.bar(x, fp32_vals, width=w, color="#0ea5e9", label=f"ONNX FP32 (Global mIoU {r['onnx_fp32']['global_miou_pct']:.2f}%)")
    b3 = ax.bar(x + w, int8_vals, width=w, color="#059669", label=f"ONNX INT8 (Global mIoU {r['onnx_int8']['global_miou_pct']:.2f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Dataset-Wide Class IoU (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.8)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.6)

    parity = val_ev.get("parity", {})
    note = (
        f"Full n={val_ev['n_val_images']} val parity: "
        f"ONNX FP32 vs PyTorch mask agreement = {parity.get('onnx_fp32_vs_pytorch_448_mask_agree_pct', 0):.2f}% | "
        f"ONNX INT8 vs FP32 mask agreement = {parity.get('onnx_int8_vs_onnx_fp32_mask_agree_pct', 0):.2f}%"
    )
    ax.set_title(f"Per-Class IoU Across All {val_ev['n_val_images']} Validation Images (448x224)", fontsize=11.5, fontweight="bold", pad=10)
    fig.text(0.5, -0.02, note, ha="center", fontsize=8.5, color="#475569")

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig5_per_class_iou_full_val.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    ds_stats = summary["latest_by_type"]["dataset_audit"]["metrics"]

    generated = [
        make_fig1_architecture(summary).relative_to(REPO_ROOT).as_posix(),
        make_fig2_dataset_overview(ds_stats).relative_to(REPO_ROOT).as_posix(),
        make_fig3_benchmark(summary).relative_to(REPO_ROOT).as_posix(),
    ]
    if SCRATCH_VIS_PATH.exists():
        generated.append(make_fig4_qualitative().relative_to(REPO_ROOT).as_posix())
    fig5 = make_fig5_per_class_iou(summary)
    if fig5 is not None:
        generated.append(fig5.relative_to(REPO_ROOT).as_posix())

    record_event(
        event_type="figures_generated",
        source_script="research_paper_hub/generate_figures.py",
        config={"matplotlib": matplotlib.__version__},
        metrics={"generated_figures": generated, "count": len(generated)},
        notes="Generated architecture diagram, dataset audit charts, runtime benchmark, qualitative panel, and full-val per-class IoU.",
    )
    print("Generated figures:", generated)


if __name__ == "__main__":
    main()
