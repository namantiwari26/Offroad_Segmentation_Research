"""
TerrainVision Master API v4.1 - Hardware-Agnostic Adaptive Runtime Pipeline
Supports adaptive runtime selection across PyTorch FP32, ONNX FP32, and ONNX INT8.
"""

from __future__ import annotations

import gc
import hashlib
import io
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import psutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

try:
    import torch
    import torch.nn.functional as F
    from model import UNetDecoder
except ImportError:  # pragma: no cover - lightweight ONNX-only edge container omits PyTorch
    torch = None
    F = None
    UNetDecoder = None
OUTPUTS_DIR = BACKEND_DIR / "outputs"
WEIGHTS_DIR = BACKEND_DIR / "weights"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("terrainvision")

app = FastAPI(title="TerrainVision Master API", version="4.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Runtime-Backend", "X-Execution-Provider", "X-Inference-Ms"],
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(OUTPUTS_DIR)), name="static")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Verified offroad 10-class RGB palette
COLOR_MAP = np.array(
    [
        [135, 206, 235],  # 0: Sky (Light Blue)
        [139, 69, 19],    # 1: Ground/Dirt (Brown)
        [34, 139, 34],    # 2: Vegetation (Green)
        [255, 0, 0],      # 3: Severe Obstacles (Red)
        [128, 128, 128],  # 4: Fixed Boulders (Grey)
        [255, 255, 0],    # 5: Rocks / Rough Gravel (Yellow)
        [255, 165, 0],    # 6: Debris / Loose Sand (Orange)
        [255, 20, 147],   # 7: Safe Main Driving Path (Pink)
        [0, 0, 0],        # 8: Unclassified / Shadows (Black)
        [255, 255, 255],  # 9: Reserved Boundary (White)
    ],
    dtype=np.uint8,
)

# Runtime state
active_runtime = "uninitialized"
active_provider = "none"
w, h = 448, 224
backbone = None
decoder = None
ort_session = None
torch_device = None

# Temporal image hash cache
last_logits = None
last_image_hash = None

# Telemetry counters
telemetry = {
    "total_image_requests": 0,
    "cache_hits": 0,
    "total_inference_ms": 0.0,
    "last_inference_ms": None,
}


def _select_runtime() -> str:
    requested = os.getenv("RUNTIME_BACKEND", "auto").strip().lower()
    if requested != "auto":
        return requested

    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    if cuda_ok and (WEIGHTS_DIR / "unet_model.pth").exists():
        return "pytorch"
    if ort is not None and (WEIGHTS_DIR / "offroad_pipeline_int8.onnx").exists():
        return "onnx_int8"
    if ort is not None and (WEIGHTS_DIR / "offroad_pipeline.onnx").exists():
        return "onnx_fp32"
    return "pytorch"


def _preprocess_pil(pil_img: Image.Image, target_w: int, target_h: int) -> np.ndarray:
    resized = pil_img.resize((target_w, target_h), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def _logits_to_mask(logits: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Upsample [1, C, H_l, W_l] logits to (out_h, out_w) and apply morphological smoothing."""
    chw = logits[0]
    hwc = np.transpose(chw, (1, 2, 0))
    up_hwc = cv2.resize(hwc, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    raw_mask = np.argmax(up_hwc, axis=2).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    smoothed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(smoothed, cv2.MORPH_OPEN, kernel)


def _infer_logits(pil_img: Image.Image) -> np.ndarray:
    x_np = _preprocess_pil(pil_img, w, h)
    if active_runtime in ("onnx_fp32", "onnx_int8"):
        return ort_session.run(None, {"input": x_np})[0]
    with torch.no_grad():
        x_t = torch.from_numpy(x_np).to(torch_device)
        features = backbone.forward_features(x_t)["x_norm_patchtokens"]
        return decoder(features, h // 14, w // 14).cpu().numpy()


@app.on_event("startup")
async def load_models():
    global active_runtime, active_provider, w, h, backbone, decoder, ort_session, torch_device

    active_runtime = _select_runtime()
    if active_runtime in ("onnx_fp32", "onnx_int8"):
        if ort is None:
            raise RuntimeError("onnxruntime is required for ONNX runtime backends.")
        onnx_file = (
            WEIGHTS_DIR / "offroad_pipeline_int8.onnx"
            if active_runtime == "onnx_int8"
            else WEIGHTS_DIR / "offroad_pipeline.onnx"
        )
        w, h = 448, 224
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ort_session = ort.InferenceSession(str(onnx_file), providers=providers)
        active_provider = ort_session.get_providers()[0]
        print(f"✅ Loaded {active_runtime} ({onnx_file.name}) on {active_provider} [{w}x{h}]")
    else:
        if torch is None or UNetDecoder is None:
            raise RuntimeError("PyTorch and backend/model.py are required for pytorch runtime.")
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w = int(os.getenv("INFER_WIDTH", "672"))
        h = int(os.getenv("INFER_HEIGHT", "336"))
        local_hub = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
        if local_hub.exists():
            backbone = torch.hub.load(str(local_hub), "dinov2_vits14", source="local").to(torch_device)
        else:
            backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(torch_device)
        backbone.eval()
        decoder = UNetDecoder(in_channels=384, out_channels=10).to(torch_device)
        decoder.load_state_dict(torch.load(WEIGHTS_DIR / "unet_model.pth", map_location=torch_device))
        decoder.eval()
        active_provider = torch_device.type.upper()
        print(f"✅ Loaded pytorch ({active_provider}) [{w}x{h}]")


@app.get("/")
async def root():
    return {
        "service": "TerrainVision Master API",
        "version": "4.1",
        "runtime_backend": active_runtime,
        "provider": active_provider,
        "docs": "/docs",
        "health": "/health",
        "runtime_info": "/runtime-info",
    }


@app.get("/health")
async def health():
    return {"status": "ok", "runtime_backend": active_runtime, "provider": active_provider}


@app.get("/runtime-info")
async def runtime_info():
    proc = psutil.Process(os.getpid())
    n_req = telemetry["total_image_requests"]
    avg_ms = round(telemetry["total_inference_ms"] / n_req, 2) if n_req else None
    weights_mb = {
        p.name: round(p.stat().st_size / (1024 * 1024), 3)
        for p in sorted(WEIGHTS_DIR.iterdir())
        if p.is_file()
    }
    return {
        "runtime_backend": active_runtime,
        "provider": active_provider,
        "input_resolution": {"width": w, "height": h},
        "host": {
            "platform": platform.platform(),
            "arch": platform.machine(),
            "logical_cpus": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
            "ort_providers": ort.get_available_providers() if ort is not None else [],
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        },
        "weights_mb": weights_mb,
        "telemetry": {**telemetry, "avg_inference_ms": avg_ms},
    }


@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    global last_logits, last_image_hash

    image_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    original_size = img.size

    current_hash = hashlib.sha256(image_bytes).hexdigest()
    unique_id = str(uuid.uuid4())[:8]

    t0 = time.perf_counter()
    if current_hash == last_image_hash and last_logits is not None:
        telemetry["cache_hits"] += 1
        logits = last_logits
    else:
        logits = _infer_logits(img)
        last_logits = logits
        last_image_hash = current_hash
    infer_ms = (time.perf_counter() - t0) * 1000.0

    telemetry["total_image_requests"] += 1
    telemetry["total_inference_ms"] += infer_ms
    telemetry["last_inference_ms"] = round(infer_ms, 2)

    final_mask = _logits_to_mask(logits, original_size[0], original_size[1])
    color_mask = COLOR_MAP[final_mask]
    result_img = Image.fromarray(color_mask)

    local_save_path = OUTPUTS_DIR / f"segmented_{unique_id}.png"
    result_img.save(local_save_path, format="PNG")

    eval_mask_img = Image.fromarray(final_mask.astype(np.uint8), mode="L")
    eval_save_path = OUTPUTS_DIR / f"raw_eval_{unique_id}.png"
    eval_mask_img.save(eval_save_path)

    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    buf.seek(0)
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={
            "X-Runtime-Backend": active_runtime,
            "X-Execution-Provider": active_provider,
            "X-Inference-Ms": f"{infer_ms:.2f}",
        },
    )


def _open_video_writer(
    output_stem: Path, fps: float, frame_size: tuple[int, int]
) -> tuple[cv2.VideoWriter, Path, str]:
    """Try supported codecs with explicit isOpened() verification and fallback."""
    candidates = [("mp4v", ".mp4"), ("XVID", ".mp4"), ("avc1", ".mp4"), ("MJPG", ".avi")]
    for fourcc_str, ext in candidates:
        candidate_path = output_stem.with_suffix(ext)
        writer = cv2.VideoWriter(
            str(candidate_path),
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps,
            frame_size,
        )
        if writer.isOpened():
            return writer, candidate_path, fourcc_str
        writer.release()
        candidate_path.unlink(missing_ok=True)
    raise HTTPException(
        status_code=500,
        detail="Unable to initialize OpenCV VideoWriter with any supported codec (mp4v/XVID/avc1/MJPG).",
    )


def _transcode_to_h264_if_available(src_path: Path, output_stem: Path) -> tuple[Path, str | None]:
    """Transcode mp4v/XVID output to browser-playable H.264 MP4 when ffmpeg is installed."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src_path, None
    h264_path = output_stem.with_name(f"{output_stem.name}_h264.mp4")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(h264_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and h264_path.exists() and h264_path.stat().st_size > 0:
            src_path.unlink(missing_ok=True)
            final_mp4 = output_stem.with_suffix(".mp4")
            h264_path.replace(final_mp4)
            return final_mp4, "h264"
        logger.warning("ffmpeg transcode failed (code=%s): %s", proc.returncode, proc.stderr.strip()[:300])
    except Exception as exc:
        logger.warning("ffmpeg transcode skipped due to error: %s", exc)
    h264_path.unlink(missing_ok=True)
    return src_path, None


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    upload_suffix = Path(file.filename or "input.mp4").suffix.lower()
    if upload_suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        upload_suffix = ".mp4"

    temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=upload_suffix)
    temp_input_path = Path(temp_input.name)
    cap = None
    out = None
    output_path: Path | None = None

    unique_id = str(uuid.uuid4())[:8]
    output_stem = OUTPUTS_DIR / f"segmented_{unique_id}"
    max_video_frames = int(os.getenv("MAX_VIDEO_FRAMES", "3600"))
    proc = psutil.Process(os.getpid())

    try:
        total_bytes = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            temp_input.write(chunk)
            total_bytes += len(chunk)
        temp_input.close()

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        cap = cv2.VideoCapture(str(temp_input_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to decode uploaded video file.")

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if raw_fps and np.isfinite(raw_fps) and 1.0 <= raw_fps <= 120.0 else 30.0

        process_w, process_h = 896, 504
        out, output_path, used_codec = _open_video_writer(output_stem, fps, (process_w, process_h))

        frame_skip = 3
        frame_idx = 0
        inference_calls = 0
        cached_color_mask = None
        cached_pred_mask = None
        peak_rss_mb = proc.memory_info().rss / (1024 * 1024)
        t_start = time.perf_counter()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx >= max_video_frames:
                raise HTTPException(
                    status_code=413,
                    detail=f"Video exceeds MAX_VIDEO_FRAMES={max_video_frames}; split or trim the clip.",
                )

            frame_resized = cv2.resize(frame, (process_w, process_h))

            if frame_idx % frame_skip == 0 or cached_color_mask is None:
                rgb_img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_img)
                logits = _infer_logits(pil_img)
                cached_pred_mask = _logits_to_mask(logits, process_w, process_h)
                cached_color_mask = cv2.cvtColor(COLOR_MAP[cached_pred_mask], cv2.COLOR_RGB2BGR)
                inference_calls += 1
                del logits, pil_img, rgb_img
                if inference_calls % 30 == 0:
                    gc.collect()
                peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

            blended_frame = cv2.addWeighted(frame_resized, 0.6, cached_color_mask, 0.4, 0)
            roi_top = int(process_h * 0.5)

            hazards = np.isin(cached_pred_mask[roi_top:, :], [2, 3, 4, 5])
            drivable_area = (~hazards).astype(np.uint8)

            M = cv2.moments(drivable_area)
            center_x = process_w // 2
            bottom_y = process_h - 20

            if M["m00"] > 0:
                target_x = int(M["m10"] / M["m00"])
                target_y = int(M["m01"] / M["m00"]) + roi_top
                cv2.arrowedLine(
                    blended_frame, (center_x, bottom_y), (target_x, target_y), (0, 255, 0), 4, tipLength=0.2
                )
                offset = target_x - center_x
                if offset < -30:
                    text, color = "<- STEER LEFT", (0, 255, 255)
                elif offset > 30:
                    text, color = "STEER RIGHT ->", (0, 255, 255)
                else:
                    text, color = "SYSTEM: STRAIGHT", (0, 255, 0)

                cv2.putText(
                    blended_frame, text, (center_x - 100, bottom_y - 25), cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 2
                )
                cv2.circle(blended_frame, (target_x, target_y), 6, (255, 0, 0), -1)
            else:
                cv2.putText(
                    blended_frame,
                    "CRITICAL: NO DRIVABLE PATH",
                    (center_x - 150, bottom_y - 25),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            out.write(blended_frame)
            frame_idx += 1

        if frame_idx == 0:
            raise HTTPException(status_code=400, detail="Uploaded video contains zero decodable frames.")

        cap.release()
        cap = None
        out.release()
        out = None

        if used_codec != "avc1":
            output_path, transcoded_codec = _transcode_to_h264_if_available(output_path, output_stem)
            if transcoded_codec:
                used_codec = transcoded_codec

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        logger.info(
            "Video segmented: file=%s backend=%s codec=%s frames=%d inferences=%d elapsed_ms=%.1f peak_rss_mb=%.1f",
            output_path.name,
            active_runtime,
            used_codec,
            frame_idx,
            inference_calls,
            elapsed_ms,
            peak_rss_mb,
        )
        return {
            "filename": output_path.name,
            "runtime_backend": active_runtime,
            "provider": active_provider,
            "codec": used_codec,
            "frames_processed": frame_idx,
            "inference_calls": inference_calls,
            "fps": round(fps, 2),
            "elapsed_ms": round(elapsed_ms, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
        }
    except HTTPException:
        if out is not None:
            out.release()
            out = None
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        logger.exception("Unhandled error in /predict-video")
        if out is not None:
            out.release()
            out = None
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Video segmentation failed: {exc}") from exc
    finally:
        try:
            temp_input.close()
        except Exception:
            pass
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()
        try:
            temp_input_path.unlink(missing_ok=True)
        except OSError:
            pass
