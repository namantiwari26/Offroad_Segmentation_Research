"""
Standalone Research Script: Offroad Video Processing Engine with Temporal Frame Skipping.
Optimized for Core CPU/GPU Throughput & Perfect Spatial Resolution Grid Alignment.
"""
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import time
import os
from model import UNetDecoder

# Global Device Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Canonical 10-Class Segmentation RGB Color Palette (converted to BGR for OpenCV)
COLOR_MAP = np.array([
    [135, 206, 235], # 0: Sky (Light Blue, #87CEEB)
    [139, 69, 19],  # 1: Ground/Dirt (Brown, #8B4513)
    [34, 139, 34],  # 2: Vegetation (Green, #228B22)
    [255, 0, 0],    # 3: Severe Obstacles (Red, #FF0000)
    [128, 128, 128],# 4: Fixed Boulders (Grey, #808080) [reserved/unmapped in GT]
    [255, 255, 0],  # 5: Rocks / Rough Gravel (Yellow, #FFFF00)
    [255, 165, 0],  # 6: Debris / Loose Sand (Orange, #FFA500)
    [255, 20, 147], # 7: Safe Main Driving Path (Pink, #FF1493) [reserved/unmapped in GT]
    [0, 0, 0],      # 8: Unclassified / Shadows (Black, #000000) [reserved/unmapped in GT]
    [255, 255, 255] # 9: Reserved Boundary (White, #FFFFFF) [reserved/unmapped in GT]
], dtype=np.uint8)

def process_video_pipeline(video_path, output_path, frame_skip=5):
    print(f"📥 Loading AI Hybrid Models into Memory on: {str(device).upper()}...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    backbone.eval()
    
    decoder = UNetDecoder(in_channels=384, out_channels=10).to(device)
    decoder.load_state_dict(torch.load("weights/unet_model.pth", map_location=device))
    decoder.eval()
    print("✅ System Ready: Neural Engines Synced.")

    # Open Target Input Video File Array
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Video file open nahi ho payi at: {video_path}")
        return

    # Get Original Video Attributes
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) else 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 💡 Academic Alignment Resolution (Perfectly divisible by DINOv2 patch size 14)
    # 896 / 14 = 64 | 504 / 14 = 36. Zero matrix distortion!
    process_w, process_h = 896, 504
    w_model, h_model = 448, 224 # Internal backbone template sizing
    
    print(f"📊 Original Resolution: {orig_w}x{orig_h} | Target Aligned Resolution: {process_w}x{process_h}")
    print(f"📊 Video Core Telemetry: {fps} FPS | Total Video Frames: {total_frames}")

    # Setup Video Writer Node using highly compatible Windows/Web DIVX layout codec chain
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')  
    out = cv2.VideoWriter(output_path, fourcc, fps, (process_w, process_h))

    # Standard Dimension Normalizer Transformation
    transform = transforms.Compose([
        transforms.Resize((h_model, w_model)), 
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    frame_idx = 0
    cached_color_mask = None
    start_total_time = time.time()

    print("\n⚡ Starting Video Frame Processing Run...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Instant downscaling for safe hardware pipeline trace execution
        frame_resized = cv2.resize(frame, (process_w, process_h))

        # --- Academic Innovation: Temporal Frame Skipping Check ---
        if frame_idx % frame_skip == 0 or cached_color_mask is None:
            # OpenCV BGR to PyTorch Normalization Layer Convert Matrix
            rgb_img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            input_tensor = transform(pil_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                features = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
                logits = decoder(features, h_model//14, w_model//14)
                outputs = F.interpolate(logits, size=(process_h, process_w), mode="bilinear", align_corners=False)
                pred_mask = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()
            
            # Map Classes to Color space structure array
            cached_color_mask = COLOR_MAP[pred_mask]
            cached_color_mask = cv2.cvtColor(cached_color_mask, cv2.COLOR_RGB2BGR)
            print(f"⚙️ Processed Heavy Transformer Inference for Frame: {frame_idx}/{total_frames}")
        else:
            print(f"⚡ Temporal Cache Match! Bypassed DINOv2 Core for Frame: {frame_idx}/{total_frames}")

        # Alpha Layer Blend Node (60% background, 40% custom segmented layer mask)
        blended_frame = cv2.addWeighted(frame_resized, 0.6, cached_color_mask, 0.4, 0)
        
        # Write Frame Vector Matrix to Output stream
        out.write(blended_frame)
        frame_idx += 1

    # Release file locks from memory pool
    cap.release()
    out.release()
    
    end_total_time = time.time()
    total_duration = end_total_time - start_total_time
    print("\n=======================================================")
    print(f"🎉 Success! Segmented Video saved at: {output_path}")
    print(f"⏱️ Total Processing Pipeline Time: {total_duration:.2f} seconds")
    print(f"📊 Average Throughput Benchmark Speed: {total_duration / total_frames:.3f} seconds per frame")
    print("=======================================================")

if __name__ == "__main__":
    # --- Local Standalone Testing Channel ---
    # Agar direct terminal se chala kar verify karna chahte ho:
    # 1. Apne backend folder ke andar ek video rakho 'sample.mp4' naam se
    # 2. Niche wali line ka '#' hatao aur save karke run karo: `python process_video.py`
    
    # process_video_pipeline("sample.mp4", "output_segmented.mp4", frame_skip=5)
    pass