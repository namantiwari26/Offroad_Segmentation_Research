"""
Main FastAPI Server for Offroad Semantic Segmentation.
"""
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import io
import numpy as np
from model import UNetDecoder

app = FastAPI(title="Offroad Segmentation API", version="1.0")

@app.get("/")
async def root():
    return {"message": "Offroad AI Server is Running! Go to /docs to test the API."}

# --- Global Configuration ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
backbone = None
decoder = None
w, h = 448, 224

# Color mapping for the 10 classes to return a visual mask
COLOR_MAP = np.array([
    [135, 206, 235], # 0: Sky (Light Blue)
    [139, 69, 19],   # 1: Ground (Brown)
    [34, 139, 34],   # 2: Vegetation (Green)
    [255, 0, 0],     # 3: Obstacles (Red)
    [128, 128, 128], # 4: Rocks (Grey)
    [255, 255, 0],   # 5: Unknown1 (Yellow)
    [255, 165, 0],   # 6: Unknown2 (Orange)
    [255, 20, 147],  # 7: Unknown3 (Pink)
    [0, 0, 0],       # 8: Debris (Black)
    [255, 255, 255]  # 9: Unclassified (White)
], dtype=np.uint8)

@app.on_event("startup")
async def load_models():
    """Loads the DINOv2 backbone and U-Net decoder into memory on server startup."""
    global backbone, decoder
    print(f"🚀 Initializing AI Models on: {device.type.upper()}")
    
    # 1. Load DINOv2 Backbone
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    backbone.eval()
    
    # 2. Load U-Net Decoder
    decoder = UNetDecoder(in_channels=384, out_channels=10).to(device)
    decoder.load_state_dict(torch.load("weights/unet_model.pth", map_location=device))
    decoder.eval()
    
    print("✅ System Ready: Models loaded successfully!")

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    """Receives an image, runs segmentation, and returns a colored mask."""
    # 1. Read input image
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_size = img.size
    
    # 2. Preprocess
    transform = transforms.Compose([
        transforms.Resize((h, w)), 
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    # 3. Model Inference
    with torch.no_grad():
        features = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
        logits = decoder(features, h//14, w//14)
        outputs = F.interpolate(logits, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=False)
        pred_mask = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()
    
    # 4. Generate Colored Mask
    color_mask = COLOR_MAP[pred_mask]
    result_img = Image.fromarray(color_mask)
    
    # 5. Send back as PNG
    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    buf.seek(0)
    
    return Response(content=buf.getvalue(), media_type="image/png")