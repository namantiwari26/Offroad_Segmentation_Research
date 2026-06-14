"""
Optimized PyTorch Caching Server with Automatic Startup Warm-up.
"""
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import io
import numpy as np
from model import UNetDecoder

app = FastAPI(title="Offroad Segmentation API - AutoWarmup", version="3.5")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global Configuration ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
backbone = None
decoder = None
w, h = 448, 224

# Cache Memory Variables
last_features = None 
last_image_hash = None

COLOR_MAP = np.array([
    [135, 206, 235], [139, 69, 19], [34, 139, 34], [255, 0, 0],
    [128, 128, 128], [255, 255, 0], [255, 165, 0], [255, 20, 147],
    [0, 0, 0], [255, 255, 255]
], dtype=np.uint8)

@app.on_event("startup")
async def load_models():
    global backbone, decoder, last_features, last_image_hash
    print(f"🚀 Initializing AI Models on: {device.type.upper()}")
    
    # 1. Load Networks
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    backbone.eval()
    
    decoder = UNetDecoder(in_channels=384, out_channels=10).to(device)
    decoder.load_state_dict(torch.load("weights/unet_model.pth", map_location=device))
    decoder.eval()
    
    # 2. ⚡ AUTOMATIC PIPELINE WARM-UP ⚡
    print("⏳ Running Pipeline Warm-up to prevent Cold-Start Latency...")
    try:
        with torch.no_grad():
            # Server startup par hi ek dummy image tensor process karwa rahe hain
            dummy_input = torch.randn(1, 3, h, w).to(device)
            # Extracted dummy features ko cache mein pehle se save kar rahe hain
            last_features = backbone.forward_features(dummy_input)["x_norm_patchtokens"]
            # Koi bhi default target state initialize kar rahe hain
            last_image_hash = "warmed_up_state"
        print("✅ System Ready: Pipeline Fully Warmed Up & Cached!")
    except Exception as e:
        print(f"⚠️ Warm-up warning: {e}")

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    global last_features, last_image_hash
    
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_size = img.size
    
    # Generate image specific hash matrix signature
    current_hash = str(hash(image_bytes))
    
    transform = transforms.Compose([
        transforms.Resize((h, w)), 
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Condition Check: If it's a new unique image frame vector input
        if current_hash != last_image_hash:
            print("⏳ Heavy Compute: Running DINOv2 Backbone for New Image Frame...")
            last_features = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
            last_image_hash = current_hash
        else:
            print("⚡ Lightning Fast: Accessing Ready System Feature Cache Core!")
        
        # Fast Decoder Processing Segment Layer Execution
        logits = decoder(last_features, h//14, w//14)
        outputs = F.interpolate(logits, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=False)
        pred_mask = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()
    
    color_mask = COLOR_MAP[pred_mask]
    result_img = Image.fromarray(color_mask)
    
    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    buf.seek(0)
    
    return Response(content=buf.getvalue(), media_type="image/png")