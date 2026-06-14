import torch
import torch.nn as nn
import torch.nn.functional as F
from model import UNetDecoder
import os

# 1. Combined Pipeline Wrapper Class
class FullOffroadPipeline(nn.Module):
    def __init__(self, decoder_weights_path):
        super().__init__()
        print("📥 Loading DINOv2 Backbone...")
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        
        print("📥 Loading U-Net Decoder...")
        self.decoder = UNetDecoder(in_channels=384, out_channels=10)
        self.decoder.load_state_dict(torch.load(decoder_weights_path, map_location='cpu'))
        
        self.backbone.eval()
        self.decoder.eval()

    def forward(self, x):
        # Base logic from main.py wrapped into a single forward pass
        features = self.backbone.forward_features(x)["x_norm_patchtokens"]
        # patch_h = 224 // 14 = 16, patch_w = 448 // 14 = 32
        logits = self.decoder(features, 16, 32)
        return logits

if __name__ == "__main__":
    weights_path = "weights/unet_model.pth"
    output_onnx_path = "weights/offroad_pipeline.onnx"
    
    if not os.path.exists(weights_path):
        print(f"❌ Error: {weights_path} nahi mila! Pehle weights folder check karo.")
        exit()

    # Instantiate the full pipeline
    pipeline = FullOffroadPipeline(weights_path)
    
    # Create Dummy Input matching the shape (Batch, Channels, Height, Width)
    # Our resolution is 448x224
    dummy_input = torch.randn(1, 3, 224, 448)
    
    print("⚡ Converting PyTorch graph to ONNX format (Tracing)...")
    
    # Export to ONNX
    torch.onnx.export(
        pipeline,
        dummy_input,
        output_onnx_path,
        export_params=True,
        opset_version=14,  # Modern opset for transformer support
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} # Allow variable batch size
    )
    
    print(f"🎉 Success! Optimized model saved at: {output_onnx_path}")