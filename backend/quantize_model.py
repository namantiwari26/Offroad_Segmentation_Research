import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
import os

def do_quantization():
    model_fp32 = "weights/offroad_pipeline.onnx"
    model_int8 = "weights/offroad_pipeline_int8.onnx"
    
    if not os.path.exists(model_fp32):
        print(f"❌ Error: {model_fp32} nahi mila! Pehle export_onnx.py chalao.")
        return

    print("⚡ Starting INT8 Dynamic Quantization...")
    print("📥 Processing heavy Transformer blocks and Conv layers...")

    # Dynamic quantization converts weights to INT8 while keeping activations dynamic
    quantize_dynamic(
        model_input=model_fp32,
        model_output=model_int8,
        weight_type=QuantType.QUInt8 # Converts matrix weights to 8-bit unsigned integers
    )
    
    print(f"🎉 Success! Quantized model saved at: {model_int8}")
    
    # Size comparison check
    size_fp32 = os.path.getsize(model_fp32) / (1024 * 1024)
    size_int8 = os.path.getsize(model_int8) / (1024 * 1024)
    print(f"📊 Original Model Size: {size_fp32:.2f} MB")
    print(f"📊 Quantized Model Size: {size_int8:.2f} MB (Compression: {((size_fp32 - size_int8)/size_fp32)*100:.1f}%)")

if __name__ == "__main__":
    do_quantization()