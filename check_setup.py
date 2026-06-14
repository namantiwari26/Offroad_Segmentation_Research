import torch

# 1. Verify the Engine
print("--- PyTorch Diagnostics ---")
print(f"PyTorch Version: {torch.__version__}")

# 2. Verify the Hardware (This is your device-agnostic code!)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Compute Device: {device}")

# 3. Simulate an Image
# AI doesn't see JPEG or PNG files. It sees "Tensors" (massive grids of numbers).
# Here, we create a fake image using random numbers. 
# The format is (Batch Size, Color Channels, Height, Width).
# So: 1 image, 3 colors (Red, Green, Blue), 512x512 pixels.
dummy_image = torch.rand(1, 3, 512, 512)

print("\n--- Data Simulation ---")
print(f"Dummy Image Shape: {dummy_image.shape}")
print("If you see the shape above, your AI workspace is fully operational!")