"""
Segmentation Training Script: U-Net Decoder Architecture
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
from tqdm import tqdm

# ============================================================================
# Mask Conversion & Utils
# ============================================================================
value_map = {0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9}
n_classes = len(value_map)

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)

# ============================================================================
# U-Net Decoder Architecture
# ============================================================================
class UNetDecoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Encoder output (from DINOv2) to high-res mask
        self.up1 = nn.ConvTranspose2d(in_channels, 256, kernel_size=2, stride=2)
        self.conv1 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x, H, W):
        # B, N, C -> B, C, H, W
        x = x.reshape(x.shape[0], H, W, x.shape[2]).permute(0, 3, 1, 2)
        x = self.up1(x)
        x = self.conv1(x)
        x = self.up2(x)
        x = self.conv2(x)
        return self.final(x)

# 

# ============================================================================
# Dataset Class (Same)
# ============================================================================
class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None, mask_transform=None):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.transform = transform
        self.mask_transform = mask_transform
        self.data_ids = os.listdir(self.image_dir)

    def __len__(self): return len(self.data_ids)
    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        img = Image.open(os.path.join(self.image_dir, data_id)).convert("RGB")
        mask = convert_mask(Image.open(os.path.join(self.masks_dir, data_id)))
        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(mask) * 255
        return img, mask

# ============================================================================
# Main Training Function
# ============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size, lr, n_epochs = 2, 1e-4, 10
    w, h = 448, 224 # Optimized for DINOv2 VITS14 stride
    
    transform = transforms.Compose([transforms.Resize((h, w)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    mask_transform = transforms.Compose([transforms.Resize((h, w)), transforms.ToTensor()])

    data_dir = '/content/drive/MyDrive/Colab_Datasets/Offroad_Segmentation_Training_Dataset/train'
    val_dir = '/content/drive/MyDrive/Colab_Datasets/Offroad_Segmentation_Training_Dataset/val'

    train_loader = DataLoader(MaskDataset(data_dir, transform, mask_transform), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(MaskDataset(val_dir, transform, mask_transform), batch_size=batch_size)

    print("Loading DINOv2 backbone...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    
    # Init Decoder
    classifier = UNetDecoder(in_channels=384, out_channels=n_classes).to(device) # VITS14 embed dim is 384
    
    optimizer = optim.Adam(classifier.parameters(), lr=lr)
    loss_fct = nn.CrossEntropyLoss()

    print("\nStarting U-Net Training...")
    for epoch in range(n_epochs):
        classifier.train()
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.no_grad():
                features = backbone.forward_features(imgs)["x_norm_patchtokens"]
            
            logits = classifier(features, h//14, w//14)
            outputs = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            
            loss = loss_fct(outputs, labels.squeeze(1).long())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    # Save
    torch.save(classifier.state_dict(), '/content/drive/MyDrive/Colab_Datasets/unet_model.pth')
    print("\nTraining Complete! Model saved.")

if __name__ == "__main__":
    main()