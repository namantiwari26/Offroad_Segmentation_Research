"""
U-Net Decoder Architecture for Offroad Semantic Segmentation.
"""
import torch
import torch.nn as nn

class UNetDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(in_channels, 256, kernel_size=2, stride=2)
        self.conv1 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True))
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True))
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x.reshape(x.shape[0], H, W, x.shape[2]).permute(0, 3, 1, 2)
        x = self.up1(x)
        x = self.conv1(x)
        x = self.up2(x)
        x = self.conv2(x)
        return self.final(x)