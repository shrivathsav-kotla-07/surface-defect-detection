import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleBlock(nn.Module):
    """Parallel Convolutions: 3x3 Standard vs 3x3 Dilated (equiv to 5x5)"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv_std = nn.Conv2d(in_ch, out_ch//2, kernel_size=3, padding=1)
        self.conv_dilated = nn.Conv2d(in_ch, out_ch//2, kernel_size=3, padding=2, dilation=2)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        return self.relu(torch.cat([self.conv_std(x), self.conv_dilated(x)], dim=1))

class MultiScaleCNN(nn.Module):
    """Advanced Architecture with Multi-Scale blocks and Skip Connections"""
    def __init__(self, num_classes=6):
        super().__init__()
        self.init_layer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1)
        )
        self.msb1 = MultiScaleBlock(32, 64)
        self.pool = nn.MaxPool2d(2, 2)
        self.msb2 = MultiScaleBlock(64, 128)
        
        # Skip Connection to preserve spatial information
        self.skip = nn.Conv2d(32, 128, kernel_size=1, stride=4)
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x0 = self.init_layer(x)             # Output: (32, 56, 56)
        x1 = self.pool(self.msb1(x0))       # Output: (64, 28, 28)
        x2 = self.msb2(x1)                   # Output: (128, 28, 28)
        
        s = self.skip(x0)                   
        if s.shape != x2.shape:
            s = F.interpolate(s, size=x2.shape[2:])
            
        return self.classifier(x2 + s)
