import torch
import torch.nn as nn
import torch.nn.functional as F

class Network(nn.Module):
    def __init__(self):
        super(Network, self).__init__()
        self.conv_bloc = nn.Sequential(
            self._make_bloc(3, 64),
            self._make_bloc(64, 128),
            self._make_bloc(128, 256),
            self._make_bloc(256, 512)
        )

        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.dense = nn.Linear(in_features=512, out_features=128)

    
    def _make_bloc(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
    
    def forward(self, x):
        x = self.conv_bloc(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dense(x)
        return F.normalize(x)