import torch
from torch import nn
import numpy as np

import torch
from torch import nn
from torch.ao.nn.quantized import BatchNorm2d
from torch.nn import functional as F

from torch.utils.data import TensorDataset, DataLoader
import random
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def forward(self, x):
        return x + self.block(x)

class Qvant(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(12, 128),
            nn.GELU(),
            nn.GELU(),
        )

        self.res1 = ResidualBlock(128)
        self.res2 = ResidualBlock(128)

        self.head = nn.Sequential(
            nn.Linear(128, 128),

            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64,10)
        )

    def forward(self, h):
        x = self.encoder(h)



        return self.head(x)

class QvantOptimizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(22,128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128,64),
            nn.GELU(),
            nn.Linear(64,10)

        )
    def forward(self,x):
        return self.delta(x)
