
import pandas as pd
import numpy as np
import torch as torch
from multiprocessing.pool import ThreadPool
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


data = np.load("qaoa_targets.npz")
print(data["best_P"][286:].mean())
J = np.load("J.npy")
h = np.load("h_train.npy")
h = torch.as_tensor(h, dtype=torch.float32)
h = h[286:]
angles = np.load("qaoa_targets.npz")
angles = torch.tensor(
    angles["best_angles"][286:])
X = np.concatenate([h, angles], axis=1)
print(X.shape)