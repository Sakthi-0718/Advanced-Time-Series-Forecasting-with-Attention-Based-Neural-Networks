import numpy as np
import pandas as pd
from scipy import signal
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

def generate_synthetic(n_series=3, length=2000, seed=42):
    np.random.seed(seed)
    t = np.arange(length)
    data = []
    # series 0: trend + seasonality
    s0 = 0.01 * t + 2*np.sin(2*np.pi*t/200) + 0.5*np.sin(2*np.pi*t/50) + 0.2*np.random.randn(length)
    # series 1: seasonal with break
    s1 = 1.5*np.sin(2*np.pi*t/100) + 0.3*np.random.randn(length)
    s1[1000:1100] += 2.0  # structural break
    # series 2: lagged combination
    s2 = 0.5*np.roll(s0, 3) + 0.3*np.roll(s1, 5) + 0.3*np.random.randn(length)
    data = np.vstack([s0, s1, s2]).T  # shape (length, n_series)
    return data.astype(np.float32)

class TimeSeriesDataset(Dataset):
    def __init__(self, data, input_window=60, output_window=10, scaler=None):
        # data: numpy array (T, features)
        self.input_window = input_window
        self.output_window = output_window
        if scaler is None:
            self.scaler = StandardScaler()
            self.scaled = self.scaler.fit_transform(data)
        else:
            self.scaler = scaler
            self.scaled = self.scaler.transform(data)
        self.data = self.scaled
    def __len__(self):
        return len(self.data) - self.input_window - self.output_window + 1
    def __getitem__(self, idx):
        x = self.data[idx:idx+self.input_window]
        y = self.data[idx+self.input_window: idx+self.input_window+self.output_window, 0]  # predict first series
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def get_dataloaders(input_window=60, output_window=10, batch_size=64):
    data = generate_synthetic(length=3000)
    train = data[:2200]
    val = data[2200:2600]
    test = data[2600:]
    scaler = None
    train_ds = TimeSeriesDataset(train, input_window, output_window, scaler=scaler)
    scaler = train_ds.scaler
    val_ds = TimeSeriesDataset(val, input_window, output_window, scaler=scaler)
    test_ds = TimeSeriesDataset(test, input_window, output_window, scaler=scaler)
    from torch.utils.data import DataLoader
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True), DataLoader(val_ds, batch_size=batch_size), DataLoader(test_ds, batch_size=batch_size), scaler
