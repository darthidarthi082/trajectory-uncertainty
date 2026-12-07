import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

SCALE = 30.0  # metres; positions and velocities are divided by this

class TrajDataset(Dataset):
    def __init__(self, split):
        d = np.load(f"data/processed/{split}.npz")
        hist, fut = d["hist"], d["fut"]
        vel = np.zeros_like(hist)
        vel[:, 1:] = hist[:, 1:] - hist[:, :-1]          # per-step velocity
        vel[:, 0] = vel[:, 1]                            # copy first step
        self.x = torch.tensor(np.concatenate([hist, vel * 10], -1) / SCALE, dtype=torch.float32)  # (N,20,4)
        self.y = torch.tensor(fut / SCALE, dtype=torch.float32)                                   # (N,60,2)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

def get_loader(split, batch_size=64, shuffle=False):
    return DataLoader(TrajDataset(split), batch_size=batch_size, shuffle=shuffle)

if __name__ == "__main__":
    tr = get_loader("train", shuffle=True)
    va = get_loader("val")
    xb, yb = next(iter(tr))
    print("train batches:", len(tr), "| val batches:", len(va))
    print("input batch:", tuple(xb.shape), "| target batch:", tuple(yb.shape))
    print("input range:", xb.min().item(), xb.max().item())
