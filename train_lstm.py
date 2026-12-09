import os
import numpy as np
import torch
import torch.nn as nn
from dataset import get_loader, SCALE
from baseline_cv import metrics

torch.manual_seed(0)

class Seq2Seq(nn.Module):
    def __init__(self, h=128, steps=60):
        super().__init__()
        self.steps = steps
        self.enc = nn.LSTM(4, h, batch_first=True)
        self.dec = nn.LSTMCell(2, h)
        self.out = nn.Linear(h, 2)

    def forward(self, x):
        _, (hn, cn) = self.enc(x)
        h, c = hn[0], cn[0]
        inp = x[:, -1, 2:4] / 10.0            # last per-step displacement (normalised)
        pos = torch.zeros_like(inp)
        outs = []
        for _ in range(self.steps):
            h, c = self.dec(inp, (h, c))
            delta = inp + 0.02 * self.out(h)  # residual on previous displacement
            pos = pos + delta
            outs.append(pos)
            inp = delta
        return torch.stack(outs, 1)           # (B,60,2)

def evaluate(model, loader):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(model(xb).numpy() * SCALE)
            Y.append(yb.numpy() * SCALE)
    return np.concatenate(P), np.concatenate(Y)

if __name__ == "__main__":
    tr = get_loader("train", shuffle=True)
    va = get_loader("val")
    model = Seq2Seq()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss(); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
    best = 1e9
    os.makedirs("outputs", exist_ok=True)
    for ep in range(1, 201):
        model.train()
        tot = 0.0
        for xb, yb in tr:
            opt.zero_grad()
            loss = loss_fn(model(xb) * SCALE, yb * SCALE)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        P, Y = evaluate(model, va)
        ade, fde, miss = metrics(P, Y, 60)
        if fde < best:
            best = fde
            torch.save(model.state_dict(), "outputs/lstm.pt")
            np.save("outputs/lstm_val_pred.npy", P)
        if ep % 20 == 0 or ep == 1:
            print(f"epoch {ep:>2} | train loss {tot/len(tr):.3f} | val 6s minADE {ade:.2f} | minFDE {fde:.2f} | miss {miss*100:.1f}%")
    model.load_state_dict(torch.load("outputs/lstm.pt"))
    P, Y = evaluate(model, va)
    for name, T in (("3 s", 30), ("6 s", 60)):
        ade, fde, miss = metrics(P, Y, T)
        print(f"LSTM @ {name}:  minADE {ade:.2f} m | minFDE {fde:.2f} m | miss rate {miss*100:.1f}%")
