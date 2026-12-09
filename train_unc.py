import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from dataset import get_loader, SCALE
from train_lstm import Seq2Seq
from baseline_cv import metrics

torch.manual_seed(0)

class UncSeq2Seq(Seq2Seq):
    def __init__(self):
        super().__init__()
        self.var = nn.Linear(128, 1)
        nn.init.zeros_(self.var.weight)
        nn.init.constant_(self.var.bias, -2.0)

    def forward(self, x):
        _, (hn, cn) = self.enc(x)
        h, c = hn[0], cn[0]
        inp = x[:, -1, 2:4] / 10.0
        pos = torch.zeros_like(inp)
        P, L = [], []
        for _ in range(self.steps):
            h, c = self.dec(inp, (h, c))
            delta = inp + 0.02 * self.out(h)
            pos = pos + delta
            P.append(pos)
            L.append(self.var(h).squeeze(-1))
            inp = delta
        return torch.stack(P, 1), torch.stack(L, 1).clamp(-8, 4)

if __name__ == "__main__":
    tr = get_loader("train", shuffle=True)
    va = get_loader("val")
    model = UncSeq2Seq()
    model.load_state_dict(torch.load("outputs/lstm.pt"), strict=False)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    EPOCHS = 80
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for xb, yb in tr:
            opt.zero_grad()
            pred, lv = model(xb)
            e2 = ((pred - yb) ** 2).sum(-1)
            loss = (0.5 * torch.exp(-lv) * e2 + lv).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        if ep % 20 == 0 or ep == 1:
            print(f"epoch {ep:>2} | NLL loss {tot/len(tr):.3f}")
    torch.save(model.state_dict(), "outputs/lstm_unc.pt")

    model.eval()
    P, L, Y = [], [], []
    with torch.no_grad():
        for xb, yb in va:
            p, lv = model(xb)
            P.append(p.numpy() * SCALE); L.append(lv.numpy()); Y.append(yb.numpy() * SCALE)
    P, L, Y = np.concatenate(P), np.concatenate(L), np.concatenate(Y)
    ade, fde, miss = metrics(P, Y, 60)
    print(f"Unc-LSTM @ 6 s: minADE {ade:.2f} m | minFDE {fde:.2f} m | miss {miss*100:.1f}%")
    err = np.linalg.norm(P[:, -1] - Y[:, -1], axis=-1)
    sigma = np.exp(L[:, -1] / 2) * SCALE
    print("Spearman (uncertainty vs error):", round(spearmanr(sigma, err)[0], 3))
    fail = (err > 10).astype(int)
    print("failure rate (final error > 10 m):", round(fail.mean() * 100, 1), "%")
    print("failure-detection AUROC:", round(roc_auc_score(fail, sigma), 3))
    np.savez("outputs/unc_val.npz", pred=P, logvar=L, fut=Y, err=err, sigma=sigma)
