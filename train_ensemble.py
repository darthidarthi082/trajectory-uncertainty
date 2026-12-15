import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from dataset import get_loader, SCALE
from train_lstm import Seq2Seq, evaluate
from baseline_cv import metrics

N, EPOCHS = 5, 60
tr = get_loader("train", shuffle=True)
va = get_loader("val")
preds = []
for s in range(N):
    torch.manual_seed(100 + s)
    model = Seq2Seq()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    loss_fn = nn.SmoothL1Loss()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in tr:
            opt.zero_grad()
            loss = loss_fn(model(xb) * SCALE, yb * SCALE)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    P, Y = evaluate(model, va)
    preds.append(P)
    ade, fde, miss = metrics(P, Y, 60)
    print(f"model {s+1}/{N}: 6 s minADE {ade:.2f} | minFDE {fde:.2f} | miss {miss*100:.1f}%", flush=True)

preds = np.stack(preds)
mean = preds.mean(0)
ade, fde, miss = metrics(mean, Y, 60)
print(f"ENSEMBLE mean: 6 s minADE {ade:.2f} | minFDE {fde:.2f} | miss {miss*100:.1f}%")
spread = np.linalg.norm(preds[:, :, -1] - mean[:, -1], axis=-1).mean(0)
err = np.linalg.norm(mean[:, -1] - Y[:, -1], axis=-1)
fail = (err > 10).astype(int)
print("failure rate:", round(fail.mean() * 100, 1), "%")
print("Spearman (disagreement vs error):", round(spearmanr(spread, err)[0], 3))
print("failure-detection AUROC (disagreement):", round(roc_auc_score(fail, spread), 3))
np.savez("outputs/ens_val.npz", preds=preds, fut=Y, spread=spread, err=err)
