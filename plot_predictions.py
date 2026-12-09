import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from baseline_cv import cv_predict

d = np.load("data/processed/val.npz")
hist, fut = d["hist"], d["fut"]
lstm = np.load("outputs/lstm_val_pred.npy")
cv = cv_predict(hist)

idx = np.argsort(np.linalg.norm(fut[:, -1], axis=1))[::-1]
idx = idx[np.linspace(0, 150, 6).astype(int)]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, i in zip(axes.ravel(), idx):
    ax.plot(*hist[i].T, "b-", lw=2, label="history (2 s)")
    ax.plot(*fut[i].T, "g-", lw=2, label="true future (6 s)")
    ax.plot(*lstm[i].T, "r--", lw=2, label="LSTM")
    ax.plot(*cv[i].T, color="orange", ls=":", lw=2, label="const. velocity")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_title(f"scene {d['sid'][i][:8]}")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Predicted vs true trajectories (focal vehicle frame, metres)")
fig.tight_layout()
fig.savefig("outputs/lstm_predictions.png", dpi=120)
print("saved outputs/lstm_predictions.png")
