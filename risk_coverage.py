import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

h = np.load("data/processed/val.npz")["hist"]
e = np.load("outputs/ens_val.npz")
spread, err = e["spread"], e["err"]
y = (err > 10).astype(int)
n = len(err)

v = np.diff(h, axis=1) * 10
speed = np.linalg.norm(v, axis=-1)
ang = np.arctan2(v[..., 1], v[..., 0])
motion = np.stack([
    speed[:, -1], speed[:, -1] - speed[:, 0], np.abs(speed[:, -1] - speed[:, 0]),
    speed.std(1), np.abs(ang[:, 0]), speed.sum(1) * 0.1, np.abs(h[:, 0, 1]),
], 1)
dis = np.log(spread + 1e-3)[:, None]
X = np.concatenate([motion, dis], 1)
rf = RandomForestClassifier(200, min_samples_leaf=5, random_state=0)
risk_rf = cross_val_predict(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]

scores = {
    "ensemble disagreement": spread,
    "motion + disagreement (RF)": risk_rf,
    "oracle (best possible)": err,
}
cov = np.arange(1, n + 1) / n
fig, ax = plt.subplots(figsize=(8, 5))
ax.axhline(err.mean(), color="gray", ls="--", label="no rejection (random)")
print(f"all scenes kept: mean final error {err.mean():.2f} m")
for name, s in scores.items():
    order = np.argsort(s)
    curve = np.cumsum(err[order]) / np.arange(1, n + 1)
    ax.plot(cov, curve, label=name)
    row = " | ".join(f"{int(c*100)}% kept: {curve[int(c*n)-1]:.2f} m" for c in (0.8, 0.6, 0.5))
    print(f"{name:<28} {row}")
ax.set_xlabel("coverage (fraction of scenes kept, most trusted first)")
ax.set_ylabel("mean final error at 6 s (m)")
ax.set_title("Risk-coverage curve (val, 1,000 scenes)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("outputs/risk_coverage.png", dpi=130)
print("saved outputs/risk_coverage.png")
