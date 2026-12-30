import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

h = np.load("data/processed/val.npz")["hist"]
e = np.load("outputs/ens_val.npz")
mapf = np.load("outputs/map_val.npy")
spread, err = e["spread"], e["err"]
y = (err > 10).astype(int)

v = np.diff(h, axis=1) * 10
speed = np.linalg.norm(v, axis=-1)
ang = np.arctan2(v[..., 1], v[..., 0])
motion = np.stack([
    speed[:, -1], speed[:, -1] - speed[:, 0], np.abs(speed[:, -1] - speed[:, 0]),
    speed.std(1), np.abs(ang[:, 0]), speed.sum(1) * 0.1, np.abs(h[:, 0, 1]),
], 1)
dis = np.log(spread + 1e-3)[:, None]

sets = {
    "motion + disagreement": np.concatenate([motion, dis], 1),
    "motion + disagreement + map": np.concatenate([motion, dis, mapf], 1),
}
for name, X in sets.items():
    aucs, base = [], []
    kept = {0.8: [], 0.6: [], 0.5: []}
    for seed in range(10):
        Xtr, Xte, ytr, yte, etr, ete = train_test_split(X, y, err, test_size=0.3, stratify=y, random_state=seed)
        rf = RandomForestClassifier(200, min_samples_leaf=5, random_state=0).fit(Xtr, ytr)
        p = rf.predict_proba(Xte)[:, 1]
        aucs.append(roc_auc_score(yte, p))
        base.append(ete.mean())
        order = np.argsort(p)
        for c in kept:
            kept[c].append(ete[order[: int(c * len(ete))]].mean())
    print(f"{name}")
    print(f"  held-out AUROC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")
    print(f"  mean error, no rejection: {np.mean(base):.2f} m | " +
          " | ".join(f"{int(c*100)}% kept: {np.mean(v):.2f} m" for c, v in kept.items()))
