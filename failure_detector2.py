import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

h = np.load("data/processed/val.npz")["hist"]
e = np.load("outputs/ens_val.npz")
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
    "disagreement only": dis,
    "motion features": motion,
    "motion + disagreement": np.concatenate([motion, dis], 1),
}
for name, X in sets.items():
    for mname, mk in (("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                      ("forest", lambda: RandomForestClassifier(200, min_samples_leaf=5, random_state=0))):
        aucs = []
        for seed in range(5):
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            p = cross_val_predict(mk(), X, y, cv=cv, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(y, p))
        print(f"{name:<24} {mname:<7} AUROC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")
