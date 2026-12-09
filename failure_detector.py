import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

h = np.load("data/processed/val.npz")["hist"]
u = np.load("outputs/unc_val.npz")
err, sigma, pred = u["err"], u["sigma"], u["pred"]
y = (err > 10).astype(int)

v = np.diff(h, axis=1) * 10
speed = np.linalg.norm(v, axis=-1)
ang = np.arctan2(v[..., 1], v[..., 0])
motion = np.stack([
    speed[:, -1],
    speed[:, -1] - speed[:, 0],
    np.abs(speed[:, -1] - speed[:, 0]),
    speed.std(1),
    np.abs(ang[:, 0]),
    speed.sum(1) * 0.1,
    np.abs(h[:, 0, 1]),
], 1)
extra = np.stack([np.log(sigma), np.linalg.norm(pred[:, -1], axis=1)], 1)

sets = {
    "variance head only": np.log(sigma)[:, None],
    "motion features": motion,
    "motion + variance + pred distance": np.concatenate([motion, extra], 1),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, X in sets.items():
    for mname, m in (("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                     ("forest", RandomForestClassifier(200, min_samples_leaf=5, random_state=0))):
        p = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
        print(f"{name:<36} {mname:<7} AUROC {roc_auc_score(y, p):.3f}")
