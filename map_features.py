import numpy as np
from pathlib import Path
from tqdm import tqdm
from av2.map.map_api import ArgoverseStaticMap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

d = np.load("data/processed/val.npz")
origin, rot, sid, hist = d["origin"], d["rot"], d["sid"], d["hist"]

feats = []
for i in tqdm(range(len(sid)), desc="map features"):
    s = str(sid[i])
    m = ArgoverseStaticMap.from_json(Path("data/val") / s / f"log_map_archive_{s}.json")
    th = np.arctan2(rot[i, 0, 1], rot[i, 0, 0])
    pos = origin[i]
    best = (1e9, 0.0, 0)
    near = near_int = 0
    for ls in m.vector_lane_segments.values():
        c = m.get_lane_segment_centerline(ls.id)[:, :2]
        dd = np.linalg.norm(c - pos, axis=1)
        j = int(dd.argmin())
        if dd[j] < 30:
            near += 1
            near_int += int(ls.is_intersection)
        if dd[j] < best[0]:
            k = min(j, len(c) - 2)
            t = c[k + 1] - c[k]
            diff = abs((th - np.arctan2(t[1], t[0]) + np.pi) % (2 * np.pi) - np.pi)
            best = (dd[j], diff, int(ls.is_intersection))
    feats.append([best[0], best[1], best[2], near, near_int])
mapf = np.array(feats)
np.save("outputs/map_val.npy", mapf)

e = np.load("outputs/ens_val.npz")
y = (e["err"] > 10).astype(int)
dis = np.log(e["spread"] + 1e-3)[:, None]
v = np.diff(hist, axis=1) * 10
speed = np.linalg.norm(v, axis=-1)
ang = np.arctan2(v[..., 1], v[..., 0])
motion = np.stack([
    speed[:, -1], speed[:, -1] - speed[:, 0], np.abs(speed[:, -1] - speed[:, 0]),
    speed.std(1), np.abs(ang[:, 0]), speed.sum(1) * 0.1, np.abs(hist[:, 0, 1]),
], 1)

names = ["dist to lane", "heading vs lane", "in intersection", "lanes within 30 m", "intersection lanes within 30 m"]
for n, col in zip(names, mapf.T):
    print(f"single feature AUROC  {n:<32} {roc_auc_score(y, col):.3f}")

sets = {
    "map only": mapf,
    "motion + disagreement": np.concatenate([motion, dis], 1),
    "motion + disagreement + map": np.concatenate([motion, dis, mapf], 1),
}
for name, X in sets.items():
    aucs = []
    for seed in range(5):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        rf = RandomForestClassifier(200, min_samples_leaf=5, random_state=0)
        aucs.append(roc_auc_score(y, cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]))
    print(f"forest  {name:<30} AUROC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")
