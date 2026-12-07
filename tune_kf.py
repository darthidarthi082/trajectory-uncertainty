import numpy as np
import baseline_kf as bk
from baseline_cv import metrics

d = np.load("data/processed/val.npz")
for q in (0.5, 5, 50, 500):
    bk.Q = np.diag([0.01, 0.01, q, q])
    pred = bk.kf_predict(d["hist"])
    ade, fde, miss = metrics(pred, d["fut"], 60)
    print(f"Q_vel={q:>6}: 6 s minADE {ade:.2f} m | minFDE {fde:.2f} m | miss {miss*100:.1f}%")
