import numpy as np
from baseline_cv import metrics

DT = 0.1
F = np.array([[1,0,DT,0],[0,1,0,DT],[0,0,1,0],[0,0,0,1]], dtype=np.float64)
H = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float64)
Q = np.diag([0.01, 0.01, 0.5, 0.5])   # process noise
R = np.eye(2) * 0.05                  # measurement noise

def kf_predict(hist, steps=60):
    out = np.zeros((len(hist), steps, 2), dtype=np.float32)
    for n, h in enumerate(hist):
        x = np.array([h[0,0], h[0,1], 0, 0], dtype=np.float64)
        P = np.eye(4)
        for z in h[1:]:
            x = F @ x; P = F @ P @ F.T + Q
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
            x = x + K @ (z - H @ x); P = (np.eye(4) - K @ H) @ P
        for t in range(steps):
            x = F @ x
            out[n, t] = x[:2]
    return out

if __name__ == "__main__":
    d = np.load("data/processed/val.npz")
    pred = kf_predict(d["hist"])
    for name, T in (("3 s", 30), ("6 s", 60)):
        ade, fde, miss = metrics(pred, d["fut"], T)
        print(f"KF @ {name}:  minADE {ade:.2f} m | minFDE {fde:.2f} m | miss rate {miss*100:.1f}%")
