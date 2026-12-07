import numpy as np

def cv_predict(hist, steps=60):
    v = hist[:, -1] - hist[:, -2]                      # per-step velocity (N,2)
    k = np.arange(1, steps + 1, dtype=np.float32)[None, :, None]
    return hist[:, -1:, :] + v[:, None, :] * k          # (N,steps,2)

def metrics(pred, fut, T):
    err = np.linalg.norm(pred[:, :T] - fut[:, :T], axis=-1)   # (N,T)
    return err.mean(), err[:, -1].mean(), (err[:, -1] > 2.0).mean()

if __name__ == "__main__":
    d = np.load("data/processed/val.npz")
    hist, fut = d["hist"], d["fut"]
    pred = cv_predict(hist)
    for name, T in (("3 s", 30), ("6 s", 60)):
        ade, fde, miss = metrics(pred, fut, T)
        print(f"CV @ {name}:  minADE {ade:.2f} m | minFDE {fde:.2f} m | miss rate {miss*100:.1f}%")
