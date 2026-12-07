import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from av2.datasets.motion_forecasting import scenario_serialization

HIST, FUT, OBS_END = 20, 60, 50  # 2 s in, 6 s out, 5 s observed at 10 Hz

def build(split):
    root = Path("data") / split
    H, F, O, R, S = [], [], [], [], []
    for sid in tqdm(sorted(os.listdir(root)), desc=split):
        sc = scenario_serialization.load_argoverse_scenario_parquet(root / sid / f"scenario_{sid}.parquet")
        focal = next((t for t in sc.tracks if t.track_id == sc.focal_track_id), None)
        if focal is None:
            continue
        st = {s.timestep: s for s in focal.object_states}
        if any(t not in st for t in range(OBS_END - HIST, OBS_END + FUT)):
            continue
        pos = np.array([st[t].position for t in range(OBS_END - HIST, OBS_END + FUT)], dtype=np.float32)
        origin = pos[HIST - 1].copy()
        th = st[OBS_END - 1].heading
        rot = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]], dtype=np.float32)
        p = (pos - origin) @ rot.T
        H.append(p[:HIST]); F.append(p[HIST:]); O.append(origin); R.append(rot); S.append(sid)
    os.makedirs("data/processed", exist_ok=True)
    np.savez(f"data/processed/{split}.npz", hist=np.stack(H), fut=np.stack(F),
             origin=np.stack(O), rot=np.stack(R), sid=np.array(S))
    print(split, "hist", np.stack(H).shape, "fut", np.stack(F).shape)

for s in ("train", "val"):
    build(s)
print("DONE")
