import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from av2.map.map_api import ArgoverseStaticMap

d = np.load("data/processed/val.npz")
origin, rot, sid, hist, fut = d["origin"], d["rot"], d["sid"], d["hist"], d["fut"]
mapf = np.load("outputs/map_val.npy")
e = np.load("outputs/ens_val.npz")
err, mean = e["err"], e["preds"].mean(0)

cols = ["dist_to_lane_m", "heading_vs_lane_deg", "in_intersection", "lanes_within_30m", "intersection_lanes_within_30m"]
df = pd.DataFrame(mapf, columns=cols)
df["heading_vs_lane_deg"] = np.degrees(df["heading_vs_lane_deg"])
df.insert(0, "scenario", [str(s)[:8] for s in sid])
df["final_error_6s_m"] = err
df["failure_over_10m"] = (err > 10).astype(int)
df.round(2).to_csv("outputs/map_features.csv", index=False)
print(df.round(2).head(8).to_string(index=False))

bad = np.where((mapf[:, 2] == 1) & (err > 10))[0]
good = np.where((mapf[:, 2] == 0) & (err < 3))[0]
picks = [("FAILURE", bad[0] if len(bad) else int(np.argmax(err))),
         ("GOOD", good[0] if len(good) else int(np.argmin(err)))]

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
for ax, (label, i) in zip(axes, picks):
    s = str(sid[i])
    m = ArgoverseStaticMap.from_json(Path("data/val") / s / f"log_map_archive_{s}.json")
    for ls in m.vector_lane_segments.values():
        c = m.get_lane_segment_centerline(ls.id)[:, :2]
        p = (c - origin[i]) @ rot[i].T
        ax.plot(p[:, 0], p[:, 1], color="orange" if ls.is_intersection else "lightgray", lw=1.5 if ls.is_intersection else 1)
    ax.plot(*hist[i].T, "b-", lw=3, label="history (2 s)")
    ax.plot(*fut[i].T, "g-", lw=3, label="true future (6 s)")
    ax.plot(*mean[i].T, "r--", lw=3, label="ensemble prediction")
    ax.plot(0, 0, "ko", ms=8)
    ax.set_xlim(-100, 130); ax.set_ylim(-115, 115); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    f = mapf[i]
    ax.set_title(f"{label} (error {err[i]:.1f} m)\ndist to lane {f[0]:.1f} m | heading vs lane {np.degrees(f[1]):.0f} deg | "
                 f"in intersection {int(f[2])} | lanes within 30 m {int(f[3])} ({int(f[4])} intersection)", fontsize=9)
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Lane-map features (orange lanes = intersection, black dot = vehicle position)")
fig.tight_layout()
fig.savefig("outputs/map_features_demo.png", dpi=130)
print("saved outputs/map_features_demo.png and outputs/map_features.csv")
