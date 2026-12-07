import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from av2.datasets.motion_forecasting import scenario_serialization
from av2.map.map_api import ArgoverseStaticMap

root = Path("data/train")
sid = sorted(os.listdir(root))[0]
d = root / sid
scenario = scenario_serialization.load_argoverse_scenario_parquet(d / f"scenario_{sid}.parquet")
smap = ArgoverseStaticMap.from_json(d / f"log_map_archive_{sid}.json")

print("scenario:", sid, "| city:", scenario.city_name)
print("tracks:", len(scenario.tracks), "| timesteps:", len(scenario.timestamps_ns), "| focal:", scenario.focal_track_id)

fig, ax = plt.subplots(figsize=(9, 9))
for ls in smap.vector_lane_segments.values():
    c = smap.get_lane_segment_centerline(ls.id)
    ax.plot(c[:, 0], c[:, 1], color="lightgray", lw=1)

for t in scenario.tracks:
    obs = [(s.position[0], s.position[1]) for s in t.object_states if s.observed]
    fut = [(s.position[0], s.position[1]) for s in t.object_states if not s.observed]
    focal = t.track_id == scenario.focal_track_id
    if obs:
        ax.plot(*zip(*obs), color="red" if focal else "steelblue", lw=2 if focal else 1)
    if fut:
        ax.plot(*zip(*fut), color="red" if focal else "steelblue", lw=2 if focal else 1, ls="--")

ax.set_aspect("equal")
ax.set_title(f"Scenario {sid[:8]} (solid = past, dashed = future, red = focal)")
os.makedirs("outputs", exist_ok=True)
fig.savefig("outputs/scene_sample.png", dpi=120)
print("saved outputs/scene_sample.png")
