import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

m = ["Constant\nvelocity", "Kalman\nfilter", "LSTM", "LSTM ensemble\n(3 models)"]
f = [11.77, 11.77, 9.92, 9.98]
b = ax[0].bar(m, f, color=["#999999", "#999999", "#2a7ab9", "#2a7ab9"])
ax[0].bar_label(b, fmt="%.2f")
ax[0].set_ylabel("minFDE at 6 s (m), lower is better")
ax[0].set_title("Trajectory prediction error (val, 1,000 scenes)")

s = ["Map\nfeatures", "Ensemble\ndisagreement", "Motion +\ndisagreement", "Motion + disagr.\n+ map"]
a = [0.578, 0.632, 0.710, 0.721]
b = ax[1].bar(s, a, color=["#999999", "#d98a2b", "#2a9d5c", "#2a9d5c"])
ax[1].bar_label(b, fmt="%.3f")
ax[1].axhline(0.5, color="red", ls="--", lw=1)
ax[1].set_ylim(0.4, 0.8)
ax[1].set_ylabel("AUROC, higher is better (red = chance)")
ax[1].set_title("Failure detection (final error > 10 m)")

fig.tight_layout()
fig.savefig("outputs/summary_results.png", dpi=130)
print("saved outputs/summary_results.png")
