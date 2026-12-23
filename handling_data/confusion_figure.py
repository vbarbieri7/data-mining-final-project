"""Figure 1: confusion matrices of the four final models (test_masked, 6,000 reviews).
Usage: python confusion_figure.py figure1_confusion_matrices.png"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CLASSES = ["negative", "neutral", "positive"]
MODELS = {  # rows = actual, columns = predicted
    "DistilBERT": [[391, 198, 30], [175, 767, 276], [86, 867, 3210]],
    "Random forest": [[299, 173, 147], [154, 618, 446], [132, 676, 3355]],
    "Logistic regression": [[342, 195, 82], [261, 598, 359], [311, 842, 3010]],
    "J48 decision tree": [[325, 187, 107], [384, 502, 332], [582, 1191, 2390]],
}
cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#1f5fae"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.6))
for i, (ax, (name, m)) in enumerate(zip(axes.flat, MODELS.items())):
    share = [[v / sum(row) for v in row] for row in m]
    ax.imshow(share, cmap=cmap, vmin=0, vmax=0.85)
    for r in range(3):
        for c in range(3):
            ax.text(c, r, f"{share[r][c]:.0%}\n({m[r][c]:,})", ha="center", va="center",
                    color="white" if share[r][c] > 0.45 else "#191919",
                    fontweight="bold" if r == c else "normal")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(name, fontweight="bold", fontsize=11.5)
    if i >= 2:
        ax.set_xlabel("predicted class")
    if i % 2 == 0:
        ax.set_ylabel("actual class")
fig.tight_layout(h_pad=2, w_pad=2)
fig.savefig(sys.argv[1], dpi=200, facecolor="white")
