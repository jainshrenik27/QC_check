# show_grade_examples.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pydicom
import sys
sys.path.insert(0, ".")

df = pd.read_csv("qc_results_production/metrics.csv")

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle("One example per QC Grade", fontsize=14, fontweight="bold")

for ax, grade in zip(axes, ["A", "B", "C", "D"]):
    subset = df[df["grade"] == grade]
    if subset.empty:
        ax.text(0.5, 0.5, f"No Grade {grade}\nimages found",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        continue

    # Pick the image closest to the median QC score for that grade
    median_score = subset["qc_score"].median()
    row = subset.iloc[(subset["qc_score"] - median_score).abs().argsort()[:1]].iloc[0]

    try:
        ds     = pydicom.dcmread(row["file_path"])
        pixels = ds.pixel_array.astype(float)
        pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min() + 1e-9)

        colours = {"A": "green", "B": "yellowgreen", "C": "orange", "D": "red"}
        ax.imshow(pixels, cmap="gray", aspect="auto")
        ax.set_title(
            f"Grade {grade}\n"
            f"QC: {row['qc_score']:.1f}  Blur: {row['blur_score']:.1f}\n"
            f"Noise: {row['noise_score']:.1f}  Contrast: {row['contrast_score']:.1f}",
            color=colours[grade], fontsize=9, fontweight="bold"
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(colours[grade])
            spine.set_linewidth(3)
        ax.set_xticks([])
        ax.set_yticks([])

    except Exception as e:
        ax.text(0.5, 0.5, f"Could not load\n{e}",
                ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.axis("off")

plt.tight_layout()
plt.savefig("grade_examples.png", dpi=150, bbox_inches="tight")
print("Saved: grade_examples.png")
plt.show()