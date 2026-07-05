# show_all_grades.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pydicom, sys, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

df = pd.read_csv("qc_results_drsudhir/metrics.csv")

GRADES  = ["A", "B", "C", "D"]
COLOURS = {"A": "#22c55e", "B": "#f59e0b", "C": "#f97316", "D": "#ef4444"}
N       = 5   # images per grade

# pick N evenly spread across qc_score range for each grade
picks = {}
for grade in GRADES:
    sub = df[df["grade"] == grade].sort_values("qc_score")
    if len(sub) == 0:
        picks[grade] = []
    elif len(sub) <= N:
        picks[grade] = [sub.iloc[i] for i in range(len(sub))]
    else:
        idxs = np.linspace(0, len(sub)-1, N, dtype=int)
        picks[grade] = [sub.iloc[i] for i in idxs]

# count actual rows needed
rows = sum(1 for g in GRADES if picks[g])
cols = N

fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.8))
fig.patch.set_facecolor("#0d1117")

# make axes always 2D
if rows == 1:
    axes = [axes]
axes = list(axes)

row_idx = 0
for grade in GRADES:
    grade_picks = picks[grade]
    if not grade_picks:
        continue

    for col_idx in range(cols):
        ax = axes[row_idx][col_idx]
        ax.set_facecolor("#161b22")

        if col_idx < len(grade_picks):
            r = grade_picks[col_idx]
            try:
                ds     = pydicom.dcmread(r["file_path"])
                pixels = ds.pixel_array.astype(float)
                pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min() + 1e-9)
                ax.imshow(pixels, cmap="gray", aspect="auto")

                ax.set_title(
                    f"QC {r['qc_score']:.0f}  Blur {r['blur_score']:.0f}",
                    color=COLOURS[grade], fontsize=8, fontweight="bold", pad=4
                )
            except Exception as e:
                ax.text(0.5, 0.5, f"Load error\n{str(e)[:40]}",
                        ha="center", va="center", color="white",
                        fontsize=7, transform=ax.transAxes, wrap=True)
        else:
            # empty slot — no image for this grade
            ax.text(0.5, 0.5, "—", ha="center", va="center",
                    color="#444", fontsize=20, transform=ax.transAxes)

        for spine in ax.spines.values():
            spine.set_edgecolor(COLOURS[grade])
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])

        # grade label on leftmost column only
        if col_idx == 0:
            ax.set_ylabel(
                f"Grade {grade}\n({len(df[df['grade']==grade])} imgs)",
                color=COLOURS[grade], fontsize=10, fontweight="bold",
                rotation=0, labelpad=60, va="center"
            )

    row_idx += 1

fig.suptitle("Dr Sudhir LS Spine — sample images per grade",
             color="white", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("drsudhir_all_grades.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
print("Saved: drsudhir_all_grades.png")
plt.show()