# show_ab_comparison.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pydicom
import sys, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

df = pd.read_csv("qc_results_chanda_calibrated/metrics.csv")

N = 10
COLOURS = {"A": "#22c55e", "B": "#f59e0b", "C": "#f97316", "D": "#ef4444"}

for grade in ["A", "B", "C", "D"]:
    sub = df[df["grade"] == grade].sort_values("qc_score")

    if len(sub) == 0:
        print(f"Grade {grade}: no images found — skipping")
        continue

    idxs       = np.linspace(0, len(sub)-1, min(N, len(sub)), dtype=int)
    grade_picks = [sub.iloc[i] for i in idxs]
    n_picks     = len(grade_picks)

    cols = min(5, n_picks)
    rows = max(1, int(np.ceil(n_picks / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*4))
    fig.patch.set_facecolor("#0d1117")

    # always make axes 2D
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [list(axes)]
    elif cols == 1:
        axes = [[ax] for ax in axes]
    else:
        axes = [list(row) for row in axes]

    for idx in range(rows * cols):
        row_i = idx // cols
        col_i = idx % cols
        ax    = axes[row_i][col_i]
        ax.set_facecolor("#161b22")

        if idx < len(grade_picks):
            r = grade_picks[idx]
            try:
                ds     = pydicom.dcmread(r["file_path"])
                pixels = ds.pixel_array.astype(float)
                pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min() + 1e-9)
                ax.imshow(pixels, cmap="gray", aspect="auto")
            except Exception as e:
                ax.text(0.5, 0.5, f"Error\n{str(e)[:30]}",
                        ha="center", va="center", color="white",
                        fontsize=7, transform=ax.transAxes)

            ax.set_title(
                f"QC:{r['qc_score']:.0f}  Blur:{r['blur_score']:.0f}\n"
                f"Noise:{r['noise_score']:.0f}  Contrast:{r['contrast_score']:.0f}",
                color=COLOURS[grade], fontsize=8, fontweight="bold", pad=4
            )
            flags = str(r.get("flags", ""))
            if flags and flags != "nan":
                short = flags.replace("EXPOSURE_","").replace("CONTRAST_","").replace("BLUR_","")
                ax.set_xlabel(short[:50], color="#94a3b8", fontsize=6)
        else:
            # empty slot
            ax.axis("off")

        for spine in ax.spines.values():
            spine.set_edgecolor(COLOURS[grade])
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Ms. Chanda Devi Soni — Grade {grade} ({len(sub)} images total)",
        color="white", fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    out = f"chanda_grade_{grade}_samples.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved: {out}")
    plt.show()