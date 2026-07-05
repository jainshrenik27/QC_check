# test_single_image.py
import sys, warnings, yaml
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

from qc_core.blur_assessor     import BlurAssessor
from qc_core.noise_assessor    import NoiseAssessor
from qc_core.contrast_assessor import ContrastAssessor
from qc_core.qc_classifier     import QCClassifier

# ── load config ───────────────────────────────────────────────────────────────
with open("config/qc_config.yaml") as f:
    config = yaml.safe_load(f)

# ── load image ────────────────────────────────────────────────────────────────
IMAGE_PATH = "a0049a31-9c56-49e0-bca2-fd88ce54ffed.jpg"
img = np.array(Image.open(IMAGE_PATH).convert("L")).astype(np.float32)

# ── run assessors ─────────────────────────────────────────────────────────────
blur_r     = BlurAssessor(config["blur"]).assess(img)
noise_r    = NoiseAssessor(config["noise"]).assess(img)
contrast_r = ContrastAssessor({
    "contrast": config["contrast"],
    "exposure": config["exposure"],
}).assess(img)

classifier = QCClassifier(config)
qc = classifier.classify(blur_r, noise_r, contrast_r, file_path=IMAGE_PATH)

# ── print results ─────────────────────────────────────────────────────────────
print("=" * 50)
print(f"  File     : {IMAGE_PATH}")
print(f"  Grade    : {qc.grade}")
print(f"  QC Score : {qc.qc_score:.1f} / 100")
print("=" * 50)
print(f"  Blur score      : {qc.blur_score:.1f}  ({blur_r.category})")
print(f"    Laplacian var : {blur_r.laplacian_var:.1f}")
print(f"    Tenengrad     : {blur_r.tenengrad:.1f}")
print(f"    FFT ratio     : {blur_r.fft_ratio:.3f}")
print(f"  Noise score     : {qc.noise_score:.1f}  ({noise_r.category})")
print(f"    SNR           : {noise_r.snr_db:.1f} dB")
print(f"    Sigma est     : {noise_r.sigma_est:.1f}")
print(f"  Contrast score  : {qc.contrast_score:.1f}  ({contrast_r.category})")
print(f"    Michelson     : {contrast_r.michelson_contrast:.3f}")
print(f"    Dynamic range : {contrast_r.dynamic_range:.1f}")
print(f"    Mean intensity: {contrast_r.mean_intensity:.1f}")
print(f"    Overexposed   : {contrast_r.is_overexposed}")
print(f"    Underexposed  : {contrast_r.is_underexposed}")
print(f"  Flags    : {qc.flags}")
print("=" * 50)

# ── visualise ─────────────────────────────────────────────────────────────────
GRADE_COLOURS = {"A": "#22c55e", "B": "#f59e0b", "C": "#f97316", "D": "#ef4444"}
colour = GRADE_COLOURS.get(qc.grade, "white")

fig = plt.figure(figsize=(14, 5))
fig.patch.set_facecolor("#0d1117")
gs  = gridspec.GridSpec(1, 2, width_ratios=[1, 1.2], wspace=0.3)

# left — image
ax_img = fig.add_subplot(gs[0])
ax_img.imshow(img, cmap="gray", aspect="auto")
ax_img.set_title(
    f"Grade {qc.grade}  |  QC Score: {qc.qc_score:.1f}",
    color=colour, fontsize=13, fontweight="bold"
)
for spine in ax_img.spines.values():
    spine.set_edgecolor(colour)
    spine.set_linewidth(3)
ax_img.set_xticks([])
ax_img.set_yticks([])

# right — bar chart
ax_bar = fig.add_subplot(gs[1])
ax_bar.set_facecolor("#161b22")
metrics     = ["Blur", "Noise", "Contrast", "QC Score"]
values      = [qc.blur_score, qc.noise_score, qc.contrast_score, qc.qc_score]
bar_colours = ["#3b82f6", "#8b5cf6", "#06b6d4", colour]
bars = ax_bar.barh(metrics, values, color=bar_colours, height=0.5)
ax_bar.set_xlim(0, 100)
ax_bar.axvline(x=80, color="#22c55e", linestyle="--", alpha=0.5, label="Grade A (80)")
ax_bar.axvline(x=60, color="#f59e0b", linestyle="--", alpha=0.5, label="Grade B (60)")
ax_bar.axvline(x=40, color="#f97316", linestyle="--", alpha=0.5, label="Grade C (40)")
for bar, val in zip(bars, values):
    ax_bar.text(val + 1, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}", va="center", color="white", fontsize=10)
ax_bar.set_xlabel("Score (0-100)", color="white")
ax_bar.tick_params(colors="white")
ax_bar.spines["bottom"].set_color("#444")
ax_bar.spines["top"].set_visible(False)
ax_bar.spines["right"].set_visible(False)
ax_bar.spines["left"].set_color("#444")
ax_bar.legend(fontsize=8, facecolor="#1e293b", labelcolor="white", loc="lower right")
ax_bar.set_title("Score breakdown", color="white", fontsize=11)

flags_text = "\n".join(qc.flags) if qc.flags else "No flags"
fig.text(0.5, -0.02, f"Flags: {flags_text}",
         ha="center", color="#94a3b8", fontsize=8)

plt.savefig("single_image_qc_result.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
print("Saved: single_image_qc_result.png")
plt.show()