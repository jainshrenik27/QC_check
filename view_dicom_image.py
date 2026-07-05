# view_dicom_image.py
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

study = r"Dr Sudhir_LS Spine\EXTRACTED\1.2.156.112605.158716359694426.260505053926.2.15220.12760"

# collect all files
files = [f for f in Path(study).rglob("*") 
         if f.is_file() and (f.suffix.lower()==".dcm" or f.suffix=="")]

print(f"Found {len(files)} files")

# show 5 sample slices
fig, axes = plt.subplots(1, 5, figsize=(20, 5))
fig.patch.set_facecolor("#0d1117")

step = max(1, len(files)//5)
samples = files[::step][:5]

for ax, f in zip(axes, samples):
    try:
        ds     = pydicom.dcmread(str(f))
        pixels = ds.pixel_array.astype(float)
        pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min() + 1e-9)
        ax.imshow(pixels, cmap="gray")
        ax.set_title(f.name[:15], color="white", fontsize=8)
        ax.axis("off")
    except Exception as e:
        ax.text(0.5,0.5,str(e),color="red",
                ha="center",va="center",transform=ax.transAxes,fontsize=7)
        ax.axis("off")

plt.suptitle("Sample DICOM slices — Dr Sudhir LS Spine", 
             color="white", fontsize=12)
plt.tight_layout()

# save as PNG
plt.savefig("sample_slices.png", dpi=150, 
            bbox_inches="tight", facecolor=fig.get_facecolor())
print("Saved: sample_slices.png")
plt.show()