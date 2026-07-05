# unzip_all.py
import zipfile
from pathlib import Path

source = Path("Ms. Chanda Devi Soni_MR_Study1")
output = Path("Ms. Chanda Devi Soni_MR_Study1/EXTRACTED")

output.mkdir(parents=True, exist_ok=True)

zips = list(source.rglob("*.zip"))
print(f"Found {len(zips)} zip files")

for i, zp in enumerate(zips, 1):
    extract_to = output / zp.stem
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, 'r') as z:
        z.extractall(extract_to)
    print(f"[{i}/{len(zips)}] Extracted {zp.name}")

# Verify
dcm_files = list(output.rglob("*.dcm"))
print(f"\nDone. Found {len(dcm_files)} .dcm files total")
print("Example path:", dcm_files[0] if dcm_files else "none found")