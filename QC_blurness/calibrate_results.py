"""
calibrate_thresholds.py
────────────────────────
Run this AFTER qc_results are generated to get data-driven thresholds
for ALL 6 blur metrics from your actual dataset.

Usage:
    python calibrate_thresholds.py --metrics qc_results_calibrated/metrics.csv

Prints the exact values to paste into config/qc_config.yaml.
"""

import argparse
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--metrics", default="qc_results_calibrated/metrics.csv")
args = parser.parse_args()

df = pd.read_csv(args.metrics)
print(f"\nDataset: {args.metrics}  ({len(df)} images)\n")
print("=" * 60)

metrics = {
    # (column_name, direction, yaml_key)
    "blur_laplacian_var":  ("higher_better", "laplacian"),
    "blur_fft_ratio":      ("higher_better", "fft_ratio"),
    "blur_fwhm":           ("lower_better",  "fwhm"),
    "blur_efc":            ("lower_better",  "efc"),
    "blur_fber":           ("higher_better", "fber"),
    "blur_norm_gradient":  ("higher_better", "norm_gradient"),
}

print("\nPaste this into config/qc_config.yaml under 'blur:':\n")

for col, (direction, yaml_key) in metrics.items():
    if col not in df.columns:
        print(f"  # {yaml_key}: column '{col}' not found in CSV — re-run run_qc.py first")
        continue

    vals = df[col].dropna()
    p10  = round(float(vals.quantile(0.10)), 4)
    p25  = round(float(vals.quantile(0.25)), 4)
    p50  = round(float(vals.quantile(0.50)), 4)
    p75  = round(float(vals.quantile(0.75)), 4)
    p90  = round(float(vals.quantile(0.90)), 4)

    print(f"  # {yaml_key} — p10={p10}  p25={p25}  p50={p50}  p75={p75}  p90={p90}")

    if direction == "higher_better":
        good = p50
        mod  = p10
        print(f"  {yaml_key}:")
        print(f"    good:     {good}   # p50 — top half of your data")
        print(f"    moderate: {mod}    # p10 — bottom 10% is Poor")
    else:
        good = p25
        mod  = p75
        print(f"  {yaml_key}:")
        print(f"    good:     {good}   # p25 — bottom quarter is sharp")
        print(f"    moderate: {mod}    # p75 — above this is Poor")
    print()

print("=" * 60)
print("\nWeights recommendation (blur only mode):")
print("""
  weights:
    laplacian:      0.35
    tenengrad:      0.00   # keep disabled for spine MRI
    fft_ratio:      0.25
    fwhm:           0.20
    efc:            0.10
    fber:           0.05
    norm_gradient:  0.05
""")