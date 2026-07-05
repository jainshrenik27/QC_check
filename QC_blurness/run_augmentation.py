"""
run_augmentation.py
────────────────────
CLI entry point — augment a dataset of images (PNG / NPY) with blur and noise
variants for QC-robust model training.

Usage
─────
  # Augment everything from a QC-assessed CSV
  python run_augmentation.py \
      --input    /path/to/original_images \
      --metrics  ./qc_results/metrics.csv \
      --output   ./augmented_data \
      --strategy all

  # Only generate blur variants
  python run_augmentation.py \
      --input  /path/to/original_images \
      --output ./augmented_data \
      --strategy blur

  # Augment only grade C and D images
  python run_augmentation.py \
      --input    /path/to/original_images \
      --metrics  ./qc_results/metrics.csv \
      --output   ./augmented_data \
      --grades   C D
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("run_augmentation")


def load_config(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    except Exception:
        return {
            "augmentation": {
                "blur": {
                    "gaussian_sigmas": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                    "motion_kernels":  [3, 5, 7, 9, 11, 15],
                    "motion_angles":   [0, 45, 90, 135],
                },
                "noise": {
                    "gaussian_stds": [5, 10, 15, 20, 25],
                    "rician_stds":   [5, 10, 15, 20],
                    "sp_amounts":    [0.01, 0.02, 0.05],
                },
                "combined": {
                    "blur_sigma_range": [0.5, 2.0],
                    "noise_std_range":  [5,   20],
                    "num_combined":     3,
                },
                "augment_grades":  ["C", "D"],
                "augment_grade_B": True,
            }
        }


def load_metrics_csv(csv_path: str) -> dict:
    """Return dict of {file_path: grade} from metrics CSV."""
    mapping = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            fp    = row.get("file_path", "")
            grade = row.get("grade", "B")
            if fp:
                mapping[fp] = grade
    return mapping


def collect_images(input_dir: Path) -> list[Path]:
    """Collect PNG and NPY files recursively."""
    files = list(input_dir.rglob("*.png")) + list(input_dir.rglob("*.npy"))
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(
        description="QC-aware DICOM augmentation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",    required=True, help="Folder of source images (PNG/NPY)")
    parser.add_argument("--output",   default="./augmented_data")
    parser.add_argument("--metrics",  default=None,  help="QC metrics CSV (optional)")
    parser.add_argument("--config",   default="config/qc_config.yaml")
    parser.add_argument("--strategy", default="all",
                        choices=["all", "blur", "noise", "combined"],
                        help="Augmentation strategy")
    parser.add_argument("--grades",   nargs="+", default=["C", "D"],
                        help="Grades to augment heavily (e.g. C D)")
    parser.add_argument("--default_grade", default="B",
                        help="Grade to assign when no metrics CSV provided")
    parser.add_argument("--label_col", default="label",
                        help="Column name for class label in metrics CSV")
    args = parser.parse_args()

    config      = load_config(args.config)
    output_dir  = Path(args.output)
    input_dir   = Path(args.input)

    # Override augment_grades from CLI
    config["augmentation"]["augment_grades"] = args.grades

    # ── Load metrics if provided ──────────────────────────────────────────────
    grade_map: dict = {}
    label_map: dict = {}
    if args.metrics and Path(args.metrics).exists():
        with open(args.metrics, newline="") as f:
            for row in csv.DictReader(f):
                fp    = row.get("file_path", "")
                grade = row.get("grade", args.default_grade)
                label = row.get(args.label_col, "unknown")
                if fp:
                    grade_map[fp] = grade
                    label_map[fp] = label
        logger.info("Loaded %d entries from metrics CSV", len(grade_map))

    # ── Collect images ────────────────────────────────────────────────────────
    image_files = collect_images(input_dir)
    if not image_files:
        logger.error("No PNG or NPY files found in %s", input_dir)
        sys.exit(1)
    logger.info("Found %d images to augment", len(image_files))

    # ── Initialise pipeline ───────────────────────────────────────────────────
    try:
        from augmentation.augmentation_pipeline import AugmentationPipeline
    except ImportError as e:
        logger.error("Import error: %s\nRun: pip install -r requirements.txt", e)
        sys.exit(1)

    pipeline = AugmentationPipeline(config, output_dir)

    # ── Load image helper ─────────────────────────────────────────────────────
    import numpy as np
    try:
        import cv2
        _cv2 = True
    except ImportError:
        _cv2 = False

    def load_image(path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(str(path))
        if _cv2:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img
        from PIL import Image
        return np.array(Image.open(path).convert("L"))

    # ── Process ───────────────────────────────────────────────────────────────
    total_out = 0
    for i, img_path in enumerate(image_files, 1):
        try:
            image = load_image(img_path)
            grade = grade_map.get(str(img_path), args.default_grade)
            label = label_map.get(str(img_path), None)

            saved = pipeline.process_image(image, grade, str(img_path), label)
            total_out += len(saved)

            logger.info(
                "[%d/%d] %s | grade=%s → %d variants",
                i, len(image_files), img_path.name, grade, len(saved),
            )
        except Exception as exc:
            logger.warning("Skipping %s — %s", img_path.name, exc)

    logger.info("Augmentation complete. %d total files written.", total_out)
    logger.info("Log: %s", output_dir / "augmentation_log.csv")


if __name__ == "__main__":
    main()