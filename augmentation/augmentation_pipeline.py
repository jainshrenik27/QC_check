"""
augmentation/augmentation_pipeline.py
──────────────────────────────────────
Orchestrates blur + noise augmentation for an entire dataset.

Strategy
────────
  - Load each DICOM, run QC assessment.
  - Grade C & D images: generate many blur + noise variants.
  - Grade B images:      generate a smaller set of light variants.
  - Grade A images:      optionally copy unchanged (or skip augmentation).
  - Save augmented images as PNG (or NPY) with QC labels in metadata CSV.

Output folder structure
───────────────────────
  augmented_data/
    ├── original/               ← original images (all grades)
    ├── gaussian_blur/
    ├── motion_blur/
    ├── gaussian_noise/
    ├── rician_noise/
    ├── salt_pepper/
    ├── combined/               ← blur + noise together
    └── augmentation_log.csv   ← one row per output file
"""

from __future__ import annotations

import csv
import logging
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from augmentation.blur_augmentor  import BlurAugmentor
from augmentation.noise_augmentor import NoiseAugmentor

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


# ─────────────────────────────────────────────────────────────────────────────

class AugmentationPipeline:
    """
    Full dataset augmentation pipeline.

    Parameters
    ----------
    config : dict
        Full qc_config.yaml dict.
    output_dir : str | Path
        Root directory where augmented images will be saved.
    seed : int
        Random seed for reproducibility.
    """

    SUBDIRS = [
        "original", "gaussian_blur", "motion_blur",
        "gaussian_noise", "rician_noise", "salt_pepper", "combined",
    ]

    def __init__(
        self,
        config:     dict,
        output_dir: str | Path,
        seed:       int = 42,
    ):
        aug_cfg          = config.get("augmentation", {})
        self.blur_aug    = BlurAugmentor(aug_cfg.get("blur",  {}))
        self.noise_aug   = NoiseAugmentor(aug_cfg.get("noise", {}), seed=seed)
        self.combined_cfg = aug_cfg.get("combined", {})
        self.aug_grades  = set(aug_cfg.get("augment_grades", ["C", "D"]))
        self.aug_b       = aug_cfg.get("augment_grade_B", True)
        self.rng         = np.random.default_rng(seed)

        self.output_dir = Path(output_dir)
        for sub in self.SUBDIRS:
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)

        self.log_path = self.output_dir / "augmentation_log.csv"
        self._init_log()

    # ── public entry point ────────────────────────────────────────────────────

    def process_image(
        self,
        image:      np.ndarray,
        grade:      str,
        source_path: str,
        label:      Optional[str] = None,
    ) -> List[str]:
        """
        Augment a single image according to its QC grade.

        Returns list of output file paths.
        """
        stem  = Path(source_path).stem
        ts    = int(time.time() * 1000)
        saved = []

        # Always save original
        orig_path = self._save(image, "original", f"{stem}_original", label)
        saved.append(orig_path)
        self._log_row(source_path, orig_path, "original", {}, grade, label)

        # Decide augmentation level
        if grade in self.aug_grades:
            # Heavy augmentation — all types
            saved += self._augment_heavy(image, stem, grade, source_path, label)
        elif grade == "B" and self.aug_b:
            # Light augmentation — small Gaussian blur + Rician noise only
            saved += self._augment_light(image, stem, grade, source_path, label)
        else:
            # Grade A — no augmentation
            logger.debug("Grade A — skipping augmentation for %s", stem)

        return saved

    def process_dataset(
        self,
        image_grade_pairs: List[tuple],   # (image_array, grade, source_path, label)
    ) -> List[str]:
        """
        Process multiple images.

        Parameters
        ----------
        image_grade_pairs : list of (image, grade, source_path, label)
        """
        all_paths = []
        total = len(image_grade_pairs)
        for i, (img, grade, src, label) in enumerate(image_grade_pairs, 1):
            logger.info("[%d/%d] Augmenting %s (grade=%s)", i, total, src, grade)
            paths = self.process_image(img, grade, src, label)
            all_paths.extend(paths)
        logger.info("Augmentation complete. %d total files written.", len(all_paths))
        return all_paths

    # ── augmentation strategies ───────────────────────────────────────────────

    def _augment_heavy(
        self,
        image:       np.ndarray,
        stem:        str,
        grade:       str,
        source_path: str,
        label:       Optional[str],
    ) -> List[str]:
        saved = []

        # Gaussian blur
        for aug, meta in self.blur_aug.generate_all_gaussian(image):
            fname = f"{stem}_gblu_s{meta['sigma']}"
            p = self._save(aug, "gaussian_blur", fname, label)
            self._log_row(source_path, p, "gaussian_blur", meta, grade, label)
            saved.append(p)

        # Motion blur
        for aug, meta in self.blur_aug.generate_all_motion(image):
            fname = f"{stem}_mblu_k{meta['kernel']}_a{meta['angle']}"
            p = self._save(aug, "motion_blur", fname, label)
            self._log_row(source_path, p, "motion_blur", meta, grade, label)
            saved.append(p)

        # Gaussian noise
        for aug, meta in self.noise_aug.generate_all_gaussian(image):
            fname = f"{stem}_gnoi_s{meta['std']}"
            p = self._save(aug, "gaussian_noise", fname, label)
            self._log_row(source_path, p, "gaussian_noise", meta, grade, label)
            saved.append(p)

        # Rician noise (MRI-realistic)
        for aug, meta in self.noise_aug.generate_all_rician(image):
            fname = f"{stem}_rnoi_s{meta['std']}"
            p = self._save(aug, "rician_noise", fname, label)
            self._log_row(source_path, p, "rician_noise", meta, grade, label)
            saved.append(p)

        # Salt & Pepper
        for aug, meta in self.noise_aug.generate_all_sp(image):
            fname = f"{stem}_sp_a{meta['amount']}"
            p = self._save(aug, "salt_pepper", fname, label)
            self._log_row(source_path, p, "salt_pepper", meta, grade, label)
            saved.append(p)

        # Combined blur + noise
        n_comb = self.combined_cfg.get("num_combined", 3)
        sig_lo, sig_hi = self.combined_cfg.get("blur_sigma_range", [0.5, 2.0])
        noi_lo, noi_hi = self.combined_cfg.get("noise_std_range",  [5,   20])
        for i in range(n_comb):
            sigma = float(self.rng.uniform(sig_lo, sig_hi))
            nstd  = float(self.rng.uniform(noi_lo, noi_hi))
            blurred = self.blur_aug.gaussian_blur(image, sigma)
            noisy   = self.noise_aug.rician_noise(blurred, nstd)
            meta    = {"type": "combined", "blur_sigma": sigma, "noise_std": nstd}
            fname   = f"{stem}_comb_{i}_s{sigma:.1f}_n{nstd:.0f}"
            p = self._save(noisy, "combined", fname, label)
            self._log_row(source_path, p, "combined", meta, grade, label)
            saved.append(p)

        return saved

    def _augment_light(
        self,
        image:       np.ndarray,
        stem:        str,
        grade:       str,
        source_path: str,
        label:       Optional[str],
    ) -> List[str]:
        """Light augmentation for grade-B images."""
        saved = []
        light_sigmas = [0.5, 1.0]
        light_rstds  = [5, 10]

        for sigma in light_sigmas:
            aug  = self.blur_aug.gaussian_blur(image, sigma)
            meta = {"type": "gaussian_blur", "sigma": sigma}
            fname = f"{stem}_gblu_s{sigma}"
            p = self._save(aug, "gaussian_blur", fname, label)
            self._log_row(source_path, p, "gaussian_blur", meta, grade, label)
            saved.append(p)

        for std in light_rstds:
            aug  = self.noise_aug.rician_noise(image, std)
            meta = {"type": "rician_noise", "std": std}
            fname = f"{stem}_rnoi_s{std}"
            p = self._save(aug, "rician_noise", fname, label)
            self._log_row(source_path, p, "rician_noise", meta, grade, label)
            saved.append(p)

        return saved

    # ── file saving ───────────────────────────────────────────────────────────

    def _save(
        self,
        image: np.ndarray,
        subdir: str,
        name:   str,
        label:  Optional[str],
    ) -> str:
        """Save image as PNG (or NPY as fallback). Returns file path."""
        label_prefix = f"{label}_" if label else ""
        filename = f"{label_prefix}{name}.png"
        fpath    = self.output_dir / subdir / filename

        img8 = self._to_uint8(image)
        if _CV2:
            cv2.imwrite(str(fpath), img8)
        else:
            try:
                from PIL import Image
                Image.fromarray(img8).save(str(fpath))
            except ImportError:
                # Final fallback: save as NPY
                fpath = fpath.with_suffix(".npy")
                np.save(str(fpath), image)

        return str(fpath)

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        img = image.astype(np.float64)
        vmin, vmax = img.min(), img.max()
        if vmax > vmin:
            img = (img - vmin) / (vmax - vmin) * 255
        return np.clip(img, 0, 255).astype(np.uint8)

    # ── logging ───────────────────────────────────────────────────────────────

    def _init_log(self):
        if not self.log_path.exists():
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "source_path", "output_path", "aug_type",
                    "aug_params", "qc_grade", "label", "created_at",
                ])

    def _log_row(
        self,
        source:     str,
        output:     str,
        aug_type:   str,
        params:     dict,
        grade:      str,
        label:      Optional[str],
    ):
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                source, output, aug_type,
                str(params), grade, label or "",
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ])