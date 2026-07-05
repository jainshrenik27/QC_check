"""
training/dataset.py
────────────────────
QC-aware PyTorch Dataset.

Features
────────
  • Loads images from a directory (PNG / NPY) or from a CSV manifest.
  • Reads QC grades from augmentation_log.csv or metrics.csv.
  • Applies QC-weighted oversampling via WeightedRandomSampler so the
    training loop sees harder (blurrier / noisier) images more often.
  • Optional on-the-fly augmentation for additional stochastic variation.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# ── optional torch import ─────────────────────────────────────────────────────
try:
    import torch
    from torch.utils.data import Dataset, WeightedRandomSampler
    _TORCH = True
except ImportError:
    _TORCH = False
    logger.warning("torch not available — Dataset class cannot be used.")

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


# ─────────────────────────────────────────────────────────────────────────────

if _TORCH:
    class DicomQCDataset(Dataset):
        """
        Dataset that loads augmented images and provides QC-weighted sampling.

        Parameters
        ----------
        manifest_csv : str | Path
            Path to augmentation_log.csv or a custom CSV with columns:
            [output_path, label, qc_grade].
        grade_weights : dict
            Sampling weight per grade, e.g. {"A":1,"B":1.5,"C":3,"D":5}.
        image_size : tuple(int,int)
            Resize images to (H, W).
        transform : callable | None
            Additional torchvision transforms applied after loading.
        """

        GRADE_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3}

        def __init__(
            self,
            manifest_csv:  Union[str, Path],
            grade_weights: Dict[str, float],
            image_size:    Tuple[int, int] = (256, 256),
            transform:     Optional[Callable] = None,
        ):
            self.image_size    = image_size
            self.transform     = transform
            self.grade_weights = grade_weights

            self.records: List[dict] = []
            self._load_manifest(Path(manifest_csv))

            logger.info(
                "Dataset loaded: %d images (%s)",
                len(self.records),
                {g: sum(1 for r in self.records if r["grade"] == g)
                 for g in "ABCD"},
            )

        # ── Dataset interface ─────────────────────────────────────────────────

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> Tuple["torch.Tensor", int, str]:
            rec    = self.records[idx]
            image  = self._load_image(rec["path"])
            tensor = self._to_tensor(image)

            if self.transform:
                tensor = self.transform(tensor)

            label  = int(rec.get("label_idx", 0))
            grade  = rec["grade"]
            return tensor, label, grade

        # ── sampling ──────────────────────────────────────────────────────────

        def make_weighted_sampler(self) -> "WeightedRandomSampler":
            """
            Build a WeightedRandomSampler that upsamples C and D grade images.
            """
            weights = [
                self.grade_weights.get(r["grade"], 1.0)
                for r in self.records
            ]
            return WeightedRandomSampler(
                weights     = weights,
                num_samples = len(weights),
                replacement = True,
            )

        # ── internals ─────────────────────────────────────────────────────────

        def _load_manifest(self, csv_path: Path):
            if not csv_path.exists():
                raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")

            label_to_idx: Dict[str, int] = {}
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    path  = row.get("output_path") or row.get("file_path", "")
                    grade = row.get("qc_grade") or row.get("grade", "D")
                    label = row.get("label", "unknown")

                    if label not in label_to_idx:
                        label_to_idx[label] = len(label_to_idx)

                    if not Path(path).exists():
                        logger.debug("Skipping missing file: %s", path)
                        continue

                    self.records.append({
                        "path":      path,
                        "grade":     grade,
                        "label":     label,
                        "label_idx": label_to_idx[label],
                    })

        def _load_image(self, path: str) -> np.ndarray:
            if path.endswith(".npy"):
                img = np.load(path)
            elif _CV2:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise FileNotFoundError(f"Cannot read image: {path}")
                img = cv2.resize(img, (self.image_size[1], self.image_size[0]))
            else:
                from PIL import Image
                img = np.array(
                    Image.open(path).convert("L").resize(
                        (self.image_size[1], self.image_size[0])
                    )
                )
            return img.astype(np.float32) / 255.0

        def _to_tensor(self, image: np.ndarray) -> "torch.Tensor":
            if image.ndim == 2:
                image = image[np.newaxis, ...]   # (1, H, W)
            return torch.from_numpy(image)


# ─────────────────────────────────────────────────────────────────────────────

if _TORCH:
    class QCLossWrapper(torch.nn.Module):
        """
        Wraps a loss function and applies per-sample weights based on QC grade.

        Usage
        -----
        criterion = QCLossWrapper(
            base_loss    = torch.nn.CrossEntropyLoss(reduction='none'),
            grade_weights = {"A": 1.0, "B": 1.2, "C": 1.5, "D": 2.0},
        )
        loss = criterion(logits, targets, grades)
        """

        def __init__(
            self,
            base_loss:     "torch.nn.Module",
            grade_weights: Dict[str, float],
        ):
            super().__init__()
            self.base_loss    = base_loss
            self.grade_weights = grade_weights

        def forward(
            self,
            predictions: "torch.Tensor",
            targets:     "torch.Tensor",
            grades:      List[str],
        ) -> "torch.Tensor":
            per_sample_loss = self.base_loss(predictions, targets)  # (N,)
            weights = torch.tensor(
                [self.grade_weights.get(g, 1.0) for g in grades],
                device=per_sample_loss.device,
                dtype=per_sample_loss.dtype,
            )
            return (per_sample_loss * weights).mean()