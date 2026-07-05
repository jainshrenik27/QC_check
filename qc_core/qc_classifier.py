"""
qc_core/qc_classifier.py
────────────────────────
Combines blur, noise and contrast scores into a single composite QC score
and assigns a quality grade (A / B / C / D).

Grade  Score    Interpretation
─────  ───────  ──────────────────────────────────────────────────
  A    80–100   Excellent — safe for inference, highest confidence
  B    60– 79   Good      — minor issues, usable
  C    40– 59   Moderate  — flag for review, augment for training
  D     0– 39   Poor      — exclude from production, augment heavily

Also generates structured QC flags for audit / monitoring.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from qc_core.blur_assessor     import BlurResult
from qc_core.noise_assessor    import NoiseResult
from qc_core.contrast_assessor import ContrastResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QCResult:
    # Input info
    file_path:   str  = ""
    patient_id:  str  = ""
    study_uid:   str  = ""
    series_uid:  str  = ""

    # Sub-scores  (0-100)
    blur_score:     float = 0.0
    noise_score:    float = 0.0
    contrast_score: float = 0.0

    # Composite
    qc_score: float = 0.0
    grade:    str   = "D"

    # Categories from individual assessors
    blur_category:     str  = "Unknown"
    noise_category:    str  = "Unknown"
    contrast_category: str  = "Unknown"

    # Exposure flags
    is_underexposed: bool = False
    is_overexposed:  bool = False

    # Detailed metrics
    blur_metrics:     Dict = field(default_factory=dict)
    noise_metrics:    Dict = field(default_factory=dict)
    contrast_metrics: Dict = field(default_factory=dict)

    # QC flags  (human-readable warnings)
    flags: List[str] = field(default_factory=list)

    # Timestamp
    assessed_at: float = field(default_factory=time.time)

    # ── convenience ──────────────────────────────────────────────────────────

    def to_flat_dict(self) -> Dict:
        """Flatten to a 1-level dict suitable for CSV / DataFrame row."""
        d = {
            "file_path":          self.file_path,
            "patient_id":         self.patient_id,
            "study_uid":          self.study_uid,
            "series_uid":         self.series_uid,
            "blur_score":         round(self.blur_score,    2),
            "noise_score":        round(self.noise_score,   2),
            "contrast_score":     round(self.contrast_score,2),
            "qc_score":           round(self.qc_score,      2),
            "grade":              self.grade,
            "blur_category":      self.blur_category,
            "noise_category":     self.noise_category,
            "contrast_category":  self.contrast_category,
            "is_underexposed":    self.is_underexposed,
            "is_overexposed":     self.is_overexposed,
            "flags":              "|".join(self.flags),
            "assessed_at":        self.assessed_at,
        }
        # Flatten sub-metric dicts with prefix
        for k, v in self.blur_metrics.items():
            d[f"blur_{k}"] = round(float(v), 4) if isinstance(v, (int, float)) else v
        for k, v in self.noise_metrics.items():
            d[f"noise_{k}"] = round(float(v), 4) if isinstance(v, (int, float)) else v
        for k, v in self.contrast_metrics.items():
            d[f"contrast_{k}"] = round(float(v), 4) if isinstance(v, (int, float)) else v
        return d


# ─────────────────────────────────────────────────────────────────────────────

class QCClassifier:
    """
    Combine blur / noise / contrast results into a QC grade.

    Parameters
    ----------
    config : dict
        Full qc_config.yaml dict. Uses 'qc_grades' and 'qc_weights' sections.
    """

    GRADE_ORDER = ["A", "B", "C", "D"]

    def __init__(self, config: dict):
        self.weights = config.get("qc_weights", {
            "blur": 0.40, "noise": 0.35, "contrast": 0.25,
        })
        self.grade_thresholds = config.get("qc_grades", {
            "A": 80, "B": 60, "C": 40, "D": 0,
        })

    # ── public ───────────────────────────────────────────────────────────────

    def classify(
        self,
        blur_result:     BlurResult,
        noise_result:    NoiseResult,
        contrast_result: ContrastResult,
        metadata:        Optional[Dict] = None,
        file_path:       str = "",
    ) -> QCResult:
        """Combine sub-assessor results into a single QCResult."""
        if metadata is None:
            metadata = {}

        qc_score = (
            self.weights["blur"]     * blur_result.blur_score
            + self.weights["noise"]  * noise_result.noise_score
            + self.weights["contrast"] * contrast_result.contrast_score
        )
        qc_score = float(qc_score)
        grade    = self._score_to_grade(qc_score)
        flags    = self._generate_flags(
            blur_result, noise_result, contrast_result, qc_score
        )

        return QCResult(
            file_path         = file_path or metadata.get("file", ""),
            patient_id        = metadata.get("patient_id", ""),
            study_uid         = metadata.get("study_uid", ""),
            series_uid        = metadata.get("series_uid", ""),
            blur_score        = blur_result.blur_score,
            noise_score       = noise_result.noise_score,
            contrast_score    = contrast_result.contrast_score,
            qc_score          = qc_score,
            grade             = grade,
            blur_category     = blur_result.category,
            noise_category    = noise_result.category,
            contrast_category = contrast_result.category,
            is_underexposed   = contrast_result.is_underexposed,
            is_overexposed    = contrast_result.is_overexposed,
            blur_metrics      = blur_result.raw_metrics,
            noise_metrics     = noise_result.raw_metrics,
            contrast_metrics  = contrast_result.raw_metrics,
            flags             = flags,
        )

    # ── internals ────────────────────────────────────────────────────────────

    def _score_to_grade(self, score: float) -> str:
        for grade in ["A", "B", "C"]:
            if score >= self.grade_thresholds[grade]:
                return grade
        return "D"

    @staticmethod
    def _generate_flags(
        blur:     BlurResult,
        noise:    NoiseResult,
        contrast: ContrastResult,
        qc_score: float,
    ) -> List[str]:
        flags = []

        # Blur flags
        if blur.category == "Poor":
            flags.append("BLUR_SEVERE")
        elif blur.category == "Moderate":
            flags.append("BLUR_MODERATE")
        if blur.laplacian_var < 20:
            flags.append("BLUR_EXTREME_LAPLACIAN_BELOW_20")

        # Noise flags
        if noise.category == "Poor":
            flags.append("NOISE_HIGH")
        if noise.snr_db < 5:
            flags.append("NOISE_EXTREME_SNR_BELOW_5dB")
        if noise.sigma_est > 25:
            flags.append("NOISE_SIGMA_ABOVE_25")

        # Contrast / exposure flags
        if contrast.is_underexposed:
            flags.append("EXPOSURE_UNDEREXPOSED")
        if contrast.is_overexposed:
            flags.append("EXPOSURE_OVEREXPOSED")
        if contrast.category == "Poor":
            flags.append("CONTRAST_LOW")
        if contrast.dynamic_range < 30:
            flags.append("CONTRAST_VERY_LOW_DYNAMIC_RANGE")

        # Overall flags
        if qc_score < 20:
            flags.append("QC_CRITICAL_FAIL")
        elif qc_score < 40:
            flags.append("QC_FAIL")

        return flags


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline helper
# ─────────────────────────────────────────────────────────────────────────────

class QCPipeline:
    """
    Convenience wrapper that runs blur + noise + contrast + classify
    for a single image in one call.
    """

    def __init__(self, config: dict):
        from qc_core.blur_assessor     import BlurAssessor
        from qc_core.noise_assessor    import NoiseAssessor
        from qc_core.contrast_assessor import ContrastAssessor

        self.blur_assessor     = BlurAssessor(config["blur"])
        self.noise_assessor    = NoiseAssessor(config["noise"])
        self.contrast_assessor = ContrastAssessor({
            "contrast": config["contrast"],
            "exposure": config["exposure"],
        })
        self.classifier = QCClassifier(config)

    def run(
        self,
        image:     "np.ndarray",
        metadata:  Optional[Dict] = None,
        file_path: str = "",
    ) -> QCResult:
        import numpy as np  # local import so module-level works without numpy
        blur     = self.blur_assessor.assess(image)
        noise    = self.noise_assessor.assess(image)
        contrast = self.contrast_assessor.assess(image)
        return self.classifier.classify(
            blur, noise, contrast, metadata=metadata, file_path=file_path
        )