"""
qc_core/contrast_assessor.py
────────────────────────────
Assesses image contrast and exposure quality via:
  1. Michelson contrast      — (max-min)/(max+min)
  2. RMS contrast            — standard deviation of normalised pixel values
  3. Dynamic range           — p99 - p1 pixel spread
  4. Underexposure flag      — mean intensity too low
  5. Overexposure flag       — mean intensity too high OR clipping ratio exceeded
  6. CLAHE response delta    — if contrast enhancement changes image a lot,
                               original had poor contrast

Produces a contrast_score (0-100) and exposure flags.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ContrastResult:
    michelson_contrast: float = 0.0
    rms_contrast:       float = 0.0
    dynamic_range:      float = 0.0
    clahe_delta:        float = 0.0
    mean_intensity:     float = 0.0
    clipping_ratio:     float = 0.0
    is_underexposed:    bool  = False
    is_overexposed:     bool  = False
    contrast_score:     float = 0.0    # 0-100
    category:           str   = "Unknown"
    raw_metrics:        Dict  = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────

class ContrastAssessor:
    """
    Assess contrast and exposure of a 2-D image.

    Parameters
    ----------
    config : dict
        The 'contrast' and 'exposure' sections from qc_config.yaml combined.
    """

    def __init__(self, config: dict):
        self.cfg = config
        contrast_cfg  = config.get("contrast", {})
        exposure_cfg  = config.get("exposure", {})

        self.mic_good = contrast_cfg.get("michelson", {}).get("good", 0.6)
        self.mic_mod  = contrast_cfg.get("michelson", {}).get("moderate", 0.3)
        self.rms_good = contrast_cfg.get("rms", {}).get("good", 30.0)
        self.rms_mod  = contrast_cfg.get("rms", {}).get("moderate", 15.0)
        self.dr_good  = contrast_cfg.get("dynamic_range", {}).get("good", 150.0)
        self.dr_mod   = contrast_cfg.get("dynamic_range", {}).get("moderate", 60.0)

        self.underexp_max   = exposure_cfg.get("mean_intensity", {}).get("underexposed_max", 30.0)
        self.overexp_min    = exposure_cfg.get("mean_intensity", {}).get("overexposed_min", 220.0)
        self.clip_ratio_max = exposure_cfg.get("clipping_ratio_max", 0.02)

    # ── public ───────────────────────────────────────────────────────────────

    def assess(self, image: np.ndarray) -> ContrastResult:
        img_f  = self._to_float255(image)

        mic    = self._michelson_contrast(img_f)
        rms    = self._rms_contrast(img_f)
        dr     = self._dynamic_range(img_f)
        clahe  = self._clahe_delta(img_f)
        mean_i = float(img_f.mean())
        clip_r = self._clipping_ratio(img_f)

        underexp = mean_i < self.underexp_max
        overexp  = (mean_i > self.overexp_min) or (clip_r > self.clip_ratio_max)

        mic_norm  = self._norm(mic,  0, self.mic_good  * 1.5)
        rms_norm  = self._norm(rms,  0, self.rms_good  * 2.0)
        dr_norm   = self._norm(dr,   0, self.dr_good   * 2.0)

        # Exposure penalty: reduce score if over/under exposed
        exp_penalty = 0.0
        if underexp: exp_penalty += 15.0
        if overexp:  exp_penalty += 15.0

        score = float(np.clip(
            0.40 * mic_norm + 0.35 * rms_norm + 0.25 * dr_norm - exp_penalty,
            0, 100
        ))

        category = self._categorise(mic, underexp, overexp)

        return ContrastResult(
            michelson_contrast = float(mic),
            rms_contrast       = float(rms),
            dynamic_range      = float(dr),
            clahe_delta        = float(clahe),
            mean_intensity     = mean_i,
            clipping_ratio     = float(clip_r),
            is_underexposed    = underexp,
            is_overexposed     = overexp,
            contrast_score     = score,
            category           = category,
            raw_metrics        = {
                "michelson":        mic,
                "michelson_norm":   mic_norm,
                "rms_contrast":     rms,
                "rms_norm":         rms_norm,
                "dynamic_range":    dr,
                "dr_norm":          dr_norm,
                "clahe_delta":      clahe,
                "mean_intensity":   mean_i,
                "clipping_ratio":   clip_r,
                "underexposed":     underexp,
                "overexposed":      overexp,
                "exposure_penalty": exp_penalty,
            },
        )

    # ── metric implementations ────────────────────────────────────────────────

    @staticmethod
    def _michelson_contrast(img: np.ndarray) -> float:
        """(I_max - I_min) / (I_max + I_min)."""
        p1  = np.percentile(img, 1)
        p99 = np.percentile(img, 99)
        denom = p99 + p1 + 1e-9
        return float((p99 - p1) / denom)

    @staticmethod
    def _rms_contrast(img: np.ndarray) -> float:
        """Root-mean-square contrast = std of normalised pixel values."""
        norm = img / 255.0
        return float(norm.std())

    @staticmethod
    def _dynamic_range(img: np.ndarray) -> float:
        """p99 - p1 spread in pixel values."""
        return float(np.percentile(img, 99) - np.percentile(img, 1))

    @staticmethod
    def _clipping_ratio(img: np.ndarray) -> float:
        """Fraction of pixels at saturation (>= 253)."""
        return float(np.sum(img >= 253) / img.size)

    @staticmethod
    def _clahe_delta(img: np.ndarray) -> float:
        """
        Apply CLAHE and measure mean absolute difference from original.
        A large delta means the original had poor contrast.
        """
        img8 = np.clip(img, 0, 255).astype(np.uint8)
        if _CV2:
            clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(img8).astype(np.float32)
        else:
            # Rough approximation without cv2
            p2, p98  = np.percentile(img8, 2), np.percentile(img8, 98)
            enhanced = np.clip((img8.astype(np.float32) - p2) / (p98 - p2 + 1e-9) * 255, 0, 255)

        delta = float(np.mean(np.abs(enhanced - img.astype(np.float32))))
        return delta

    # ── helpers ───────────────────────────────────────────────────────────────

    def _categorise(self, mic: float, underexp: bool, overexp: bool) -> str:
        if underexp or overexp:
            return "Poor"
        if mic >= self.mic_good:
            return "Good"
        elif mic >= self.mic_mod:
            return "Moderate"
        else:
            return "Poor"

    @staticmethod
    def _norm(val: float, lo: float, hi: float) -> float:
        return float(np.clip((val - lo) / max(hi - lo, 1e-9) * 100, 0, 100))

    @staticmethod
    def _to_float255(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = image.mean(-1)
        img = image.astype(np.float64)
        vmin, vmax = img.min(), img.max()
        if vmax > vmin:
            img = (img - vmin) / (vmax - vmin) * 255
        return img


# ── convenience ───────────────────────────────────────────────────────────────

def default_contrast_assessor() -> ContrastAssessor:
    cfg = {
        "contrast": {
            "michelson":     {"good": 0.6,   "moderate": 0.3},
            "rms":           {"good": 30.0,  "moderate": 15.0},
            "dynamic_range": {"good": 150.0, "moderate": 60.0},
        },
        "exposure": {
            "mean_intensity":      {"underexposed_max": 30.0, "overexposed_min": 220.0},
            "clipping_ratio_max":  0.02,
        },
    }
    return ContrastAssessor(cfg)