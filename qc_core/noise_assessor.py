"""
qc_core/noise_assessor.py
─────────────────────────
Measures image noise using three complementary metrics:
  1. Signal-to-Noise Ratio (SNR)  — classic ratio metric
  2. Estimated noise sigma (σ)    — via Gaussian difference estimation
  3. RMS noise in flat ROI        — local background region

Combines into a noise_score (0–100, higher = cleaner) and categorises
each image as Good / Moderate / Poor.

MRI-Specific Notes
──────────────────
MRI noise follows a Rician distribution (not Gaussian). In regions with
signal >> noise the Rician distribution approximates Gaussian, so standard
deviation-based estimators are still useful. For accurate sigma estimation
in MRI, the Donoho-Johnstone wavelet-based estimator is used as an
alternative to simple background SD.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


# ─────────────────────────────────────────────────────────────────────────────
# Data container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class NoiseResult:
    snr_db:       float = 0.0
    sigma_est:    float = 0.0
    rms_noise:    float = 0.0
    noise_score:  float = 0.0     # 0-100, higher = less noise
    category:     str   = "Unknown"
    raw_metrics:  Dict  = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Assessor
# ─────────────────────────────────────────────────────────────────────────────

class NoiseAssessor:
    """
    Assess noise level in a 2-D image.

    Parameters
    ----------
    config : dict
        The 'noise' section from qc_config.yaml.
    """

    def __init__(self, config: dict):
        self.cfg       = config
        self.snr_good  = config["snr"]["good"]
        self.snr_mod   = config["snr"]["moderate"]
        self.sig_good  = config["sigma"]["good"]
        self.sig_mod   = config["sigma"]["moderate"]
        self.rms_good  = config["rms_noise"]["good"]
        self.rms_mod   = config["rms_noise"]["moderate"]

    # ── public ───────────────────────────────────────────────────────────────

    def assess(self, image: np.ndarray) -> NoiseResult:
        """
        Assess noise in a single image.

        Parameters
        ----------
        image : np.ndarray  shape (H, W), float [0,1] or uint8 [0,255]
        """
        img_f  = self._to_float255(image)

        snr    = self._compute_snr(img_f)
        sigma  = self._estimate_sigma(img_f)
        rms    = self._rms_noise_flat_roi(img_f)

        snr_norm   = self._normalise_snr(snr)
        sigma_norm = self._normalise_sigma(sigma)
        rms_norm   = self._normalise_rms(rms)

        # Equal weighting for now — adjust if needed
        score = float(np.clip(
            0.40 * snr_norm + 0.35 * sigma_norm + 0.25 * rms_norm,
            0, 100
        ))

        category = self._categorise(snr)

        return NoiseResult(
            snr_db      = float(snr),
            sigma_est   = float(sigma),
            rms_noise   = float(rms),
            noise_score = score,
            category    = category,
            raw_metrics = {
                "snr_db":       snr,
                "snr_norm":     snr_norm,
                "sigma_est":    sigma,
                "sigma_norm":   sigma_norm,
                "rms_noise":    rms,
                "rms_norm":     rms_norm,
            },
        )

    # ── metric implementations ────────────────────────────────────────────────

    @staticmethod
    def _compute_snr(img_f: np.ndarray) -> float:
        """
        SNR = 20 * log10(signal_mean / noise_std)
        Signal region: top 25th percentile pixels (bright tissue).
        Noise region : bottom 5th percentile pixels (background air).
        """
        flat  = img_f.flatten()
        sig   = flat[flat >= np.percentile(flat, 75)]
        noise = flat[flat <= np.percentile(flat, 5)]

        signal_mean = sig.mean() + 1e-9
        noise_std   = noise.std() + 1e-9

        snr_linear = signal_mean / noise_std
        return float(20 * np.log10(max(snr_linear, 1e-9)))

    @staticmethod
    def _estimate_sigma(img_f: np.ndarray) -> float:
        """
        Donoho-Johnstone wavelet-based noise sigma estimator.
        Uses high-frequency Haar wavelet detail coefficients.
        Falls back to Laplacian-based estimator if scipy unavailable.
        """
        try:
            from scipy.signal import convolve2d
            # High-pass filter (diagonal wavelet detail)
            kernel = np.array([[ 1, -1],
                                [-1,  1]], dtype=np.float64) / 4.0
            detail = convolve2d(img_f, kernel, mode="valid")
            sigma  = np.median(np.abs(detail)) / 0.6745
            return float(sigma)
        except ImportError:
            # Simple Laplacian-residual estimator
            if _CV2:
                lap = cv2.Laplacian(img_f.astype(np.float32), cv2.CV_64F)
            else:
                k = np.array([[0, 1, 0],[1,-4, 1],[0, 1, 0]], np.float64)
                from scipy.ndimage import convolve
                lap = convolve(img_f, k)
            return float(np.std(lap) / np.sqrt(36))

    @staticmethod
    def _rms_noise_flat_roi(img_f: np.ndarray) -> float:
        """
        Estimate noise std in a flat (background) ROI.
        Selects a 64×64 patch from the corner with lowest local variance
        as the background region, then returns its std as noise estimate.
        """
        h, w       = img_f.shape
        patch_size = min(64, h // 4, w // 4)
        best_var   = np.inf
        best_std   = 0.0

        step = patch_size // 2
        for y in range(0, h - patch_size, step):
            for x in range(0, w - patch_size, step):
                patch = img_f[y:y+patch_size, x:x+patch_size]
                var   = float(patch.var())
                if var < best_var:
                    best_var = var
                    best_std = float(patch.std())

        return best_std

    # ── normalisation helpers ─────────────────────────────────────────────────

    def _normalise_snr(self, snr: float) -> float:
        """Map SNR (dB) to 0-100."""
        # 0 dB → 0, good threshold → 100
        max_snr = self.snr_good * 1.5
        return float(np.clip(snr / max(max_snr, 1e-9) * 100, 0, 100))

    def _normalise_sigma(self, sigma: float) -> float:
        """Lower sigma = less noise = higher score."""
        # sigma 0 → 100, sigma >= moderate threshold → 0
        max_bad = self.sig_mod * 1.5
        score   = (1.0 - sigma / max(max_bad, 1e-9)) * 100
        return float(np.clip(score, 0, 100))

    def _normalise_rms(self, rms: float) -> float:
        """Lower RMS noise = higher score."""
        max_bad = self.rms_mod * 1.5
        score   = (1.0 - rms / max(max_bad, 1e-9)) * 100
        return float(np.clip(score, 0, 100))

    def _categorise(self, snr: float) -> str:
        if snr >= self.snr_good:
            return "Good"
        elif snr >= self.snr_mod:
            return "Moderate"
        else:
            return "Poor"

    # ── utility ───────────────────────────────────────────────────────────────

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

def default_noise_assessor() -> NoiseAssessor:
    cfg = {
        "snr":       {"good": 20.0,  "moderate": 10.0},
        "sigma":     {"good":  5.0,  "moderate": 15.0},
        "rms_noise": {"good":  8.0,  "moderate": 20.0},
    }
    return NoiseAssessor(cfg)