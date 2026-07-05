"""
qc_core/blur_assessor.py
────────────────────────
Measures blur using 6 complementary metrics:

  Classic metrics (calibrated to your scanner):
    1. Laplacian variance   — second derivative energy, sensitive to focus
    2. FFT high-freq ratio  — frequency domain sharpness

  MRIQC-inspired metrics (work directly on raw DICOM, no atlas needed):
    3. FWHM estimate        — Gaussian fit to autocorrelation (MRIQC primary)
    4. EFC                  — Entropy Focus Criterion (motion / blur via entropy)
    5. FBER                 — Foreground/Background Energy Ratio
    6. Normalised gradient  — mean gradient magnitude normalised to image range

  Tenengrad is DISABLED by default (weight=0) — unreliable on spine MRI
  because bone/soft-tissue boundaries inflate it on any scan regardless
  of blur level.

All six are combined via configurable weights into a single blur_score
(0-100, higher = sharper) and a category (Good / Moderate / Poor).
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
    logger.warning("cv2 not found — falling back to scipy/numpy implementations.")

try:
    from scipy.ndimage import gaussian_filter, sobel, convolve
    from scipy.optimize import curve_fit
    _SCIPY = True
except ImportError:
    _SCIPY = False
    logger.warning("scipy not found — FWHM estimation will use fallback method.")


# ─────────────────────────────────────────────────────────────────────────────
# Data container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BlurResult:
    # Classic metrics
    laplacian_var:   float = 0.0
    tenengrad:       float = 0.0
    fft_ratio:       float = 0.0
    # MRIQC-inspired metrics
    fwhm:            float = 0.0     # lower = sharper (pixels)
    efc:             float = 0.0     # lower = sharper (0-1)
    fber:            float = 0.0     # higher = better (ratio)
    norm_gradient:   float = 0.0     # higher = sharper
    # Combined
    blur_score:      float = 0.0     # 0-100, higher = sharper
    category:        str   = "Unknown"
    raw_metrics:     Dict  = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Assessor
# ─────────────────────────────────────────────────────────────────────────────

class BlurAssessor:
    """
    Assess image sharpness / blur using 6 metrics.

    Parameters
    ----------
    config : dict
        The 'blur' section from qc_config.yaml.

    Config keys expected
    --------------------
    laplacian:
        good, moderate          (variance thresholds)
    fft_ratio:
        good, moderate          (0-1 ratio thresholds)
    fwhm:
        good, moderate          (pixels — lower = sharper)
    efc:
        good, moderate          (0-1 — lower = sharper)
    fber:
        good, moderate          (ratio — higher = better)
    norm_gradient:
        good, moderate
    tenengrad:
        good, moderate          (kept for config compatibility, weight=0)
    weights:
        laplacian, tenengrad, fft_ratio, fwhm, efc, fber, norm_gradient
    """

    def __init__(self, config: dict):
        self.cfg = config

        # Laplacian
        self.lap_good  = config["laplacian"]["good"]
        self.lap_mod   = config["laplacian"]["moderate"]

        # Tenengrad (disabled by default)
        self.ten_good  = config["tenengrad"]["good"]
        self.ten_mod   = config["tenengrad"]["moderate"]

        # FFT
        self.fft_good  = config["fft_ratio"]["good"]
        self.fft_mod   = config["fft_ratio"]["moderate"]

        # FWHM (lower = sharper, so thresholds are inverted)
        fwhm_cfg       = config.get("fwhm", {"good": 3.0, "moderate": 6.0})
        self.fwhm_good = fwhm_cfg["good"]      # below this = Good
        self.fwhm_mod  = fwhm_cfg["moderate"]  # below this = Moderate

        # EFC (lower = sharper)
        efc_cfg        = config.get("efc", {"good": 0.4, "moderate": 0.6})
        self.efc_good  = efc_cfg["good"]
        self.efc_mod   = efc_cfg["moderate"]

        # FBER (higher = better)
        fber_cfg       = config.get("fber", {"good": 500.0, "moderate": 100.0})
        self.fber_good = fber_cfg["good"]
        self.fber_mod  = fber_cfg["moderate"]

        # Normalised gradient (higher = sharper)
        ng_cfg         = config.get("norm_gradient", {"good": 15.0, "moderate": 6.0})
        self.ng_good   = ng_cfg["good"]
        self.ng_mod    = ng_cfg["moderate"]

        # Weights
        default_weights = {
            "laplacian":     0.35,
            "tenengrad":     0.00,   # disabled
            "fft_ratio":     0.25,
            "fwhm":          0.20,
            "efc":           0.10,
            "fber":          0.05,
            "norm_gradient": 0.05,
        }
        self.weights = {**default_weights, **config.get("weights", {})}

    # ── public ───────────────────────────────────────────────────────────────

    def assess(self, image: np.ndarray) -> BlurResult:
        """
        Assess blur of a single image.

        Parameters
        ----------
        image : np.ndarray
            2-D array (H, W). Float [0,1] or uint8 [0,255].

        Returns
        -------
        BlurResult
        """
        img8  = self._to_uint8(image)
        img_f = img8.astype(np.float64)

        # ── compute all 6 metrics ─────────────────────────────────────────────
        lap   = self._laplacian_variance(img8)
        ten   = self._tenengrad(img8)
        fft   = self._fft_sharpness(img8)
        fwhm  = self._fwhm_estimate(img_f)
        efc   = self._efc(img_f)
        fber  = self._fber(img_f)
        ng    = self._norm_gradient(img8)

        # ── normalise each to 0-100 ───────────────────────────────────────────
        lap_norm  = self._norm_higher_better(lap,  self.lap_good  * 3)
        ten_norm  = self._norm_higher_better(ten,  self.ten_good  * 3)
        fft_norm  = self._norm_higher_better(fft,  self.fft_good  * 1.5)
        fwhm_norm = self._norm_lower_better(fwhm,  self.fwhm_mod  * 2,  self.fwhm_good)
        efc_norm  = self._norm_lower_better(efc,   self.efc_mod   * 1.5, self.efc_good)
        fber_norm = self._norm_higher_better(fber, self.fber_good * 3)
        ng_norm   = self._norm_higher_better(ng,   self.ng_good   * 3)

        # ── weighted composite score ──────────────────────────────────────────
        score = (
            self.weights.get("laplacian",     0.35) * lap_norm
            + self.weights.get("tenengrad",   0.00) * ten_norm
            + self.weights.get("fft_ratio",   0.25) * fft_norm
            + self.weights.get("fwhm",        0.20) * fwhm_norm
            + self.weights.get("efc",         0.10) * efc_norm
            + self.weights.get("fber",        0.05) * fber_norm
            + self.weights.get("norm_gradient",0.05)* ng_norm
        )
        score    = float(np.clip(score, 0, 100))
        category = self._categorise(lap, fwhm, efc)

        return BlurResult(
            laplacian_var = float(lap),
            tenengrad     = float(ten),
            fft_ratio     = float(fft),
            fwhm          = float(fwhm),
            efc           = float(efc),
            fber          = float(fber),
            norm_gradient = float(ng),
            blur_score    = score,
            category      = category,
            raw_metrics   = {
                "laplacian_var":    lap,
                "laplacian_norm":   lap_norm,
                "tenengrad":        ten,
                "tenengrad_norm":   ten_norm,
                "fft_ratio":        fft,
                "fft_norm":         fft_norm,
                "fwhm":             fwhm,
                "fwhm_norm":        fwhm_norm,
                "efc":              efc,
                "efc_norm":         efc_norm,
                "fber":             fber,
                "fber_norm":        fber_norm,
                "norm_gradient":    ng,
                "norm_gradient_norm": ng_norm,
            },
        )

    def assess_batch(self, images: list) -> list:
        return [self.assess(img) for img in images]

    # ── 1. Laplacian variance ─────────────────────────────────────────────────

    @staticmethod
    def _laplacian_variance(img8: np.ndarray) -> float:
        """
        Variance of the Laplacian (second derivative).
        Low = blurry (smooth), High = sharp (lots of edges).
        """
        if _CV2:
            lap = cv2.Laplacian(img8, cv2.CV_64F)
        else:
            kernel = np.array([[0,  1, 0],
                                [1, -4, 1],
                                [0,  1, 0]], dtype=np.float64)
            lap = convolve(img8.astype(np.float64), kernel)
        return float(lap.var())

    # ── 2. Tenengrad ──────────────────────────────────────────────────────────

    @staticmethod
    def _tenengrad(img8: np.ndarray) -> float:
        """
        Tenengrad = mean(Gx² + Gy²).
        NOTE: weight=0 by default — unreliable on spine MRI.
        """
        if _CV2:
            gx = cv2.Sobel(img8, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(img8, cv2.CV_64F, 0, 1, ksize=3)
        elif _SCIPY:
            f  = img8.astype(np.float64)
            gx = sobel(f, axis=1)
            gy = sobel(f, axis=0)
        else:
            return 0.0
        return float(np.mean(gx**2 + gy**2))

    # ── 3. FFT high-frequency ratio ───────────────────────────────────────────

    @staticmethod
    def _fft_sharpness(img8: np.ndarray) -> float:
        """
        Ratio of high-frequency energy to total energy.
        Sharp images retain more high-frequency content.
        """
        f      = np.fft.fft2(img8.astype(np.float64))
        fshift = np.fft.fftshift(f)
        mag    = np.abs(fshift)

        h, w   = img8.shape
        cy, cx = h // 2, w // 2
        radius = min(h, w) // 8

        y, x   = np.ogrid[:h, :w]
        mask   = (y - cy)**2 + (x - cx)**2 <= radius**2

        total_energy    = np.sum(mag) + 1e-9
        low_freq_energy = np.sum(mag[mask])
        return float(np.clip(1.0 - low_freq_energy / total_energy, 0, 1))

    # ── 4. FWHM estimate (MRIQC-inspired) ────────────────────────────────────

    @staticmethod
    def _fwhm_estimate(img_f: np.ndarray) -> float:
        """
        Full Width at Half Maximum — estimates the PSF blur width.
        Fits a Gaussian to the image autocorrelation function.

        Lower FWHM = sharper image.
        Uses centre row + centre column, returns average.

        Falls back to a simpler spectral estimate if scipy unavailable.
        """
        def _fwhm_1d(signal: np.ndarray) -> float:
            sig   = signal - signal.mean()
            acf   = np.correlate(sig, sig, mode="full")
            acf   = acf[len(acf) // 2:]          # keep positive lags
            if acf[0] < 1e-9:
                return float(len(signal))         # flat signal = very blurry
            acf   = acf / acf[0]
            x     = np.arange(min(len(acf), 30))

            if _SCIPY:
                try:
                    def gaussian(x, sigma):
                        return np.exp(-x**2 / (2 * sigma**2))
                    popt, _ = curve_fit(
                        gaussian, x, acf[:len(x)],
                        p0=[2.0], bounds=(0.1, 50.0)
                    )
                    return float(abs(popt[0]) * 2.355)   # sigma → FWHM
                except Exception:
                    pass

            # Fallback: find where ACF drops below 0.5
            below = np.where(acf[:len(x)] < 0.5)[0]
            if len(below) > 0:
                return float(below[0] * 2 * 2.355 / 2)
            return float(len(signal))

        # Sample centre row and column
        h, w     = img_f.shape
        row_fwhm = _fwhm_1d(img_f[h // 2, :])
        col_fwhm = _fwhm_1d(img_f[:, w // 2])
        return float((row_fwhm + col_fwhm) / 2)

    # ── 5. EFC — Entropy Focus Criterion (MRIQC-inspired) ────────────────────

    @staticmethod
    def _efc(img_f: np.ndarray) -> float:
        """
        Entropy Focus Criterion.
        Measures how much of the image energy is spread outside
        the main signal — high EFC = blurry / motion artefact.

        Lower is better (sharper).
        Range: 0 (perfect) to 1 (maximum blur/noise).

        Based on: Atkinson et al., IEEE Trans. Med. Imaging, 1997.
        """
        b_max = np.sqrt(np.sum(img_f ** 2))
        if b_max < 1e-9:
            return 1.0

        coef = img_f.flatten() / b_max
        coef = coef[coef > 1e-9]            # avoid log(0)

        efc_val  = float(-np.sum(coef * np.log(coef)))
        n        = img_f.size
        efc_max  = float(np.log(n))         # maximum possible entropy
        return float(np.clip(efc_val / (efc_max + 1e-9), 0, 1))

    # ── 6. FBER — Foreground/Background Energy Ratio (MRIQC-inspired) ────────

    @staticmethod
    def _fber(img_f: np.ndarray) -> float:
        """
        Foreground/Background Energy Ratio.
        Foreground = pixels above mean intensity (tissue).
        Background = pixels below mean intensity (air / noise).

        Higher is better — strong signal relative to background noise.
        """
        threshold = img_f.mean()
        fg = img_f[img_f > threshold]
        bg = img_f[img_f <= threshold]

        if bg.size == 0 or fg.size == 0:
            return 0.0

        fg_energy = float(np.sum(fg ** 2) / fg.size)
        bg_energy = float(np.sum(bg ** 2) / bg.size)
        return float(fg_energy / (bg_energy + 1e-9))

    # ── 7. Normalised gradient magnitude ─────────────────────────────────────

    @staticmethod
    def _norm_gradient(img8: np.ndarray) -> float:
        """
        Mean gradient magnitude normalised to image dynamic range.
        Unlike raw Tenengrad, dividing by dynamic range makes this
        scanner-agnostic — comparable across different MRI machines.

        Higher = sharper.
        """
        if _CV2:
            gx = cv2.Sobel(img8, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(img8, cv2.CV_64F, 0, 1, ksize=3)
        elif _SCIPY:
            f  = img8.astype(np.float64)
            gx = sobel(f, axis=1)
            gy = sobel(f, axis=0)
        else:
            return 0.0

        grad_mag    = np.sqrt(gx**2 + gy**2)
        dynamic_range = float(img8.max()) - float(img8.min()) + 1e-9
        return float(np.mean(grad_mag) / dynamic_range * 100)

    # ── normalisation helpers ─────────────────────────────────────────────────

    @staticmethod
    def _norm_higher_better(val: float, max_val: float) -> float:
        """Higher raw value → higher score (0-100)."""
        return float(np.clip(val / max(max_val, 1e-9) * 100, 0, 100))

    @staticmethod
    def _norm_lower_better(
        val: float, worst: float, best: float
    ) -> float:
        """
        Lower raw value → higher score (0-100).
        val <= best  → 100
        val >= worst → 0
        """
        if val <= best:
            return 100.0
        if val >= worst:
            return 0.0
        return float((1.0 - (val - best) / (worst - best)) * 100)

    # ── categorisation ────────────────────────────────────────────────────────

    def _categorise(
        self, lap: float, fwhm: float, efc: float
    ) -> str:
        """
        Category based on three independent signals:
          Laplacian (higher=better), FWHM (lower=better), EFC (lower=better).
        Majority vote — at least 2 of 3 must agree.
        """
        votes_good = 0
        votes_mod  = 0
        votes_poor = 0

        # Laplacian vote
        if lap >= self.lap_good:
            votes_good += 1
        elif lap >= self.lap_mod:
            votes_mod += 1
        else:
            votes_poor += 1

        # FWHM vote (lower = sharper)
        if fwhm <= self.fwhm_good:
            votes_good += 1
        elif fwhm <= self.fwhm_mod:
            votes_mod += 1
        else:
            votes_poor += 1

        # EFC vote (lower = sharper)
        if efc <= self.efc_good:
            votes_good += 1
        elif efc <= self.efc_mod:
            votes_mod += 1
        else:
            votes_poor += 1

        if votes_poor >= 2:
            return "Poor"
        if votes_good >= 2:
            return "Good"
        return "Moderate"

    # ── static utility ────────────────────────────────────────────────────────

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        """Convert any 2-D image array to uint8 grayscale."""
        if image.ndim == 3:
            image = (
                image[..., 0] if image.shape[-1] == 1
                else image.mean(-1)
            )
        img = image.astype(np.float64)
        vmin, vmax = img.min(), img.max()
        if vmax > vmin:
            img = (img - vmin) / (vmax - vmin) * 255
        else:
            img = np.zeros_like(img)
        return img.astype(np.uint8)


# ── Convenience function ──────────────────────────────────────────────────────

def default_blur_assessor() -> BlurAssessor:
    """
    Return a BlurAssessor with generic default thresholds.
    For production use, calibrate thresholds from your real dataset
    using percentile analysis on qc_results/metrics.csv.
    """
    cfg = {
        "laplacian":     {"good": 948.0,  "moderate": 292.0},
        "tenengrad":     {"good": 200.0,  "moderate":  80.0},
        "fft_ratio":     {"good":   0.62, "moderate":   0.50},
        "fwhm":          {"good":   3.0,  "moderate":   7.0},
        "efc":           {"good":   0.40, "moderate":   0.65},
        "fber":          {"good": 500.0,  "moderate": 100.0},
        "norm_gradient": {"good":  15.0,  "moderate":   6.0},
        "weights": {
            "laplacian":      0.35,
            "tenengrad":      0.00,   # disabled for spine MRI
            "fft_ratio":      0.25,
            "fwhm":           0.20,
            "efc":            0.10,
            "fber":           0.05,
            "norm_gradient":  0.05,
        },
    }
    return BlurAssessor(cfg)