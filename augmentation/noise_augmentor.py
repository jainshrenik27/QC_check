"""
augmentation/noise_augmentor.py
───────────────────────────────
Generates synthetic noise variants of MRI images.

Supported noise types
─────────────────────
  1. Gaussian noise        — additive white noise (AWGN)
  2. Rician noise          — MRI-realistic; magnitude of complex Gaussian
  3. Salt-and-pepper noise — impulse noise (scanner artefacts)
  4. Speckle noise         — multiplicative noise

MRI Background
──────────────
Real MRI images contain Rician noise because the scanner measures the
magnitude of the complex signal (real + imaginary), each corrupted by
Gaussian noise. When SNR is high, Rician ≈ Gaussian.  Simulating Rician
noise yields more realistic augmentation than pure Gaussian.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

class NoiseAugmentor:
    """
    Add synthetic noise to 2-D or 3-D images.

    Parameters
    ----------
    config : dict
        The 'augmentation.noise' section from qc_config.yaml.
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(self, config: dict, seed: int | None = None):
        self.gaussian_stds = config.get("gaussian_stds",  [5, 10, 15, 20, 25])
        self.rician_stds   = config.get("rician_stds",    [5, 10, 15, 20])
        self.sp_amounts    = config.get("sp_amounts",     [0.01, 0.02, 0.05])
        self.rng           = np.random.default_rng(seed)

    # ── per-type noise ────────────────────────────────────────────────────────

    def gaussian_noise(self, image: np.ndarray, std: float) -> np.ndarray:
        """
        Additive Gaussian (white) noise.

        Parameters
        ----------
        image : np.ndarray   pixel values in [0,255] or [0,1]
        std   : float        noise standard deviation in the same pixel scale
        """
        img_f   = image.astype(np.float64)
        noise   = self.rng.normal(0, std, size=img_f.shape)
        noisy   = img_f + noise
        return self._clip_and_cast(noisy, image)

    def rician_noise(self, image: np.ndarray, std: float) -> np.ndarray:
        """
        Rician noise — realistic for MRI magnitude images.

        If   M = true signal magnitude,  σ = noise std
        Then noisy_magnitude = sqrt( (M + n_r)² + n_i² )
        where n_r, n_i ~ N(0, σ²) are real and imaginary noise.
        """
        img_f = image.astype(np.float64)
        n_r   = self.rng.normal(0, std, size=img_f.shape)
        n_i   = self.rng.normal(0, std, size=img_f.shape)
        noisy = np.sqrt((img_f + n_r) ** 2 + n_i ** 2)
        return self._clip_and_cast(noisy, image)

    def salt_and_pepper(self, image: np.ndarray, amount: float) -> np.ndarray:
        """
        Salt-and-pepper (impulse) noise.

        Parameters
        ----------
        amount : float   fraction of pixels corrupted (e.g. 0.02 = 2%)
        """
        img  = image.copy()
        flat = img.flatten().astype(np.float64)
        n    = len(flat)

        # Determine max pixel value
        pmax = 255.0 if image.max() > 1.0 else 1.0

        n_salt   = int(n * amount / 2)
        n_pepper = int(n * amount / 2)

        salt_idx   = self.rng.choice(n, n_salt,   replace=False)
        pepper_idx = self.rng.choice(n, n_pepper, replace=False)

        flat[salt_idx]   = pmax
        flat[pepper_idx] = 0.0

        noisy = flat.reshape(img.shape)
        return self._clip_and_cast(noisy, image)

    def speckle_noise(self, image: np.ndarray, std: float) -> np.ndarray:
        """
        Multiplicative speckle noise: out = image * (1 + N(0, σ²)).
        """
        img_f  = image.astype(np.float64)
        speckle = self.rng.normal(0, std / 255.0, size=img_f.shape)
        noisy   = img_f + img_f * speckle
        return self._clip_and_cast(noisy, image)

    # ── batch generation ──────────────────────────────────────────────────────

    def generate_all_gaussian(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        results = []
        for std in self.gaussian_stds:
            aug  = self.gaussian_noise(image, std)
            meta = {"type": "gaussian_noise", "std": std}
            results.append((aug, meta))
        return results

    def generate_all_rician(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        results = []
        for std in self.rician_stds:
            aug  = self.rician_noise(image, std)
            meta = {"type": "rician_noise", "std": std}
            results.append((aug, meta))
        return results

    def generate_all_sp(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        results = []
        for amt in self.sp_amounts:
            aug  = self.salt_and_pepper(image, amt)
            meta = {"type": "salt_pepper", "amount": amt}
            results.append((aug, meta))
        return results

    def generate_all(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        """Generate all noise variants."""
        return (
            self.generate_all_gaussian(image)
            + self.generate_all_rician(image)
            + self.generate_all_sp(image)
        )

    # ── helper ────────────────────────────────────────────────────────────────

    @staticmethod
    def _clip_and_cast(output: np.ndarray, original: np.ndarray) -> np.ndarray:
        if original.dtype == np.uint8:
            return np.clip(output, 0, 255).astype(np.uint8)
        if original.max() <= 1.0:
            return np.clip(output, 0.0, 1.0).astype(np.float32)
        return np.clip(output, 0, 255).astype(original.dtype)