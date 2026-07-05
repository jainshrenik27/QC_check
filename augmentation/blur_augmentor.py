"""
augmentation/blur_augmentor.py
──────────────────────────────
Generates synthetic blur variants of clean MRI images to train the model
to be robust to focus / motion artefacts seen in real production scans.

Supported blur types
────────────────────
  1. Gaussian blur       — isotropic defocus simulation
  2. Motion blur         — linear kernel at multiple angles
  3. Anisotropic blur    — different sigma in x vs y (asymmetric focus)
  4. Lens blur (disk)    — circular aperture defocus (optional, requires cv2)
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False
    logger.warning("cv2 not found — motion_blur and lens_blur unavailable.")

try:
    from scipy.ndimage import gaussian_filter
    _SCIPY = True
except ImportError:
    _SCIPY = False


# ─────────────────────────────────────────────────────────────────────────────

class BlurAugmentor:
    """
    Apply synthetic blur to a 2-D or 3-D (H,W,C) image.

    Parameters
    ----------
    config : dict
        The 'augmentation.blur' section from qc_config.yaml.
    """

    def __init__(self, config: dict):
        self.gaussian_sigmas = config.get("gaussian_sigmas", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        self.motion_kernels  = config.get("motion_kernels",  [3, 5, 7, 9, 11, 15])
        self.motion_angles   = config.get("motion_angles",   [0, 45, 90, 135])

    # ── per-type augmentation ─────────────────────────────────────────────────

    def gaussian_blur(self, image: np.ndarray, sigma: float) -> np.ndarray:
        """Apply isotropic Gaussian blur."""
        img = self._to_float(image)
        if _CV2:
            ksize = self._sigma_to_ksize(sigma)
            blurred = cv2.GaussianBlur(img.astype(np.float32), ksize, sigma)
        elif _SCIPY:
            blurred = gaussian_filter(img, sigma=sigma)
        else:
            raise ImportError("Either cv2 or scipy is required for Gaussian blur.")
        return self._match_dtype(blurred, image)

    def motion_blur(
        self, image: np.ndarray, kernel_size: int, angle_deg: float
    ) -> np.ndarray:
        """Apply directional motion blur."""
        if not _CV2:
            logger.warning("cv2 required for motion_blur; returning original.")
            return image

        kernel = self._make_motion_kernel(kernel_size, angle_deg)
        img    = self._to_float(image).astype(np.float32)
        blurred = cv2.filter2D(img, -1, kernel)
        return self._match_dtype(blurred, image)

    def anisotropic_blur(
        self,
        image: np.ndarray,
        sigma_x: float,
        sigma_y: float,
    ) -> np.ndarray:
        """Blur with different sigma in x and y directions."""
        img = self._to_float(image)
        if _CV2:
            kx = self._sigma_to_ksize(sigma_x)
            ky = self._sigma_to_ksize(sigma_y)
            blurred = cv2.GaussianBlur(img.astype(np.float32), (kx[0], ky[0]), sigma_x, sigmaY=sigma_y)
        elif _SCIPY:
            blurred = gaussian_filter(img, sigma=(sigma_y, sigma_x))
        else:
            raise ImportError("cv2 or scipy required.")
        return self._match_dtype(blurred, image)

    # ── batch generation ──────────────────────────────────────────────────────

    def generate_all_gaussian(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        """
        Generate one blurred variant per sigma value.
        Returns list of (augmented_image, params_dict).
        """
        results = []
        for sigma in self.gaussian_sigmas:
            aug  = self.gaussian_blur(image, sigma)
            meta = {"type": "gaussian_blur", "sigma": sigma}
            results.append((aug, meta))
        return results

    def generate_all_motion(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        """Generate motion blur variants for every (kernel, angle) combo."""
        results = []
        for k in self.motion_kernels:
            for a in self.motion_angles:
                aug  = self.motion_blur(image, k, a)
                meta = {"type": "motion_blur", "kernel": k, "angle": a}
                results.append((aug, meta))
        return results

    def generate_all(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, dict]]:
        """Generate all Gaussian + motion blur variants."""
        return self.generate_all_gaussian(image) + self.generate_all_motion(image)

    # ── static helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _sigma_to_ksize(sigma: float) -> Tuple[int, int]:
        """Convert sigma to an appropriate odd kernel size."""
        k = int(2 * math.ceil(2 * sigma) + 1)
        k = k if k % 2 == 1 else k + 1
        return (k, k)

    @staticmethod
    def _make_motion_kernel(size: int, angle_deg: float) -> np.ndarray:
        """Build a linear motion blur kernel at the given angle."""
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[size // 2, :] = 1.0 / size

        if _CV2:
            center = (size // 2, size // 2)
            M      = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
            kernel = cv2.warpAffine(kernel, M, (size, size))
        # Normalise
        s = kernel.sum()
        if s > 0:
            kernel /= s
        return kernel

    @staticmethod
    def _to_float(image: np.ndarray) -> np.ndarray:
        return image.astype(np.float64)

    @staticmethod
    def _match_dtype(output: np.ndarray, original: np.ndarray) -> np.ndarray:
        """Return output in the same dtype / range as the original."""
        if original.dtype == np.uint8:
            return np.clip(output, 0, 255).astype(np.uint8)
        return output.astype(original.dtype)