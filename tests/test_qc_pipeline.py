"""
tests/test_qc_pipeline.py
──────────────────────────
Unit tests for the QC Assessment pipeline.

Run with:
  python -m pytest tests/ -v
"""

import numpy as np
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# Synthetic image fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_sharp_image(h=256, w=256) -> np.ndarray:
    """High-contrast, sharp synthetic MRI-like image."""
    img = np.zeros((h, w), dtype=np.float32)
    # Add structured content
    img[50:200, 50:200] = 200.0
    img[80:170, 80:170] = 100.0
    img[100:150, 100:150] = 240.0
    return img

def make_blurry_image(h=256, w=256, sigma=5.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    sharp = make_sharp_image(h, w)
    return gaussian_filter(sharp, sigma=sigma).astype(np.float32)

def make_noisy_image(h=256, w=256, std=30.0) -> np.ndarray:
    rng   = np.random.default_rng(42)
    sharp = make_sharp_image(h, w)
    noise = rng.normal(0, std, size=sharp.shape).astype(np.float32)
    return np.clip(sharp + noise, 0, 255).astype(np.float32)

def make_dark_image(h=256, w=256) -> np.ndarray:
    return np.full((h, w), 10.0, dtype=np.float32)

def make_bright_image(h=256, w=256) -> np.ndarray:
    return np.full((h, w), 245.0, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Blur Assessor Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBlurAssessor:
    def setup_method(self):
        from qc_core.blur_assessor import default_blur_assessor
        self.assessor = default_blur_assessor()

    def test_sharp_image_scores_high(self):
        result = self.assessor.assess(make_sharp_image())
        assert result.blur_score > 50, f"Sharp image score too low: {result.blur_score}"

    def test_blurry_image_scores_lower_than_sharp(self):
        sharp_r  = self.assessor.assess(make_sharp_image())
        blurry_r = self.assessor.assess(make_blurry_image(sigma=5.0))
        assert sharp_r.blur_score > blurry_r.blur_score, \
            f"Sharp={sharp_r.blur_score} should > blurry={blurry_r.blur_score}"

    def test_laplacian_var_positive(self):
        result = self.assessor.assess(make_sharp_image())
        assert result.laplacian_var >= 0

    def test_fft_ratio_in_range(self):
        result = self.assessor.assess(make_sharp_image())
        assert 0.0 <= result.fft_ratio <= 1.0

    def test_category_for_blurry_image(self):
        result = self.assessor.assess(make_blurry_image(sigma=10.0))
        assert result.category in ("Moderate", "Poor")

    def test_blur_score_bounded(self):
        for img in [make_sharp_image(), make_blurry_image(), make_dark_image()]:
            result = self.assessor.assess(img)
            assert 0 <= result.blur_score <= 100


# ─────────────────────────────────────────────────────────────────────────────
# Noise Assessor Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestNoiseAssessor:
    def setup_method(self):
        from qc_core.noise_assessor import default_noise_assessor
        self.assessor = default_noise_assessor()

    def test_clean_image_scores_higher_than_noisy(self):
        clean_r = self.assessor.assess(make_sharp_image())
        noisy_r = self.assessor.assess(make_noisy_image(std=40.0))
        # Noisy images should have lower noise_score
        assert clean_r.noise_score >= noisy_r.noise_score, \
            f"clean={clean_r.noise_score} should >= noisy={noisy_r.noise_score}"

    def test_snr_is_finite(self):
        result = self.assessor.assess(make_sharp_image())
        assert np.isfinite(result.snr_db)

    def test_sigma_nonnegative(self):
        result = self.assessor.assess(make_noisy_image())
        assert result.sigma_est >= 0

    def test_rms_noise_nonnegative(self):
        result = self.assessor.assess(make_sharp_image())
        assert result.rms_noise >= 0

    def test_score_bounded(self):
        for img in [make_sharp_image(), make_noisy_image(), make_dark_image()]:
            r = self.assessor.assess(img)
            assert 0 <= r.noise_score <= 100


# ─────────────────────────────────────────────────────────────────────────────
# Contrast Assessor Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestContrastAssessor:
    def setup_method(self):
        from qc_core.contrast_assessor import default_contrast_assessor
        self.assessor = default_contrast_assessor()

    def test_sharp_image_has_good_contrast(self):
        result = self.assessor.assess(make_sharp_image())
        assert result.contrast_score > 30

    def test_dark_image_flagged_underexposed(self):
        result = self.assessor.assess(make_dark_image())
        assert result.is_underexposed

    def test_bright_image_flagged_overexposed(self):
        result = self.assessor.assess(make_bright_image())
        assert result.is_overexposed

    def test_michelson_in_range(self):
        result = self.assessor.assess(make_sharp_image())
        assert 0.0 <= result.michelson_contrast <= 1.0

    def test_dynamic_range_nonneg(self):
        result = self.assessor.assess(make_sharp_image())
        assert result.dynamic_range >= 0

    def test_score_bounded(self):
        for img in [make_sharp_image(), make_dark_image(), make_bright_image()]:
            r = self.assessor.assess(img)
            assert 0 <= r.contrast_score <= 100


# ─────────────────────────────────────────────────────────────────────────────
# QC Classifier Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestQCClassifier:
    def _make_pipeline(self):
        from qc_core.qc_classifier import QCPipeline
        config = {
            "blur": {
                "laplacian": {"good": 100.0, "moderate": 40.0, "poor": 0.0},
                "tenengrad": {"good": 200.0, "moderate": 80.0, "poor": 0.0},
                "fft_ratio": {"good": 0.15,  "moderate": 0.07, "poor": 0.0},
                "weights":   {"laplacian": 0.50, "tenengrad": 0.30, "fft_ratio": 0.20},
            },
            "noise": {
                "snr":       {"good": 20.0, "moderate": 10.0},
                "sigma":     {"good": 5.0,  "moderate": 15.0},
                "rms_noise": {"good": 8.0,  "moderate": 20.0},
            },
            "contrast": {
                "michelson":     {"good": 0.6,   "moderate": 0.3},
                "rms":           {"good": 30.0,  "moderate": 15.0},
                "dynamic_range": {"good": 150.0, "moderate": 60.0},
            },
            "exposure": {
                "mean_intensity":     {"underexposed_max": 30.0, "overexposed_min": 220.0},
                "clipping_ratio_max": 0.02,
            },
            "qc_grades":  {"A": 80, "B": 60, "C": 40, "D": 0},
            "qc_weights": {"blur": 0.40, "noise": 0.35, "contrast": 0.25},
        }
        return QCPipeline(config)

    def test_grade_is_valid(self):
        pipe   = self._make_pipeline()
        result = pipe.run(make_sharp_image())
        assert result.grade in ("A", "B", "C", "D")

    def test_qc_score_bounded(self):
        pipe   = self._make_pipeline()
        result = pipe.run(make_sharp_image())
        assert 0 <= result.qc_score <= 100

    def test_flat_dict_has_required_keys(self):
        pipe   = self._make_pipeline()
        result = pipe.run(make_sharp_image())
        d      = result.to_flat_dict()
        for key in ("qc_score", "grade", "blur_score", "noise_score", "contrast_score"):
            assert key in d, f"Missing key: {key}"

    def test_flags_is_list(self):
        pipe   = self._make_pipeline()
        result = pipe.run(make_dark_image())
        assert isinstance(result.flags, list)

    def test_dark_image_has_underexposed_flag(self):
        pipe   = self._make_pipeline()
        result = pipe.run(make_dark_image())
        assert result.is_underexposed


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBlurAugmentor:
    def setup_method(self):
        from augmentation.blur_augmentor import BlurAugmentor
        cfg = {
            "gaussian_sigmas": [0.5, 1.0],
            "motion_kernels":  [3, 5],
            "motion_angles":   [0, 45],
        }
        self.aug = BlurAugmentor(cfg)

    def test_gaussian_blur_output_shape(self):
        img = make_sharp_image()
        out = self.aug.gaussian_blur(img, sigma=1.0)
        assert out.shape == img.shape

    def test_generate_all_gaussian_returns_list(self):
        results = self.aug.generate_all_gaussian(make_sharp_image())
        assert len(results) == 2    # two sigmas
        for aug, meta in results:
            assert aug.shape == (256, 256)
            assert "sigma" in meta

    def test_blur_changes_image(self):
        img     = make_sharp_image()
        blurred = self.aug.gaussian_blur(img, sigma=2.0)
        assert not np.array_equal(img, blurred)


class TestNoiseAugmentor:
    def setup_method(self):
        from augmentation.noise_augmentor import NoiseAugmentor
        cfg = {
            "gaussian_stds": [5, 10],
            "rician_stds":   [5, 10],
            "sp_amounts":    [0.01],
        }
        self.aug = NoiseAugmentor(cfg, seed=42)

    def test_gaussian_noise_shape(self):
        img = make_sharp_image()
        out = self.aug.gaussian_noise(img, std=10)
        assert out.shape == img.shape

    def test_rician_noise_nonneg(self):
        img = make_sharp_image()
        out = self.aug.rician_noise(img, std=10)
        assert out.min() >= 0

    def test_sp_changes_image(self):
        img   = make_sharp_image()
        noisy = self.aug.salt_and_pepper(img, amount=0.05)
        assert not np.array_equal(img, noisy)

    def test_generate_all_rician(self):
        results = self.aug.generate_all_rician(make_sharp_image())
        assert len(results) == 2