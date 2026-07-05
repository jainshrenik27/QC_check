"""
utils/dicom_loader.py
─────────────────────
Utility for loading DICOM files, applying window/level, and returning
normalised NumPy arrays ready for QC assessment or model inference.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# ── optional pydicom import ──────────────────────────────────────────────────
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    _PYDICOM_AVAILABLE = True
except ImportError:
    _PYDICOM_AVAILABLE = False
    warnings.warn(
        "pydicom not installed. Install with: pip install pydicom",
        ImportWarning,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

class DicomLoader:
    """
    Load DICOM files and return pixel arrays with optional windowing.

    Parameters
    ----------
    window_center : int | None
        Window centre for HU windowing. None → use DICOM tag if present.
    window_width  : int | None
        Window width for HU windowing.  None → use DICOM tag if present.
    output_size   : tuple(int, int) | None
        If given, resize the image to (H, W) after loading.
    normalise     : bool
        If True, scale output to [0, 1] float32. Else return uint8 [0, 255].
    """

    # Windowing presets for spine MRI
    PRESETS = {
        "spine_soft_tissue": (50,  350),
        "spine_bone":        (400, 1800),
        "default":           (127, 256),
    }

    def __init__(
        self,
        window_center: Optional[int] = None,
        window_width:  Optional[int] = None,
        output_size:   Optional[Tuple[int, int]] = None,
        normalise:     bool = True,
        preset:        Optional[str] = None,
    ):
        if not _PYDICOM_AVAILABLE:
            raise ImportError("pydicom is required. Run: pip install pydicom")

        if preset and preset in self.PRESETS:
            window_center, window_width = self.PRESETS[preset]

        self.window_center = window_center
        self.window_width  = window_width
        self.output_size   = output_size
        self.normalise     = normalise

    # ── main entry point ─────────────────────────────────────────────────────

    def load(self, dicom_path: Union[str, Path]) -> Tuple[np.ndarray, dict]:
        """
        Load a single DICOM file.

        Returns
        -------
        pixel_array : np.ndarray   shape (H, W), dtype float32 or uint8
        metadata    : dict         selected DICOM tags
        """
        path = Path(dicom_path)
        if not path.exists():
            raise FileNotFoundError(f"DICOM not found: {path}")

        ds = pydicom.dcmread(str(path))
        pixels = self._extract_pixels(ds)
        pixels = self._apply_windowing(ds, pixels)
        pixels = self._postprocess(pixels)

        metadata = self._extract_metadata(ds, path)
        return pixels, metadata

    def load_series(
        self,
        series_dir: Union[str, Path],
        sort_by_instance: bool = True,
    ) -> Tuple[np.ndarray, list[dict]]:
        """
        Load all DICOM slices from a directory and stack into a volume.

        Returns
        -------
        volume   : np.ndarray  shape (N, H, W)
        metadata : list[dict]  one entry per slice
        """
        series_dir = Path(series_dir)
        dcm_files  = sorted(series_dir.glob("*.dcm"))

        if not dcm_files:
            raise ValueError(f"No .dcm files found in {series_dir}")

        slices_meta = []
        for f in dcm_files:
            ds = pydicom.dcmread(str(f))
            slices_meta.append((ds, f))

        if sort_by_instance:
            slices_meta.sort(
                key=lambda x: int(getattr(x[0], "InstanceNumber", 0))
            )

        arrays, metas = [], []
        for ds, f in slices_meta:
            try:
                pixels = self._extract_pixels(ds)
                pixels = self._apply_windowing(ds, pixels)
                pixels = self._postprocess(pixels)
                arrays.append(pixels)
                metas.append(self._extract_metadata(ds, f))
            except Exception as exc:
                logger.warning("Skipping %s — %s", f.name, exc)

        if not arrays:
            raise ValueError("No slices could be loaded.")

        volume = np.stack(arrays, axis=0)   # (N, H, W)
        return volume, metas

    # ── internal helpers ──────────────────────────────────────────────────────

    def _extract_pixels(self, ds: "pydicom.Dataset") -> np.ndarray:
        """Return raw pixel data as float32."""
        pixels = ds.pixel_array.astype(np.float32)

        # Apply rescale slope / intercept (Hounsfield units for CT; arbitrary for MRI)
        slope     = float(getattr(ds, "RescaleSlope",     1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))
        pixels = pixels * slope + intercept
        return pixels

    def _apply_windowing(
        self, ds: "pydicom.Dataset", pixels: np.ndarray
    ) -> np.ndarray:
        """Apply window centre / width to map HU → display range."""
        wc = self.window_center
        ww = self.window_width

        # Fall back to DICOM tags if not overridden
        if wc is None:
            wc = float(getattr(ds, "WindowCenter", 127))
            if isinstance(wc, pydicom.multival.MultiValue):
                wc = float(wc[0])
        if ww is None:
            ww = float(getattr(ds, "WindowWidth", 256))
            if isinstance(ww, pydicom.multival.MultiValue):
                ww = float(ww[0])

        lower = wc - ww / 2
        upper = wc + ww / 2
        pixels = np.clip(pixels, lower, upper)
        # Scale to 0-255
        pixels = (pixels - lower) / (upper - lower) * 255.0
        return pixels.astype(np.float32)

    def _postprocess(self, pixels: np.ndarray) -> np.ndarray:
        """Resize and normalise."""
        if self.output_size is not None:
            try:
                import cv2
                pixels = cv2.resize(
                    pixels,
                    (self.output_size[1], self.output_size[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            except ImportError:
                logger.warning("cv2 not available; skipping resize.")

        if self.normalise:
            pixels = pixels / 255.0
            pixels = pixels.astype(np.float32)
        else:
            pixels = np.clip(pixels, 0, 255).astype(np.uint8)

        return pixels

    @staticmethod
    def _extract_metadata(ds: "pydicom.Dataset", path: Path) -> dict:
        """Extract a useful subset of DICOM tags."""
        def _get(tag, default=""):
            val = getattr(ds, tag, default)
            if isinstance(val, pydicom.multival.MultiValue):
                val = list(val)
            return val

        return {
            "file":            str(path),
            "patient_id":      _get("PatientID"),
            "study_uid":       _get("StudyInstanceUID"),
            "series_uid":      _get("SeriesInstanceUID"),
            "instance_number": _get("InstanceNumber", 0),
            "modality":        _get("Modality"),
            "rows":            _get("Rows"),
            "columns":         _get("Columns"),
            "pixel_spacing":   _get("PixelSpacing", []),
            "slice_thickness": _get("SliceThickness", None),
            "series_description": _get("SeriesDescription"),
        }


# ── convenience function ──────────────────────────────────────────────────────

def load_dicom_as_array(
    path: Union[str, Path],
    normalise: bool = True,
    preset: str = "default",
) -> Tuple[np.ndarray, dict]:
    """One-liner wrapper around DicomLoader.load()."""
    loader = DicomLoader(normalise=normalise, preset=preset)
    return loader.load(path)


    # AFTER — handles both .dcm files AND extension-less DICOM files
def collect_dcm_files(root):
    root = Path(root)
    results = []
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        # accept .dcm files OR extension-less files (common in DICOM exports)
        if f.suffix.lower() == ".dcm" or f.suffix == "":
            results.append(f)
    return sorted(results)