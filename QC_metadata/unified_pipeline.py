"""
unified_pipeline.py
────────────────────
Combines BOTH validation checks into ONE pipeline run per study:

  1. METADATA GATE   — DICOM header validation (Level 2-4):
                        mandatory tags, TR/TE/NEX/Matrix/SliceThickness,
                        T2 sequence identification, series exclusion keywords

  2. PIXEL QUALITY GATE — blur/noise/contrast assessment (Level 5):
                        Laplacian, FFT, FWHM, EFC, FBER, norm_gradient

Both gates run for every study (not short-circuited), so the final report
shows the COMPLETE picture — what metadata says AND what the pixels say —
in one combined JSON / CSV / PDF.

The two results are kept as SEPARATE fields in the output (metadata_verdict,
pixel_verdict) rather than mathematically merged into one score, because:
  - A study can pass metadata but fail pixels (correct protocol, motion blur)
  - A study can fail metadata but pass pixels (wrong sequence, sharp image)
  - Averaging them would hide which gate actually failed

final_verdict = "READY" only if BOTH gates pass.

Usage
─────
  # Single study
  python unified_pipeline.py --input "path/to/study_folder"

  # All studies in a root folder
  python unified_pipeline.py --input "path/to/root_folder" --batch --output ./unified_results

  # Then generate the combined PDF report
  python generate_unified_report.py --json unified_results/unified_validation.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("unified_pipeline")

try:
    import pydicom
except ImportError:
    logger.error("pydicom not installed. Run: pip install pydicom")
    sys.exit(1)

try:
    from scipy.ndimage import convolve, gaussian_filter, sobel
    from scipy.optimize import curve_fit
    _SCIPY = True
except ImportError:
    _SCIPY = False
    logger.warning("scipy not found — some blur metrics will use fallback methods.")

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


# ─────────────────────────────────────────────────────────────────────────────
# Constants — Metadata gate
# ─────────────────────────────────────────────────────────────────────────────

MANDATORY_DICOM_TAGS = [
    "PatientID", "ImagePositionPatient", "ImageOrientationPatient",
    "PixelSpacing", "InstanceNumber", "SliceLocation", "SliceThickness",
    "SpacingBetweenSlices", "WindowCenter", "WindowWidth",
]

SERIES_EXCLUSION_KEYWORDS = ["upper", "stir", "screen", "dor", "mid"]

SPINE_BODY_PARTS = [
    "SPINE", "LSPINE", "CSPINE", "TSPINE", "LUMBAR", "CERVICAL", "THORACIC",
    "L-SPINE", "C-SPINE", "T-SPINE", "LUMBAR SPINE", "LS SPINE", "LS_SPINE",
]

PARAM_RANGES = {
    "TR":             {"good": (3000, 4000), "acceptable": (2500, 4500), "unit": "ms"},
    "TE":             {"good": (100, 120),   "acceptable": (70, 140),    "unit": "ms"},
    "SliceThickness": {"good": (3.0, 5.0),   "acceptable": (2.0, 6.0),   "unit": "mm"},
    "Gap":            {"good": (0, 10),      "acceptable": (0, 50),      "unit": "%"},
    "NEX":            {"good": (2.0, 999),   "acceptable": (1.5, 999),   "unit": ""},
    "Matrix":         {"good": (256, 99999), "acceptable": (220, 99999), "unit": "px"},
}

# ─────────────────────────────────────────────────────────────────────────────
# Constants — Pixel quality gate (calibrated to spine MRI — adjust per scanner)
# ─────────────────────────────────────────────────────────────────────────────

BLUR_THRESHOLDS = {
    "laplacian":     {"good": 948.0,  "moderate": 292.0},
    "fft_ratio":     {"good": 0.62,   "moderate": 0.50},
    "fwhm":          {"good": 3.0,    "moderate": 7.0},     # lower=better
    "efc":           {"good": 0.40,   "moderate": 0.65},    # lower=better
    "fber":          {"good": 500.0,  "moderate": 100.0},
}
BLUR_WEIGHTS = {
    "laplacian": 0.40, "fft_ratio": 0.25, "fwhm": 0.20, "efc": 0.10, "fber": 0.05,
}
PIXEL_STOP_THRESHOLD = 40.0   # composite blur_score below this = Stop


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def collect_dcm_files(root: Path) -> List[Path]:
    results = []
    for f in root.rglob("*"):
        if f.is_file() and (f.suffix.lower() == ".dcm" or f.suffix == ""):
            results.append(f)
    return sorted(results)


def read_header(path: Path):
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception:
        return None


def _get(ds, attr, default=None):
    val = getattr(ds, attr, default)
    if val is None:
        return default
    if hasattr(val, "__iter__") and not isinstance(val, str):
        lst = list(val)
        return lst[0] if len(lst) == 1 else lst
    return val


def _get_float(ds, attr, default=None):
    val = _get(ds, attr, default)
    if val is None:
        return default
    try:
        return float(val[0]) if isinstance(val, list) else float(val)
    except (ValueError, TypeError):
        return default


def _get_int(ds, attr, default=None):
    v = _get_float(ds, attr, default)
    return int(v) if v is not None else default


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GateResult:
    gate_name: str
    passed:    bool = True
    errors:    List[str] = field(default_factory=list)
    warnings:  List[str] = field(default_factory=list)
    score:     Optional[float] = None     # 0-100 if applicable
    tier:      str = "Unknown"            # Good / Acceptable / Stop
    details:   Dict = field(default_factory=dict)


@dataclass
class UnifiedResult:
    study_path:  str
    patient_id:  str = ""
    series_desc: str = ""
    modality:    str = ""

    metadata_gate: GateResult = field(default_factory=lambda: GateResult("Metadata"))
    pixel_gate:    GateResult = field(default_factory=lambda: GateResult("Pixel Quality"))

    final_verdict: str = "BLOCKED"   # READY / BLOCKED
    block_reasons: List[str] = field(default_factory=list)

    dicom_params:  Dict = field(default_factory=dict)
    pixel_metrics: Dict = field(default_factory=dict)

    def to_flat_dict(self) -> dict:
        d = {
            "study_path":         self.study_path,
            "patient_id":         self.patient_id,
            "series_desc":        self.series_desc,
            "modality":           self.modality,
            "final_verdict":      self.final_verdict,
            "block_reasons":      "|".join(self.block_reasons),
            "metadata_passed":    self.metadata_gate.passed,
            "metadata_tier":      self.metadata_gate.tier,
            "metadata_errors":    "|".join(self.metadata_gate.errors),
            "metadata_warnings":  "|".join(self.metadata_gate.warnings),
            "pixel_passed":       self.pixel_gate.passed,
            "pixel_tier":         self.pixel_gate.tier,
            "pixel_score":        self.pixel_gate.score,
            "pixel_errors":       "|".join(self.pixel_gate.errors),
            "pixel_warnings":     "|".join(self.pixel_gate.warnings),
        }
        d.update({f"dicom_{k}": v for k, v in self.dicom_params.items()})
        d.update({f"pixel_{k}": v for k, v in self.pixel_metrics.items()})
        return d


# ─────────────────────────────────────────────────────────────────────────────
# GATE 1 — Metadata validation
# ─────────────────────────────────────────────────────────────────────────────

def _check_param(name: str, value: Optional[float], ranges: dict) -> tuple:
    if value is None:
        return "Unknown", ""
    g_min, g_max = ranges["good"]
    a_min, a_max = ranges["acceptable"]
    unit = ranges["unit"]
    if g_min <= value <= g_max:
        return "Good", ""
    elif a_min <= value <= a_max:
        return "Acceptable", f"{name} outside recommended range ({g_min}-{g_max}{unit}). Value: {value}{unit}"
    else:
        return "Stop", f"{name} outside accepted range ({a_min}-{a_max}{unit}). Value: {value}{unit}"


def run_metadata_gate(
    dcm_files: List[Path],
    all_ds:    List["pydicom.Dataset"],
) -> tuple[GateResult, Dict]:
    """Runs Level 2 (DICOM tags) + Level 3 (acquisition params) + Level 4 (T2 ID)."""
    gate = GateResult(gate_name="Metadata")
    dicom_params = {}

    if not dcm_files or not all_ds:
        gate.passed = False
        gate.tier   = "Stop"
        gate.errors.append("No DICOM files found")
        return gate, dicom_params

    primary_ds = all_ds[0]

    # ── Level 2: mandatory tags ─────────────────────────────────────────────
    missing = [t for t in MANDATORY_DICOM_TAGS if getattr(primary_ds, t, None) is None]
    if "PatientID" in missing:
        gate.warnings.append("No PatientID in DICOM (Batch Processing Only)")
        missing.remove("PatientID")
    if missing:
        gate.errors.append(f"Missing mandatory DICOM tags: {', '.join(missing)}")
        gate.passed = False

    # ── Level 3: acquisition parameters ─────────────────────────────────────
    modality = str(_get(primary_ds, "Modality", ""))
    if modality != "MR":
        gate.passed = False
        gate.tier   = "Stop"
        gate.errors.append(f"Unsupported Modality (MR Required). Found: {modality}")
        return gate, dicom_params

    tr  = _get_float(primary_ds, "RepetitionTime")
    te  = _get_float(primary_ds, "EchoTime")
    st  = _get_float(primary_ds, "SliceThickness")
    nex = _get_float(primary_ds, "NumberOfAverages")
    spacing = _get_float(primary_ds, "SpacingBetweenSlices")
    gap_pct = None
    if spacing is not None and st is not None and st > 0:
        gap_pct = max(0, spacing - st) / st * 100

    rows = _get_int(primary_ds, "Rows")
    cols = _get_int(primary_ds, "Columns")
    matrix = min(rows, cols) if rows and cols else None

    params = {
        "TR": tr, "TE": te, "SliceThickness": st,
        "Gap": gap_pct, "NEX": nex, "Matrix": matrix,
    }
    tiers = []
    for name, value in params.items():
        tier, msg = _check_param(name, value, PARAM_RANGES[name])
        tiers.append(tier)
        if tier == "Stop":
            gate.errors.append(msg)
            gate.passed = False
        elif tier == "Acceptable":
            gate.warnings.append(msg)

    if "Stop" in tiers:
        gate.tier = "Stop"
    elif "Acceptable" in tiers:
        gate.tier = "Acceptable"
    elif gate.passed:
        gate.tier = "Good"

    if matrix and matrix > 320:
        gate.warnings.append(f"Matrix {matrix} > 320 — may require resampling")

    # ── Level 4: T2 sequence identification ─────────────────────────────────
    sd  = str(_get(primary_ds, "SeriesDescription", "")).lower()
    excluded_kw = next((kw for kw in SERIES_EXCLUSION_KEYWORDS if kw in sd), None)
    if excluded_kw:
        gate.warnings.append(f"Series excluded by keyword filter: '{excluded_kw}'")

    is_t2  = "t2" in sd
    is_sag = any(k in sd for k in ["sag", "sagit"])
    is_axl = any(k in sd for k in ["ax", "tra", "axial"])
    if not is_t2:
        gate.warnings.append(
            f"Series description '{sd}' does not indicate T2 sequence"
        )

    dicom_params = {
        "manufacturer":       str(_get(primary_ds, "Manufacturer", "")),
        "scanner_model":      str(_get(primary_ds, "ManufacturerModelName", "")),
        "body_part":          str(_get(primary_ds, "BodyPartExamined", "")),
        "TR_ms": tr, "TE_ms": te, "slice_thickness_mm": st,
        "spacing_between_mm": spacing, "nex": nex,
        "rows": rows, "columns": cols,
        "window_center":      _get_float(primary_ds, "WindowCenter"),
        "window_width":       _get_float(primary_ds, "WindowWidth"),
        "pixel_spacing":      str(_get(primary_ds, "PixelSpacing", "")),
        "scanning_sequence":  str(_get(primary_ds, "ScanningSequence", "")),
        "sequence_name":      str(_get(primary_ds, "SequenceName", "")),
        "is_t2":              is_t2,
        "is_sagittal":        is_sag,
        "is_axial":           is_axl,
    }

    return gate, dicom_params


# ─────────────────────────────────────────────────────────────────────────────
# GATE 2 — Pixel quality (blur/noise via 5 metrics)
# ─────────────────────────────────────────────────────────────────────────────

def _to_uint8(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float64)
    vmin, vmax = img.min(), img.max()
    if vmax > vmin:
        img = (img - vmin) / (vmax - vmin) * 255
    else:
        img = np.zeros_like(img)
    return img.astype(np.uint8)


def _laplacian_var(img8: np.ndarray) -> float:
    if _CV2:
        lap = cv2.Laplacian(img8, cv2.CV_64F)
    else:
        kernel = np.array([[0,1,0],[1,-4,1],[0,1,0]], np.float64)
        lap = convolve(img8.astype(np.float64), kernel) if _SCIPY else img8.astype(np.float64)
    return float(lap.var())


def _fft_ratio(img8: np.ndarray) -> float:
    f = np.fft.fft2(img8.astype(np.float64))
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    h, w = img8.shape
    cy, cx = h//2, w//2
    radius = min(h, w) // 8
    y, x = np.ogrid[:h, :w]
    mask = (y-cy)**2 + (x-cx)**2 <= radius**2
    total = np.sum(mag) + 1e-9
    low = np.sum(mag[mask])
    return float(np.clip(1.0 - low/total, 0, 1))


def _fwhm_estimate(img_f: np.ndarray) -> float:
    def fwhm_1d(signal):
        sig = signal - signal.mean()
        acf = np.correlate(sig, sig, mode="full")
        acf = acf[len(acf)//2:]
        if acf[0] < 1e-9:
            return float(len(signal))
        acf = acf / acf[0]
        x = np.arange(min(len(acf), 30))
        if _SCIPY:
            try:
                def gaussian(x, sigma): return np.exp(-x**2/(2*sigma**2))
                popt, _ = curve_fit(gaussian, x, acf[:len(x)], p0=[2.0], bounds=(0.1, 50.0))
                return float(abs(popt[0]) * 2.355)
            except Exception:
                pass
        below = np.where(acf[:len(x)] < 0.5)[0]
        return float(below[0]*2.355) if len(below) > 0 else float(len(signal))

    h, w = img_f.shape
    return float((fwhm_1d(img_f[h//2,:]) + fwhm_1d(img_f[:,w//2])) / 2)


def _efc(img_f: np.ndarray) -> float:
    b_max = np.sqrt(np.sum(img_f**2))
    if b_max < 1e-9:
        return 1.0
    coef = img_f.flatten() / b_max
    coef = coef[coef > 1e-9]
    efc_val = float(-np.sum(coef * np.log(coef)))
    efc_max = float(np.log(img_f.size))
    return float(np.clip(efc_val / (efc_max + 1e-9), 0, 1))


def _fber(img_f: np.ndarray) -> float:
    threshold = img_f.mean()
    fg = img_f[img_f > threshold]
    bg = img_f[img_f <= threshold]
    if bg.size == 0 or fg.size == 0:
        return 0.0
    fg_e = float(np.sum(fg**2)/fg.size)
    bg_e = float(np.sum(bg**2)/bg.size)
    return float(fg_e/(bg_e+1e-9))


def _norm_score(val, threshold_good, higher_better=True, scale=3.0):
    if higher_better:
        return float(np.clip(val / max(threshold_good*scale, 1e-9) * 100, 0, 100))
    else:
        worst = threshold_good * scale
        if val <= threshold_good:
            return 100.0
        if val >= worst:
            return 0.0
        return float((1 - (val-threshold_good)/(worst-threshold_good)) * 100)


def run_pixel_gate(dcm_files: List[Path], sample_n: int = 10) -> tuple[GateResult, Dict]:
    """Runs Level 5: blur/quality assessment using 5 metrics."""
    gate = GateResult(gate_name="Pixel Quality")
    metrics_out = {}

    if not dcm_files:
        gate.passed = False
        gate.tier   = "Stop"
        gate.errors.append("No spine detected — no images to assess")
        return gate, metrics_out

    idxs   = np.linspace(0, len(dcm_files)-1, min(sample_n, len(dcm_files)), dtype=int)
    sample = [dcm_files[i] for i in idxs]

    lap_l, fft_l, fwhm_l, efc_l, fber_l = [], [], [], [], []
    failed = 0

    for f in sample:
        try:
            ds     = pydicom.dcmread(str(f))
            pixels = ds.pixel_array.astype(np.float64)
            img8   = _to_uint8(pixels)
            lap_l.append(_laplacian_var(img8))
            fft_l.append(_fft_ratio(img8))
            fwhm_l.append(_fwhm_estimate(pixels))
            efc_l.append(_efc(pixels))
            fber_l.append(_fber(pixels))
        except Exception:
            failed += 1

    if not lap_l:
        gate.warnings.append("Could not compute image quality — pixel data unreadable")
        return gate, metrics_out

    mean_lap  = float(np.mean(lap_l))
    mean_fft  = float(np.mean(fft_l))
    mean_fwhm = float(np.mean(fwhm_l))
    mean_efc  = float(np.mean(efc_l))
    mean_fber = float(np.mean(fber_l))

    lap_score  = _norm_score(mean_lap,  BLUR_THRESHOLDS["laplacian"]["good"], True)
    fft_score  = _norm_score(mean_fft,  BLUR_THRESHOLDS["fft_ratio"]["good"], True, scale=1.5)
    fwhm_score = _norm_score(mean_fwhm, BLUR_THRESHOLDS["fwhm"]["good"],      False, scale=4)
    efc_score  = _norm_score(mean_efc,  BLUR_THRESHOLDS["efc"]["good"],      False, scale=2)
    fber_score = _norm_score(mean_fber, BLUR_THRESHOLDS["fber"]["good"],     True)

    composite = (
        BLUR_WEIGHTS["laplacian"] * lap_score
        + BLUR_WEIGHTS["fft_ratio"] * fft_score
        + BLUR_WEIGHTS["fwhm"]      * fwhm_score
        + BLUR_WEIGHTS["efc"]       * efc_score
        + BLUR_WEIGHTS["fber"]      * fber_score
    )
    composite = float(np.clip(composite, 0, 100))
    gate.score = round(composite, 1)

    metrics_out = {
        "mean_laplacian":  round(mean_lap, 1),
        "mean_fft_ratio":  round(mean_fft, 3),
        "mean_fwhm":       round(mean_fwhm, 2),
        "mean_efc":        round(mean_efc, 3),
        "mean_fber":       round(mean_fber, 1),
        "blur_score":      gate.score,
        "samples_checked": len(lap_l),
        "unreadable_files":failed,
    }

    if composite < PIXEL_STOP_THRESHOLD:
        gate.passed = False
        gate.tier   = "Stop"
        gate.errors.append(
            f"Image Quality Below Acceptable Threshold — composite blur score "
            f"{composite:.1f}/100 (threshold: {PIXEL_STOP_THRESHOLD})"
        )
    elif composite < 70:
        gate.tier = "Acceptable"
        gate.warnings.append(
            f"Reduced Image Quality — composite blur score {composite:.1f}/100"
        )
    else:
        gate.tier = "Good"

    return gate, metrics_out


# ─────────────────────────────────────────────────────────────────────────────
# Unified runner
# ─────────────────────────────────────────────────────────────────────────────

class UnifiedPipeline:
    def validate_study(self, study_path: Union[str, Path]) -> UnifiedResult:
        study_path = Path(study_path)
        result = UnifiedResult(study_path=str(study_path))

        dcm_files = collect_dcm_files(study_path)
        all_ds = []
        for f in dcm_files[:50]:
            ds = read_header(f)
            if ds is not None:
                all_ds.append(ds)

        if all_ds:
            result.patient_id  = str(_get(all_ds[0], "PatientID", ""))
            result.series_desc = str(_get(all_ds[0], "SeriesDescription", ""))
            result.modality    = str(_get(all_ds[0], "Modality", ""))

        # ── Run BOTH gates — always, regardless of each other's outcome ──────
        meta_gate, dicom_params  = run_metadata_gate(dcm_files, all_ds)
        pixel_gate, pixel_metrics = run_pixel_gate(dcm_files)

        result.metadata_gate = meta_gate
        result.pixel_gate    = pixel_gate
        result.dicom_params  = dicom_params
        result.pixel_metrics = pixel_metrics

        # ── Combine into final verdict (logical AND, not averaged score) ─────
        block_reasons = []
        if not meta_gate.passed:
            block_reasons += [f"[Metadata] {e}" for e in meta_gate.errors]
        if not pixel_gate.passed:
            block_reasons += [f"[Pixel] {e}" for e in pixel_gate.errors]

        result.block_reasons  = block_reasons
        result.final_verdict  = "READY" if (meta_gate.passed and pixel_gate.passed) else "BLOCKED"

        return result

    def validate_batch(
        self, root: Union[str, Path], output_dir: Union[str, Path] = "./unified_results"
    ) -> List[UnifiedResult]:
        root       = Path(root)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        study_dirs = [d for d in root.iterdir() if d.is_dir()]
        if not study_dirs:
            study_dirs = [root]

        logger.info("Found %d study directories", len(study_dirs))
        results = []
        for i, sd in enumerate(study_dirs, 1):
            logger.info("[%d/%d] Validating %s", i, len(study_dirs), sd.name)
            r = self.validate_study(sd)
            results.append(r)
            logger.info(
                "  Verdict=%s | Metadata=%s(%s) | Pixel=%s(%s, score=%s)",
                r.final_verdict,
                "PASS" if r.metadata_gate.passed else "FAIL", r.metadata_gate.tier,
                "PASS" if r.pixel_gate.passed else "FAIL", r.pixel_gate.tier, r.pixel_gate.score,
            )

        self._save(results, output_dir)
        self._print_summary(results)
        return results

    def _save(self, results: List[UnifiedResult], output_dir: Path):
        rows = [r.to_flat_dict() for r in results]
        if rows:
            all_fields, seen = [], set()
            for row in rows:
                for k in row.keys():
                    if k not in seen:
                        all_fields.append(k); seen.add(k)
            csv_path = output_dir / "unified_validation.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=all_fields, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    full = {k: "" for k in all_fields}
                    full.update(row)
                    writer.writerow(full)
            logger.info("CSV saved: %s", csv_path)

        json_path = output_dir / "unified_validation.json"
        data = []
        for r in results:
            data.append({
                "study_path":    r.study_path,
                "patient_id":    r.patient_id,
                "series_desc":   r.series_desc,
                "modality":      r.modality,
                "final_verdict": r.final_verdict,
                "block_reasons": r.block_reasons,
                "metadata_gate": {
                    "passed": r.metadata_gate.passed, "tier": r.metadata_gate.tier,
                    "errors": r.metadata_gate.errors, "warnings": r.metadata_gate.warnings,
                },
                "pixel_gate": {
                    "passed": r.pixel_gate.passed, "tier": r.pixel_gate.tier,
                    "score": r.pixel_gate.score,
                    "errors": r.pixel_gate.errors, "warnings": r.pixel_gate.warnings,
                },
                "dicom_params":  r.dicom_params,
                "pixel_metrics": r.pixel_metrics,
            })
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("JSON saved: %s", json_path)

    @staticmethod
    def _print_summary(results: List[UnifiedResult]):
        total = len(results)
        ready = sum(1 for r in results if r.final_verdict == "READY")
        meta_fail_only  = sum(1 for r in results if not r.metadata_gate.passed and r.pixel_gate.passed)
        pixel_fail_only = sum(1 for r in results if r.metadata_gate.passed and not r.pixel_gate.passed)
        both_fail       = sum(1 for r in results if not r.metadata_gate.passed and not r.pixel_gate.passed)

        print("\n" + "="*65)
        print("  UNIFIED PIPELINE — METADATA + PIXEL QUALITY SUMMARY")
        print("="*65)
        print(f"  Total studies          : {total}")
        print(f"  READY (both pass)       : {ready:4d} ({ready/max(total,1)*100:.1f}%)")
        print(f"  Metadata fail only      : {meta_fail_only:4d} ({meta_fail_only/max(total,1)*100:.1f}%)")
        print(f"  Pixel quality fail only : {pixel_fail_only:4d} ({pixel_fail_only/max(total,1)*100:.1f}%)")
        print(f"  Both gates fail         : {both_fail:4d} ({both_fail/max(total,1)*100:.1f}%)")
        print("="*65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Single-study pretty printer
# ─────────────────────────────────────────────────────────────────────────────

def print_single(r: UnifiedResult):
    print("\n" + "="*65)
    print("  UNIFIED VALIDATION — METADATA + PIXEL QUALITY")
    print("="*65)
    print(f"  Study     : {Path(r.study_path).name}")
    print(f"  Patient   : {r.patient_id}")
    print(f"  Series    : {r.series_desc}")
    print(f"  Modality  : {r.modality}")
    print(f"\n  FINAL VERDICT: {r.final_verdict}")
    if r.block_reasons:
        for reason in r.block_reasons:
            print(f"    x {reason}")

    print("\n  --- GATE 1: METADATA ---")
    print(f"  Status: {'PASS' if r.metadata_gate.passed else 'FAIL'} | Tier: {r.metadata_gate.tier}")
    for e in r.metadata_gate.errors:
        print(f"    x {e}")
    for w in r.metadata_gate.warnings:
        print(f"    ! {w}")

    print("\n  --- GATE 2: PIXEL QUALITY ---")
    print(f"  Status: {'PASS' if r.pixel_gate.passed else 'FAIL'} | Tier: {r.pixel_gate.tier} | Score: {r.pixel_gate.score}/100")
    for e in r.pixel_gate.errors:
        print(f"    x {e}")
    for w in r.pixel_gate.warnings:
        print(f"    ! {w}")

    print("\n  --- KEY METRICS ---")
    for k, v in r.dicom_params.items():
        print(f"    {k:<22}: {v}")
    print()
    for k, v in r.pixel_metrics.items():
        print(f"    {k:<22}: {v}")
    print("="*65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Unified pipeline: metadata gate + pixel quality gate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", default="./unified_results")
    parser.add_argument("--batch",  action="store_true")
    args = parser.parse_args()

    pipeline = UnifiedPipeline()

    if args.batch:
        pipeline.validate_batch(args.input, args.output)
    else:
        result = pipeline.validate_study(args.input)
        print_single(result)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        pipeline._save([result], Path(args.output))


if __name__ == "__main__":
    main()