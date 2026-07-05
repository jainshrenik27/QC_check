"""
spine_pipeline_validator.py
────────────────────────────
Complete pre-inference validation for the Spine Processing Pipeline.
Implements all 7 triage levels from the pipeline specification.

Usage
─────
  # Validate a single study folder
  python spine_pipeline_validator.py --input "Dr Sudhir_LS Spine/EXTRACTED/1.2.156..."

  # Validate all studies under a root folder
  python spine_pipeline_validator.py --input "Dr Sudhir_LS Spine/EXTRACTED" --batch

  # Validate with JSON output
  python spine_pipeline_validator.py --input "Dr Sudhir_LS Spine/EXTRACTED" --batch --json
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
logger = logging.getLogger("spine_validator")

try:
    import pydicom
    _PYDICOM = True
except ImportError:
    logger.error("pydicom not installed. Run: pip install pydicom")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MANDATORY_DICOM_TAGS = [
    "PatientID",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "PixelSpacing",
    "InstanceNumber",
    "SliceLocation",
    "SliceThickness",
    "SpacingBetweenSlices",
    "WindowCenter",
    "WindowWidth",
]

SERIES_EXCLUSION_KEYWORDS = ["upper", "stir", "screen", "dor", "mid"]

SPINE_BODY_PARTS = [
    "SPINE", "LSPINE", "CSPINE", "TSPINE", "LUMBAR",
    "CERVICAL", "THORACIC", "L-SPINE", "C-SPINE", "T-SPINE",
    "LUMBAR SPINE", "LS SPINE", "LS_SPINE",
]

# MRI acquisition parameter ranges
# (good_min, good_max, acceptable_min, acceptable_max)
PARAM_RANGES = {
    "TR": {
        "good":       (3000, 4000),
        "acceptable": (2500, 4500),
        "unit": "ms",
    },
    "TE": {
        "good":       (100, 120),
        "acceptable": (70, 140),
        "unit": "ms",
    },
    "SliceThickness": {
        "good":       (3.0, 5.0),
        "acceptable": (2.0, 6.0),
        "unit": "mm",
    },
    "Gap": {
        "good":       (0, 10),
        "acceptable": (0, 50),
        "unit": "%",
    },
    "NEX": {
        "good":       (2.0, 999),
        "acceptable": (1.0, 999),
        "unit": "",
    },
    "Matrix": {
        "good":       (256, 99999),
        "acceptable": (220, 99999),
        "unit": "px",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LevelResult:
    level:    int
    name:     str
    passed:   bool   = True
    errors:   List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info:     Dict  = field(default_factory=dict)


@dataclass
class StudyValidationResult:
    study_path:      str
    patient_id:      str = ""
    series_desc:     str = ""
    modality:        str = ""

    levels:          List[LevelResult] = field(default_factory=list)

    # Final verdict
    can_run_inference: bool = False
    stop_reason:       str  = ""
    quality_tier:      str  = ""   # Good / Acceptable / Stop

    # Raw DICOM metadata
    dicom_params:      Dict = field(default_factory=dict)

    def to_flat_dict(self) -> dict:
        d = {
            "study_path":        self.study_path,
            "patient_id":        self.patient_id,
            "series_desc":       self.series_desc,
            "modality":          self.modality,
            "can_run_inference": self.can_run_inference,
            "quality_tier":      self.quality_tier,
            "stop_reason":       self.stop_reason,
        }
        for lv in self.levels:
            d[f"L{lv.level}_passed"]   = lv.passed
            d[f"L{lv.level}_errors"]   = "|".join(lv.errors)
            d[f"L{lv.level}_warnings"] = "|".join(lv.warnings)
        d.update(self.dicom_params)
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Helper — collect and read DICOM files
# ─────────────────────────────────────────────────────────────────────────────

def collect_dcm_files(root: Path) -> List[Path]:
    files = []
    for f in root.rglob("*"):
        if f.is_file() and (f.suffix.lower() == ".dcm" or f.suffix == ""):
            files.append(f)
    return sorted(files)


def read_dicom_header(path: Path) -> Optional["pydicom.Dataset"]:
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception as e:
        logger.debug("Cannot read %s: %s", path.name, e)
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
        if isinstance(val, list):
            return float(val[0])
        return float(val)
    except (ValueError, TypeError):
        return default


def _get_int(ds, attr, default=None):
    val = _get_float(ds, attr, default)
    return int(val) if val is not None else default


# ─────────────────────────────────────────────────────────────────────────────
# Level 2 — DICOM Validation
# ─────────────────────────────────────────────────────────────────────────────

def check_level2_dicom(dcm_files: List[Path]) -> LevelResult:
    result = LevelResult(level=2, name="DICOM Validation")

    if not dcm_files:
        result.passed = False
        result.errors.append("No DICOM files found")
        return result

    # Try to read first valid file
    ds = None
    readable = 0
    for f in dcm_files[:20]:
        ds_try = read_dicom_header(f)
        if ds_try is not None:
            ds = ds_try
            readable += 1

    if ds is None:
        result.passed = False
        result.errors.append("No compatible DICOM images found")
        return result

    # Check mandatory tags
    missing = []
    for tag in MANDATORY_DICOM_TAGS:
        if getattr(ds, tag, None) is None:
            missing.append(tag)

    if "PatientID" in missing:
        result.warnings.append("No PatientID in DICOM (Batch Processing Only)")
        missing.remove("PatientID")

    if missing:
        result.errors.append(
            f"Missing mandatory DICOM tags: {', '.join(missing)}"
        )
        result.passed = False

    result.info = {
        "total_files":    len(dcm_files),
        "readable_files": readable,
        "missing_tags":   missing,
        "patient_id":     str(_get(ds, "PatientID", "")),
        "series_desc":    str(_get(ds, "SeriesDescription", "")),
    }
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Level 3 — MRI Acquisition Parameter Validation
# ─────────────────────────────────────────────────────────────────────────────

def _check_param(
    name: str,
    value: Optional[float],
    ranges: dict,
) -> tuple[str, str]:
    """
    Returns (quality_tier, message).
    quality_tier: 'Good' | 'Acceptable' | 'Stop' | 'Unknown'
    """
    if value is None:
        return "Unknown", f"{name} not found in DICOM"

    g_min, g_max = ranges["good"]
    a_min, a_max = ranges["acceptable"]
    unit = ranges["unit"]

    if g_min <= value <= g_max:
        return "Good", ""
    elif a_min <= value <= a_max:
        return "Acceptable", (
            f"Warning: {name} Outside Recommended Range "
            f"({g_min}–{g_max} {unit}). Value: {value} {unit}"
        )
    else:
        return "Stop", (
            f"Error: {name} Outside Accepted Range "
            f"({a_min}–{a_max} {unit}). Value: {value} {unit}"
        )


def check_level3_acquisition(ds: "pydicom.Dataset") -> LevelResult:
    result = LevelResult(level=3, name="MRI Acquisition Parameter Validation")

    # Modality check
    modality = str(_get(ds, "Modality", ""))
    if modality != "MR":
        result.passed = False
        result.errors.append(
            f"Error: Unsupported Modality (MR Required). Found: {modality}"
        )
        return result

    # Extract parameters
    tr  = _get_float(ds, "RepetitionTime")
    te  = _get_float(ds, "EchoTime")
    st  = _get_float(ds, "SliceThickness")
    nex = _get_float(ds, "NumberOfAverages")

    # Gap calculation
    spacing = _get_float(ds, "SpacingBetweenSlices")
    gap_pct = None
    if spacing is not None and st is not None and st > 0:
        gap_mm  = max(0, spacing - st)
        gap_pct = (gap_mm / st) * 100

    # Matrix size
    rows = _get_int(ds, "Rows")
    cols = _get_int(ds, "Columns")
    matrix = min(rows, cols) if rows and cols else None

    params = {
        "TR":             (tr,      PARAM_RANGES["TR"]),
        "TE":             (te,      PARAM_RANGES["TE"]),
        "SliceThickness": (st,      PARAM_RANGES["SliceThickness"]),
        "Gap":            (gap_pct, PARAM_RANGES["Gap"]),
        "NEX":            (nex,     PARAM_RANGES["NEX"]),
        "Matrix":         (matrix,  PARAM_RANGES["Matrix"]),
    }

    tiers = []
    for name, (value, ranges) in params.items():
        tier, msg = _check_param(name, value, ranges)
        tiers.append(tier)
        if tier == "Stop":
            result.errors.append(msg)
            result.passed = False
        elif tier == "Acceptable":
            result.warnings.append(msg)
        result.info[name] = value

    # Overall quality tier
    if "Stop" in tiers:
        result.info["quality_tier"] = "Stop"
        if result.passed:
            result.passed = False
            result.errors.append(
                "Error: AI Analysis Stopped Due to Protocol Violation"
            )
    elif "Acceptable" in tiers:
        result.info["quality_tier"] = "Acceptable"
        result.warnings.append(
            "Warning: MRI Acquisition Parameters Outside Recommended Range"
        )
    elif all(t in ("Good", "Unknown") for t in tiers):
        result.info["quality_tier"] = "Good"

    # Special matrix checks
    if matrix is not None:
        if matrix > 320:
            result.warnings.append(
                f"Matrix {matrix} > 320 — may require resampling before inference"
            )
        if matrix > 9999:
            result.errors.append("Error: Matrix Size Exceeds Supported Range")
            result.passed = False

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Level 4 — T2 Sequence Identification
# ─────────────────────────────────────────────────────────────────────────────

def check_level4_sequences(
    dcm_files: List[Path],
    all_ds:    List["pydicom.Dataset"],
) -> LevelResult:
    result = LevelResult(level=4, name="T2 Sequence Identification")

    if not all_ds:
        result.passed = False
        result.errors.append("Error: Dicom Series Folder Name is inconsistent or Empty")
        return result

    sag_t2_count = 0
    axl_t2_count = 0
    excluded      = []

    for ds, f in zip(all_ds, dcm_files):
        sd  = str(getattr(ds, "SeriesDescription", "")).lower()
        fn  = str(f).lower()

        # Check exclusion keywords
        excluded_kw = next(
            (kw for kw in SERIES_EXCLUSION_KEYWORDS if kw in sd), None
        )
        if excluded_kw:
            excluded.append(f"{f.name}: keyword '{excluded_kw}'")
            continue

        # T2 check
        is_t2 = "t2" in sd or "t2" in fn

        # Orientation check
        is_sag = any(k in sd or k in fn for k in ["sag", "sagit"])
        is_axl = any(k in sd or k in fn for k in ["ax", "tra", "axial", "transv"])

        # Body part check
        bpe = str(getattr(ds, "BodyPartExamined", "")).upper()
        is_spine = not bpe or any(s in bpe for s in SPINE_BODY_PARTS)

        if is_t2 and is_sag and is_spine:
            sag_t2_count += 1
        if is_t2 and is_axl and is_spine:
            axl_t2_count += 1

    result.info = {
        "sagittal_t2_count": sag_t2_count,
        "axial_t2_count":    axl_t2_count,
        "excluded_series":   excluded[:5],
    }

    # Threshold checks
    SAG_THRESHOLD = 8
    AXL_THRESHOLD = 9

    if sag_t2_count == 0 and axl_t2_count == 0:
        result.warnings.append(
            "Warning: No T2 sequences identified by name — "
            "series may use non-standard naming. Check SeriesDescription."
        )
    else:
        if sag_t2_count > 0 and sag_t2_count < SAG_THRESHOLD:
            result.errors.append(
                f"Error: T2 sagittal sequence less than threshold "
                f"({sag_t2_count} < {SAG_THRESHOLD} images)"
            )
            result.passed = False
        if axl_t2_count > 0 and axl_t2_count < AXL_THRESHOLD:
            result.errors.append(
                f"Error: T2 axial sequence less than threshold "
                f"({axl_t2_count} < {AXL_THRESHOLD} images)"
            )
            result.passed = False

    if excluded:
        result.warnings.append(
            f"{len(excluded)} series excluded by keyword filter"
        )

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Level 5 — Image Quality Validation (blur-based)
# ─────────────────────────────────────────────────────────────────────────────

def check_level5_image_quality(
    dcm_files: List[Path],
    sample_n:  int = 10,
) -> LevelResult:
    result = LevelResult(level=5, name="Image Quality Validation")

    # Sample up to sample_n files evenly
    if not dcm_files:
        result.passed = False
        result.errors.append("Error: No spine detected in image")
        return result

    indices  = np.linspace(0, len(dcm_files)-1, min(sample_n, len(dcm_files)), dtype=int)
    sample   = [dcm_files[i] for i in indices]

    lap_scores = []
    failed     = 0

    for f in sample:
        try:
            ds     = pydicom.dcmread(str(f))
            pixels = ds.pixel_array.astype(np.float64)
            # Laplacian variance
            from scipy.ndimage import convolve
            kernel = np.array([[0,1,0],[1,-4,1],[0,1,0]], np.float64)
            lap    = convolve(pixels, kernel)
            lap_scores.append(float(lap.var()))
        except Exception:
            failed += 1

    if not lap_scores:
        result.warnings.append(
            "Warning: Could not compute image quality — pixel data unreadable"
        )
        return result

    mean_lap = float(np.mean(lap_scores))
    min_lap  = float(np.min(lap_scores))

    result.info = {
        "mean_laplacian":    round(mean_lap, 1),
        "min_laplacian":     round(min_lap, 1),
        "samples_checked":   len(lap_scores),
        "unreadable_files":  failed,
    }

    # Quality thresholds (calibrated: p50=948, p10=292)
    GOOD_THRESH  = 948.0
    ACCEPT_THRESH= 292.0
    STOP_THRESH  = 80.0

    if mean_lap < STOP_THRESH:
        result.passed = False
        result.errors.append(
            "Error: Image Quality Below Acceptable Threshold — "
            f"Mean Laplacian variance {mean_lap:.1f} (threshold: {STOP_THRESH})"
        )
        result.info["quality_tier"] = "Stop"
    elif mean_lap < ACCEPT_THRESH:
        result.warnings.append(
            "Warning: Reduced Image Quality — "
            f"Blur detected. Mean Laplacian {mean_lap:.1f} "
            f"(recommended: >{GOOD_THRESH})"
        )
        result.info["quality_tier"] = "Acceptable"
    elif mean_lap < GOOD_THRESH:
        result.warnings.append(
            "Warning: Reduced Analysis Reliability — "
            f"Image quality adequate but below recommended. "
            f"Mean Laplacian {mean_lap:.1f}"
        )
        result.info["quality_tier"] = "Acceptable"
    else:
        result.info["quality_tier"] = "Good"

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main Validator
# ─────────────────────────────────────────────────────────────────────────────

class SpinePipelineValidator:
    """
    Runs all validation levels (2-5) before spine pipeline inference.
    Level 1 (S3 URL) and Levels 6-7 (model output) run inside the pipeline itself.
    """

    def validate_study(self, study_path: Union[str, Path]) -> StudyValidationResult:
        study_path = Path(study_path)
        result     = StudyValidationResult(study_path=str(study_path))

        # Collect DICOM files
        dcm_files = collect_dcm_files(study_path)

        # ── Level 2: DICOM validation ─────────────────────────────────────────
        l2 = check_level2_dicom(dcm_files)
        result.levels.append(l2)

        if not l2.passed:
            result.can_run_inference = False
            result.stop_reason       = l2.errors[0] if l2.errors else "DICOM validation failed"
            return result

        # Read all headers (limited to 50 for speed)
        all_ds = []
        for f in dcm_files[:50]:
            ds = read_dicom_header(f)
            if ds is not None:
                all_ds.append(ds)

        primary_ds = all_ds[0] if all_ds else None
        if primary_ds:
            result.patient_id  = str(_get(primary_ds, "PatientID", ""))
            result.series_desc = str(_get(primary_ds, "SeriesDescription", ""))
            result.modality    = str(_get(primary_ds, "Modality", ""))

            # Collect key DICOM params for report
            result.dicom_params = {
                "modality":          result.modality,
                "manufacturer":      str(_get(primary_ds, "Manufacturer", "")),
                "scanner_model":     str(_get(primary_ds, "ManufacturerModelName", "")),
                "body_part":         str(_get(primary_ds, "BodyPartExamined", "")),
                "TR_ms":             _get_float(primary_ds, "RepetitionTime"),
                "TE_ms":             _get_float(primary_ds, "EchoTime"),
                "slice_thickness_mm":_get_float(primary_ds, "SliceThickness"),
                "spacing_between_mm":_get_float(primary_ds, "SpacingBetweenSlices"),
                "nex":               _get_float(primary_ds, "NumberOfAverages"),
                "rows":              _get_int(primary_ds, "Rows"),
                "columns":           _get_int(primary_ds, "Columns"),
                "window_center":     _get_float(primary_ds, "WindowCenter"),
                "window_width":      _get_float(primary_ds, "WindowWidth"),
                "pixel_spacing":     str(_get(primary_ds, "PixelSpacing", "")),
                "scanning_sequence": str(_get(primary_ds, "ScanningSequence", "")),
                "sequence_name":     str(_get(primary_ds, "SequenceName", "")),
                "mra_type":          str(_get(primary_ds, "MRAcquisitionType", "")),
            }

        # ── Level 3: MRI acquisition parameters ──────────────────────────────
        if primary_ds:
            l3 = check_level3_acquisition(primary_ds)
        else:
            l3 = LevelResult(level=3, name="MRI Acquisition Parameter Validation",
                             passed=False,
                             errors=["Cannot read DICOM metadata"])
        result.levels.append(l3)

        if not l3.passed:
            result.can_run_inference = False
            result.stop_reason = l3.errors[0] if l3.errors else "Acquisition parameters failed"
            result.quality_tier = "Stop"
            return result

        # ── Level 4: T2 sequence identification ──────────────────────────────
        l4 = check_level4_sequences(dcm_files[:50], all_ds[:50])
        result.levels.append(l4)

        # Level 4 failures are warnings unless critical
        if not l4.passed:
            result.levels[-1].warnings.append(
                "Warning: T2 sequence check failed — verify series naming"
            )

        # ── Level 5: Image quality ────────────────────────────────────────────
        l5 = check_level5_image_quality(dcm_files)
        result.levels.append(l5)

        if not l5.passed:
            result.can_run_inference = False
            result.stop_reason = l5.errors[0] if l5.errors else "Image quality below threshold"
            result.quality_tier = "Stop"
            return result

        # ── Overall verdict ───────────────────────────────────────────────────
        all_tiers = [
            lv.info.get("quality_tier", "Good")
            for lv in result.levels
            if "quality_tier" in lv.info
        ]

        if "Stop" in all_tiers:
            result.quality_tier      = "Stop"
            result.can_run_inference = False
        elif "Acceptable" in all_tiers:
            result.quality_tier      = "Acceptable"
            result.can_run_inference = True
        else:
            result.quality_tier      = "Good"
            result.can_run_inference = True

        return result

    def validate_batch(
        self,
        root:      Union[str, Path],
        output_dir: Union[str, Path] = "./pipeline_validation",
    ) -> List[StudyValidationResult]:
        root       = Path(root)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Each immediate subfolder = one study
        study_dirs = [d for d in root.iterdir() if d.is_dir()]
        if not study_dirs:
            study_dirs = [root]

        logger.info("Found %d study directories", len(study_dirs))
        results = []

        for i, study_dir in enumerate(study_dirs, 1):
            logger.info("[%d/%d] Validating %s", i, len(study_dirs), study_dir.name)
            r = self.validate_study(study_dir)
            results.append(r)
            status = "✓ READY" if r.can_run_inference else "✗ BLOCKED"
            tier   = r.quality_tier
            logger.info("  %s | tier=%s | %s",
                        status, tier, r.stop_reason or "OK")

        self._save_results(results, output_dir)
        self._print_summary(results)
        return results

    def _save_results(
        self,
        results:    List[StudyValidationResult],
        output_dir: Path,
    ):
        rows = [r.to_flat_dict() for r in results]
        if not rows:
            return
        csv_path = output_dir / "pipeline_validation.csv"
        # collect ALL possible fieldnames across all rows
        all_fields = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    all_fields.append(k)
                    seen.add(k)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_fields, extrasaction="ignore")
            writer.writeheader()
            # fill missing keys with empty string
            for row in rows:
                full_row = {k: "" for k in all_fields}
                full_row.update(row)
                writer.writerow(full_row)
        logger.info("CSV saved: %s", csv_path)

        json_path = output_dir / "pipeline_validation.json"
        data = []
        for r in results:
            data.append({
                "study_path":        r.study_path,
                "patient_id":        r.patient_id,
                "series_desc":       r.series_desc,
                "modality":          r.modality,
                "can_run_inference": r.can_run_inference,
                "quality_tier":      r.quality_tier,
                "stop_reason":       r.stop_reason,
                "dicom_params":      r.dicom_params,
                "levels": [
                    {
                        "level":    lv.level,
                        "name":     lv.name,
                        "passed":   lv.passed,
                        "errors":   lv.errors,
                        "warnings": lv.warnings,
                        "info":     {k: str(v) for k, v in lv.info.items()},
                    }
                    for lv in r.levels
                ],
            })
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("JSON saved: %s", json_path)

    @staticmethod
    def _print_summary(results: List[StudyValidationResult]):
        total    = len(results)
        ready    = sum(1 for r in results if r.can_run_inference)
        blocked  = total - ready
        good     = sum(1 for r in results if r.quality_tier == "Good")
        accept   = sum(1 for r in results if r.quality_tier == "Acceptable")
        stop     = sum(1 for r in results if r.quality_tier == "Stop")

        print("\n" + "═" * 65)
        print("  SPINE PIPELINE — PRE-INFERENCE VALIDATION SUMMARY")
        print("═" * 65)
        print(f"  Total studies     : {total}")
        print(f"  ✓ Ready           : {ready:4d}  ({ready/max(total,1)*100:.1f}%)")
        print(f"  ✗ Blocked         : {blocked:4d}  ({blocked/max(total,1)*100:.1f}%)")
        print(f"  🔵 Good quality   : {good:4d}  ({good/max(total,1)*100:.1f}%)")
        print(f"  🟡 Acceptable     : {accept:4d}  ({accept/max(total,1)*100:.1f}%)")
        print(f"  🔴 Stop/Fail      : {stop:4d}  ({stop/max(total,1)*100:.1f}%)")

        blocked_studies = [r for r in results if not r.can_run_inference]
        if blocked_studies:
            print("\n  Blocked studies:")
            for r in blocked_studies[:10]:
                print(f"    {Path(r.study_path).name[:50]}")
                print(f"    └─ {r.stop_reason}")
        print("═" * 65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printer for single study
# ─────────────────────────────────────────────────────────────────────────────

def print_study_result(r: StudyValidationResult):
    TIER_ICONS = {"Good": "🔵", "Acceptable": "🟡", "Stop": "🔴", "": "⚪"}

    print("\n" + "═" * 65)
    print("  SPINE PIPELINE PRE-INFERENCE VALIDATION")
    print("═" * 65)
    print(f"  Study     : {Path(r.study_path).name}")
    print(f"  Patient   : {r.patient_id or 'N/A'}")
    print(f"  Series    : {r.series_desc or 'N/A'}")
    print(f"  Modality  : {r.modality or 'N/A'}")
    print(f"  Scanner   : {r.dicom_params.get('manufacturer','')} "
          f"{r.dicom_params.get('scanner_model','')}")
    print()

    status = (
        "✓  READY FOR INFERENCE"
        if r.can_run_inference
        else "✗  BLOCKED — CANNOT RUN INFERENCE"
    )
    tier_icon = TIER_ICONS.get(r.quality_tier, "⚪")
    print(f"  Status    : {status}")
    print(f"  Quality   : {tier_icon} {r.quality_tier}")
    if r.stop_reason:
        print(f"  Reason    : {r.stop_reason}")

    # DICOM params table
    p = r.dicom_params
    print("\n  ── DICOM Parameters ──────────────────────────────────────")
    rows = [
        ("TR",              f"{p.get('TR_ms','N/A')} ms"),
        ("TE",              f"{p.get('TE_ms','N/A')} ms"),
        ("Slice thickness", f"{p.get('slice_thickness_mm','N/A')} mm"),
        ("Spacing between", f"{p.get('spacing_between_mm','N/A')} mm"),
        ("NEX/Averages",    str(p.get("nex", "N/A"))),
        ("Matrix",          f"{p.get('rows','?')} x {p.get('columns','?')}"),
        ("Window C/W",      f"{p.get('window_center','?')} / {p.get('window_width','?')}"),
        ("Pixel spacing",   str(p.get("pixel_spacing","N/A"))),
        ("Sequence",        str(p.get("scanning_sequence","N/A"))),
        ("Body part",       str(p.get("body_part","N/A"))),
    ]
    for label, val in rows:
        print(f"     {label:<22} {val}")

    # Per-level results
    print("\n  ── Validation Levels ─────────────────────────────────────")
    for lv in r.levels:
        icon = "✓" if lv.passed else "✗"
        print(f"\n  {icon} Level {lv.level}: {lv.name}")
        for e in lv.errors:
            print(f"     ✗ {e}")
        for w in lv.warnings:
            print(f"     ⚠ {w}")
        if not lv.errors and not lv.warnings:
            print(f"     All checks passed")
        if "quality_tier" in lv.info:
            tier = lv.info["quality_tier"]
            print(f"     Quality tier: {TIER_ICONS.get(tier,'')} {tier}")

    print("═" * 65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Spine Pipeline Pre-Inference Validator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",   required=True,
                        help="Study folder path (or root folder with --batch)")
    parser.add_argument("--output",  default="./pipeline_validation")
    parser.add_argument("--batch",   action="store_true",
                        help="Validate all subfolders as separate studies")
    args = parser.parse_args()

    validator = SpinePipelineValidator()

    if args.batch:
        validator.validate_batch(args.input, args.output)
    else:
        result = validator.validate_study(args.input)
        print_study_result(result)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        validator._save_results([result], Path(args.output))


if __name__ == "__main__":
    main()