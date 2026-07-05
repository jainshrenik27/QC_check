"""
dicom_header_validator.py
─────────────────────────
Validates DICOM header fields required by the Spine Processing Pipeline.

Checks all 10 mandatory fields, series tie-breaking fields, and optional
filtering fields. Produces a per-file validation report and a summary CSV.

Usage
─────
  # Validate a folder
  python dicom_header_validator.py --input "Dr Sudhir_LS Spine/EXTRACTED"

  # Validate + save CSV report
  python dicom_header_validator.py --input "Dr Sudhir_LS Spine/EXTRACTED" \
                                   --output ./header_validation

  # Validate a single file
  python dicom_header_validator.py --input path/to/file.dcm --single
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("dicom_validator")

try:
    import pydicom
    _PYDICOM = True
except ImportError:
    _PYDICOM = False
    logger.error("pydicom not installed. Run: pip install pydicom")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Field definitions
# ─────────────────────────────────────────────────────────────────────────────

MANDATORY_FIELDS = [
    # (attr_name,            dicom_tag,      purpose)
    ("PatientID",            "(0010,0020)",  "Patient identification"),
    ("ImagePositionPatient", "(0020,0032)",  "Slice sorting and spatial positioning"),
    ("ImageOrientationPatient","(0020,0037)","Sagittal-to-axial geometric mapping"),
    ("PixelSpacing",         "(0028,0030)",  "Real-world mm measurements"),
    ("InstanceNumber",       "(0020,0013)",  "Axial slice selection per disc level"),
    ("SliceLocation",        "(0020,1041)",  "Slice position metadata"),
    ("SliceThickness",       "(0018,0050)",  "Volume reconstruction"),
    ("SpacingBetweenSlices", "(0018,0088)",  "Volume reconstruction"),
    ("WindowCenter",         "(0028,1050)",  "Pixel intensity windowing"),
    ("WindowWidth",          "(0028,1051)",  "Pixel intensity windowing"),
]

TIEBREAK_FIELDS = [
    ("SeriesNumber",   "Select latest/preferred series"),
    ("AcquisitionTime","Select latest acquisition"),
    ("SeriesDate",     "Select latest acquisition date"),
]

OPTIONAL_FIELDS = [
    ("BodyPartExamined",  "Must indicate spine exam if present"),
    ("SeriesDescription", "Excluded if contains: upper/stir/screen/dor/mid"),
]

# Keywords that trigger series exclusion
EXCLUSION_KEYWORDS = ["upper", "stir", "screen", "dor", "mid"]

# BodyPart values considered valid for spine
SPINE_BODY_PARTS = [
    "SPINE", "LSPINE", "CSPINE", "TSPINE", "LUMBAR",
    "CERVICAL", "THORACIC", "L-SPINE", "C-SPINE", "T-SPINE",
    "LUMBAR SPINE", "LS SPINE", "LS_SPINE",
]


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FieldStatus:
    name:      str
    tag:       str
    present:   bool
    value:     Any      = None
    valid:     bool     = True
    issue:     str      = ""


@dataclass
class ValidationResult:
    file_path:          str
    patient_id:         str  = ""
    series_description: str  = ""

    # Mandatory field statuses
    mandatory:          List[FieldStatus] = field(default_factory=list)
    tiebreak:           List[FieldStatus] = field(default_factory=list)
    optional:           List[FieldStatus] = field(default_factory=list)

    # Summary
    missing_mandatory:  List[str] = field(default_factory=list)
    invalid_fields:     List[str] = field(default_factory=list)
    warnings:           List[str] = field(default_factory=list)
    exclusion_reason:   str  = ""

    # Overall verdict
    pipeline_ready:     bool = False   # all mandatory present + no exclusion
    will_be_excluded:   bool = False   # excluded by filtering rules

    # Raw metadata snapshot
    metadata:           Dict = field(default_factory=dict)

    def to_flat_dict(self) -> dict:
        d = {
            "file_path":          self.file_path,
            "patient_id":         self.patient_id,
            "series_description": self.series_description,
            "pipeline_ready":     self.pipeline_ready,
            "will_be_excluded":   self.will_be_excluded,
            "missing_mandatory":  "|".join(self.missing_mandatory),
            "invalid_fields":     "|".join(self.invalid_fields),
            "warnings":           "|".join(self.warnings),
            "exclusion_reason":   self.exclusion_reason,
        }
        # Add each mandatory field value
        for fs in self.mandatory:
            safe_val = str(fs.value)[:80] if fs.value is not None else "MISSING"
            d[f"field_{fs.name}"] = safe_val
            d[f"present_{fs.name}"] = fs.present
        # Pixel spacing quality
        d.update({
            "pixel_spacing_mm":      self.metadata.get("pixel_spacing_mm", ""),
            "slice_thickness_mm":    self.metadata.get("slice_thickness_mm", ""),
            "spacing_between_mm":    self.metadata.get("spacing_between_mm", ""),
            "window_center":         self.metadata.get("window_center", ""),
            "window_width":          self.metadata.get("window_width", ""),
        })
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Validator
# ─────────────────────────────────────────────────────────────────────────────

class DicomHeaderValidator:
    """
    Validates DICOM header fields required by the Spine Processing Pipeline.
    """

    def validate_file(self, path: Union[str, Path]) -> ValidationResult:
        path = Path(path)
        result = ValidationResult(file_path=str(path))

        try:
            # Read header only (faster — no pixel data)
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        except Exception as e:
            result.missing_mandatory = [f[0] for f in MANDATORY_FIELDS]
            result.warnings.append(f"Cannot read DICOM file: {e}")
            result.pipeline_ready = False
            return result

        result.patient_id         = str(getattr(ds, "PatientID", ""))
        result.series_description = str(getattr(ds, "SeriesDescription", ""))

        # ── 1. Check mandatory fields ─────────────────────────────────────────
        for attr, tag, purpose in MANDATORY_FIELDS:
            val     = getattr(ds, attr, None)
            present = val is not None
            status  = FieldStatus(name=attr, tag=tag, present=present, value=val)

            if not present:
                result.missing_mandatory.append(attr)
                status.valid = False
                status.issue = "MISSING — pipeline will fail"
            else:
                # Field-specific validation
                issue = self._validate_field_value(attr, val)
                if issue:
                    status.valid  = False
                    status.issue  = issue
                    result.invalid_fields.append(attr)

            result.mandatory.append(status)

        # ── 2. Check tie-breaking fields ──────────────────────────────────────
        for attr, purpose in TIEBREAK_FIELDS:
            val     = getattr(ds, attr, None)
            present = val is not None
            status  = FieldStatus(name=attr, tag="", present=present, value=val)
            if not present:
                result.warnings.append(f"{attr} missing — series tie-breaking may fail")
            result.tiebreak.append(status)

        # ── 3. Check optional / filtering fields ─────────────────────────────
        for attr, purpose in OPTIONAL_FIELDS:
            val     = getattr(ds, attr, None)
            present = val is not None
            status  = FieldStatus(name=attr, tag="", present=present, value=val)

            if attr == "BodyPartExamined" and present:
                bpe = str(val).upper().strip()
                if not any(s in bpe for s in SPINE_BODY_PARTS):
                    status.valid = False
                    status.issue = f"'{val}' is not a recognised spine body part — series may be skipped"
                    result.warnings.append(status.issue)

            if attr == "SeriesDescription" and present:
                sd = str(val).lower()
                for kw in EXCLUSION_KEYWORDS:
                    if kw in sd:
                        result.will_be_excluded  = True
                        result.exclusion_reason  = f"SeriesDescription contains exclusion keyword: '{kw}'"
                        status.issue             = result.exclusion_reason
                        status.valid             = False
                        break

            result.optional.append(status)

        # ── 4. Extract quality-relevant metadata ──────────────────────────────
        result.metadata = self._extract_quality_metadata(ds)

        # ── 5. Overall verdict ────────────────────────────────────────────────
        result.pipeline_ready = (
            len(result.missing_mandatory) == 0
            and not result.will_be_excluded
        )

        return result

    def validate_folder(
        self,
        root:       Union[str, Path],
        max_files:  Optional[int] = None,
    ) -> List[ValidationResult]:
        """Validate all DICOM files under a directory."""
        root  = Path(root)
        files = self._collect_files(root)

        if not files:
            logger.error("No DICOM files found in %s", root)
            return []

        if max_files:
            files = files[:max_files]

        logger.info("Validating %d DICOM files in %s", len(files), root)
        results = []

        for i, f in enumerate(files, 1):
            r = self.validate_file(f)
            results.append(r)

            status = "✓ READY" if r.pipeline_ready else (
                "⚠ EXCLUDED" if r.will_be_excluded else "✗ FAIL"
            )
            if (i % 100 == 0) or (i <= 5) or not r.pipeline_ready:
                logger.info(
                    "[%d/%d] %s %s | missing=%s",
                    i, len(files), status, f.name,
                    r.missing_mandatory or "none",
                )

        return results

    # ── field-level validation ────────────────────────────────────────────────

    @staticmethod
    def _validate_field_value(attr: str, val: Any) -> str:
        """Return issue string if value is invalid, else empty string."""
        try:
            if attr == "ImagePositionPatient":
                lst = list(val)
                if len(lst) != 3:
                    return f"Expected 3 values, got {len(lst)}"
                _ = [float(v) for v in lst]

            elif attr == "ImageOrientationPatient":
                lst = list(val)
                if len(lst) != 6:
                    return f"Expected 6 values, got {len(lst)}"
                cosines = [float(v) for v in lst]
                row_vec = np.array(cosines[:3])
                col_vec = np.array(cosines[3:])
                row_norm = np.linalg.norm(row_vec)
                col_norm = np.linalg.norm(col_vec)
                if not (0.95 < row_norm < 1.05):
                    return f"Row cosine vector not unit length: {row_norm:.3f}"
                if not (0.95 < col_norm < 1.05):
                    return f"Col cosine vector not unit length: {col_norm:.3f}"

            elif attr == "PixelSpacing":
                lst = list(val)
                if len(lst) < 2:
                    return f"Expected 2 values, got {len(lst)}"
                ps = [float(v) for v in lst[:2]]
                if any(p <= 0 for p in ps):
                    return f"PixelSpacing must be positive: {ps}"
                if any(p > 10 for p in ps):
                    return f"PixelSpacing unusually large (>{10}mm): {ps}"

            elif attr == "SliceThickness":
                st = float(val)
                if st <= 0:
                    return f"SliceThickness must be positive: {st}"
                if st > 20:
                    return f"SliceThickness unusually large: {st}mm"

            elif attr == "SpacingBetweenSlices":
                sbs = float(val)
                if sbs <= 0:
                    return f"SpacingBetweenSlices must be positive: {sbs}"

            elif attr == "WindowCenter":
                v = val
                if hasattr(v, '__iter__') and not isinstance(v, str):
                    v = list(v)[0]
                float(v)

            elif attr == "WindowWidth":
                v = val
                if hasattr(v, '__iter__') and not isinstance(v, str):
                    v = list(v)[0]
                ww = float(v)
                if ww <= 0:
                    return f"WindowWidth must be positive: {ww}"

            elif attr == "InstanceNumber":
                int(val)

            elif attr == "SliceLocation":
                float(val)

        except (ValueError, TypeError) as e:
            return f"Cannot parse value '{val}': {e}"

        return ""

    @staticmethod
    def _extract_quality_metadata(ds) -> dict:
        """Extract fields relevant to image quality assessment."""
        def _get(attr, default=None):
            v = getattr(ds, attr, default)
            if v is None:
                return default
            if hasattr(v, '__iter__') and not isinstance(v, str):
                v = list(v)
                return v[0] if len(v) == 1 else v
            return v

        ps  = _get("PixelSpacing")
        if isinstance(ps, list) and len(ps) >= 2:
            ps_str = f"{float(ps[0]):.3f} x {float(ps[1]):.3f} mm"
        else:
            ps_str = str(ps)

        wc = _get("WindowCenter")
        if isinstance(wc, list):
            wc = wc[0]
        ww = _get("WindowWidth")
        if isinstance(ww, list):
            ww = ww[0]

        return {
            "modality":           _get("Modality", ""),
            "rows":               _get("Rows", ""),
            "columns":            _get("Columns", ""),
            "pixel_spacing_mm":   ps_str,
            "slice_thickness_mm": str(_get("SliceThickness", "")),
            "spacing_between_mm": str(_get("SpacingBetweenSlices", "")),
            "window_center":      str(wc),
            "window_width":       str(ww),
            "series_number":      str(_get("SeriesNumber", "")),
            "acquisition_time":   str(_get("AcquisitionTime", "")),
            "series_date":        str(_get("SeriesDate", "")),
            "body_part":          str(_get("BodyPartExamined", "")),
            "bits_allocated":     str(_get("BitsAllocated", "")),
            "photometric":        str(_get("PhotometricInterpretation", "")),
        }

    @staticmethod
    def _collect_files(root: Path) -> List[Path]:
        """Collect .dcm files and extension-less files (GE scanner format)."""
        results = []
        for f in root.rglob("*"):
            if not f.is_file():
                continue
            if f.suffix.lower() == ".dcm" or f.suffix == "":
                results.append(f)
        return sorted(results)


# ─────────────────────────────────────────────────────────────────────────────
# Reporter
# ─────────────────────────────────────────────────────────────────────────────

class ValidationReporter:
    """Prints and saves validation results."""

    def print_single(self, r: ValidationResult):
        """Pretty-print result for a single file."""
        print("\n" + "═" * 65)
        print(f"  File      : {Path(r.file_path).name}")
        print(f"  Patient   : {r.patient_id}")
        print(f"  Series    : {r.series_description}")
        print("═" * 65)

        status = "✓  PIPELINE READY" if r.pipeline_ready else (
            "⚠  EXCLUDED BY FILTER" if r.will_be_excluded
            else "✗  PIPELINE WILL FAIL"
        )
        print(f"\n  Status: {status}\n")

        # ── Mandatory fields ──────────────────────────────────────────────────
        print("  MANDATORY FIELDS (10 required)")
        print("  " + "─" * 60)
        for fs in r.mandatory:
            icon  = "✓" if fs.present and fs.valid else ("✗" if not fs.present else "⚠")
            val_s = str(fs.value)[:45] if fs.value is not None else "— MISSING —"
            print(f"  {icon}  {fs.name:<30} {val_s}")
            if fs.issue:
                print(f"     └─ {fs.issue}")

        # ── Tie-breaking fields ───────────────────────────────────────────────
        print("\n  SERIES TIE-BREAKING FIELDS")
        print("  " + "─" * 60)
        for fs in r.tiebreak:
            icon  = "✓" if fs.present else "–"
            val_s = str(fs.value)[:45] if fs.value is not None else "not present"
            print(f"  {icon}  {fs.name:<30} {val_s}")

        # ── Optional fields ───────────────────────────────────────────────────
        print("\n  OPTIONAL / FILTERING FIELDS")
        print("  " + "─" * 60)
        for fs in r.optional:
            icon  = "✓" if fs.present and fs.valid else ("⚠" if fs.present else "–")
            val_s = str(fs.value)[:45] if fs.value is not None else "not present"
            print(f"  {icon}  {fs.name:<30} {val_s}")
            if fs.issue:
                print(f"     └─ {fs.issue}")

        # ── Quality metadata ──────────────────────────────────────────────────
        print("\n  IMAGE QUALITY METADATA")
        print("  " + "─" * 60)
        m = r.metadata
        rows = [
            ("Pixel spacing",          m.get("pixel_spacing_mm",   "")),
            ("Slice thickness",         m.get("slice_thickness_mm", "")),
            ("Spacing between slices",  m.get("spacing_between_mm", "")),
            ("Window center",           m.get("window_center",      "")),
            ("Window width",            m.get("window_width",       "")),
            ("Image size",              f"{m.get('rows','')} x {m.get('columns','')} px"),
            ("Modality",               m.get("modality",           "")),
            ("Bits allocated",         m.get("bits_allocated",     "")),
        ]
        for label, val in rows:
            if val and str(val).strip():
                print(f"     {label:<28} {val}")

        # ── Warnings ──────────────────────────────────────────────────────────
        if r.warnings:
            print("\n  WARNINGS")
            for w in r.warnings:
                print(f"  ⚠  {w}")

        if r.exclusion_reason:
            print(f"\n  EXCLUSION REASON: {r.exclusion_reason}")

        print("═" * 65 + "\n")

    def print_summary(self, results: List[ValidationResult]):
        """Print batch summary statistics."""
        total     = len(results)
        ready     = sum(1 for r in results if r.pipeline_ready)
        excluded  = sum(1 for r in results if r.will_be_excluded)
        failing   = sum(1 for r in results if not r.pipeline_ready and not r.will_be_excluded)

        # Count which mandatory fields are most commonly missing
        missing_counts: Dict[str, int] = {}
        for r in results:
            for m in r.missing_mandatory:
                missing_counts[m] = missing_counts.get(m, 0) + 1

        print("\n" + "═" * 65)
        print("  VALIDATION SUMMARY")
        print("═" * 65)
        print(f"  Total files validated : {total}")
        print(f"  ✓ Pipeline ready      : {ready:4d}  ({ready/max(total,1)*100:.1f}%)")
        print(f"  ⚠ Excluded by filter  : {excluded:4d}  ({excluded/max(total,1)*100:.1f}%)")
        print(f"  ✗ Will fail           : {failing:4d}  ({failing/max(total,1)*100:.1f}%)")

        if missing_counts:
            print("\n  Most commonly missing mandatory fields:")
            for field_name, count in sorted(
                missing_counts.items(), key=lambda x: -x[1]
            )[:10]:
                pct = count / total * 100
                print(f"    {field_name:<30} missing in {count:4d} files ({pct:.1f}%)")

        if excluded > 0:
            ex_reasons: Dict[str, int] = {}
            for r in results:
                if r.exclusion_reason:
                    ex_reasons[r.exclusion_reason] = ex_reasons.get(r.exclusion_reason, 0) + 1
            print("\n  Exclusion reasons:")
            for reason, count in sorted(ex_reasons.items(), key=lambda x: -x[1]):
                print(f"    {reason}  ({count} files)")

        print("═" * 65 + "\n")

    def save_csv(
        self,
        results: List[ValidationResult],
        output_dir: Union[str, Path],
    ) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "header_validation.csv"

        rows = [r.to_flat_dict() for r in results]
        if not rows:
            return csv_path

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        logger.info("CSV saved: %s", csv_path)
        return csv_path

    def save_json(
        self,
        results: List[ValidationResult],
        output_dir: Union[str, Path],
    ) -> Path:
        """Save full validation results as JSON for detailed audit."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path  = output_dir / "header_validation.json"

        data = []
        for r in results:
            data.append({
                "file_path":         r.file_path,
                "patient_id":        r.patient_id,
                "series_description":r.series_description,
                "pipeline_ready":    r.pipeline_ready,
                "will_be_excluded":  r.will_be_excluded,
                "missing_mandatory": r.missing_mandatory,
                "invalid_fields":    r.invalid_fields,
                "warnings":          r.warnings,
                "exclusion_reason":  r.exclusion_reason,
                "mandatory_fields":  [
                    {"name": fs.name, "tag": fs.tag,
                     "present": fs.present, "valid": fs.valid,
                     "value": str(fs.value)[:100] if fs.value is not None else None,
                     "issue": fs.issue}
                    for fs in r.mandatory
                ],
                "metadata": r.metadata,
            })

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info("JSON saved: %s", json_path)
        return json_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="DICOM Header Validator — Spine Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",     required=True,
                        help="DICOM folder or single file path")
    parser.add_argument("--output",    default="./header_validation",
                        help="Output folder for reports (default: ./header_validation)")
    parser.add_argument("--single",    action="store_true",
                        help="Treat --input as a single file")
    parser.add_argument("--max_files", type=int, default=None,
                        help="Limit number of files (useful for quick checks)")
    parser.add_argument("--json",      action="store_true",
                        help="Also save full JSON report")
    args = parser.parse_args()

    validator = DicomHeaderValidator()
    reporter  = ValidationReporter()

    if args.single or Path(args.input).is_file():
        # Single file mode
        result = validator.validate_file(args.input)
        reporter.print_single(result)
        reporter.save_csv([result], args.output)
        if args.json:
            reporter.save_json([result], args.output)
    else:
        # Folder mode
        results = validator.validate_folder(args.input, max_files=args.max_files)
        if results:
            reporter.print_summary(results)
            reporter.save_csv(results, args.output)
            if args.json:
                reporter.save_json(results, args.output)
        else:
            logger.error("No results — check the input path.")
            sys.exit(1)


if __name__ == "__main__":
    main()