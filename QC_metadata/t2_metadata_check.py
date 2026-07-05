"""
t2_metadata_check.py
─────────────────────
Runs the METADATA gate (Level 2-4) on ONLY the T2 series subfolders inside
each patient study folder. Skips T1, localizer, screen save, and report
folders automatically based on folder name.

Folder structure expected (from "correct/correct/<uuid>/<series_name>/*.dcm"):

    correct/correct/
      <patient_uuid>/
        MR AI MR Ax T2 FSE/         ← INCLUDED (has "T2")
        MR AI MR Sag T2 frFSE/      ← INCLUDED (has "T2")
        MR Ax T1 FSE/               ← SKIPPED  (T1, not T2)
        MR LOCALIZAR LS/            ← SKIPPED  (localizer)
        MR Sag T2 FSE STIR/         ← SKIPPED  (STIR — exclusion keyword)
        MR Screen Save/             ← SKIPPED  (screen save)
        MR AI report/               ← SKIPPED  (report, not image series)

Usage
─────
  python t2_metadata_check.py --input "correct/correct" --max_images 50 --output ./t2_results
  python generate_t2_report.py --json t2_results/t2_metadata.json --output t2_report.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("t2_metadata_check")

try:
    import pydicom
except ImportError:
    logger.error("pydicom not installed. Run: pip install pydicom")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Folder name filters
# ─────────────────────────────────────────────────────────────────────────────

# A series folder is INCLUDED only if its name contains "t2" (case-insensitive)
T2_INCLUDE_KEYWORD = "t2"

# Even if it contains "t2", exclude if it ALSO contains any of these
EXCLUSION_KEYWORDS = ["upper", "stir", "screen", "dor", "mid", "report", "localizar", "localiser", "localizer"]

MANDATORY_DICOM_TAGS = [
    "PatientID", "ImagePositionPatient", "ImageOrientationPatient",
    "PixelSpacing", "InstanceNumber", "SliceLocation", "SliceThickness",
    "SpacingBetweenSlices", "WindowCenter", "WindowWidth",
]

PARAM_RANGES = {
    "TR":             {"good": (3000, 4000), "acceptable": (2500, 4500), "unit": "ms"},
    "TE":             {"good": (100, 120),   "acceptable": (70, 140),    "unit": "ms"},
    "SliceThickness": {"good": (3.0, 5.0),   "acceptable": (2.0, 6.0),   "unit": "mm"},
    "Gap":            {"good": (0, 10),      "acceptable": (0, 50),      "unit": "%"},
    "NEX":            {"good": (2.0, 999),   "acceptable": (1.0, 999),   "unit": ""},
    "Matrix":         {"good": (256, 99999), "acceptable": (220, 99999), "unit": "px"},
}


# ─────────────────────────────────────────────────────────────────────────────
# Folder discovery — find T2 series subfolders only
# ─────────────────────────────────────────────────────────────────────────────

def is_t2_series_folder(folder_name: str) -> bool:
    """True only if folder name contains 't2' and no exclusion keyword."""
    name_lower = folder_name.lower()
    if T2_INCLUDE_KEYWORD not in name_lower:
        return False
    if any(kw in name_lower for kw in EXCLUSION_KEYWORDS):
        return False
    return True


def find_t2_series_folders(root: Path) -> List[Path]:
    """
    Walk patient_uuid/series_name structure and return only series folders
    whose name indicates a T2 sequence.
    """
    t2_folders = []
    patient_dirs = [d for d in root.iterdir() if d.is_dir()]

    for patient_dir in patient_dirs:
        series_dirs = [d for d in patient_dir.iterdir() if d.is_dir()]
        for series_dir in series_dirs:
            if is_t2_series_folder(series_dir.name):
                t2_folders.append(series_dir)

    return sorted(t2_folders)


def collect_dcm_files(folder: Path) -> List[Path]:
    results = []
    for f in folder.rglob("*"):
        if f.is_file() and (f.suffix.lower() == ".dcm" or f.suffix == "") \
           and f.name != ".DS_Store":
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
class T2ValidationResult:
    series_path:  str
    patient_id:   str = ""
    series_desc:  str = ""
    folder_name:  str = ""
    n_dcm_files:  int = 0

    passed:       bool = True
    tier:         str  = "Unknown"
    errors:       List[str] = field(default_factory=list)
    warnings:     List[str] = field(default_factory=list)

    dicom_params: Dict = field(default_factory=dict)

    def to_flat_dict(self) -> dict:
        d = {
            "series_path": self.series_path,
            "folder_name": self.folder_name,
            "patient_id":  self.patient_id,
            "series_desc": self.series_desc,
            "n_dcm_files": self.n_dcm_files,
            "passed":      self.passed,
            "tier":        self.tier,
            "errors":      "|".join(self.errors),
            "warnings":    "|".join(self.warnings),
        }
        d.update({f"dicom_{k}": v for k, v in self.dicom_params.items()})
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Metadata check (Level 2-3) for one T2 series folder
# ─────────────────────────────────────────────────────────────────────────────

def _check_param(name: str, value, ranges: dict) -> tuple:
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


def validate_t2_series(series_folder: Path) -> T2ValidationResult:
    result = T2ValidationResult(
        series_path=str(series_folder),
        folder_name=series_folder.name,
    )

    dcm_files = collect_dcm_files(series_folder)
    result.n_dcm_files = len(dcm_files)

    if not dcm_files:
        result.passed = False
        result.tier   = "Stop"
        result.errors.append("No DICOM files found in T2 series folder")
        return result

    ds = read_header(dcm_files[0])
    if ds is None:
        result.passed = False
        result.tier   = "Stop"
        result.errors.append("Cannot read DICOM header")
        return result

    result.patient_id  = str(_get(ds, "PatientID", ""))
    result.series_desc = str(_get(ds, "SeriesDescription", ""))

    # ── Level 2: mandatory tags ─────────────────────────────────────────────
    missing = [t for t in MANDATORY_DICOM_TAGS if getattr(ds, t, None) is None]
    if "PatientID" in missing:
        result.warnings.append("No PatientID in DICOM (Batch Processing Only)")
        missing.remove("PatientID")
    if missing:
        result.errors.append(f"Missing mandatory DICOM tags: {', '.join(missing)}")
        result.passed = False

    # ── Level 3: acquisition parameters ─────────────────────────────────────
    modality = str(_get(ds, "Modality", ""))
    if modality != "MR":
        result.passed = False
        result.tier   = "Stop"
        result.errors.append(f"Unsupported Modality (MR Required). Found: {modality}")
        return result

    tr  = _get_float(ds, "RepetitionTime")
    te  = _get_float(ds, "EchoTime")
    st  = _get_float(ds, "SliceThickness")
    nex = _get_float(ds, "NumberOfAverages")
    spacing = _get_float(ds, "SpacingBetweenSlices")
    gap_pct = None
    if spacing is not None and st is not None and st > 0:
        gap_pct = max(0, spacing - st) / st * 100

    rows = _get_int(ds, "Rows")
    cols = _get_int(ds, "Columns")
    matrix = min(rows, cols) if rows and cols else None

    params = {"TR": tr, "TE": te, "SliceThickness": st, "Gap": gap_pct, "NEX": nex, "Matrix": matrix}
    tiers = []
    for name, value in params.items():
        tier, msg = _check_param(name, value, PARAM_RANGES[name])
        tiers.append(tier)
        if tier == "Stop":
            result.errors.append(msg)
            result.passed = False
        elif tier == "Acceptable":
            result.warnings.append(msg)

    if "Stop" in tiers:
        result.tier = "Stop"
    elif "Acceptable" in tiers:
        result.tier = "Acceptable"
    elif result.passed:
        result.tier = "Good"

    if matrix and matrix > 320:
        result.warnings.append(f"Matrix {matrix} > 320 — may require resampling")

    result.dicom_params = {
        "manufacturer":       str(_get(ds, "Manufacturer", "")),
        "scanner_model":      str(_get(ds, "ManufacturerModelName", "")),
        "body_part":          str(_get(ds, "BodyPartExamined", "")),
        "TR_ms": tr, "TE_ms": te, "slice_thickness_mm": st,
        "spacing_between_mm": spacing, "nex": nex,
        "rows": rows, "columns": cols,
        "window_center":      _get_float(ds, "WindowCenter"),
        "window_width":       _get_float(ds, "WindowWidth"),
        "pixel_spacing":      str(_get(ds, "PixelSpacing", "")),
        "scanning_sequence":  str(_get(ds, "ScanningSequence", "")),
        "sequence_name":      str(_get(ds, "SequenceName", "")),
        "gap_pct":            gap_pct,
        "matrix":             matrix,
    }

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Runner — limit to N images (sample images, not N series)
# ─────────────────────────────────────────────────────────────────────────────

def run_t2_check(
    root:        Union[str, Path],
    max_images:  int = 50,
    output_dir:  Union[str, Path] = "./t2_results",
) -> List[T2ValidationResult]:
    root       = Path(root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t2_folders = find_t2_series_folders(root)
    logger.info("Found %d T2 series folders (filtered from all patient series)", len(t2_folders))

    if not t2_folders:
        logger.error("No T2 series folders found. Check folder naming.")
        return []

    results = []
    images_used = 0

    for i, folder in enumerate(t2_folders, 1):
        if i > max_images:
            logger.info("Reached max_images=%d series limit — stopping.", max_images)
            break

        n_files = len(collect_dcm_files(folder))
        remaining = max_images - images_used
        n_to_count = min(n_files, remaining)

        logger.info(
            "[%d/%d] %s — %d dcm files (using %d toward %d limit)",
            i, len(t2_folders), folder.name, n_files, n_to_count, max_images
        )

        r = validate_t2_series(folder)
        results.append(r)
        images_used += n_to_count

        status = "PASS" if r.passed else "FAIL"
        logger.info("    -> %s | tier=%s", status, r.tier)

    logger.info("Total images counted toward limit: %d / %d", images_used, max_images)

    _save_results(results, output_dir)
    _print_summary(results, images_used, max_images)
    return results


def _save_results(results: List[T2ValidationResult], output_dir: Path):
    rows = [r.to_flat_dict() for r in results]
    if rows:
        all_fields, seen = [], set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    all_fields.append(k); seen.add(k)
        csv_path = output_dir / "t2_metadata.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                full = {k: "" for k in all_fields}
                full.update(row)
                writer.writerow(full)
        logger.info("CSV saved: %s", csv_path)

    json_path = output_dir / "t2_metadata.json"
    data = [
        {
            "series_path":  r.series_path,
            "folder_name":  r.folder_name,
            "patient_id":   r.patient_id,
            "series_desc":  r.series_desc,
            "n_dcm_files":  r.n_dcm_files,
            "passed":       r.passed,
            "tier":         r.tier,
            "errors":       r.errors,
            "warnings":     r.warnings,
            "dicom_params": r.dicom_params,
        }
        for r in results
    ]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("JSON saved: %s", json_path)


def _print_summary(results: List[T2ValidationResult], images_used: int, max_images: int):
    total   = len(results)
    passed  = sum(1 for r in results if r.passed)
    failed  = total - passed
    good    = sum(1 for r in results if r.tier == "Good")
    accept  = sum(1 for r in results if r.tier == "Acceptable")
    stop    = sum(1 for r in results if r.tier == "Stop")

    print("\n" + "="*65)
    print("  T2-ONLY METADATA VALIDATION SUMMARY")
    print("="*65)
    print(f"  Images sampled (limit)  : {images_used} / {max_images}")
    print(f"  T2 series checked       : {total}")
    print(f"  PASS                    : {passed:4d} ({passed/max(total,1)*100:.1f}%)")
    print(f"  FAIL                    : {failed:4d} ({failed/max(total,1)*100:.1f}%)")
    print(f"  Good                    : {good:4d}")
    print(f"  Acceptable              : {accept:4d}")
    print(f"  Stop/Fail               : {stop:4d}")

    fails = [r for r in results if not r.passed]
    if fails:
        print("\n  Failing series:")
        for r in fails[:15]:
            print(f"    {r.folder_name}  ({r.patient_id})")
            for e in r.errors[:2]:
                print(f"      x {e}")
    print("="*65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Metadata validation restricted to T2 series folders only",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",      required=True, help="Root folder containing patient_uuid subfolders")
    parser.add_argument("--max_images", type=int, default=50, help="Stop after this many images counted")
    parser.add_argument("--output",     default="./t2_results")
    args = parser.parse_args()

    run_t2_check(args.input, max_images=args.max_images, output_dir=args.output)


if __name__ == "__main__":
    main()