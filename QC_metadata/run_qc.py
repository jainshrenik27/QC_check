"""
run_qc.py
─────────
CLI entry point — assess image quality of an entire folder of DICOM files.

Usage
─────
  python run_qc.py --input /path/to/DICOM_FOLDER --output ./qc_results

  # With custom config
  python run_qc.py --input /path/to/DICOM_FOLDER \
                   --output ./qc_results \
                   --config config/qc_config.yaml

  # Generate HTML report
  python run_qc.py --input /path/to/DICOM_FOLDER \
                   --output ./qc_results \
                   --report

  # Limit to N files (useful for quick checks)
  python run_qc.py --input /path/to/DICOM_FOLDER \
                   --output ./qc_results \
                   --max_files 50
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_qc")


def load_config(config_path: str) -> dict:
    """Load YAML config or fall back to sensible defaults."""
    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.warning("Could not load config (%s). Using defaults.", e)
        return _default_config()


def _default_config() -> dict:
    return {
        "blur": {
            "laplacian":  {"good": 100.0, "moderate": 40.0, "poor": 0.0},
            "tenengrad":  {"good": 200.0, "moderate": 80.0, "poor": 0.0},
            "fft_ratio":  {"good": 0.15,  "moderate": 0.07, "poor": 0.0},
            "weights":    {"laplacian": 0.50, "tenengrad": 0.30, "fft_ratio": 0.20},
        },
        "noise": {
            "snr":       {"good": 20.0,  "moderate": 10.0},
            "sigma":     {"good":  5.0,  "moderate": 15.0},
            "rms_noise": {"good":  8.0,  "moderate": 20.0},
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
        "output": {
            "metrics_csv": "qc_results/metrics.csv",
            "metrics_db":  "qc_results/qc_metrics.db",
            "report_dir":  "qc_results/reports",
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="DICOM Image Quality QC Assessment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",     required=True, help="Input DICOM folder")
    parser.add_argument("--output",    default="./qc_results", help="Output folder")
    parser.add_argument("--config",    default="config/qc_config.yaml")
    parser.add_argument("--report",    action="store_true", help="Generate HTML report")
    parser.add_argument("--max_files", type=int, default=None, help="Limit N files")
    parser.add_argument("--preset",    default="default",
                        choices=["default", "spine_soft_tissue", "spine_bone"],
                        help="DICOM windowing preset")
    args = parser.parse_args()

    config     = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Imports (lazy, so missing packages give clear errors) ─────────────────
    try:
        from utils.dicom_loader     import DicomLoader, collect_dcm_files
        from qc_core.qc_classifier  import QCPipeline
        from utils.metrics_store    import MetricsStore
    except ImportError as e:
        logger.error("Import error: %s", e)
        logger.error("Run: pip install -r requirements.txt")
        sys.exit(1)

    # ── Collect DICOM files ───────────────────────────────────────────────────
    dcm_files = collect_dcm_files(args.input)
    if args.max_files:
        dcm_files = dcm_files[:args.max_files]

    if not dcm_files:
        logger.error("No .dcm files found in %s", args.input)
        sys.exit(1)

    logger.info("Found %d DICOM files in %s", len(dcm_files), args.input)

    # ── Initialise components ─────────────────────────────────────────────────
    loader  = DicomLoader(normalise=False, preset=args.preset)
    qc_pipe = QCPipeline(config)
    store   = MetricsStore(
        csv_path = output_dir / "metrics.csv",
        db_path  = output_dir / "qc_metrics.db",
    )

    results   = []
    grade_tally = {"A": 0, "B": 0, "C": 0, "D": 0}
    t_start   = time.time()

    # ── Process each file ─────────────────────────────────────────────────────
    for i, dcm_path in enumerate(dcm_files, 1):
        try:
            image, metadata = loader.load(dcm_path)
            qc_result       = qc_pipe.run(
                image, metadata=metadata, file_path=str(dcm_path)
            )
            store.save(qc_result)
            results.append(qc_result)
            grade_tally[qc_result.grade] += 1

            elapsed = time.time() - t_start
            rate    = i / elapsed
            eta     = (len(dcm_files) - i) / max(rate, 1e-9)

            logger.info(
                "[%4d/%d] %s | Grade=%s Score=%.1f "
                "(blur=%.1f noise=%.1f contrast=%.1f) | ETA %ds",
                i, len(dcm_files), dcm_path.name,
                qc_result.grade, qc_result.qc_score,
                qc_result.blur_score, qc_result.noise_score,
                qc_result.contrast_score, int(eta),
            )

        except Exception as exc:
            logger.warning("Skipping %s — %s", dcm_path.name, exc)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("QC Assessment complete in %.1fs", elapsed)
    logger.info("Grade distribution: %s", grade_tally)
    logger.info("Metrics CSV : %s", output_dir / "metrics.csv")
    logger.info("Metrics DB  : %s", output_dir / "qc_metrics.db")

    dist = store.grade_distribution()
    for grade in "ABCD":
        n   = dist.get(grade, 0)
        pct = n / max(len(results), 1) * 100
        logger.info("  Grade %s: %4d images (%5.1f%%)", grade, n, pct)

    # ── Optional HTML report ──────────────────────────────────────────────────
    if args.report and results:
        try:
            from reports.qc_report_generator import QCReportGenerator
            gen  = QCReportGenerator(output_dir / "reports")
            path = gen.generate_from_results(results)
            logger.info("HTML report: %s", path)
        except Exception as e:
            logger.warning("Could not generate report: %s", e)


if __name__ == "__main__":
    main()