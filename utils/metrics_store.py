"""
utils/metrics_store.py
──────────────────────
Persist QC metrics to CSV and SQLite for:
  - Audit trails
  - Drift monitoring
  - Per-grade model performance tracking
  - Production vs training dataset comparison
"""

from __future__ import annotations

import csv
import logging
import sqlite3
import time
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

class MetricsStore:
    """
    Dual-backend metrics store: writes to CSV and SQLite simultaneously.

    Parameters
    ----------
    csv_path : str | Path
        Path to the output CSV file.
    db_path  : str | Path
        Path to the SQLite database file.
    """

    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS qc_metrics (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        file_path        TEXT,
        patient_id       TEXT,
        study_uid        TEXT,
        series_uid       TEXT,
        blur_score       REAL,
        noise_score      REAL,
        contrast_score   REAL,
        qc_score         REAL,
        grade            TEXT,
        blur_category    TEXT,
        noise_category   TEXT,
        contrast_category TEXT,
        is_underexposed  INTEGER,
        is_overexposed   INTEGER,
        flags            TEXT,
        assessed_at      REAL,
        -- Raw metrics (key subset)
        laplacian_var    REAL,
        tenengrad        REAL,
        fft_ratio        REAL,
        snr_db           REAL,
        sigma_est        REAL,
        michelson_contrast REAL,
        dynamic_range    REAL,
        mean_intensity   REAL,
        -- Optional prediction tracking
        model_prediction TEXT,
        model_confidence REAL,
        ground_truth     TEXT,
        is_correct       INTEGER,
        inference_at     REAL
    );
    """

    GRADE_SUMMARY_VIEW = """
    CREATE VIEW IF NOT EXISTS grade_summary AS
    SELECT
        grade,
        COUNT(*)              AS total_images,
        AVG(qc_score)         AS avg_qc_score,
        AVG(blur_score)       AS avg_blur_score,
        AVG(noise_score)      AS avg_noise_score,
        AVG(contrast_score)   AS avg_contrast_score,
        SUM(is_underexposed)  AS n_underexposed,
        SUM(is_overexposed)   AS n_overexposed,
        AVG(CASE WHEN is_correct IS NOT NULL THEN is_correct ELSE NULL END) AS model_accuracy
    FROM qc_metrics
    GROUP BY grade
    ORDER BY grade;
    """

    def __init__(self, csv_path: Union[str, Path], db_path: Union[str, Path]):
        self.csv_path = Path(csv_path)
        self.db_path  = Path(db_path)

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()
        self._csv_initialised = False

    # ── public ───────────────────────────────────────────────────────────────

    def save(self, qc_result: "QCResult") -> None:
        """Persist a single QCResult to both CSV and SQLite."""
        row = qc_result.to_flat_dict()
        self._write_csv(row)
        self._write_db(row)

    def save_batch(self, results: List["QCResult"]) -> None:
        for r in results:
            self.save(r)

    def update_prediction(
        self,
        file_path:        str,
        prediction:       str,
        confidence:       float,
        ground_truth:     Optional[str] = None,
    ) -> None:
        """Record model prediction for a previously assessed image."""
        is_correct = None
        if ground_truth is not None:
            is_correct = int(prediction == ground_truth)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE qc_metrics
                SET model_prediction = ?,
                    model_confidence = ?,
                    ground_truth     = ?,
                    is_correct       = ?,
                    inference_at     = ?
                WHERE file_path = ?
                """,
                (prediction, confidence, ground_truth, is_correct,
                 time.time(), file_path),
            )

    def grade_distribution(self) -> dict:
        """Return count of images per grade."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT grade, COUNT(*) FROM qc_metrics GROUP BY grade"
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def performance_by_grade(self) -> list[dict]:
        """Return model accuracy grouped by QC grade."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT grade,
                       COUNT(*) as n,
                       AVG(is_correct) as accuracy,
                       AVG(qc_score) as avg_qc
                FROM qc_metrics
                WHERE is_correct IS NOT NULL
                GROUP BY grade
                ORDER BY grade
                """
            ).fetchall()
        return [
            {"grade": r[0], "n": r[1], "accuracy": r[2], "avg_qc_score": r[3]}
            for r in rows
        ]

    def blur_distribution_stats(self) -> dict:
        """Statistical summary of blur metrics."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    AVG(blur_score), MIN(blur_score), MAX(blur_score),
                    AVG(laplacian_var), MIN(laplacian_var), MAX(laplacian_var)
                FROM qc_metrics
                """
            ).fetchone()
        if not row or row[0] is None:
            return {}
        return {
            "blur_score_mean": row[0], "blur_score_min": row[1], "blur_score_max": row[2],
            "laplacian_mean":  row[3], "laplacian_min":  row[4], "laplacian_max":  row[5],
        }

    def get_poor_quality_images(self, grade: str = "D") -> list[str]:
        """Return file paths of images at or below a given grade."""
        grades = [g for g in ["D", "C", "B", "A"]
                  if g <= grade]
        placeholders = ",".join("?" * len(grades))
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT file_path FROM qc_metrics WHERE grade IN ({placeholders})",
                grades,
            ).fetchall()
        return [r[0] for r in rows]

    def to_dataframe(self):
        """Load all records as a Pandas DataFrame (if pandas available)."""
        try:
            import pandas as pd
            return pd.read_csv(self.csv_path)
        except ImportError:
            raise ImportError("pandas is required for to_dataframe(). pip install pandas")

    # ── internals ─────────────────────────────────────────────────────────────

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(self.CREATE_TABLE_SQL)
            conn.execute(self.GRADE_SUMMARY_VIEW)

    def _write_db(self, row: dict):
        cols = [
            "file_path", "patient_id", "study_uid", "series_uid",
            "blur_score", "noise_score", "contrast_score", "qc_score",
            "grade", "blur_category", "noise_category", "contrast_category",
            "is_underexposed", "is_overexposed", "flags", "assessed_at",
            "laplacian_var", "tenengrad", "fft_ratio",
            "snr_db", "sigma_est", "michelson_contrast",
            "dynamic_range", "mean_intensity",
        ]
        # Remap flat dict keys to DB column names
        key_map = {
            "blur_laplacian_var":        "laplacian_var",
            "blur_tenengrad":            "tenengrad",
            "blur_fft_ratio":            "fft_ratio",
            "noise_snr_db":              "snr_db",
            "noise_sigma_est":           "sigma_est",
            "contrast_michelson":        "michelson_contrast",
            "contrast_dynamic_range":    "dynamic_range",
            "contrast_mean_intensity":   "mean_intensity",
        }
        mapped = {key_map.get(k, k): v for k, v in row.items()}

        values = [mapped.get(c, None) for c in cols]
        placeholders = ",".join("?" * len(cols))
        sql = (
            f"INSERT INTO qc_metrics ({','.join(cols)}) VALUES ({placeholders})"
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(sql, values)

    def _write_csv(self, row: dict):
        write_header = not self.csv_path.exists() or not self._csv_initialised
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._csv_initialised = True
            writer.writerow(row)