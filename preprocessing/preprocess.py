"""
Preprocessing adapter for the Sentinel Federation dashboard.

Uses the fitted artifacts supplied with the trained model:
- scaler.pkl
- label_encoder.pkl
- columns_to_drop.pkl

The scaler contains the exact 70 training feature names/order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd


@dataclass
class PreprocessReport:
    rows_in: int
    rows_dropped_non_numeric: int = 0
    dropped_id_columns: List[str] = field(default_factory=list)
    dropped_known_unused_columns: List[str] = field(default_factory=list)
    extra_unknown_columns: List[str] = field(default_factory=list)
    missing_required_columns: List[str] = field(default_factory=list)


class Preprocessor:
    """
    Transform raw CICFlowMeter-style CSV data into the exact feature
    representation expected by the trained global XGBoost ensemble.
    """

    def __init__(self, artifact_dir: str | Path | None = None):
        if artifact_dir is None:
            artifact_dir = Path(__file__).resolve().parent.parent / "models"

        artifact_dir = Path(artifact_dir)

        self.scaler_path = artifact_dir / "scaler.pkl"
        self.label_encoder_path = artifact_dir / "label_encoder.pkl"
        self.columns_to_drop_path = artifact_dir / "columns_to_drop.pkl"

        # Fall back to project-root artifacts if the user placed them there.
        project_root = artifact_dir.parent
        if not self.scaler_path.exists():
            alt = project_root / "scaler.pkl"
            if alt.exists():
                self.scaler_path = alt

        if not self.label_encoder_path.exists():
            alt = project_root / "label_encoder.pkl"
            if alt.exists():
                self.label_encoder_path = alt

        if not self.columns_to_drop_path.exists():
            alt = project_root / "columns_to_drop.pkl"
            if alt.exists():
                self.columns_to_drop_path = alt

        missing = [
            str(p)
            for p in (
                self.scaler_path,
                self.label_encoder_path,
                self.columns_to_drop_path,
            )
            if not p.exists()
        ]

        if missing:
            raise FileNotFoundError(
                "Missing preprocessing artifact(s):\n"
                + "\n".join(missing)
            )

        self.scaler = joblib.load(self.scaler_path)
        self.label_encoder = joblib.load(self.label_encoder_path)
        self.columns_to_drop = list(
            joblib.load(self.columns_to_drop_path)
        )

        self.feature_names = list(
            getattr(self.scaler, "feature_names_in_", [])
        )

        if len(self.feature_names) != 70:
            raise ValueError(
                "Expected the fitted StandardScaler to contain "
                f"70 feature names, but found {len(self.feature_names)}."
            )

    def transform(self, df: pd.DataFrame):
        report = PreprocessReport(rows_in=len(df))

        work = df.copy()

        # Label is not a model feature when users upload a raw inference CSV.
        # It is retained in the original dataframe for display only.
        removable_id_names = {
            "Flow ID",
            "Src IP",
            "Dst IP",
            "Source IP",
            "Destination IP",
            "Timestamp",
            "Label",
        }

        for col in list(work.columns):
            if col in removable_id_names:
                report.dropped_id_columns.append(col)

        # Drop known training-time unused columns.
        for col in self.columns_to_drop:
            if col in work.columns:
                work = work.drop(columns=col)
                report.dropped_known_unused_columns.append(col)

        # Also drop standard identifiers if present.
        id_cols_present = [
            c for c in removable_id_names
            if c in work.columns
        ]
        if id_cols_present:
            work = work.drop(columns=id_cols_present, errors="ignore")

        missing = [
            col for col in self.feature_names
            if col not in work.columns
        ]

        report.missing_required_columns = missing

        if missing:
            # Return an empty matrix; dashboard will display the report.
            return np.empty((0, len(self.feature_names))), report

        # Ignore columns not used by the scaler/model.
        report.extra_unknown_columns = [
            c for c in work.columns
            if c not in self.feature_names
        ]

        X = work[self.feature_names].copy()

        # Exact numeric conversion used before the fitted scaler.
        X = X.apply(pd.to_numeric, errors="coerce")

        values = X.to_numpy(dtype=np.float64)

        finite_mask = np.isfinite(values).all(axis=1)

        report.rows_dropped_non_numeric = int(
            (~finite_mask).sum()
        )

        X = X.loc[finite_mask]

        if X.empty:
            return np.empty((0, len(self.feature_names))), report

        scaled = self.scaler.transform(X)

        return np.asarray(scaled, dtype=np.float64), report

    def decode_labels(self, encoded):
        return self.label_encoder.inverse_transform(
            np.asarray(encoded, dtype=int)
        )
