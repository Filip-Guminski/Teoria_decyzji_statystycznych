"""Data loading and integrity verification utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    LABEL_TO_INT,
    MANIFEST_JSON,
    REQUIRED_COLUMNS,
)


def load_dataset(
    csv_path: str | Path,
    *,
    require_labels: bool = True,
) -> pd.DataFrame:
    """Load an email CSV file using a full UTF-8 CSV parser and validate schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)

    expected_cols = REQUIRED_COLUMNS if require_labels else ("text",)
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {path}: {missing_cols}")

    if df.empty:
        raise ValueError(f"Dataset {path} is empty.")

    for col in expected_cols:
        if (df[col] == "").any():
            raise ValueError(f"Column '{col}' in {path} contains empty values.")

    if require_labels:
        invalid_labels = set(df["label"].unique()) - set(LABEL_TO_INT.keys())
        if invalid_labels:
            raise ValueError(
                f"Invalid labels in {path}: {sorted(invalid_labels)}. "
                f"Expected subset of {sorted(LABEL_TO_INT.keys())}."
            )

    return df


def encode_labels(labels: pd.Series | list[str]) -> np.ndarray:
    """Convert string labels ('ham'/'spam') to integer numpy array (0/1)."""
    return np.array([LABEL_TO_INT[lbl] for lbl in labels], dtype=int)


def split_columns(
    df: pd.DataFrame,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Return (texts, y, message_ids) separating message_id from model inputs."""
    texts = df["text"].tolist()
    y = encode_labels(df["label"])
    message_ids = df["message_id"].tolist()
    return texts, y, message_ids


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_integrity(
    manifest_path: str | Path = MANIFEST_JSON,
    data_dir: str | Path = DATA_DIR,
) -> dict[str, dict[str, bool]]:
    """Verify CSV checksums and row/class counts against manifest.json."""
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    results: dict[str, dict[str, bool]] = {}
    for filename, meta in manifest["files"].items():
        file_path = Path(data_dir) / filename
        actual_sha = compute_sha256(file_path)
        df = load_dataset(file_path, require_labels=True)
        counts = df["label"].value_counts().to_dict()
        results[filename] = {
            "sha256_match": actual_sha == meta["sha256"],
            "rows_match": len(df) == meta["rows"],
            "ham_match": counts.get("ham", 0) == meta["ham"],
            "spam_match": counts.get("spam", 0) == meta["spam"],
            "no_duplicate_ids": not df["message_id"].duplicated().any(),
        }
    return results
