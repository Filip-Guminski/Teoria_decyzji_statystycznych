"""Inference utilities for classifying emails using saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    INT_TO_LABEL,
    METADATA_ARTIFACT,
    PIPELINE_ARTIFACT,
)
from src.data import load_dataset


def load_artifacts(
    *,
    pipeline_path: str | Path = PIPELINE_ARTIFACT,
    metadata_path: str | Path = METADATA_ARTIFACT,
) -> tuple[Pipeline, dict]:
    """Load saved pipeline and metadata from disk without retraining."""
    p_path = Path(pipeline_path)
    m_path = Path(metadata_path)
    if not p_path.exists():
        raise FileNotFoundError(f"Model pipeline artifact not found: {p_path}")
    if not m_path.exists():
        raise FileNotFoundError(f"Metadata artifact not found: {m_path}")

    pipeline = joblib.load(p_path)
    with m_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


def predict_texts(
    texts: list[str],
    pipeline: Pipeline,
    threshold: float,
) -> tuple[list[str], np.ndarray]:
    """Predict labels ('spam'/'ham') and spam probabilities in [0, 1]."""
    probas = pipeline.predict_proba(texts)[:, 1]
    pred_ints = (probas >= threshold).astype(int)
    labels = [INT_TO_LABEL[int(p)] for p in pred_ints]
    return labels, probas


def predict_single(
    text: str,
    pipeline: Pipeline,
    threshold: float,
) -> dict:
    """Classify a single raw email message."""
    labels, probas = predict_texts([text], pipeline, threshold)
    return {
        "label": labels[0],
        "spam_probability": float(probas[0]),
        "threshold": float(threshold),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict spam/ham using saved model artifacts."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--threshold", type=float, default=None)

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", type=str, help="Raw email text to classify.")
    input_group.add_argument(
        "--file", type=Path, help="Path to a UTF-8 text file with a single email."
    )
    input_group.add_argument(
        "--csv", type=Path, help="Path to a CSV file containing a 'text' column."
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Output CSV path (used with --csv)."
    )
    args = parser.parse_args()

    pipeline, metadata = load_artifacts(
        pipeline_path=args.artifacts_dir / PIPELINE_ARTIFACT.name,
        metadata_path=args.artifacts_dir / METADATA_ARTIFACT.name,
    )
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(metadata["threshold"])
    )

    if args.text is not None:
        result = predict_single(args.text, pipeline, threshold)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.file is not None:
        raw_text = args.file.read_text(encoding="utf-8")
        result = predict_single(raw_text, pipeline, threshold)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        df = load_dataset(args.csv, require_labels=False)
        labels, probas = predict_texts(df["text"].tolist(), pipeline, threshold)
        out_df = pd.DataFrame(
            {
                "message_id": (
                    df["message_id"]
                    if "message_id" in df.columns
                    else range(len(df))
                ),
                "predicted_label": labels,
                "spam_probability": np.round(probas, 6),
            }
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(args.output, index=False, encoding="utf-8")
            print(f"Saved {len(out_df)} predictions to {args.output}")
        else:
            print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
