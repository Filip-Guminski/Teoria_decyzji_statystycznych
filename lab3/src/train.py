"""Model training and artifact persistence."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_THRESHOLD,
    LOGREG_PARAMS,
    METADATA_ARTIFACT,
    PIPELINE_ARTIFACT,
    STRUCTURAL_FEATURE_NAMES,
    TFIDF_PARAMS,
    TRAIN_CSV,
)
from src.data import load_dataset, split_columns
from src.features import build_feature_transformer


def build_pipeline(
    *,
    tfidf_params: dict | None = None,
    logreg_params: dict | None = None,
    include_structural: bool = True,
    use_log_length: bool = False,
) -> Pipeline:
    """Build the full scikit-learn classification pipeline."""
    lr_params = dict(LOGREG_PARAMS)
    if logreg_params:
        lr_params.update(logreg_params)

    features = build_feature_transformer(
        tfidf_params=tfidf_params,
        include_structural=include_structural,
        use_log_length=use_log_length,
    )
    return Pipeline(
        steps=[
            ("features", features),
            ("classifier", LogisticRegression(**lr_params)),
        ]
    )


def train_and_save(
    *,
    train_csv: str | Path = TRAIN_CSV,
    pipeline_path: str | Path = PIPELINE_ARTIFACT,
    metadata_path: str | Path = METADATA_ARTIFACT,
    threshold: float = DEFAULT_THRESHOLD,
    tfidf_params: dict | None = None,
    logreg_params: dict | None = None,
    include_structural: bool = True,
    use_log_length: bool = False,
    max_char_length: int | None = None,
) -> tuple[Pipeline, dict]:
    """Fit pipeline strictly on train.csv and save reusable artifacts to disk."""
    train_df = load_dataset(train_csv, require_labels=True)
    if max_char_length is not None:
        train_df = train_df[train_df["text"].str.len() <= max_char_length].reset_index(
            drop=True
        )

    texts, y, _ = split_columns(train_df)

    effective_tfidf = dict(TFIDF_PARAMS)
    if tfidf_params:
        effective_tfidf.update(tfidf_params)

    effective_logreg = dict(LOGREG_PARAMS)
    if logreg_params:
        effective_logreg.update(logreg_params)

    pipeline = build_pipeline(
        tfidf_params=effective_tfidf,
        logreg_params=effective_logreg,
        include_structural=include_structural,
        use_log_length=use_log_length,
    )
    pipeline.fit(texts, y)

    features_step = pipeline.named_steps["features"]
    if include_structural:
        vocab_size = len(features_step.named_transformers["tfidf"].vocabulary_)
        structural_names = list(STRUCTURAL_FEATURE_NAMES)
    else:
        vocab_size = len(features_step.vocabulary_)
        structural_names = []

    pipeline_file = Path(pipeline_path)
    metadata_file = Path(metadata_path)
    pipeline_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, pipeline_file)

    metadata = {
        "threshold": float(threshold),
        "include_structural": bool(include_structural),
        "use_log_length": bool(use_log_length),
        "max_char_length": max_char_length,
        "tfidf_params": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in effective_tfidf.items()
        },
        "logreg_params": effective_logreg,
        "structural_features": structural_names,
        "vocab_size": int(vocab_size),
        "total_features": int(vocab_size + len(structural_names)),
        "train_rows": int(len(texts)),
        "train_class_counts": {
            "ham": int((y == 0).sum()),
            "spam": int((y == 1).sum()),
        },
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with metadata_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return pipeline, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train spam classifier on train.csv.")
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-df", type=int, default=TFIDF_PARAMS["min_df"])
    parser.add_argument("--C", type=float, default=LOGREG_PARAMS["C"])
    parser.add_argument("--log-length", action="store_true")
    parser.add_argument("--no-structural", action="store_true")
    parser.add_argument("--max-char-length", type=int, default=None)
    args = parser.parse_args()

    pipeline_path = args.artifacts_dir / PIPELINE_ARTIFACT.name
    metadata_path = args.artifacts_dir / METADATA_ARTIFACT.name

    _, metadata = train_and_save(
        train_csv=args.train_csv,
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
        threshold=args.threshold,
        tfidf_params={"min_df": args.min_df},
        logreg_params={"C": args.C},
        include_structural=not args.no_structural,
        use_log_length=args.log_length,
        max_char_length=args.max_char_length,
    )
    print(f"Saved pipeline to {pipeline_path}")
    print(f"Saved metadata to {metadata_path}")
    print(
        f"Trained on {metadata['train_rows']} emails | "
        f"vocab={metadata['vocab_size']} | "
        f"total_features={metadata['total_features']} | "
        f"threshold={metadata['threshold']}"
    )


if __name__ == "__main__":
    main()
