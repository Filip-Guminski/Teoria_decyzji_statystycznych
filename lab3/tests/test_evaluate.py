"""Tests for evaluation metrics, output consistency, and error reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import TRAIN_CSV, VALIDATION_CSV
from src.data import load_dataset
from src.evaluate import compute_classification_metrics, evaluate_saved_model
from src.train import train_and_save


def test_compute_classification_metrics_exact() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])
    m = compute_classification_metrics(y_true, y_pred)
    cm = m["confusion_matrix"]

    assert cm == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == 6
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)


def test_evaluate_saved_model_consistency(tmp_path: Path) -> None:
    pipeline_path = tmp_path / "model_pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"
    predictions_csv = tmp_path / "predictions.csv"
    metrics_json = tmp_path / "metrics.json"
    errors_csv = tmp_path / "errors.csv"

    train_and_save(
        train_csv=TRAIN_CSV,
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )

    report = evaluate_saved_model(
        validation_csv=VALIDATION_CSV,
        train_csv=TRAIN_CSV,
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
        predictions_csv=predictions_csv,
        metrics_json=metrics_json,
        errors_csv=errors_csv,
    )

    assert predictions_csv.exists()
    assert metrics_json.exists()
    assert errors_csv.exists()

    val_df = load_dataset(VALIDATION_CSV)
    pred_df = pd.read_csv(predictions_csv, dtype={"message_id": str})
    err_df = pd.read_csv(errors_csv, dtype={"message_id": str})

    assert len(pred_df) == 60
    assert pred_df["message_id"].tolist() == val_df["message_id"].tolist()
    assert (pred_df["spam_probability"] >= 0.0).all()
    assert (pred_df["spam_probability"] <= 1.0).all()

    cm = report["metrics"]["confusion_matrix"]
    assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == 60
    assert len(err_df) == cm["fp"] + cm["fn"]

    # Check JSON is readable and matches metrics
    with metrics_json.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["metrics"]["confusion_matrix"] == cm
