"""Behavioral tests for model training, artifact reload, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import TRAIN_CSV, VALIDATION_CSV
from src.data import load_dataset
from src.predict import load_artifacts, predict_single, predict_texts
from src.train import train_and_save


def test_save_reload_and_predict_without_retraining(tmp_path: Path) -> None:
    pipeline_path = tmp_path / "model_pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"

    in_memory_pipeline, metadata = train_and_save(
        train_csv=TRAIN_CSV,
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
        threshold=0.50,
    )
    assert pipeline_path.exists()
    assert metadata_path.exists()
    assert metadata["train_rows"] == 180

    val_df = load_dataset(VALIDATION_CSV)
    val_texts = val_df["text"].tolist()

    labels_mem, probas_mem = predict_texts(
        val_texts, in_memory_pipeline, metadata["threshold"]
    )

    # Reload from disk and predict without calling fit()
    reloaded_pipeline, reloaded_meta = load_artifacts(
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )
    labels_disk, probas_disk = predict_texts(
        val_texts, reloaded_pipeline, reloaded_meta["threshold"]
    )

    assert labels_mem == labels_disk
    assert np.allclose(probas_mem, probas_disk, atol=1e-12)
    assert len(labels_disk) == 60
    assert set(labels_disk).issubset({"ham", "spam"})
    assert np.all((probas_disk >= 0.0) & (probas_disk <= 1.0))


def test_predict_raw_unlabeled_messages(tmp_path: Path) -> None:
    pipeline_path = tmp_path / "model_pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"

    train_and_save(
        train_csv=TRAIN_CSV,
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )
    pipeline, metadata = load_artifacts(
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )

    spam_like = (
        "Subject: FREE CREDIT OFFER NOW!!!\n"
        "<html><body>CLICK HERE FOR FREE MONEY AND LOW RATES!</body></html>"
    )
    ham_like = (
        "Subject: Re: [Spambayes] python patch\n"
        "Thanks, I committed the fix to the repository and ran the unit tests."
    )

    res_spam = predict_single(spam_like, pipeline, metadata["threshold"])
    res_ham = predict_single(ham_like, pipeline, metadata["threshold"])

    for res in (res_spam, res_ham):
        assert res["label"] in {"ham", "spam"}
        assert 0.0 <= res["spam_probability"] <= 1.0
        assert res["threshold"] == 0.50

    assert res_spam["spam_probability"] > res_ham["spam_probability"]


def test_threshold_controls_decision_boundary(tmp_path: Path) -> None:
    pipeline_path = tmp_path / "model_pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"

    train_and_save(
        train_csv=TRAIN_CSV,
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )
    pipeline, _ = load_artifacts(
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )

    sample = ["Subject: Special offer\nClick to save money today."]
    labels_low, probas_low = predict_texts(sample, pipeline, threshold=0.0)
    labels_high, probas_high = predict_texts(sample, pipeline, threshold=1.0)

    assert np.allclose(probas_low, probas_high)
    assert labels_low == ["spam"]
    assert labels_high == ["ham"]
