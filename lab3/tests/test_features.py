"""Unit and behavioral tests for data loading and feature extraction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import TRAIN_CSV, VALIDATION_CSV
from src.data import load_dataset, split_columns, verify_manifest_integrity
from src.features import (
    StructuralFeatureExtractor,
    build_feature_transformer,
    extract_structural_features_single,
)


def test_manifest_integrity() -> None:
    results = verify_manifest_integrity()
    assert set(results.keys()) == {"train.csv", "validation.csv"}
    for filename, checks in results.items():
        for check_name, passed in checks.items():
            assert passed, f"{filename} failed check: {check_name}"


def test_load_train_and_validation_splits() -> None:
    train_df = load_dataset(TRAIN_CSV)
    val_df = load_dataset(VALIDATION_CSV)

    assert len(train_df) == 180
    assert len(val_df) == 60
    assert set(train_df["message_id"]).isdisjoint(set(val_df["message_id"]))

    texts, y, ids = split_columns(train_df)
    assert len(texts) == len(y) == len(ids) == 180
    assert int(y.sum()) == 60
    assert int((y == 0).sum()) == 120


def test_structural_features_known_examples() -> None:
    # Reply ham with HTML entity (not an HTML tag) and email address in angle brackets
    ham_text = "Subject: Re: meeting with <alice@example.com>\nHi &#8220;team&#8221;!"
    upper_ratio, char_len, has_html, is_reply = extract_structural_features_single(
        ham_text
    )
    assert is_reply == 1.0
    assert has_html == 0.0
    assert char_len == float(len(ham_text))
    # Uppercase letters: S, R, H -> 3; total letters: count isalpha
    alpha_count = sum(1 for c in ham_text if c.isalpha())
    assert upper_ratio == pytest.approx(3 / alpha_count)

    # Spam with ALL CAPS and real HTML tags
    spam_text = "Subject: FREE OFFER\n<html><body>CLICK NOW</body></html>"
    upper_ratio_s, char_len_s, has_html_s, is_reply_s = (
        extract_structural_features_single(spam_text)
    )
    assert is_reply_s == 0.0
    assert has_html_s == 1.0
    assert char_len_s == float(len(spam_text))
    assert upper_ratio_s > 0.3


def test_structural_features_edge_cases() -> None:
    # Empty string
    assert extract_structural_features_single("") == (0.0, 0.0, 0.0, 0.0)

    # Digits/punctuation only (0 letters -> no division by zero)
    upper_ratio, char_len, has_html, is_reply = extract_structural_features_single(
        "12345 !!! ---"
    )
    assert upper_ratio == 0.0
    assert char_len == 13.0
    assert has_html == 0.0
    assert is_reply == 0.0

    # Case-insensitive reply subject
    _, _, _, is_reply_ci = extract_structural_features_single("subject:   RE: hello")
    assert is_reply_ci == 1.0

    # Log length option
    _, log_len, _, _ = extract_structural_features_single("abcdef", use_log_length=True)
    assert log_len == pytest.approx(math.log1p(6))


def test_feature_transformer_fit_only_on_train_and_dimensions() -> None:
    train_df = load_dataset(TRAIN_CSV)
    val_df = load_dataset(VALIDATION_CSV)

    transformer = build_feature_transformer()
    X_train = transformer.fit_transform(train_df["text"].tolist())
    X_val = transformer.transform(val_df["text"].tolist())

    assert X_train.shape[0] == 180
    assert X_val.shape[0] == 60
    assert X_train.shape[1] == X_val.shape[1]

    # Verify structural features are scaled to [0, 1] on train
    structural_train = transformer.named_transformers["structural"].transform(
        train_df["text"].tolist()
    )
    assert structural_train.shape == (180, 4)
    assert np.min(structural_train) >= -1e-9
    assert np.max(structural_train) <= 1.0 + 1e-9

    # Verify vocabulary size matches X_train.shape[1] - 4
    vocab_size = len(transformer.named_transformers["tfidf"].vocabulary_)
    assert X_train.shape[1] == vocab_size + 4


def test_structural_extractor_transformer_interface() -> None:
    extractor = StructuralFeatureExtractor()
    arr = extractor.fit_transform(["Subject: Hi", "Subject: Re: Hi"])
    assert arr.shape == (2, 4)
    assert list(extractor.get_feature_names_out()) == [
        "upper_ratio",
        "char_length",
        "has_html",
        "is_reply",
    ]
