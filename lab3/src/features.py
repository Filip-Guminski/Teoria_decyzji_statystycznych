"""Text representation: structural features + TF-IDF feature union."""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    HTML_TAG_PATTERN,
    REPLY_SUBJECT_PATTERN,
    STRUCTURAL_FEATURE_NAMES,
    TFIDF_PARAMS,
)

HTML_TAG_RE = re.compile(HTML_TAG_PATTERN, re.IGNORECASE)
REPLY_SUBJECT_RE = re.compile(REPLY_SUBJECT_PATTERN, re.IGNORECASE)


def extract_structural_features_single(
    text: str,
    *,
    use_log_length: bool = False,
) -> tuple[float, float, float, float]:
    """Extract 4 structural features from raw (un-lowercased) email text.

    Returns:
        (upper_ratio, char_length, has_html, is_reply)
    """
    if not text:
        return (0.0, 0.0, 0.0, 0.0)

    alpha_count = sum(1 for c in text if c.isalpha())
    upper_count = sum(1 for c in text if c.isupper())
    upper_ratio = (upper_count / alpha_count) if alpha_count > 0 else 0.0

    raw_len = len(text)
    char_length = math.log1p(raw_len) if use_log_length else float(raw_len)

    has_html = 1.0 if HTML_TAG_RE.search(text) else 0.0

    first_line = text.splitlines()[0]
    is_reply = 1.0 if REPLY_SUBJECT_RE.search(first_line) else 0.0

    return (upper_ratio, char_length, has_html, is_reply)


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting 4 structural features from raw texts."""

    def __init__(self, use_log_length: bool = False) -> None:
        self.use_log_length = use_log_length

    def fit(self, X: Iterable[str], y=None) -> "StructuralFeatureExtractor":
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows = [
            extract_structural_features_single(
                "" if text is None else str(text),
                use_log_length=self.use_log_length,
            )
            for text in X
        ]
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(STRUCTURAL_FEATURE_NAMES, dtype=object)


def build_feature_transformer(
    *,
    tfidf_params: dict | None = None,
    include_structural: bool = True,
    use_log_length: bool = False,
) -> FeatureUnion | TfidfVectorizer:
    """Build the two-stage text representation transformer.

    When include_structural=True, extracts 4 structural features from raw text
    (scaled with MinMaxScaler) in parallel with lowercased TF-IDF (1-2 grams).
    """
    params = dict(TFIDF_PARAMS)
    if tfidf_params:
        params.update(tfidf_params)

    tfidf = TfidfVectorizer(**params)
    if not include_structural:
        return tfidf

    structural_branch = Pipeline(
        steps=[
            ("extract", StructuralFeatureExtractor(use_log_length=use_log_length)),
            ("scale", MinMaxScaler()),
        ]
    )

    return FeatureUnion(
        transformer_list=[
            ("tfidf", tfidf),
            ("structural", structural_branch),
        ]
    )
