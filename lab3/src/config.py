"""Central configuration for the spam classification prototype."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
VALIDATION_CSV = DATA_DIR / "validation.csv"
MANIFEST_JSON = DATA_DIR / "manifest.json"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PIPELINE_ARTIFACT = ARTIFACTS_DIR / "model_pipeline.joblib"
METADATA_ARTIFACT = ARTIFACTS_DIR / "metadata.json"

RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
METRICS_JSON = RESULTS_DIR / "metrics.json"
ERRORS_CSV = RESULTS_DIR / "errors.csv"

# Data schema
REQUIRED_COLUMNS = ("message_id", "text", "label")
LABEL_TO_INT = {"ham": 0, "spam": 1}
INT_TO_LABEL = {0: "ham", 1: "spam"}

# Feature & model defaults (Stage 1 agreed specification)
STRUCTURAL_FEATURE_NAMES = (
    "upper_ratio",
    "char_length",
    "has_html",
    "is_reply",
)

HTML_TAG_PATTERN = (
    r"<(?:html|body|div|p|br|table|tr|td|a|font|img|span|head|style)\b[^>]*>"
)
REPLY_SUBJECT_PATTERN = r"^Subject:\s*Re:"

RANDOM_STATE = 2026
DEFAULT_THRESHOLD = 0.50

TFIDF_PARAMS = {
    "lowercase": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": False,
}

LOGREG_PARAMS = {
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
}
