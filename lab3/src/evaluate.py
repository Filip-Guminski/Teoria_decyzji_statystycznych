"""Evaluation, error analysis, and train-only cross-validation experiments."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import (
    ARTIFACTS_DIR,
    ERRORS_CSV,
    LABEL_TO_INT,
    METADATA_ARTIFACT,
    METRICS_JSON,
    PIPELINE_ARTIFACT,
    PREDICTIONS_CSV,
    RANDOM_STATE,
    RESULTS_DIR,
    TRAIN_CSV,
    VALIDATION_CSV,
)
from src.data import load_dataset, split_columns
from src.predict import load_artifacts, predict_texts
from src.train import build_pipeline

SUBJECT_PREFIX_RE = re.compile(r"^(?:subject:\s*)?(?:(?:re|fwd|fw):\s*)*", re.IGNORECASE)


def extract_subject(text: str) -> str:
    """Return the first line of the email (Subject line)."""
    return text.splitlines()[0].strip() if text else ""


def normalize_thread_subject(text: str) -> str:
    """Normalize Subject line (strip Subject:/Re:/Fwd: and lowercase) to detect threads."""
    subj = extract_subject(text)
    cleaned = SUBJECT_PREFIX_RE.sub("", subj).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Compute confusion matrix and binary metrics for positive class 1 (spam)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "total": int(len(y_true)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def evaluate_saved_model(
    *,
    validation_csv: str | Path = VALIDATION_CSV,
    train_csv: str | Path = TRAIN_CSV,
    pipeline_path: str | Path = PIPELINE_ARTIFACT,
    metadata_path: str | Path = METADATA_ARTIFACT,
    predictions_csv: str | Path = PREDICTIONS_CSV,
    metrics_json: str | Path = METRICS_JSON,
    errors_csv: str | Path = ERRORS_CSV,
    threshold_override: float | None = None,
) -> dict:
    """Load saved artifacts, predict on validation.csv without retraining, and save outputs."""
    pipeline, metadata = load_artifacts(
        pipeline_path=pipeline_path,
        metadata_path=metadata_path,
    )
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(metadata["threshold"])
    )

    val_df = load_dataset(validation_csv, require_labels=True)
    val_texts, y_true, val_ids = split_columns(val_df)

    pred_labels, probas = predict_texts(val_texts, pipeline, threshold)
    y_pred = np.array([LABEL_TO_INT[lbl] for lbl in pred_labels], dtype=int)

    metrics = compute_classification_metrics(y_true, y_pred)

    # Identify shared threads with train.csv for Section 5 error analysis
    train_df = load_dataset(train_csv, require_labels=True)
    train_threads = {normalize_thread_subject(t) for t in train_df["text"].tolist()}
    val_threads = [normalize_thread_subject(t) for t in val_texts]
    is_shared_thread = [th != "" and th in train_threads for th in val_threads]

    error_types = []
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            error_types.append("OK")
        elif yp == 1 and yt == 0:
            error_types.append("FP")
        else:
            error_types.append("FN")

    pred_df = pd.DataFrame(
        {
            "message_id": val_ids,
            "true_label": val_df["label"].tolist(),
            "predicted_label": pred_labels,
            "spam_probability": np.round(probas, 6),
            "is_error": y_true != y_pred,
            "error_type": error_types,
            "shared_thread_with_train": is_shared_thread,
        }
    )

    err_df = pred_df[pred_df["is_error"]].copy()
    err_df["subject"] = [
        extract_subject(val_texts[idx]) for idx in err_df.index.tolist()
    ]
    err_df = err_df[
        [
            "message_id",
            "true_label",
            "predicted_label",
            "spam_probability",
            "error_type",
            "shared_thread_with_train",
            "subject",
        ]
    ]

    # Shared-thread vs non-shared-thread breakdown
    shared_mask = np.asarray(is_shared_thread, dtype=bool)
    thread_analysis = {
        "shared_thread_count": int(shared_mask.sum()),
        "shared_thread_errors": int((y_true[shared_mask] != y_pred[shared_mask]).sum())
        if shared_mask.any()
        else 0,
        "non_shared_thread_count": int((~shared_mask).sum()),
        "non_shared_thread_errors": int(
            (y_true[~shared_mask] != y_pred[~shared_mask]).sum()
        )
        if (~shared_mask).any()
        else 0,
    }

    # Diagnostic threshold table on validation (reported for analysis only)
    threshold_diagnostics = []
    for th in [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        yp_th = (probas >= th).astype(int)
        m_th = compute_classification_metrics(y_true, yp_th)
        threshold_diagnostics.append(
            {
                "threshold": th,
                "fp": m_th["confusion_matrix"]["fp"],
                "fn": m_th["confusion_matrix"]["fn"],
                "tp": m_th["confusion_matrix"]["tp"],
                "tn": m_th["confusion_matrix"]["tn"],
                "precision": round(m_th["precision"], 4),
                "recall": round(m_th["recall"], 4),
                "f1": round(m_th["f1"], 4),
            }
        )

    report = {
        "threshold": threshold,
        "metrics": metrics,
        "thread_analysis": thread_analysis,
        "threshold_diagnostics_validation": threshold_diagnostics,
        "model_metadata": metadata,
    }

    for out_path in (Path(predictions_csv), Path(metrics_json), Path(errors_csv)):
        out_path.parent.mkdir(parents=True, exist_ok=True)

    pred_df.to_csv(predictions_csv, index=False, encoding="utf-8")
    err_df.to_csv(errors_csv, index=False, encoding="utf-8")
    with Path(metrics_json).open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def _run_cv_variant(
    texts: list[str],
    y: np.ndarray,
    *,
    tfidf_params: dict | None = None,
    include_structural: bool = True,
    use_log_length: bool = False,
    max_train_char_length: int | None = None,
    threshold: float = 0.50,
    n_splits: int = 5,
) -> tuple[dict, np.ndarray]:
    """Run Stratified K-Fold CV strictly on train.csv and return OOF metrics + probas."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_probas = np.zeros(len(y), dtype=float)
    excluded_total = 0

    for train_idx, val_idx in skf.split(texts, y):
        if max_train_char_length is not None:
            kept_idx = [
                i for i in train_idx if len(texts[i]) <= max_train_char_length
            ]
            excluded_total += len(train_idx) - len(kept_idx)
            train_idx_eff = kept_idx
        else:
            train_idx_eff = train_idx

        X_tr = [texts[i] for i in train_idx_eff]
        y_tr = y[train_idx_eff]
        X_va = [texts[i] for i in val_idx]

        pipe = build_pipeline(
            tfidf_params=tfidf_params,
            include_structural=include_structural,
            use_log_length=use_log_length,
        )
        pipe.fit(X_tr, y_tr)
        oof_probas[val_idx] = pipe.predict_proba(X_va)[:, 1]

    y_pred = (oof_probas >= threshold).astype(int)
    metrics = compute_classification_metrics(y, y_pred)
    metrics["avg_excluded_per_fold"] = round(excluded_total / n_splits, 2)
    return metrics, oof_probas


def run_train_cv_experiments(
    *,
    train_csv: str | Path = TRAIN_CSV,
    output_json: str | Path = RESULTS_DIR / "experiments_cv.json",
) -> dict:
    """Run Section 5 hypotheses strictly via 5-fold Stratified CV on train.csv."""
    train_df = load_dataset(train_csv, require_labels=True)
    texts, y, _ = split_columns(train_df)

    variants = [
        ("baseline_mindf2_minmax", {"min_df": 2}, True, False, None),
        ("mindf1_minmax", {"min_df": 1}, True, False, None),
        ("mindf3_minmax", {"min_df": 3}, True, False, None),
        ("ablation_tfidf_only_mindf2", {"min_df": 2}, False, False, None),
        ("log_length_mindf2_minmax", {"min_df": 2}, True, True, None),
        ("exclude_outliers_gt15k_mindf2", {"min_df": 2}, True, False, 15000),
    ]

    variant_results: dict[str, dict] = {}
    baseline_oof: np.ndarray | None = None

    for name, tfidf_p, inc_struct, log_len, max_len in variants:
        metrics, oof_probas = _run_cv_variant(
            texts,
            y,
            tfidf_params=tfidf_p,
            include_structural=inc_struct,
            use_log_length=log_len,
            max_train_char_length=max_len,
        )
        variant_results[name] = metrics
        if name == "baseline_mindf2_minmax":
            baseline_oof = oof_probas

    assert baseline_oof is not None
    oof_thresholds = []
    for th in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        yp = (baseline_oof >= th).astype(int)
        m = compute_classification_metrics(y, yp)
        oof_thresholds.append(
            {
                "threshold": th,
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
                "tp": m["confusion_matrix"]["tp"],
                "tn": m["confusion_matrix"]["tn"],
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
            }
        )

    summary = {
        "cv_folds": 5,
        "train_rows": int(len(y)),
        "variants": variant_results,
        "baseline_oof_threshold_sweep": oof_thresholds,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved spam classifier on validation.csv."
    )
    parser.add_argument("--validation-csv", type=Path, default=VALIDATION_CSV)
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--run-cv-experiments",
        action="store_true",
        help="Also run 5-fold CV experiments strictly on train.csv.",
    )
    args = parser.parse_args()

    report = evaluate_saved_model(
        validation_csv=args.validation_csv,
        train_csv=args.train_csv,
        pipeline_path=args.artifacts_dir / PIPELINE_ARTIFACT.name,
        metadata_path=args.artifacts_dir / METADATA_ARTIFACT.name,
        predictions_csv=args.results_dir / PREDICTIONS_CSV.name,
        metrics_json=args.results_dir / METRICS_JSON.name,
        errors_csv=args.results_dir / ERRORS_CSV.name,
        threshold_override=args.threshold,
    )
    m = report["metrics"]
    cm = m["confusion_matrix"]
    print(
        f"Validation (threshold={report['threshold']}): "
        f"TP={cm['tp']} TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} | "
        f"Precision={m['precision']:.4f} Recall={m['recall']:.4f} F1={m['f1']:.4f}"
    )

    if args.run_cv_experiments:
        exp = run_train_cv_experiments(
            train_csv=args.train_csv,
            output_json=args.results_dir / "experiments_cv.json",
        )
        print("Saved train-only CV experiments to", args.results_dir / "experiments_cv.json")
        for name, vm in exp["variants"].items():
            vcm = vm["confusion_matrix"]
            print(
                f"  CV {name}: TP={vcm['tp']} FP={vcm['fp']} FN={vcm['fn']} "
                f"P={vm['precision']:.4f} R={vm['recall']:.4f} F1={vm['f1']:.4f}"
            )


if __name__ == "__main__":
    main()
