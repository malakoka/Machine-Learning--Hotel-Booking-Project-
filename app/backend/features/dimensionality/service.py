"""Adapter for the PCA/LDA experiment: committed tables and figures, with optional local integrity checks."""

import json

import pandas as pd

from ...core.paths import ROOT

FOLDER = ROOT / "results/pca_lda"
LOCAL = ROOT / "outputs/pca_lda/summary.json"
SPLIT = ROOT / "artifacts/split/metadata.json"
TARGET_VARIANCE = 0.95
CV = "StratifiedGroupKFold(5, shuffle, 42)"
FIGURES = {
    "pca_variance.png": "PCA explained variance",
    "lda_projection.png": "LDA projection",
    "confusion_matrices.png": "Confusion matrices",
}


def summary() -> dict:
    comparison_path, spectrum_path = FOLDER / "comparison.csv", FOLDER / "explained_variance.csv"
    if not comparison_path.exists() or not spectrum_path.exists():
        return {"available": False, "reason": "results/pca_lda not found."}

    spectrum = pd.read_csv(spectrum_path)
    comparison = pd.read_csv(comparison_path)
    kept = spectrum[spectrum.cumulative_explained_variance >= TARGET_VARIANCE].iloc[0]
    local = json.loads(LOCAL.read_text(encoding="utf-8")) if LOCAL.exists() else {}
    rows = json.loads(SPLIT.read_text(encoding="utf-8"))["rows"] if SPLIT.exists() else {}

    runs = [
        {
            "model": row.model,
            "features": row.features,
            "inputs": int(row.classifier_inputs),
            "cv_f1": row.cv_f1_mean,
            "cv_f1_std": row.cv_f1_std,
            "cv_roc_auc": row.cv_roc_auc_mean,
            "val_f1": row.val_f1,
            "val_roc_auc": row.val_roc_auc,
        }
        for row in comparison.itertuples()
    ]

    return {
        "available": True,
        "train_rows": rows.get("train", 0),
        "validation_rows": rows.get("validation", 0),
        "cv": local.get("cv", CV),
        "pca": {
            "encoded_features": len(spectrum),
            "components": int(kept.component),
            "explained_variance": float(kept.cumulative_explained_variance),
        },
        "spectrum": [
            {"component": int(r.component), "variance": r.explained_variance_ratio, "cumulative": r.cumulative_explained_variance}
            for r in spectrum.itertuples()
        ],
        "runs": runs,
        "checks": local.get("checks_passed", []),
        "figures": [{"name": n, "label": label} for n, label in FIGURES.items() if (FOLDER / n).exists()],
    }


def figure_path(name: str):
    return FOLDER / name if name in FIGURES and (FOLDER / name).exists() else None
