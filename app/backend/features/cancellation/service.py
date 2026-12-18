"""Adapter for the frozen cancellation classifier; swap the model here without touching the UI."""

import json
import threading

import pandas as pd

from src.inference.predict_cancellation import ClassificationPredictor

from ...core.errors import ArtifactUnavailable
from ...core.paths import ROOT

HINT = "python main.py classification register (after python main.py classification baseline, tune-rf, freeze and final-test)"
RESULTS = ROOT / "results/classification"
OUTPUTS = ROOT / "outputs/classification"  # optional local extras

_lock = threading.Lock()
_predictor: ClassificationPredictor | None = None


def _load() -> ClassificationPredictor:
    global _predictor
    with _lock:
        if _predictor is None:
            try:
                _predictor = ClassificationPredictor(ROOT)
            except (FileNotFoundError, ValueError) as error:
                raise ArtifactUnavailable(f"The cancellation model is not ready: {error}", HINT) from error
        return _predictor


def reset() -> None:
    global _predictor
    with _lock:
        _predictor = None


def model_info() -> dict:
    final_path, table_path = RESULTS / "final_test_metrics.json", RESULTS / "comparison.csv"
    if not final_path.exists() or not table_path.exists():
        return {"available": False}

    final = json.loads(final_path.read_text(encoding="utf-8"))
    table = pd.read_csv(table_path)
    row = table[(table.model == final["selected_model"]) & (table.configuration == final["selected_stage"])].iloc[0]
    test = next((r for r in final["results"] if r["model"] == row.model and r["stage"] == row.configuration), None)

    importance_path = OUTPUTS / "rf_permutation_importance.csv"
    importance = (
        pd.read_csv(importance_path).head(8).rename(columns={"mean_importance": "importance"}).to_dict(orient="records")
        if importance_path.exists()
        else []
    )

    return {
        "available": True,
        "name": {"rf": "Random Forest", "gnb": "Gaussian Naive Bayes", "logistic": "Logistic Regression"}.get(row.model, row.model),
        "stage": row.configuration,
        "criterion": "Highest mean grouped CV F1, validation F1 as tie-breaker",
        "threshold": final["selected_threshold"],
        "cv_f1": float(row.cv_f1),
        "validation": {"f1": float(row.validation_f1), "roc_auc": float(row.validation_roc_auc)},
        "test": {key: test[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")} if test else None,
        "importance": importance,
    }


def predict(clean: dict) -> dict:
    result = _load().predict(clean)
    probability = result["cancellation_probability"]
    return {
        "canceled": bool(result["predicted_class"]),
        "label": result["predicted_label"],
        "probability": probability,
        "threshold": result["threshold"],
    }
