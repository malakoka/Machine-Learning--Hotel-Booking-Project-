"""Adapter for the final ADR study, built on the project's RegressionPredictor.

The model list and scores come from the committed results; a model is served from the first
configured run that holds its fitted pipeline (created by `python main.py regression train`).
"""

import ast
import json
import threading
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor, Pool

from src.features.booking_features import CATEGORICAL
from src.inference.predict_adr import RegressionPredictor

from ...core import regression_reports as reports
from ...core.errors import ArtifactUnavailable
from ...core.paths import ROOT

HINT = "python main.py regression train"

# Engineered inputs are folded back into the fields a person actually types.
FRIENDLY = {
    "ArrivalMonthSin": "Arrival month",
    "ArrivalMonthCos": "Arrival month",
    "ArrivalWeekdaySin": "Arrival weekday",
    "ArrivalWeekdayCos": "Arrival weekday",
    "HasCompany": "Company",
    "ChildrenMissing": "Children",
}

_lock = threading.Lock()
_predictors: dict[str, RegressionPredictor] = {}


def reset() -> None:
    with _lock:
        _predictors.clear()


def _locate(model_id: str) -> str | None:
    """First configured run whose saved selection lists this model and whose pipeline file exists."""
    for run in reports.settings()["runs"]:
        for selection_path, artifacts in (
            (ROOT / "outputs/regression" / run / "selection.json", ROOT / "artifacts/regression" / run),
            (ROOT / "outputs/regression" / run / "knn/selection.json", ROOT / "artifacts/regression" / run / "knn"),
        ):
            if not selection_path.exists():
                continue
            rows = {m["id"]: m for m in json.loads(selection_path.read_text(encoding="utf-8"))["models"]}
            if model_id in rows and (Path(artifacts) / rows[model_id]["file"]).is_file():
                return run
    return None


def _frozen_rows() -> dict[str, dict]:
    table = reports.comparison()
    return {} if table is None else {row["id"]: row for row in table.to_dict("records")}


def _label(model: str, stage: str) -> str:
    return f"{reports.NAMES.get(model, model)} ({stage})"


def models() -> dict:
    study = reports.selection()
    if study is None:
        raise ArtifactUnavailable("The regression results (results/regression) are missing.", "git checkout main -- results/regression")

    items = []
    for known in _frozen_rows().values():
        items.append({
            "id": known["id"],
            "label": _label(known["model"], known["stage"]),
            "model": known["model"],
            "stage": known["stage"],
            "deployed": known["id"] == study["selected"],
            "available": _locate(known["id"]) is not None,
            "cv_rmse": known["cv_RMSE"],
            "validation_rmse": known["validation_RMSE"],
        })

    ready = [item["id"] for item in items if item["available"]]
    if not ready:
        raise ArtifactUnavailable("No fitted ADR model is available on this machine.", HINT)
    return {"default": study["selected"] if study["selected"] in ready else ready[0], "models": items}


def model_info(model_id: str | None = None) -> dict:
    study = reports.selection()
    choice = model_id or models()["default"]
    known = _frozen_rows().get(choice)
    if known is None:
        raise ValueError(f"Unknown model {choice!r}")

    changes = known.get("changes")
    test = {k: known.get(f"test_{k}") for k in ("MAE", "RMSE", "R2")}
    return {
        "id": choice,
        "name": reports.NAMES.get(known["model"], known["model"]),
        "stage": known["stage"],
        "deployed": choice == study["selected"],
        "changes": _literal(changes),
        "cv": {k: known[f"cv_{k}"] for k in ("MAE", "RMSE", "R2")},
        "validation": {k: known[f"validation_{k}"] for k in ("MAE", "RMSE", "R2")},
        "test": test if test["RMSE"] == test["RMSE"] else None,
        "criterion": study["selection_metric"],
    }


def _literal(text) -> dict:
    return ast.literal_eval(text) if isinstance(text, str) and text.strip().startswith("{") else {}


def _predictor(model_id: str) -> RegressionPredictor:
    if model_id not in _frozen_rows():
        raise ValueError(f"Unknown model {model_id!r}")
    with _lock:
        if model_id not in _predictors:
            run = _locate(model_id)
            if run is None:
                raise ArtifactUnavailable(f"Saved model {model_id} is not available on this machine.", HINT)
            _predictors[model_id] = RegressionPredictor(root=ROOT, name=run, model=model_id)
        return _predictors[model_id]


def predict(clean: dict, model_id: str | None = None) -> dict:
    choice = model_id or models()["default"]
    predictor = _predictor(choice)
    frame = pd.DataFrame([clean]).astype("string")
    value = float(predictor.predict(frame)["predicted_ADR"].iat[0])

    result = {"model": choice, "adr": max(value, 0.0), "raw": value, "clipped": value < 0,
              "base_value": None, "contributions": []}

    # The predictor keeps its fitted pipeline privately; SHAP needs the CatBoost step inside it.
    pipeline = getattr(predictor, "_pipeline", None)
    estimator = pipeline.named_steps.get("model") if pipeline is not None else None
    if isinstance(estimator, CatBoostRegressor):
        engineered = pipeline.named_steps["features"].transform(frame)
        shap = estimator.get_feature_importance(Pool(engineered, cat_features=CATEGORICAL), type="ShapValues")[0]
        merged: dict[str, float] = {}
        for name, amount in zip(engineered.columns, shap[:-1]):
            label = FRIENDLY.get(name, name)
            merged[label] = merged.get(label, 0.0) + float(amount)
        top = sorted(merged.items(), key=lambda item: abs(item[1]), reverse=True)[:8]
        result["base_value"] = float(shap[-1])
        result["contributions"] = [{"feature": name, "impact": amount} for name, amount in top]
    return result
