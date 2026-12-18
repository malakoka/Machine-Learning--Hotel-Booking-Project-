"""Regression results: committed summaries in results/regression, local study runs in outputs/regression/<run>."""

import json

import pandas as pd

from .config import load_config
from .paths import ROOT

NAMES = {"linear_regression": "Linear Regression", "catboost": "CatBoost", "random_forest": "Random Forest", "knn": "K-Nearest Neighbors"}

# From docs/regression.md: deployment is the candidate with the lowest mean grouped training-CV RMSE.
CRITERION = "Lowest mean grouped training CV RMSE among baseline and tuned models"
CV = "GroupKFold(5, shuffle=True, random_state=42)"
FIXED_FAMILIES = {"linear_regression", "catboost", "knn"}


def settings() -> dict:
    """`runs` are searched in order for fitted pipelines and search tables."""
    return {"runs": ["study"], **load_config().get("regression", {})}


def committed():
    return ROOT / "results/regression"


def run_dirs():
    return [ROOT / "outputs/regression" / run for run in settings()["runs"]]


def search_path(filename: str):
    """A local search table from the first run that has it, or None."""
    return next((d / filename for d in run_dirs() if (d / filename).exists()), None)


def comparison() -> pd.DataFrame | None:
    """Committed study table plus the supplementary KNN rows, one row per configuration."""
    main = committed() / "comparison.csv"
    if not main.exists():
        return None
    table = pd.read_csv(main)
    knn = committed() / "knn_comparison.csv"
    if knn.exists():
        table = pd.concat([table, pd.read_csv(knn)], ignore_index=True)
    return table


def selection() -> dict | None:
    path = committed() / "final_test_metrics.json"
    table = comparison()
    if not path.exists() or table is None:
        return None
    third = [m for m in table.model.unique() if m not in FIXED_FAMILIES]
    return {
        "selected": json.loads(path.read_text(encoding="utf-8"))["selected"],
        "selection_metric": CRITERION,
        "cv": CV,
        "third_model": third[0] if third else None,
    }
