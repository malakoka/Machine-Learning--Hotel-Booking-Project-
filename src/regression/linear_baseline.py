from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from .catboost_baseline import ROOT, load_partition, target
from ..features.booking_features import booking_inputs
from ..preprocessing.pipeline import make_preprocessor


def load_training_data(root=ROOT):
    """Return the team's input columns, ADR values, and aligned training groups."""
    root = Path(root)
    records, _ = load_partition(root, "train")
    assignments = pd.read_csv(
        root / "artifacts/split/assignments.csv",
        usecols=["source_row_id", "group_id"],
        dtype={"group_id": "string"},
    ).set_index("source_row_id")
    row_ids = pd.to_numeric(records["source_row_id"], errors="raise")
    groups = row_ids.map(assignments["group_id"]).rename("group_id")
    if groups.isna().any():
        raise ValueError("Every training booking must have a shared group ID.")

    x_train = booking_inputs(records)
    y_train = pd.Series(target(records), index=records.index, name="ADR")
    return x_train, y_train, groups


def build_pipeline():
    """Build an unfitted ordinary least squares baseline with shared preprocessing."""
    return Pipeline([
        ("preprocessing", make_preprocessor("regression", scaled=True)),
        ("model", LinearRegression()),
    ])


def inspect_training_data(root=ROOT):
    """Show the training inputs and target before model development."""
    x_train, y_train, groups = load_training_data(root)

    pipeline = build_pipeline()
    print(f"Training bookings: {len(x_train):,} in {groups.nunique():,} groups")
    print(f"Raw input columns ({x_train.shape[1]}): {', '.join(x_train.columns)}")
    print(f"Training ADR min/median/max: {y_train.min():,.2f} / "
          f"{y_train.median():,.2f} / {y_train.max():,.2f}")
    print(f"Training bookings with ADR = 0: {y_train.eq(0).sum():,}")
    steps = " -> ".join(pipeline.named_steps)
    print(f"Unfitted {type(pipeline.named_steps['model']).__name__} pipeline: {steps}")
