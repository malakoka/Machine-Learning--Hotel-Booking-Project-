"""Load a saved regression pipeline and predict booking ADR."""

from collections.abc import Mapping

import pandas as pd

from ..features.booking_features import booking_inputs
from ..regression.catboost_baseline import ROOT, read_records


class RegressionPredictor:
    """Load a verified regression pipeline once for repeated ADR predictions."""

    def __init__(self, root=ROOT, name="study", model=None):
        from ..regression.compare_adr_models import load_pipeline, read_selection

        _, artifacts, selection = read_selection(root, name)
        self.model_id = model or selection["selected"]
        models = {row["id"]: row for row in selection["models"]}
        if self.model_id.startswith("knn__"):
            from ..regression.knn_study import read_knn_selection

            _, artifacts, supplemental = read_knn_selection(root, name)
            models = {row["id"]: row for row in supplemental["models"]}
        if self.model_id not in models:
            raise ValueError(f"Unknown saved model {self.model_id!r}. Available: {', '.join(models)}")
        self._pipeline = load_pipeline(artifacts, models[self.model_id])

    def predict(self, bookings: Mapping[str, object] | pd.DataFrame) -> pd.DataFrame:
        """Accept a booking mapping or DataFrame and return one ADR per row."""
        records = pd.DataFrame([dict(bookings)]) if isinstance(bookings, Mapping) else bookings
        inputs = booking_inputs(records)
        predictions = self._pipeline.predict(inputs)
        result = pd.DataFrame({"predicted_ADR": predictions}, index=inputs.index)
        if "source_row_id" in records:
            result.insert(0, "source_row_id", records["source_row_id"])
        return result


def predict_bookings(path, root=ROOT, name="study", model=None):
    """Read a booking CSV and predict with the requested saved pipeline."""
    records = read_records(path)
    return RegressionPredictor(root=root, name=name, model=model).predict(records)
