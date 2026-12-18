"""Cloneable raw-record preprocessing that can be fitted inside every CV fold."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ..features.booking_features import (
    BASE_NUMERIC, BINARY, CATEGORICAL, CLUSTER_BINARY, CLUSTER_CATEGORICAL,
    CLUSTER_CYCLIC, CLUSTER_LOG, CLUSTER_NUMERIC, CYCLIC, LOG, BookingFeatures,
)


def numeric_pipeline(scale, log=False):
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if log:
        steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def make_preprocessor(task="classification", scaled=True):
    if task == "clustering":
        log_cols, plain = CLUSTER_LOG, CLUSTER_NUMERIC
        binary, cyclic, categories = CLUSTER_BINARY, CLUSTER_CYCLIC, CLUSTER_CATEGORICAL
    else:
        log_cols = LOG if scaled else []
        plain = [c for c in BASE_NUMERIC if c not in log_cols]
        binary, cyclic, categories = BINARY, CYCLIC, CATEGORICAL
    transforms = [("plain", numeric_pipeline(scaled), plain)]
    if log_cols:
        transforms.append(("log", numeric_pipeline(scaled, log=True), log_cols))
    transforms += [
        ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), binary),
        ("cyclic", "passthrough", cyclic),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=25,
                                      sparse_output=True)),
        ]), categories),
    ]
    return Pipeline([
        ("features", BookingFeatures(task=task)),
        ("columns", ColumnTransformer(transforms, sparse_threshold=1.0,
                                       verbose_feature_names_out=False)),
    ])
