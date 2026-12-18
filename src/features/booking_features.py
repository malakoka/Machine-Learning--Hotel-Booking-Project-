"""Booking-time input fields, leakage exclusions, and deterministic features."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ..data.h2_dataset import MONTHS, arrival_dates

BASE_NUMERIC = ["LeadTime", "ArrivalDateYear", "StaysInWeekendNights", "StaysInWeekNights",
                "Adults", "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled"]
BINARY = ["IsRepeatedGuest", "HasCompany", "ChildrenMissing"]
CYCLIC = ["ArrivalMonthSin", "ArrivalMonthCos", "ArrivalWeekdaySin", "ArrivalWeekdayCos"]
CATEGORICAL = ["Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "Agent", "CustomerType"]
LOG = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "PreviousCancellations", "PreviousBookingsNotCanceled"]
CLUSTER_LOG = ["LeadTime", "TotalNights"]
CLUSTER_NUMERIC = ["Adults", "Children", "Babies"]
CLUSTER_BINARY = ["IsRepeatedGuest", "HasCompany", "ChildrenMissing"]
CLUSTER_CATEGORICAL = ["Meal", "MarketSegment", "CustomerType", "ReservedRoomType"]
CLUSTER_CYCLIC = ["ArrivalMonthSin", "ArrivalMonthCos"]

RAW_INPUTS = ["LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth",
              "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
              "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
              "Company"] + CATEGORICAL

EXCLUSIONS = {
    "IsCanceled": "Classification target; excluded from all task inputs and cluster selection.",
    "ADR": "Regression target; excluded from both supervised inputs and outcome-free clustering.",
    "ReservationStatus": "Final outcome directly reveals cancellation.",
    "ReservationStatusDate": "Final-outcome timing; not an early booking input.",
    "AssignedRoomType": "Operational assignment can change after reservation; omitted conservatively.",
    "BookingChanges": "Cumulative later amendments are not known at booking creation.",
    "DepositType": "Payment-derived category can incorporate later payments and stay cost; omitted.",
    "DaysInWaitingList": "Eventual waiting duration is unavailable at initial booking request.",
    "RequiredCarParkingSpaces": "Requests can change; CSV does not establish a creation-time value.",
    "TotalOfSpecialRequests": "Request count can change; CSV does not establish a creation-time value.",
    "Country": "Retained for EDA, omitted from conservative early inputs: article warns nationality may be learned at check-in.",
    "ArrivalDateWeekNumber": "Redundant calendar encoding; use cyclic month/weekday and year.",
}


class BookingFeatures(BaseEstimator, TransformerMixin):
    """Deterministic feature creation; all learned operations occur downstream."""
    def __init__(self, task="classification"):
        self.task = task

    def fit(self, X, y=None):
        self.transform(X)
        self.n_features_in_ = len(X.columns)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Pass booking records as a pandas DataFrame with original column names.")
        missing = sorted(set(RAW_INPUTS) - set(X.columns))
        if missing:
            raise ValueError(f"Missing booking input columns: {missing}")
        # Whitelist first: targets/final outcomes are never consulted during transform.
        data = X[RAW_INPUTS].copy()
        numeric_sources = BASE_NUMERIC + ["IsRepeatedGuest", "ArrivalDateDayOfMonth"]
        for col in numeric_sources:
            tokens = data[col].astype("string").str.strip().replace({"": pd.NA, "NA": pd.NA, "NULL": pd.NA})
            data[col] = pd.to_numeric(tokens, errors="raise").astype(float)
        for col in CATEGORICAL + ["ArrivalDateMonth", "Company"]:
            data[col] = data[col].astype("string").str.strip()
            data[col] = data[col].replace({"": pd.NA, "NA": pd.NA})
        data["Agent"] = data["Agent"].replace({"NULL": "NoAgent"})
        data["Company"] = data["Company"].replace({"NULL": "NoCompany"})
        for col in CATEGORICAL + ["ArrivalDateMonth", "Company"]:
            data[col] = data[col].astype(object).where(data[col].notna(), np.nan)
        dates = arrival_dates(data)
        if dates.isna().any():
            raise ValueError("New bookings must contain a valid arrival date.")
        if (data[BASE_NUMERIC].lt(0).any().any()
                or not data["IsRepeatedGuest"].isin([0, 1]).all()):
            raise ValueError("Negative quantities or invalid repeated-guest indicator in inputs.")
        quantities = data[BASE_NUMERIC]
        if (np.isinf(quantities.to_numpy(dtype=float)).any()
                or (quantities.notna() & quantities.mod(1).ne(0)).any().any()):
            raise ValueError("Booking counts and year must be finite whole numbers when present.")
        data["HasCompany"] = np.where(data["Company"].isna(), np.nan,
                                      data["Company"].ne("NoCompany").astype(float))
        data["ChildrenMissing"] = data["Children"].isna().astype(float)
        month = dates.dt.month
        weekday = dates.dt.day_of_week
        data["ArrivalMonthSin"] = np.sin(2 * np.pi * (month - 1) / 12)
        data["ArrivalMonthCos"] = np.cos(2 * np.pi * (month - 1) / 12)
        data["ArrivalWeekdaySin"] = np.sin(2 * np.pi * weekday / 7)
        data["ArrivalWeekdayCos"] = np.cos(2 * np.pi * weekday / 7)
        data["TotalNights"] = data["StaysInWeekendNights"] + data["StaysInWeekNights"]
        if self.task == "clustering":
            columns = CLUSTER_LOG + CLUSTER_NUMERIC + CLUSTER_BINARY + CLUSTER_CYCLIC + CLUSTER_CATEGORICAL
        else:
            columns = BASE_NUMERIC + BINARY + CYCLIC + CATEGORICAL
        return data[columns]

    def get_feature_names_out(self, input_features=None):
        if self.task == "clustering":
            columns = CLUSTER_LOG + CLUSTER_NUMERIC + CLUSTER_BINARY + CLUSTER_CYCLIC + CLUSTER_CATEGORICAL
        else:
            columns = BASE_NUMERIC + BINARY + CYCLIC + CATEGORICAL
        return np.asarray(columns, dtype=object)


def booking_inputs(records: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw columns and return them in the model's input order."""
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Booking records must be a pandas DataFrame.")
    if not records.columns.is_unique:
        raise ValueError("Booking column names must be unique.")
    missing = [field for field in RAW_INPUTS if field not in records]
    if missing:
        raise ValueError(f"Missing booking columns: {', '.join(missing)}")
    if records.empty:
        raise ValueError("Provide at least one booking.")
    return records.loc[:, RAW_INPUTS]
