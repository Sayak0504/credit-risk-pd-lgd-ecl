"""Loading, cleaning and chronological splitting."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import DATA_PATH, DATE_COL, TRAIN_END, VAL_END


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["orig_month"] = df[DATE_COL].str[:7]
    df["loan_amount"] = np.log1p(df["loan_amount"])                         # heavy right tail
    df["interest_coverage"] = np.log(df["interest_coverage"].clip(lower=0.05))
    return df


def chrono_split(df: pd.DataFrame):
    """Out-of-time split: train <= TRAIN_END < val <= VAL_END < test.
    No random shuffling, so the test set mimics deploying the model on future loans."""
    m = df["orig_month"]
    train = df[m <= TRAIN_END]
    val = df[(m > TRAIN_END) & (m <= VAL_END)]
    test = df[m > VAL_END]
    return train.copy(), val.copy(), test.copy()


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its [lo, hi] training quantiles (limits outlier leverage in LR)."""

    def __init__(self, lo=0.01, hi=0.99):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lo, axis=0)
        self.hi_ = np.nanquantile(X, self.hi, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
