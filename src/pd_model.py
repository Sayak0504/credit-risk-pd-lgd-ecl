"""PD models: Logistic Regression champion, HistGradientBoosting challenger, Platt calibration."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import CATEGORICAL, NUMERIC, SEED, TARGET_PD
from src.data import Winsorizer

FEATURES = NUMERIC + CATEGORICAL


# ---------------------------------------------------------------- champion
def build_logreg(C=1.0):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("winsor", Winsorizer(0.01, 0.99)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
    ])
    # class_weight="balanced" up-weights the ~5% defaulters so the optimiser focuses on ranking them;
    # the side effect is inflated PDs, which Platt scaling fixes afterwards.
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    return Pipeline([("pre", pre), ("lr", lr)])


def fit_logreg(train, val):
    """Tune L2 strength C on the out-of-time validation AUC."""
    best = None
    for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        m = build_logreg(C).fit(train[FEATURES], train[TARGET_PD])
        auc = roc_auc_score(val[TARGET_PD], m.predict_proba(val[FEATURES])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, m)
    return best[2], {"C": best[1], "val_auc": best[0]}


def logreg_coefficients(model):
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = model.named_steps["lr"].coef_[0]
    return (pd.DataFrame({"feature": names, "coef": coefs})
            .assign(abs_coef=lambda d: d.coef.abs())
            .sort_values("abs_coef", ascending=False)
            .drop(columns="abs_coef"))


# ---------------------------------------------------------------- challenger
def build_gbm(**kw):
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),  # HGB handles NaN natively
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
    ])
    cat_idx = list(range(len(NUMERIC), len(NUMERIC) + len(CATEGORICAL)))
    gbm = HistGradientBoostingClassifier(categorical_features=cat_idx, random_state=SEED,
                                         early_stopping=False, **kw)
    return Pipeline([("pre", pre), ("gbm", gbm)])


def fit_gbm(train, val):
    grid = [
        dict(learning_rate=lr, max_depth=d, max_iter=it, min_samples_leaf=50, l2_regularization=1.0)
        for lr in [0.03, 0.1] for d in [3, 5] for it in [150, 300]
    ]
    best = None
    for params in grid:
        m = build_gbm(**params).fit(train[FEATURES], train[TARGET_PD])
        auc = roc_auc_score(val[TARGET_PD], m.predict_proba(val[FEATURES])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, params, m)
    return best[2], {"params": best[1], "val_auc": best[0]}


# ---------------------------------------------------------------- calibration
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattScaler:
    """Fit PD_cal = sigmoid(a * logit(PD_raw) + b) on a held-out (validation) sample.

    The map is strictly increasing (a > 0), so the ranking of loans - and therefore
    AUC, Gini and KS - is mathematically unchanged; only the PD levels move."""

    def fit(self, p_raw, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw), y)
        self.a_, self.b_ = float(self.lr_.coef_[0, 0]), float(self.lr_.intercept_[0])
        assert self.a_ > 0, "Platt slope must be positive to preserve ranking"
        return self

    def transform(self, p_raw):
        return self.lr_.predict_proba(_logit(p_raw))[:, 1]
