"""LGD model on defaulted loans: HistGradientBoostingRegressor vs mean baseline."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.config import LGD_CATEGORICAL, LGD_NUMERIC, SEED, TARGET_LGD

LGD_FEATURES = LGD_NUMERIC + LGD_CATEGORICAL


def build_lgd(**kw):
    pre = ColumnTransformer([
        ("num", "passthrough", LGD_NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), LGD_CATEGORICAL),
    ])
    cat_idx = list(range(len(LGD_NUMERIC), len(LGD_FEATURES)))
    reg = HistGradientBoostingRegressor(categorical_features=cat_idx,
                                        random_state=SEED, early_stopping=False, **kw)
    return Pipeline([("pre", pre), ("reg", reg)])


def fit_lgd(dev):
    """Tune with 5-fold CV (MAE) on the development defaults (train+val periods)."""
    X, y = dev[LGD_FEATURES], dev[TARGET_LGD]
    cv = KFold(5, shuffle=True, random_state=SEED)
    best = None
    for lr in [0.03, 0.1]:
        for d in [3, 4]:
            for it in [200, 400]:
                params = dict(learning_rate=lr, max_depth=d, max_iter=it, min_samples_leaf=30)
                mae = -cross_val_score(build_lgd(**params), X, y, cv=cv,
                                       scoring="neg_mean_absolute_error").mean()
                if best is None or mae < best[0]:
                    best = (mae, params)
    model = build_lgd(**best[1]).fit(X, y)
    return model, {"params": best[1], "cv_mae": best[0]}


def predict_lgd(model, df):
    return np.clip(model.predict(df[LGD_FEATURES]), 0.0, 1.0)


def lgd_report(y, pred, baseline_value):
    return {
        "mae_model": mean_absolute_error(y, pred),
        "mae_mean_baseline": mean_absolute_error(y, np.full_like(y, baseline_value, dtype=float)),
        "r2": r2_score(y, pred),
        "n_defaults": int(len(y)),
    }
