from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "loans.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
SEED = 42

# ---- chronological (out-of-time) split by origination year ----
TRAIN_END = "2020-12"   # train: 2015-2020
VAL_END = "2021-12"     # validation (tuning + Platt calibration): 2021
                        # test (out-of-time): 2022-2023

TARGET_PD = "default_12m"
TARGET_LGD = "lgd"
EAD_COL = "ead"
DATE_COL = "origination_date"

NUMERIC = [
    "log_revenue", "years_in_business", "leverage", "interest_coverage",
    "current_ratio", "roa", "n_past_delinq", "loan_amount", "term_months",
    "rating_grade", "spread_bps", "gdp_growth", "unemployment", "policy_rate",
]
CATEGORICAL = ["industry", "region", "collateral_type", "seniority"]

LGD_NUMERIC = [
    "log_revenue", "leverage", "loan_amount", "term_months", "ltv",
    "rating_grade", "gdp_growth", "unemployment", "policy_rate",
]
LGD_CATEGORICAL = ["industry", "collateral_type", "seniority"]

MACRO = ["gdp_growth", "unemployment", "policy_rate"]

# ---- 6 macro stress scenarios (12m-average GDP growth %, unemployment %, policy rate %) ----
SCENARIOS = {
    "Upside":             {"gdp_growth": 3.5,  "unemployment": 4.8, "policy_rate": 3.5, "weight": 0.10},
    "Baseline":           {"gdp_growth": 2.4,  "unemployment": 5.5, "policy_rate": 4.0, "weight": 0.40},
    "Mild downturn":      {"gdp_growth": 1.0,  "unemployment": 6.5, "policy_rate": 4.5, "weight": 0.20},
    "Moderate recession": {"gdp_growth": -1.0, "unemployment": 7.5, "policy_rate": 3.0, "weight": 0.15},
    "Stagflation":        {"gdp_growth": -0.5, "unemployment": 7.5, "policy_rate": 7.0, "weight": 0.10},
    "Severe recession":   {"gdp_growth": -4.0, "unemployment": 9.5, "policy_rate": 1.5, "weight": 0.05},
}
