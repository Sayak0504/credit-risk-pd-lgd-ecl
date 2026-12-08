"""Expected Credit Loss and macro stress testing.

ECL_i = PD_i x LGD_i x EAD_i   (12-month horizon)

Both PD and LGD models take the macro variables as inputs, so a scenario is applied by
overwriting gdp_growth / unemployment / policy_rate for every loan and re-scoring.
"""
import pandas as pd

from src.config import EAD_COL, MACRO, SCENARIOS
from src.lgd_model import predict_lgd
from src.pd_model import FEATURES


def score_portfolio(df, pd_model, platt, lgd_model):
    out = df[["loan_id", EAD_COL]].copy()
    out["pd"] = platt.transform(pd_model.predict_proba(df[FEATURES])[:, 1])
    out["lgd"] = predict_lgd(lgd_model, df)
    out["ecl"] = out["pd"] * out["lgd"] * out[EAD_COL]
    return out


def stress_test(df, pd_model, platt, lgd_model):
    rows = []
    for name, sc in SCENARIOS.items():
        shocked = df.copy()
        for v in MACRO:
            shocked[v] = sc[v]
        s = score_portfolio(shocked, pd_model, platt, lgd_model)
        ead = s[EAD_COL].sum()
        rows.append({
            "scenario": name, **{v: sc[v] for v in MACRO}, "weight": sc["weight"],
            "mean_pd": s["pd"].mean(),
            "ead_weighted_lgd": (s["lgd"] * s[EAD_COL]).sum() / ead,
            "ecl": s["ecl"].sum(),
            "ecl_pct_ead": s["ecl"].sum() / ead,
        })
    res = pd.DataFrame(rows)
    base = res.loc[res.scenario == "Baseline", "ecl"].iloc[0]
    res["ecl_vs_baseline"] = res["ecl"] / base - 1
    weighted = (res["ecl"] * res["weight"]).sum()
    return res, weighted
