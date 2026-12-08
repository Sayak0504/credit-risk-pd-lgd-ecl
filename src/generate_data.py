"""
Synthetic corporate loan portfolio generator.

Creates a realistic 50,000-loan corporate portfolio (2015-2023 originations) with:
  * borrower financials (leverage, coverage, liquidity, profitability, size, age)
  * facility terms (amount, term, spread, collateral, seniority, LTV)
  * an internal rating grade (noisy view of true risk)
  * macro conditions over each loan's 12-month outcome window
  * a 12-month default flag, a given EAD, and realised LGD for defaulted loans

Replace this file's output (data/loans.csv) with your real thesis dataset;
the rest of the pipeline only relies on the column names in src/config.py.
"""
import numpy as np
import pandas as pd

from src.config import DATA_PATH, SEED

N_LOANS = 50_000

INDUSTRIES = {  # name: (share, PD shift in logit, LGD shift)
    "Manufacturing": (0.20, 0.00, 0.00),
    "Retail":        (0.14, 0.30, 0.05),
    "Construction":  (0.10, 0.45, 0.08),
    "Services":      (0.16, 0.05, 0.03),
    "Technology":    (0.10, -0.15, 0.06),
    "Healthcare":    (0.09, -0.30, -0.03),
    "Energy":        (0.08, 0.20, -0.05),
    "Hospitality":   (0.13, 0.50, 0.07),
}
REGIONS = {"North": 0.27, "South": 0.25, "East": 0.22, "West": 0.26}
COLLATERAL = {  # name: (share, base LGD)
    "None":         (0.25, 0.62),
    "Receivables":  (0.20, 0.45),
    "Equipment":    (0.25, 0.38),
    "Real Estate":  (0.30, 0.22),
}


def macro_path() -> pd.DataFrame:
    """Monthly macro series 2015-01 .. 2024-12 with a 2020 shock and 2022-23 rate hikes."""
    months = pd.period_range("2015-01", "2024-12", freq="M")
    t = np.arange(len(months))
    gdp = 2.4 + 0.6 * np.sin(t / 14)
    unemp = 5.4 - 0.3 * np.sin(t / 14)
    rate = np.full(len(months), 2.0)
    for i, m in enumerate(months):
        y = m.year + (m.month - 1) / 12
        if 2020.15 <= y < 2021.0:          # pandemic shock
            gdp[i] -= 7.5 * np.exp(-((y - 2020.4) ** 2) / 0.05)
            unemp[i] += 4.0 * np.exp(-((y - 2020.45) ** 2) / 0.08)
            rate[i] = 0.25
        elif 2021.0 <= y < 2022.0:          # rebound
            gdp[i] += 2.0
            unemp[i] += 1.0 - (y - 2021.0)
            rate[i] = 0.25
        elif 2022.0 <= y < 2024.0:          # tightening, slowdown
            rate[i] = 0.25 + min(5.0, (y - 2022.0) * 3.5)
            gdp[i] -= 1.0
            unemp[i] += 0.4
        elif y >= 2024.0:
            rate[i] = 5.0
    return pd.DataFrame({"month": months, "gdp_growth": gdp, "unemployment": unemp, "policy_rate": rate})


def generate(n: int = N_LOANS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- origination dates (portfolio grows over time) ---
    months = pd.period_range("2015-01", "2023-12", freq="M")
    w = np.linspace(1.0, 1.8, len(months))
    orig = rng.choice(months, size=n, p=w / w.sum())

    # --- macro over the 12-month outcome window (avg of months t+1..t+12) ---
    mac = macro_path().set_index("month")
    roll = mac.rolling(12).mean().shift(-12)  # forward-looking 12m average
    m = roll.loc[orig]
    gdp, unemp, rate = (m[c].to_numpy() for c in ["gdp_growth", "unemployment", "policy_rate"])

    # --- categorical attributes ---
    ind_names = list(INDUSTRIES)
    industry = rng.choice(ind_names, size=n, p=[INDUSTRIES[k][0] for k in ind_names])
    region = rng.choice(list(REGIONS), size=n, p=list(REGIONS.values()))
    col_names = list(COLLATERAL)
    collateral = rng.choice(col_names, size=n, p=[COLLATERAL[k][0] for k in col_names])
    seniority = rng.choice(["Senior", "Subordinated"], size=n, p=[0.82, 0.18])

    # --- borrower financials (correlated via a latent firm-quality factor) ---
    q = rng.normal(size=n)  # latent quality: higher = safer
    log_revenue = rng.normal(16.5, 1.3, n) + 0.3 * q          # ~ ₹1.5 Cr - ₹100+ Cr
    years_in_business = np.clip(rng.gamma(2.2, 6.0, n) + 2 * q, 0.5, 80)
    leverage = np.clip(0.55 - 0.10 * q + rng.normal(0, 0.15, n), 0.05, 1.4)
    interest_coverage = np.exp(1.2 + 0.45 * q + rng.normal(0, 0.55, n))
    current_ratio = np.clip(1.35 + 0.25 * q + rng.normal(0, 0.35, n), 0.2, 5)
    roa = np.clip(0.04 + 0.03 * q + rng.normal(0, 0.035, n), -0.3, 0.3)
    n_past_delinq = rng.poisson(np.exp(-1.3 - 0.6 * q))

    # --- facility terms ---
    loan_amount = np.exp(log_revenue - rng.normal(1.6, 0.5, n))
    term_months = rng.choice([12, 24, 36, 48, 60, 84], size=n, p=[0.12, 0.18, 0.28, 0.18, 0.16, 0.08])
    ltv = np.where(collateral == "None", np.nan, np.clip(rng.beta(5, 3, n) * 1.1, 0.15, 1.2))
    utilisation = rng.beta(4, 2, n)

    # --- true default propensity (12m) ---
    ind_pd = np.array([INDUSTRIES[k][1] for k in industry])
    z = (
        -2.75
        + 2.2 * (leverage - 0.55)
        - 0.60 * np.log(np.clip(interest_coverage, 0.1, None))
        - 0.55 * (current_ratio - 1.35)
        - 9.0 * roa
        - 0.25 * np.log1p(years_in_business)
        - 0.20 * (log_revenue - 16.5)
        + 0.40 * n_past_delinq
        + 0.35 * (term_months / 12 - 3) * 0.3
        + ind_pd
        + 0.30 * np.where(seniority == "Subordinated", 1, 0)
        + 0.28 * (unemp - 5.5)
        - 0.10 * (gdp - 2.4)
        + 0.06 * (rate - 2.0)
        + rng.normal(0, 0.55, n)  # idiosyncratic risk the bank can't observe
    )
    pd_true = 1 / (1 + np.exp(-z))
    default_12m = (rng.uniform(size=n) < pd_true).astype(int)

    # --- internal rating grade 1 (best) .. 10 (worst): noisy view of z ---
    score = z + rng.normal(0, 0.9, n)
    cuts = np.quantile(score, np.linspace(0, 1, 11)[1:-1])
    rating_grade = np.digitize(score, cuts) + 1
    spread_bps = np.clip(120 + 45 * rating_grade + rng.normal(0, 40, n), 50, None)

    # --- EAD (given): drawn + CCF x undrawn ---
    ead = loan_amount * (utilisation + 0.5 * (1 - utilisation))

    # --- realised LGD for defaulted loans (beta noise around a structural mean) ---
    base = np.array([COLLATERAL[k][1] for k in collateral])
    ind_lgd = np.array([INDUSTRIES[k][2] for k in industry])
    mu = (
        base
        + ind_lgd
        + 0.35 * np.nan_to_num(ltv - 0.65, nan=0.0)
        + 0.15 * (seniority == "Subordinated")
        + 0.025 * (unemp - 5.5)
        - 0.03 * (log_revenue - 16.5)
        - 0.02 * (term_months / 12 - 3)
    )
    mu = np.clip(mu, 0.03, 0.97)
    kappa = 9.0
    lgd = rng.beta(mu * kappa, (1 - mu) * kappa)
    lgd = np.where(default_12m == 1, np.clip(lgd, 0, 1), np.nan)

    df = pd.DataFrame({
        "loan_id": [f"L{i:06d}" for i in range(n)],
        "origination_date": orig.astype(str),
        "industry": industry,
        "region": region,
        "collateral_type": collateral,
        "seniority": seniority,
        "log_revenue": log_revenue.round(3),
        "years_in_business": years_in_business.round(1),
        "leverage": leverage.round(4),
        "interest_coverage": interest_coverage.round(3),
        "current_ratio": current_ratio.round(3),
        "roa": roa.round(4),
        "n_past_delinq": n_past_delinq,
        "loan_amount": loan_amount.round(0),
        "term_months": term_months,
        "ltv": np.round(ltv, 3),
        "rating_grade": rating_grade,
        "spread_bps": spread_bps.round(0),
        "gdp_growth": gdp.round(3),
        "unemployment": unemp.round(3),
        "policy_rate": rate.round(3),
        "ead": ead.round(0),
        "default_12m": default_12m,
        "lgd": np.round(lgd, 4),
    })

    # realistic data issues: missing financials
    for col, frac in [("interest_coverage", 0.03), ("current_ratio", 0.02), ("roa", 0.025), ("years_in_business", 0.01)]:
        idx = rng.choice(n, int(frac * n), replace=False)
        df.loc[idx, col] = np.nan
    return df.sort_values("origination_date").reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df):,} loans to {DATA_PATH}")
    print(f"Default rate: {df.default_12m.mean():.2%} | defaults: {df.default_12m.sum():,}")
    print(df.groupby(df.origination_date.str[:4]).default_12m.mean().round(4))
