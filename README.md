# Credit Risk Modelling with Machine Learning — PD, LGD, ECL & Stress Testing

An end-to-end, IFRS 9-style credit-risk framework for a 50,000-loan corporate portfolio. It estimates
**Probability of Default (PD)** and **Loss Given Default (LGD)**, combines them with **Exposure at Default (EAD)**
into **Expected Credit Loss (ECL)**, and stress-tests the portfolio under six macroeconomic scenarios.

```
loans.csv ─► out-of-time split ─► PD: Logistic Regression (champion) vs Gradient Boosting (challenger)
                                       │
                                       ▼
                                Platt scaling (calibrated on 2021 hold-out)
                                       │
defaulted loans ─► LGD: HistGradientBoosting vs mean baseline
                                       │
                                       ▼
                         ECL = PD × LGD × EAD  ─►  6 macro stress scenarios + probability-weighted ECL
```

## Highlights

- **PD model:** out-of-time ROC-AUC **0.832** (Gini **0.664**, KS **0.526**); interpretable Logistic Regression matched a tuned Gradient Boosting challenger (AUC 0.828)
- **Calibration:** Platt scaling cut the calibration gap by **96%** and Brier score from **0.152 → 0.040**, with ranking metrics mathematically unchanged
- **LGD model:** MAE **0.126** vs **0.193** for a mean baseline, R² **0.56**
- **Stress testing:** ECL rises **+87%** under a severe recession vs baseline; probability-weighted ECL exceeds baseline due to loss convexity
- **Monitoring:** score PSI train → test = **0.009** (stable population)

## Quick start

```bash
pip install -r requirements.txt
python -m src.generate_data     # builds data/loans.csv
python run_pipeline.py          # trains models, writes metrics, CSVs and figures to outputs/
```

Runs in about 30 seconds on a laptop.

## Project structure

| File | Purpose |
|---|---|
| `src/config.py` | Column definitions, time-split boundaries, stress scenarios |
| `src/generate_data.py` | Simulated corporate portfolio (2015–2023) with a 2020 shock and 2022–23 rate hikes |
| `src/data.py` | Loading, transformations, out-of-time split, custom winsorizer |
| `src/pd_model.py` | Logistic Regression champion, Gradient Boosting challenger, Platt scaler |
| `src/lgd_model.py` | LGD regressor on defaulted loans with cross-validated tuning |
| `src/ecl.py` | Portfolio ECL scoring and scenario stress testing |
| `src/metrics.py` | AUC, Gini, KS, Brier, calibration error (ECE), PSI |
| `run_pipeline.py` | Orchestrates the full pipeline and produces outputs |

## Data

The portfolio is **simulated** to reflect realistic corporate lending structure: borrower financials
(leverage, interest coverage, current ratio, ROA, revenue, firm age, delinquency history), facility terms
(amount, tenor, spread, collateral, seniority, LTV), an internal rating grade, and macroeconomic conditions
(GDP growth, unemployment, policy rate). Each loan carries an EAD, a 12-month default flag (4.6% overall),
and realised LGD where default occurred. Missing values and outliers are included deliberately.

The pipeline depends only on the column names in `src/config.py`, so any dataset with the same schema can be
substituted.

## Methodology

**1. Out-of-time validation.** Train on 2015–2020, tune and calibrate on 2021, test on 2022–2023. A random split
would leak future information and overstate performance.

**2. PD — Logistic Regression (champion).** Median imputation with missing-value indicators, 1st/99th percentile
winsorization, standardisation, one-hot encoding, L2 regularisation tuned on validation AUC, and balanced class
weights for the low default rate. Coefficient signs align with economic intuition (leverage and weaker ratings
increase risk; profitability and coverage reduce it).

**3. PD — Gradient Boosting (challenger).** `HistGradientBoostingClassifier` with native categorical and missing-value
handling, grid-searched on validation AUC. It did not outperform the linear model out-of-time, so the more
interpretable model was retained.

**4. Calibration.** Class weighting inflates raw PDs, so Platt scaling is fit on the 2021 hold-out:
`PD_cal = σ(a · logit(PD_raw) + b)`. Since `a > 0`, the transform is strictly monotonic and preserves loan ranking.

**5. LGD.** `HistGradientBoostingRegressor` trained only on defaulted loans, using collateral type, LTV, seniority,
industry, size and macro conditions; tuned with 5-fold cross-validation.

**6. ECL and stress testing.** `ECL = PD × LGD × EAD` per loan. Each scenario overrides the macro inputs for the whole
book and re-scores both models. Scenario results are combined into a probability-weighted ECL.

## Results

Out-of-time test set: 13,641 loans originated 2022–2023.

| PD model | ROC-AUC | Gini | KS | Brier | Calibration gap |
|---|---|---|---|---|---|
| Logistic Regression (raw) | 0.832 | 0.664 | 0.526 | 0.1517 | 0.2780 |
| Gradient Boosting | 0.828 | 0.657 | 0.520 | 0.0393 | 0.0053 |
| **Logistic Regression + Platt** | **0.832** | **0.664** | **0.526** | **0.0398** | **0.0123** |

| LGD model | MAE | R² |
|---|---|---|
| Mean baseline | 0.193 | 0.00 |
| **HistGradientBoosting** | **0.126** | **0.56** |

| Scenario | GDP % | Unemp. % | Rate % | Mean PD | ECL % EAD | vs Baseline |
|---|---|---|---|---|---|---|
| Upside | 3.5 | 4.8 | 3.5 | 2.99% | 0.69% | −14% |
| Baseline | 2.4 | 5.5 | 4.0 | 3.40% | 0.81% | — |
| Mild downturn | 1.0 | 6.5 | 4.5 | 4.08% | 1.00% | +24% |
| Moderate recession | −1.0 | 7.5 | 3.0 | 5.18% | 1.36% | +68% |
| Stagflation | −0.5 | 7.5 | 7.0 | 4.93% | 1.27% | +57% |
| Severe recession | −4.0 | 9.5 | 1.5 | 5.71% | 1.51% | +87% |

<p>
  <img src="outputs/figures/roc.png" width="45%">
  <img src="outputs/figures/calibration.png" width="45%">
</p>
<p>
  <img src="outputs/figures/stress_ecl.png" width="60%">
</p>
<img src="outputs/figures/lgd.png" width="90%">

## Key findings

- **Interpretability at no cost:** the linear model matched gradient boosting out-of-time, supporting its use in a regulated setting.
- **Ranking ≠ calibration:** class weighting gave strong discrimination but PDs ~3× too high; ECL requires both, so calibration is essential.
- **Calibration window matters:** a backtest on the test book shows ECL of ₹75.0 Cr vs ₹94.6 Cr realised loss. Calibrating on a single benign year (4.1% default rate vs 4.7% in test) under-predicts; a long-run average default rate would be more robust.
- **Loss convexity:** losses rise faster in downturns than they fall in upturns, so probability-weighted ECL exceeds the baseline estimate.

## Limitations and next steps

- 12-month PD only; extend to lifetime PD term structures for IFRS 9 Stage 2 assets
- Macro shocks applied uniformly across sectors; sector-specific sensitivities would be more realistic
- Borrower financials held fixed under stress; second-round effects (rising leverage, falling profits) not modelled
- PD–LGD correlation and scenario weights are assumptions
- Add WoE/IV-based scorecard and rating-band cutoff analysis

## Tech stack

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib
