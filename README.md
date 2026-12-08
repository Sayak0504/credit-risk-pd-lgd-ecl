credit losses are asymmetric (convex)—losses explode much faster during a downturn than they shrink during an economic boom# Credit Risk Modelling using Machine Learning — PD, LGD, ECL & Stress Testing

An end-to-end credit-risk framework for a 50,000-loan corporate portfolio:

```
loans.csv ─► chronological split ─► PD model (Logistic Regression vs GBM challenger)
                                       │
                                       ▼
                                Platt scaling (fit on 2021 validation year)
                                       │
defaulted loans ─► LGD model (HistGradientBoosting vs mean baseline)
                                       │
                                       ▼
                         ECL = PD × LGD × EAD  ─►  6 macro stress scenarios
```

## How to run

```bash
pip install -r requirements.txt
python -m src.generate_data     # creates data/loans.csv (skip if you have real data)
python run_pipeline.py          # trains everything, writes outputs/
```

Runtime ≈ 30 s on a laptop.

## Project structure

| File | What it does |
|---|---|
| `src/config.py` | Column names, split dates, the 6 stress scenarios |
| `src/generate_data.py` | Synthetic 50K corporate portfolio (2015–2023), incl. 2020 shock & 2022 rate hikes |
| `src/data.py` | Loading, log transforms, out-of-time split, winsorizer |
| `src/pd_model.py` | LR champion, HGB challenger, Platt scaler |
| `src/lgd_model.py` | LGD regressor on defaulted loans, CV tuning |
| `src/ecl.py` | ECL scoring and scenario stress test |
| `src/metrics.py` | AUC, Gini, KS, Brier, calibration gap (ECE), PSI |
| `run_pipeline.py` | Runs everything, saves metrics/CSVs/figures |

## Data

Each row is a corporate loan with borrower financials (leverage, interest coverage, current ratio,
ROA, revenue, years in business, past delinquencies), facility terms (amount, term, spread, collateral,
seniority, LTV), an internal rating grade, macro conditions (GDP growth, unemployment, policy rate),
a **given EAD**, a **12-month default flag** and **realised LGD** for defaulters.

**Important:** `data/loans.csv` is synthetic. If your supervisor gives you the real thesis dataset,
rename its columns to match `src/config.py` (or edit the lists there) and rerun — nothing else changes.

## Methodology

**1. Chronological split.** Train = 2015–2020, validation = 2021, test = 2022–2023. Random splits leak
future information and overstate performance; out-of-time testing mimics real deployment.

**2. PD — Logistic Regression (champion).** Median imputation + missing-value indicators, 1st/99th
percentile winsorization, standardisation, one-hot categoricals, L2 penalty (C tuned on validation AUC),
`class_weight="balanced"` for the ~4.6% default rate. Chosen as champion because it is interpretable
(coefficient signs can be checked against economic intuition), stable, and regulator-friendly.

**3. PD — HistGradientBoosting (challenger).** Small grid on validation AUC. Used to test whether
non-linear models add enough discrimination to justify lower interpretability.

**4. Platt scaling.** Class weighting inflates PDs (raw mean PD ≫ observed default rate). We fit
`PD_cal = σ(a·logit(PD_raw) + b)` on the validation year. Because `a > 0`, the map is strictly
monotonic → loan rankings are identical → **AUC, Gini and KS are mathematically unchanged**; only the
PD levels (Brier score, calibration gap) improve.

**5. LGD.** HistGradientBoostingRegressor on defaulted loans only (collateral type, LTV, seniority,
industry, size, macro), tuned by 5-fold CV MAE; compared against predicting the historical mean LGD.

**6. ECL & stress testing.** `ECL = PD × LGD × EAD` for the test-period book. Both models take macro
variables as inputs, so each scenario overwrites GDP growth / unemployment / policy rate and re-scores
the whole book. A probability-weighted ECL (IFRS 9 style) is also reported.

## Results (synthetic data, seed 42 — out-of-time test set, 13,641 loans)

| PD model | ROC-AUC | Gini | KS | Brier | Calibration gap |
|---|---|---|---|---|---|
| Logistic Regression (raw) | 0.832 | 0.664 | 0.526 | 0.1517 | 0.2780 |
| GBM challenger | 0.828 | 0.657 | 0.520 | 0.0393 | 0.0053 |
| **LR + Platt scaling** | **0.832** | **0.664** | **0.526** | **0.0398** | **0.0123** |

- Platt scaling cut the calibration gap by **96%** and Brier from **0.152 → 0.040**, with AUC/Gini/KS unchanged.
- Score PSI train → test = 0.009 (stable population).
- **LGD:** MAE **0.126** vs **0.193** for the mean baseline, **R² 0.556** (640 test defaults).
- **ECL backtest:** predicted ₹75.0 Cr vs realised ₹94.6 Cr loss on the test book. The PD was calibrated
  on 2021, a benign year (4.1% default rate vs 4.7% in test), so it under-predicts — a good argument for
  calibrating to a long-run average default rate.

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

> Your CV numbers must be the ones **your** final run produces. Update the bullets after you run this
> on your thesis data (or keep these numbers and describe the data as synthetic/simulated).

## Interview questions you should be ready for

1. **Why LR over GBM?** Comparable out-of-time AUC, interpretable coefficients, monotone and stable, easier to validate and explain to regulators.
2. **Gini vs AUC?** Gini = 2·AUC − 1. **KS** = max gap between cumulative score distributions of defaulters and non-defaulters.
3. **Why doesn't Platt change AUC?** It's a strictly increasing transform of the score; AUC only depends on ranking.
4. **Why fit Platt on validation, not train?** Train scores are over-fit; calibration must be learned on unseen data.
5. **Why chronological split?** Avoids look-ahead leakage; tests stability under changing economic regimes.
6. **Why model LGD only on defaulted loans?** LGD is conditional on default by definition.
7. **PD/LGD/EAD and ECL?** Probability of default × loss share given default × exposure at default = expected loss. IFRS 9 Stage 1 uses 12-month ECL; Stage 2/3 use lifetime ECL.
8. **How do macro variables enter?** As model inputs representing conditions over the outcome window; in production they come from scenario forecasts.
9. **What is PSI?** Population Stability Index — < 0.1 stable, 0.1–0.25 monitor, > 0.25 significant shift.
10. **Limitations?** Synthetic data, 12-month horizon only, no lifetime PD term structure, no PD–LGD correlation modelling, scenario weights are assumptions.
