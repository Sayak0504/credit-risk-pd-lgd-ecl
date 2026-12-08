"""End-to-end credit-risk pipeline: PD -> calibration -> LGD -> ECL -> stress tests.

Usage:
    python -m src.generate_data   # only if you don't have real data in data/loans.csv
    python run_pipeline.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import EAD_COL, FIG_DIR, OUT_DIR, TARGET_LGD, TARGET_PD
from src.data import chrono_split, load
from src.ecl import score_portfolio, stress_test
from src.lgd_model import fit_lgd, lgd_report, predict_lgd
from src.metrics import pd_report, psi
from src.pd_model import FEATURES, PlattScaler, fit_gbm, fit_logreg, logreg_coefficients


def fmt(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    train, val, test = chrono_split(df)
    print(f"Split  train={len(train):,} ({train[TARGET_PD].mean():.2%} DR)  "
          f"val={len(val):,} ({val[TARGET_PD].mean():.2%})  test={len(test):,} ({test[TARGET_PD].mean():.2%})")

    # ------------------------------------------------------------ PD
    lr, lr_info = fit_logreg(train, val)
    gbm, gbm_info = fit_gbm(train, val)
    p_lr_val = lr.predict_proba(val[FEATURES])[:, 1]
    p_lr = lr.predict_proba(test[FEATURES])[:, 1]
    p_gbm = gbm.predict_proba(test[FEATURES])[:, 1]

    platt = PlattScaler().fit(p_lr_val, val[TARGET_PD])
    p_cal = platt.transform(p_lr)

    y = test[TARGET_PD].to_numpy()
    rep_lr, rep_gbm, rep_cal = pd_report(y, p_lr), pd_report(y, p_gbm), pd_report(y, p_cal)
    gap_cut = 1 - rep_cal["calibration_gap"] / rep_lr["calibration_gap"]
    score_psi = psi(lr.predict_proba(train[FEATURES])[:, 1], p_lr)

    # ------------------------------------------------------------ LGD
    dev_def = pd.concat([train, val])
    dev_def = dev_def[dev_def[TARGET_PD] == 1]
    test_def = test[test[TARGET_PD] == 1]
    lgd_m, lgd_info = fit_lgd(dev_def)
    lgd_pred = predict_lgd(lgd_m, test_def)
    rep_lgd = lgd_report(test_def[TARGET_LGD].to_numpy(), lgd_pred, dev_def[TARGET_LGD].mean())

    # ------------------------------------------------------------ ECL + backtest + stress
    scored = score_portfolio(test, lr, platt, lgd_m)
    realised_loss = (test[TARGET_PD] * test[TARGET_LGD].fillna(0) * test[EAD_COL]).sum()
    stress, weighted_ecl = stress_test(test, lr, platt, lgd_m)

    results = {
        "data": {"n_loans": len(df), "n_train": len(train), "n_val": len(val), "n_test": len(test),
                 "default_rate": round(df[TARGET_PD].mean(), 4)},
        "pd_logreg_raw": fmt(rep_lr), "pd_gbm_challenger": fmt(rep_gbm), "pd_logreg_platt": fmt(rep_cal),
        "platt": {"a": round(platt.a_, 4), "b": round(platt.b_, 4),
                  "calibration_gap_reduction": round(gap_cut, 4)},
        "score_psi_train_vs_test": round(score_psi, 4),
        "tuning": {"logreg": fmt(lr_info), "gbm": gbm_info, "lgd": lgd_info},
        "lgd": fmt(rep_lgd),
        "ecl_test_portfolio": {"ecl": round(scored["ecl"].sum()), "realised_loss": round(realised_loss),
                               "ead": round(scored[EAD_COL].sum()),
                               "ecl_pct_ead": round(scored["ecl"].sum() / scored[EAD_COL].sum(), 4),
                               "probability_weighted_ecl": round(weighted_ecl)},
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    stress.to_csv(OUT_DIR / "stress_test.csv", index=False)
    logreg_coefficients(lr).to_csv(OUT_DIR / "logreg_coefficients.csv", index=False)
    scored.to_csv(OUT_DIR / "test_portfolio_ecl.csv", index=False)

    # ------------------------------------------------------------ console summary
    print("\nPD (out-of-time test)        AUC     Gini    KS      Brier    CalGap")
    for name, r in [("LogReg (raw)", rep_lr), ("GBM challenger", rep_gbm), ("LogReg + Platt", rep_cal)]:
        print(f"  {name:<26}{r['roc_auc']:.3f}   {r['gini']:.3f}   {r['ks']:.3f}   "
              f"{r['brier']:.4f}   {r['calibration_gap']:.4f}")
    print(f"  Calibration gap reduced by {gap_cut:.0%}; score PSI train->test = {score_psi:.3f}")
    print(f"\nLGD  MAE {rep_lgd['mae_model']:.3f} vs mean-baseline {rep_lgd['mae_mean_baseline']:.3f} | "
          f"R² {rep_lgd['r2']:.3f} | n={rep_lgd['n_defaults']}")
    print(f"\nECL test book: {scored['ecl'].sum():,.0f} vs realised loss {realised_loss:,.0f} "
          f"(EAD {scored[EAD_COL].sum():,.0f})")
    print(stress[["scenario", "mean_pd", "ead_weighted_lgd", "ecl_pct_ead", "ecl_vs_baseline"]]
          .round(4).to_string(index=False))
    print(f"Probability-weighted ECL: {weighted_ecl:,.0f}")

    make_figures(y, p_lr, p_gbm, p_cal, rep_lr, rep_gbm, test_def[TARGET_LGD].to_numpy(), lgd_pred, stress)


def make_figures(y, p_lr, p_gbm, p_cal, rep_lr, rep_gbm, lgd_true, lgd_pred, stress):
    # ROC
    fig, ax = plt.subplots(figsize=(5, 5))
    for p, lab, r in [(p_lr, "Logistic Regression", rep_lr), (p_gbm, "GBM challenger", rep_gbm)]:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{lab} (AUC {r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC - out-of-time test")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "roc.png", dpi=150); plt.close(fig)

    # KS
    fig, ax = plt.subplots(figsize=(6, 4))
    grid = np.sort(p_lr)
    cdf_bad = np.searchsorted(np.sort(p_lr[y == 1]), grid, side="right") / (y == 1).sum()
    cdf_good = np.searchsorted(np.sort(p_lr[y == 0]), grid, side="right") / (y == 0).sum()
    i = np.argmax(cdf_good - cdf_bad)
    ax.plot(grid, cdf_good, label="Non-defaulters"); ax.plot(grid, cdf_bad, label="Defaulters")
    ax.vlines(grid[i], cdf_bad[i], cdf_good[i], colors="k", linestyles=":", label=f"KS = {rep_lr['ks']:.3f}")
    ax.set(xlabel="Predicted PD (raw LR)", ylabel="Cumulative share", title="KS separation")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "ks.png", dpi=150); plt.close(fig)

    # Reliability
    fig, ax = plt.subplots(figsize=(5, 5))
    for p, lab in [(p_lr, "Before Platt"), (p_cal, "After Platt")]:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
        mp = [p[idx == b].mean() for b in range(len(edges) - 1)]
        obs = [y[idx == b].mean() for b in range(len(edges) - 1)]
        ax.plot(mp, obs, "o-", label=lab)
    lim = max(max(p_lr), 0.3)
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set(xlabel="Mean predicted PD (decile)", ylabel="Observed default rate",
           title="Calibration (reliability) curve", xlim=(0, 0.9), ylim=(0, 0.3))
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "calibration.png", dpi=150); plt.close(fig)

    # LGD
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].scatter(lgd_true, lgd_pred, s=8, alpha=0.5); axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set(xlabel="Realised LGD", ylabel="Predicted LGD", title="LGD: predicted vs realised")
    axs[1].hist(lgd_true, bins=30, alpha=0.6, label="Realised"); axs[1].hist(lgd_pred, bins=30, alpha=0.6, label="Predicted")
    axs[1].set(title="LGD distribution"); axs[1].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "lgd.png", dpi=150); plt.close(fig)

    # Stress
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(stress["scenario"], stress["ecl_pct_ead"] * 100, color="#4C72B0")
    for k, v in enumerate(stress["ecl_pct_ead"] * 100):
        ax.text(k, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set(ylabel="ECL as % of EAD", title="ECL under macro stress scenarios")
    plt.xticks(rotation=20, ha="right"); fig.tight_layout()
    fig.savefig(FIG_DIR / "stress_ecl.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
