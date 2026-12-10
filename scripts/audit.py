"""Step 7: fairness audit of the predictive models, and what fixing it costs.

    python scripts/06_fairness.py        (run 05_models.py first)

The models never saw race. This script asks whether their mistakes still fall
unevenly, using the false-positive rate: among applicants the lender actually
APPROVED, what share does the model wrongly flag for denial?
  A. false-positive rate by group, for every model, on the 2025 test year
  B. mitigation: give each group its own cut-off so its false-positive rate
     matches White applicants', then slide from "no fix" to "full fix" and
     record what happens to accuracy -> the accuracy-versus-fairness curve
  C. which features the best model relies on (proxy check)
Cut-offs are always chosen on validation data and scored on the test year.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import common as K
import config as cfg

REF = cfg.REFERENCE_GROUP


def fpr_gap(rates):
    """Largest false-positive-rate gap between any headline group and White applicants."""
    r = rates.loc[[g for g in cfg.GROUPS if g in rates.index], "false_positive_rate"]
    return float((r - r[REF]).abs().max())


def audit_all_models(val, test, metrics):
    out = []
    for name, thr in zip(metrics.model, metrics.threshold):
        r = K.group_rates(test.denied, (test[f"p_{name}"] >= thr).astype(int), test.race_group)
        r["fpr_ratio_vs_white"] = r.false_positive_rate / r.loc[REF, "false_positive_rate"]
        r["fpr_gap_vs_white"] = r.false_positive_rate - r.loc[REF, "false_positive_rate"]
        out.append(r.reset_index().assign(model=name))
    return pd.concat(out, ignore_index=True)


def equalising_thresholds(val, col, base_thr):
    """Per-group cut-off whose validation false-positive rate equals the reference group's."""
    approved = val[val.denied == 0]
    target = (approved.loc[approved.race_group == REF, col] >= base_thr).mean()
    return {g: float(np.quantile(d[col], 1 - target)) for g, d in approved.groupby("race_group")}


def tradeoff(val, test, col, base_thr):
    group_thr = equalising_thresholds(val, col, base_thr)
    rows = []
    for alpha in np.linspace(0, 1, 11):          # 0 = one cut-off for all, 1 = fully equalised
        thr = test.race_group.map(lambda g: (1 - alpha) * base_thr + alpha * group_thr[g])
        pred = (test[col] >= thr).astype(int)
        rates = K.group_rates(test.denied, pred, test.race_group)
        rows.append({"alpha": round(alpha, 1),
                     "fpr_gap": fpr_gap(rates),
                     "accuracy": accuracy_score(test.denied, pred),
                     "precision": precision_score(test.denied, pred, zero_division=0),
                     "recall": recall_score(test.denied, pred, zero_division=0),
                     "f1": f1_score(test.denied, pred, zero_division=0),
                     **{f"fpr_{g}": rates.loc[g, "false_positive_rate"] for g in cfg.GROUPS}})
    thr_table = pd.DataFrame({"race_group": list(group_thr), "equalised_threshold": list(group_thr.values())})
    thr_table["single_threshold"] = base_thr
    return pd.DataFrame(rows), thr_table


def fig_fpr(audit, best):
    a = audit[(audit.model == best) & audit.race_group.isin(cfg.GROUPS)].set_index("race_group").loc[cfg.GROUPS]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars = ax.bar(a.index, a.false_positive_rate * 100, width=0.55,
                  color=[cfg.GROUP_COLORS[g] for g in a.index])
    ax.bar_label(bars, fmt="%.1f%%", padding=3, color=K.INK)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylim(0, a.false_positive_rate.max() * 100 * 1.2)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Approved applicants the model wrongly flags for denial ({best}, {cfg.TEST_YEAR})")
    ax.set_ylabel("False-positive rate")
    K.save(fig, "fairness_fpr_by_group.png")


def fig_tradeoff(curve, best):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(curve.fpr_gap * 100, curve.f1, color="#257de0", marker="o")
    first, last = curve.iloc[0], curve.iloc[-1]
    ax.annotate(f"one cut-off for everyone\nF1 {first.f1:.3f}", (first.fpr_gap * 100, first.f1),
                xytext=(6, -28), textcoords="offset points", ha="left", color=K.INK, fontsize=9)
    ax.annotate(f"group cut-offs, gap closed\nF1 {last.f1:.3f}", (last.fpr_gap * 100, last.f1),
                xytext=(4, 12), textcoords="offset points", ha="right", color=K.INK, fontsize=9)
    ax.invert_xaxis()
    ax.set_title(f"What closing the false-positive gap costs ({best}, {cfg.TEST_YEAR})")
    ax.set_xlabel("Largest false-positive-rate gap vs White applicants (percentage points)  ->  fairer")
    ax.set_ylabel("F1 on denials")
    pad = max(0.01, (curve.f1.max() - curve.f1.min()) * 0.6)
    ax.set_ylim(curve.f1.min() - pad, curve.f1.max() + pad)
    K.save(fig, "fairness_tradeoff.png")


def fig_importance():
    imp = pd.read_csv(cfg.OUTPUTS / "feature_importance.csv").sort_values("auc_drop")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(imp.feature, imp.auc_drop, color="#257de0", height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"What the {imp.model.iloc[0]} model relies on")
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    K.save(fig, "feature_importance.png")


def main():
    K.style()
    preds = pd.read_parquet(cfg.PROCESSED / "predictions.parquet")
    metrics = pd.read_csv(cfg.OUTPUTS / "model_metrics.csv")
    val, test = preds[preds.split == "validation"], preds[preds.split == "test"]

    audit = audit_all_models(val, test, metrics)
    K.save_table(audit.round(4), "fairness_by_group.csv")

    best = metrics.sort_values("validation_roc_auc").model.iloc[-1]   # chosen on validation, not test
    base_thr = float(metrics.loc[metrics.model == best, "threshold"].iloc[0])
    curve, thresholds = tradeoff(val, test, f"p_{best}", base_thr)
    K.save_table(curve.round(4), "fairness_tradeoff.csv")
    K.save_table(thresholds.round(4), "fairness_thresholds.csv")

    fig_fpr(audit, best)
    fig_tradeoff(curve, best)
    fig_importance()

    print(f"\nFalse-positive rate by group on {cfg.TEST_YEAR} (best model: {best}):")
    show = audit[audit.race_group.isin(cfg.GROUPS)].pivot(index="race_group", columns="model",
                                                         values="false_positive_rate")
    print((show.loc[cfg.GROUPS, list(metrics.model)] * 100).round(2).to_string())
    print("\nAccuracy-versus-fairness curve:")
    print(curve[["alpha", "fpr_gap", "accuracy", "precision", "recall", "f1"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
