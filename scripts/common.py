"""Helpers shared by the analysis scripts: loading the sample, feature lists,
metrics, and one chart style so every figure looks like it belongs together."""
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

import config as cfg

# ---------------------------------------------------------------- features
# Model inputs. Race, ethnicity, sex and age are deliberately NOT here: the
# predictive models never see a protected characteristic. (The regression in
# 04_odds_ratios.py does use race, because there the point is to measure it.)
#
# preapproval_requested is also left out. HMDA only allows that flag on records
# whose outcome is originated / approved-not-accepted / preapproval denied, so it
# is partly determined by the outcome itself (a leak), even though it sounds
# like something known up front.
NUMERIC = ["ltv", "log_income", "log_loan_amount", "log_property_value", "co_applicant",
           "tract_minority_pct", "tract_income_pct", "log_msa_income"]
CATEGORICAL = ["dti_bin", "term_bucket", "conforming", "aus", "channel", "state", "lender_bucket"]
FEATURES = NUMERIC + CATEGORICAL
BASELINE_FEATURES = ["dti_bin"]          # the debt-to-income-only baseline
TARGET = "denied"                        # 1 = denied, 0 = approved


def connect(read_only=True):
    return duckdb.connect(str(cfg.DB_PATH), read_only=read_only)


def load_sample():
    """The cleaned analysis sample as a pandas DataFrame."""
    con = connect()
    df = con.execute("SELECT * FROM model_sample ORDER BY app_id").df()   # fixed order = reproducible splits
    con.close()
    df["dti_bin"] = pd.Categorical(df["dti_bin"], categories=cfg.DTI_ORDER, ordered=True)
    return df


# ---------------------------------------------------------------- metrics
def best_f1_threshold(y_true, p):
    """Probability cut-off that maximises F1. Always chosen on validation data, never on test."""
    precision, recall, thresholds = precision_recall_curve(y_true, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "threshold": threshold,
    }


def group_rates(y_true, pred, groups):
    """Error rates per race group. 'Positive' means the model says DENY, so a
    false positive is an applicant who was actually approved but flagged for denial."""
    rows = []
    for g in pd.unique(groups):
        m = (groups == g).to_numpy()
        y, yhat = np.asarray(y_true)[m], np.asarray(pred)[m]
        approved, denied = (y == 0), (y == 1)
        rows.append({
            "race_group": g, "n": int(m.sum()),
            "actual_denial_rate": y.mean(),
            "predicted_denial_rate": yhat.mean(),
            "false_positive_rate": yhat[approved].mean() if approved.any() else np.nan,
            "false_negative_rate": (1 - yhat[denied]).mean() if denied.any() else np.nan,
        })
    return pd.DataFrame(rows).set_index("race_group")


# ---------------------------------------------------------------- charts
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
    })


def end_labels(ax, x, series, fmt="{:.1f}"):
    """Write each line's name and last value at its right-hand end,
    nudged apart so the labels never overlap."""
    lo, hi = ax.get_ylim()
    min_gap = (hi - lo) * 0.05
    last = None
    for name, y in sorted(series.items(), key=lambda kv: kv[1]):
        y_text = y if last is None else max(y, last + min_gap)
        last = y_text
        ax.annotate(f"{name} {fmt.format(y)}", xy=(x, y_text), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9,
                    annotation_clip=False)


def save(fig, name):
    path = cfg.FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure  figures/{name}")


def save_table(df, name, index=False):
    df.to_csv(cfg.OUTPUTS / name, index=index)
    print(f"  table   outputs/{name}")
