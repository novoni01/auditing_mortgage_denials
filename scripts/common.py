import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

import config as cfg

NUMERIC = ["ltv", "log_income", "log_loan_amount", "log_property_value", "co_applicant", "tract_minority_pct", "tract_income_pct", "log_msa_income"]
CATEGORICAL = ["dti_bin", "term_bucket", "conforming", "aus", "channel", "state", "lender_bucket"]
FEATURES = NUMERIC + CATEGORICAL
BASELINE_FEATURES = ["dti_bin"]
TARGET = "denied"


def connect(read_only=True):
    return duckdb.connect(str(cfg.DB_PATH), read_only=read_only)


def load_sample(dti_as_text=False):
    con = connect()
    df = con.execute("SELECT * FROM model_sample ORDER BY app_id").df()
    con.close()
    df["dti_bin"] = pd.Categorical(df["dti_bin"], categories=cfg.DTI_ORDER, ordered=True)
    if dti_as_text:
        df["dti_bin"] = df["dti_bin"].astype(str)
    return df


def split_sample(df):
    train_all = df[df.year.isin(cfg.TRAIN_YEARS)]
    test = df[df.year == cfg.TEST_YEAR]
    train, val = train_test_split(train_all, test_size=0.15, stratify=train_all[TARGET],
                                  random_state=cfg.RANDOM_STATE)
    return train, val, test


#METRICS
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
    unique_groups = pd.unique(groups)
    i = 0
    while i < len(unique_groups):
        g = unique_groups[i]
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
        i += 1
    return pd.DataFrame(rows).set_index("race_group")

def fpr_gap(rates): #largest gap
    r = rates.loc[[g for g in cfg.GROUPS if g in rates.index], "false_positive_rate"]
    return float((r - r[cfg.REFERENCE_GROUP]).abs().max())


def best_model(metrics): #highest rocauc
    best = metrics.sort_values("validation_roc_auc").model.iloc[-1]
    return best, float(metrics.loc[metrics.model == best, "threshold"].iloc[0])

#CHARTS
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
    items = sorted(series.items(), key=lambda kv: kv[1])
    i = 0
    while i < len(items):
        name, y = items[i]
        y_text = y if last is None else max(y, last + min_gap)
        last = y_text
        ax.annotate(f"{name} {fmt.format(y)}", xy=(x, y_text), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9,
                    annotation_clip=False)
        i += 1


def save(fig, name):
    path = cfg.FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure  figures/{name}")


def save_table(df, name, index=False):
    df.to_csv(cfg.OUTPUTS / name, index=index)
    print(f"  table   outputs/{name}")