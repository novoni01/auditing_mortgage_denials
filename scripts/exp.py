import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

import common as K
import config as cfg
import odds                   
from model import MODELS, make_pipeline

REF = cfg.REFERENCE_GROUP
BLUE = cfg.GROUP_COLORS["White"]


# EDA STATS
def chi_square(df):
    """Is denial independent of group? Cramer's V says how strong the link is (0 = none, 1 = perfect)."""
    d = df[df.race_group.isin(cfg.GROUPS)]
    rows = []
    for label, part in [(str(y), d[d.year == y]) for y in sorted(d.year.unique())] + [("all years", d)]:
        table = pd.crosstab(part.race_group, part.denied)
        chi2, p, dof, _ = chi2_contingency(table)
        n = table.to_numpy().sum()
        rows.append({"year": label, "n": int(n), "chi2": chi2, "dof": dof, "p_value": p,
                     "cramers_v": np.sqrt(chi2 / (n * (min(table.shape) - 1)))})
    K.save_table(pd.DataFrame(rows).round(4), "stats_chi_square.csv")


def distributions(df):
    d = df[df.race_group.isin(cfg.GROUPS)]
    q = lambda p: (lambda s: s.quantile(p))
    t = d.groupby("race_group").agg(
        n=("denied", "size"),
        income_k_p25=("income_k", q(.25)), income_k_median=("income_k", "median"), income_k_p75=("income_k", q(.75)),
        ltv_p25=("ltv", q(.25)), ltv_median=("ltv", "median"), ltv_p75=("ltv", q(.75)),
        loan_amount_median=("loan_amount", "median"),
        share_dti_43_plus=("dti_bin", lambda s: s.isin(["43-<50%", "50-60%", ">60%"]).mean()),
    ).loc[cfg.GROUPS]
    K.save_table(t.round(3).reset_index(), "stats_distributions_by_group.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for ax, col, title in [(axes[0], "income_k", "Income ($ thousands)"), (axes[1], "ltv", "Loan-to-value (%)")]:
        box = ax.boxplot([d.loc[d.race_group == g, col] for g in cfg.GROUPS], showfliers=False,
                         patch_artist=True, widths=0.55, medianprops={"color": K.INK})
        for patch, g in zip(box["boxes"], cfg.GROUPS):
            patch.set(facecolor=cfg.GROUP_COLORS[g], alpha=0.75, edgecolor=K.INK)
        ax.set_xticks(range(1, len(cfg.GROUPS) + 1), cfg.GROUPS)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    fig.suptitle("Applicant finances by group (boxes = middle 50%, outliers hidden)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    K.save(fig, "eda_6_distributions_by_group.png")


def correlations(df):
    """Spearman rank correlation, because income and loan size are heavily skewed."""
    cols = ["denied"] + K.NUMERIC
    corr = df[cols].corr(method="spearman")
    K.save_table(corr.round(3).reset_index(names="variable"), "stats_correlation.csv")

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else K.INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlation between numeric features and denial")
    K.save(fig, "eda_7_correlation.png")


# EXPLORE ALTS
def rolling_validation(df):
    """Train on earlier years, test on the next one. The time-ordered version of cross-validation."""
    years = sorted(cfg.TRAIN_YEARS + [cfg.TEST_YEAR])
    rows = []
    for i in range(1, len(years)):
        train, test = df[df.year.isin(years[:i])], df[df.year == years[i]]
        for name, (features, model) in MODELS.items():
            pipe = make_pipeline(clone(model), features).fit(train[features], train[K.TARGET])
            p = pipe.predict_proba(test[features])[:, 1]
            rows.append({"train_years": "-".join(map(str, (years[0], years[i - 1]))) if i > 1 else str(years[0]),
                         "test_year": years[i], "model": name, "n_train": len(train),
                         "roc_auc": roc_auc_score(test[K.TARGET], p),
                         "pr_auc": average_precision_score(test[K.TARGET], p)})
        print(f"  rolling validation: tested on {years[i]}")
    K.save_table(pd.DataFrame(rows).round(4), "experiments_rolling_validation.csv")


def tuning(df):
    """Gradient boosting settings, compared on 2024 after training on 2022-2023. The test year is
    reported for information only; it is never used to pick the setting."""
    fit_years, val_year = cfg.TRAIN_YEARS[:-1], cfg.TRAIN_YEARS[-1]
    fit, val, test = df[df.year.isin(fit_years)], df[df.year == val_year], df[df.year == cfg.TEST_YEAR]
    base = dict(max_iter=300, learning_rate=0.08, random_state=cfg.RANDOM_STATE)
    settings = {
        "current (300 trees, rate 0.08)": base,
        "shallow trees (max_depth 3)": {**base, "max_depth": 3},
        "bigger leaves (min 200 rows)": {**base, "min_samples_leaf": 200},
        "slow and long (600 trees, rate 0.03)": {**base, "max_iter": 600, "learning_rate": 0.03},
        "fast and short (100 trees, rate 0.2)": {**base, "max_iter": 100, "learning_rate": 0.2},
        "balanced class weights": {**base, "class_weight": "balanced"},
    }
    rows = []
    for label, params in settings.items():
        pipe = make_pipeline(HistGradientBoostingClassifier(**params), K.FEATURES).fit(fit[K.FEATURES], fit[K.TARGET])
        p_val = pipe.predict_proba(val[K.FEATURES])[:, 1]
        p_test = pipe.predict_proba(test[K.FEATURES])[:, 1]
        thr = K.best_f1_threshold(val[K.TARGET], p_val)
        rows.append({"setting": label,
                     "validation_roc_auc": roc_auc_score(val[K.TARGET], p_val),
                     "validation_pr_auc": average_precision_score(val[K.TARGET], p_val),
                     "validation_f1": K.evaluate(val[K.TARGET], p_val, thr)["f1"],
                     "test_roc_auc_not_used_for_choice": roc_auc_score(test[K.TARGET], p_test)})
    t = pd.DataFrame(rows)
    t["chosen_on_validation"] = t.validation_roc_auc == t.validation_roc_auc.max()
    K.save_table(t.round(4), "experiments_tuning.csv")


def ablation(df):
    """Remove one group of features at a time. If the false-positive gap shrinks when the
    neighborhood features go, they were acting as a stand-in for race."""
    neighborhood = ["tract_minority_pct", "tract_income_pct", "log_msa_income", "state"]
    finances = ["dti_bin", "ltv", "log_income", "log_loan_amount", "log_property_value"]
    variants = {
        "all features": K.FEATURES,
        "without neighborhood": [f for f in K.FEATURES if f not in neighborhood],
        "without lender": [f for f in K.FEATURES if f != "lender_bucket"],
        "without underwriting system and channel": [f for f in K.FEATURES if f not in ("aus", "channel")],
        "finances only": finances,
    }
    train_all, test = df[df.year.isin(cfg.TRAIN_YEARS)], df[df.year == cfg.TEST_YEAR]
    train, val = train_test_split(train_all, test_size=0.15, stratify=train_all[K.TARGET],
                                  random_state=cfg.RANDOM_STATE)
    rows = []
    for label, features in variants.items():
        pipe = make_pipeline(clone(MODELS["hgb"][1]), features).fit(train[features], train[K.TARGET])
        thr = K.best_f1_threshold(val[K.TARGET], pipe.predict_proba(val[features])[:, 1])
        p = pipe.predict_proba(test[features])[:, 1]
        rates = K.group_rates(test[K.TARGET], (p >= thr).astype(int), test.race_group)
        fpr = rates.loc[cfg.GROUPS, "false_positive_rate"]
        rows.append({"features": label, "n_features": len(features),
                     "test_roc_auc": roc_auc_score(test[K.TARGET], p),
                     "test_f1": K.evaluate(test[K.TARGET], p, thr)["f1"],
                     **{f"fpr_{g}": fpr[g] for g in cfg.GROUPS},
                     "largest_fpr_gap_vs_white": float((fpr - fpr[REF]).abs().max())})
    K.save_table(pd.DataFrame(rows).round(4), "experiments_ablation.csv")


# ANALYZE ERRORS
def error_analysis(df):
    preds = pd.read_parquet(cfg.PROCESSED / "predictions.parquet")
    metrics = pd.read_csv(cfg.OUTPUTS / "model_metrics.csv")
    test = preds[preds.split == "test"].merge(df[["app_id", "dti_bin"]], on="app_id")
    y = test[K.TARGET].to_numpy()

    # confusion matrices, with "approve everyone" as the floor
    rows = [{"model": "approve everyone", "true_negative": int((y == 0).sum()), "false_positive": 0,
             "false_negative": int((y == 1).sum()), "true_positive": 0}]
    for name, thr in zip(metrics.model, metrics.threshold):
        tn, fp, fn, tp = confusion_matrix(y, (test[f"p_{name}"] >= thr).astype(int)).ravel()
        rows.append({"model": name, "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp})
    cm = pd.DataFrame(rows)
    cm["accuracy"] = (cm.true_negative + cm.true_positive) / len(y)
    cm["denials_caught"] = cm.true_positive / (cm.true_positive + cm.false_negative)
    K.save_table(cm.round(4), "experiments_confusion.csv")

    best = metrics.sort_values("validation_roc_auc").model.iloc[-1]
    thr = float(metrics.loc[metrics.model == best, "threshold"].iloc[0])
    test = test.assign(pred=(test[f"p_{best}"] >= thr).astype(int))

    # where the best model goes wrong, by debt-to-income band
    band = test.groupby("dti_bin")
    by_dti = pd.DataFrame({
        "n": band.size(),
        "actual_denial_rate": band[K.TARGET].mean(),
        "denials": band[K.TARGET].sum(),
        "share_of_denials_missed": 1 - test[test[K.TARGET] == 1].groupby("dti_bin")["pred"].mean(),
        "share_of_approvals_flagged": test[test[K.TARGET] == 0].groupby("dti_bin")["pred"].mean(),
    }).reindex(cfg.DTI_ORDER)
    K.save_table(by_dti.round(4).reset_index(), "experiments_errors_by_dti.csv")

    # calibration: when the model says 30%, are about 30% denied?
    actual, predicted = calibration_curve(y, test[f"p_{best}"], n_bins=10, strategy="quantile")
    K.save_table(pd.DataFrame({"mean_predicted": predicted, "actual_denial_rate": actual}).round(4),
                 "experiments_calibration.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.6))
    bars = ax1.bar(range(len(by_dti)), by_dti.share_of_denials_missed * 100, color=BLUE, width=0.6)
    ax1.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=8, color=K.INK)
    ax1.set_xticks(range(len(by_dti)), by_dti.index, rotation=45, ha="right")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_ylim(0, 110)
    ax1.grid(axis="x", visible=False)
    ax1.set_title(f"Denials the {best} model misses")
    ax1.set_xlabel("Debt-to-income band")
    lim = max(predicted.max(), actual.max()) * 1.15
    ax2.plot([0, lim], [0, lim], color=K.MUTED, linestyle="--", linewidth=1, label="perfect")
    ax2.plot(predicted, actual, color=BLUE, marker="o", label=best)
    ax2.set_xlim(0, lim)
    ax2.set_ylim(0, lim)
    ax2.set_title("Calibration on 2025")
    ax2.set_xlabel("Predicted probability of denial")
    ax2.set_ylabel("Share actually denied")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    K.save(fig, "experiments_error_analysis.png")


#SENSITIVITY
def build_sample(con, year, keep_government_loans=False, keep_missing=False):
    """Rebuild the analysis sample for one year under a different rule (same SQL as db.py)."""
    filters = [c for label, c in cfg.SAMPLE_FILTERS if not (keep_government_loans and "loan_type" in c)]
    complete = [c for label, c in cfg.COMPLETE_CASE
                if not (keep_missing and any(k in c for k in ("dti_bin", "ltv", "income_k", "property_value")))]
    where = " AND ".join(f"({c})" for c in filters + complete)
    d = con.execute(f"""
        SELECT a.app_id, a.year, a.state, a.lei, a.denied, a.race_group, a.age_bin, a.co_applicant,
               a.loan_type, a.dti_bin, a.ltv, a.income_k, a.loan_amount, a.property_value,
               a.term_bucket, a.conforming, a.aus, a.channel,
               t.tract_minority_pct, t.tract_income_pct, ln(NULLIF(t.msa_median_income, 0)) AS log_msa_income
        FROM applications a LEFT JOIN census_tracts t USING (year, census_tract)
        WHERE a.year = {int(year)} AND {where} ORDER BY a.app_id
    """).df()
    bad = (d.ltv <= 0) | (d.ltv > 150)
    d.loc[bad, "ltv"] = np.nan
    d["missing_finances"] = (d.dti_bin.isna() | d.ltv.isna() | ~(d.income_k > 0) | ~(d.property_value > 0)).astype(int)
    d["dti_bin"] = d.dti_bin.fillna("missing")
    d["log_income"] = np.log(d.income_k.where(d.income_k > 0) * 1000)
    d["log_loan_amount"] = np.log(d.loan_amount.where(d.loan_amount > 0))
    d["log_property_value"] = np.log(d.property_value.where(d.property_value > 0))
    for col in ("ltv", "log_income", "log_loan_amount", "log_property_value"):
        d[col] = d[col].fillna(d[col].median())      # only matters when keep_missing is on
    return d


def sensitivity(df):
    """Refit the adjusted regression for the test year under four different choices."""
    year = cfg.TEST_YEAR
    main = df[df.year == year]
    con = K.connect()
    lender_rank = con.execute(f"""
        SELECT lei FROM model_sample WHERE year IN ({", ".join(map(str, cfg.TRAIN_YEARS))})
        GROUP BY lei ORDER BY count(*) DESC
    """).df().lei.tolist()
    bucket = lambda d, n: d.lei.where(d.lei.isin(lender_rank[:n]), "OTHER")

    gov = build_sample(con, year, keep_government_loans=True)
    mis = build_sample(con, year, keep_missing=True)
    con.close()
    base = f"denied ~ {odds.GROUP_TERM} + {odds.CONTROLS}"
    specs = [
        ("main specification", main, base),
        ("50 largest lenders instead of 25", main.assign(lender_bucket=bucket(main, 50)), base),
        ("adding FHA, VA and USDA loans", gov.assign(lender_bucket=bucket(gov, cfg.TOP_N_LENDERS)), base + " + C(loan_type)"),
        ("keeping rows with missing finances", mis.assign(lender_bucket=bucket(mis, cfg.TOP_N_LENDERS)), base + " + missing_finances"),
    ]
    out = []
    for label, data, formula in specs:
        m = odds.fit(formula, odds.pool_constant_lenders(data))
        t = odds.group_odds_ratios(m)
        t.insert(0, "specification", label)
        t["n"] = int(m.nobs)
        t["denial_rate"] = data.denied.mean()
        t["converged"] = bool(m.mle_retvals["converged"])
        out.append(t)
        print(f"  sensitivity: {label} ({len(data):,} rows)")
    t = pd.concat(out, ignore_index=True)
    K.save_table(t[t.race_group.isin(cfg.GROUPS)].round(4), "experiments_sensitivity.csv")


def main():
    K.style()
    df = K.load_sample()
    df["dti_bin"] = df["dti_bin"].astype(str)

    print("A. EDA statistics")
    chi_square(df)
    distributions(df)
    correlations(df)
    print("B. Alternatives explored")
    rolling_validation(df)
    tuning(df)
    ablation(df)
    print("C. Error analysis")
    error_analysis(df)
    print("D. Sensitivity of the adjusted gap")
    sensitivity(df)


if __name__ == "__main__":
    main()