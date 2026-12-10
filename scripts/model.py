"""Step 6: predictive models that never see race.

    python scripts/05_models.py

Trains on 2022-2024 and tests on 2025 (a time split: the model is always
scored on a year it has never seen). Four models, simplest first:
  baseline   logistic regression on debt-to-income band only  <- the bar to beat
  logistic   logistic regression on every feature
  rf         random forest
  hgb        gradient-boosted trees
A random 15% of the training years is held out as a validation set. It is used
only to pick each model's probability cut-off, so the 2025 test set is touched once.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import common as K
import config as cfg


def make_pipeline(model, features):
    numeric = [f for f in features if f in K.NUMERIC]
    categorical = [f for f in features if f in K.CATEGORICAL]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return Pipeline([("prep", prep), ("model", model)])


MODELS = {
    "baseline": (K.BASELINE_FEATURES, LogisticRegression(max_iter=1000)),
    "logistic": (K.FEATURES, LogisticRegression(max_iter=2000)),
    "rf": (K.FEATURES, RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=25, max_samples=0.5,
        n_jobs=-1, random_state=cfg.RANDOM_STATE)),
    "hgb": (K.FEATURES, HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, random_state=cfg.RANDOM_STATE)),
}


def main():
    df = K.load_sample()
    df["dti_bin"] = df["dti_bin"].astype(str)

    # Leakage guard: nothing known only after the decision may be a feature.
    banned = {c.replace("-", "_") for c in cfg.POST_DECISION_FIELDS} | {
        "race_group", "derived_race", "derived_ethnicity", "derived_sex", "age_bin", "denied",
        "action_taken", "preapproval_requested"}
    assert not banned & set(K.FEATURES), f"leaky or protected feature: {banned & set(K.FEATURES)}"

    train_all = df[df.year.isin(cfg.TRAIN_YEARS)]
    test = df[df.year == cfg.TEST_YEAR]
    train, val = train_test_split(train_all, test_size=0.15, stratify=train_all[K.TARGET],
                                  random_state=cfg.RANDOM_STATE)
    print(f"train {len(train):,} | validation {len(val):,} | test ({cfg.TEST_YEAR}) {len(test):,}")
    print(f"denial rate: train {train.denied.mean():.2%}, test {test.denied.mean():.2%}")

    preds = pd.concat([
        val[["app_id", "year", "race_group", K.TARGET]].assign(split="validation"),
        test[["app_id", "year", "race_group", K.TARGET]].assign(split="test"),
    ])
    rows, fitted = [], {}
    for name, (features, model) in MODELS.items():
        pipe = make_pipeline(model, features).fit(train[features], train[K.TARGET])
        fitted[name] = pipe
        p_val = pipe.predict_proba(val[features])[:, 1]
        p_test = pipe.predict_proba(test[features])[:, 1]
        threshold = K.best_f1_threshold(val[K.TARGET], p_val)
        rows.append({"model": name, "n_features": len(features),
                     "validation_roc_auc": K.evaluate(val[K.TARGET], p_val, threshold)["roc_auc"],
                     **{f"test_{k}": v for k, v in K.evaluate(test[K.TARGET], p_test, threshold).items()}})
        preds[f"p_{name}"] = list(p_val) + list(p_test)
        print(f"  {name:<9} test ROC-AUC {rows[-1]['test_roc_auc']:.3f}  F1 {rows[-1]['test_f1']:.3f}")

    metrics = pd.DataFrame(rows).rename(columns={"test_threshold": "threshold"})
    K.save_table(metrics.round(4), "model_metrics.csv")
    preds.to_parquet(cfg.PROCESSED / "predictions.parquet", index=False)
    print("  saved   data/processed/predictions.parquet")

    # Which inputs does the best model lean on? Shuffle one feature at a time on
    # test data and measure how much ROC-AUC falls. Model chosen on validation AUC.
    best = metrics.sort_values("validation_roc_auc").model.iloc[-1]
    sample = test.sample(min(30_000, len(test)), random_state=cfg.RANDOM_STATE)
    imp = permutation_importance(fitted[best], sample[K.FEATURES], sample[K.TARGET],
                                 scoring="roc_auc", n_repeats=5, random_state=cfg.RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": K.FEATURES, "auc_drop": imp.importances_mean,
                                "std": imp.importances_std, "model": best})
                  .sort_values("auc_drop", ascending=False))
    K.save_table(importance.round(5), "feature_importance.csv")

    print("\n" + metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
