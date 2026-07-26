"""
Money Mule Detection on the PaySim dataset.

Detects accounts behaving like "money mules" — accounts that receive money and
immediately forward it, hiding a fraud trail. Fraud is only ~0.13% of the data,
so we optimise for recall and AUC-PR rather than accuracy.

Run:
    python src/train.py --data data/PS_20174392719_1491204439457_log.csv

Dataset: PaySim on Kaggle (ealaxi/paysim1)
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def load_data(path):
    """Load the PaySim CSV into a DataFrame."""
    print(f"Loading data from {path} ...")
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} transactions.")
    return df


def engineer_features(df):
    """
    Build features that capture mule / pass-through behaviour.

    Fraud in PaySim only ever happens in TRANSFER and CASH_OUT transactions,
    so we focus there. The strongest signals are 'balance errors' — cases where
    the account balances before and after a transaction don't add up.
    """
    print("Filtering to TRANSFER and CASH_OUT (where fraud lives) ...")
    df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    # Encode the two remaining transaction types as 0/1
    df["type_CASH_OUT"] = (df["type"] == "CASH_OUT").astype(int)

    # Balance-error features: the money in vs. money out should reconcile.
    # When it doesn't, that's a strong fraud signal.
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    # Mule "zero-out" flag: account emptied completely after sending money out.
    df["origEmptiedOut"] = ((df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)).astype(int)

    # Whole balance moved in one go.
    df["movedWholeBalance"] = (df["amount"] == df["oldbalanceOrg"]).astype(int)

    feature_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "type_CASH_OUT",
        "errorBalanceOrig",
        "errorBalanceDest",
        "origEmptiedOut",
        "movedWholeBalance",
    ]

    X = df[feature_cols]
    y = df["isFraud"]

    print(f"Working set: {len(df):,} rows, fraud rate = {y.mean() * 100:.3f}%")
    return X, y, feature_cols


def evaluate(name, model, X_test, y_test):
    """Print the metrics that actually matter for imbalanced fraud data."""
    preds = model.predict(X_test)
    # Probability of the positive (fraud) class for AUC-PR / AUC-ROC
    proba = model.predict_proba(X_test)[:, 1]

    print(f"\n{'=' * 55}\n{name}\n{'=' * 55}")
    print(classification_report(y_test, preds, digits=4))
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, preds))
    print(f"AUC-PR  (main metric): {average_precision_score(y_test, proba):.4f}")
    print(f"AUC-ROC              : {roc_auc_score(y_test, proba):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        required=True,
        help="Path to the PaySim CSV file.",
    )
    parser.add_argument(
        "--shap",
        action="store_true",
        help="Run SHAP explainability on the XGBoost model (needs `shap` installed).",
    )
    args = parser.parse_args()

    df = load_data(args.data)
    X, y, feature_cols = engineer_features(df)

    # Stratified split keeps the rare fraud cases represented in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    # ---- Model 1: Logistic Regression (baseline) ----
    # Scale features so logistic regression behaves. class_weight balances the
    # rare fraud class.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logreg = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    logreg.fit(X_train_scaled, y_train)
    evaluate("Logistic Regression (baseline)", logreg, X_test_scaled, y_test)

    # ---- Model 2: Random Forest ----
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test)

    # ---- Model 3: XGBoost (usually the best) ----
    try:
        from xgboost import XGBClassifier

        # scale_pos_weight handles imbalance without needing SMOTE.
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        xgb = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        xgb.fit(X_train, y_train)
        evaluate("XGBoost", xgb, X_test, y_test)

        # ---- SHAP explainability (the standout touch) ----
        if args.shap:
            import shap

            print("\nComputing SHAP values (this may take a minute) ...")
            explainer = shap.TreeExplainer(xgb)
            sample = X_test.sample(min(2000, len(X_test)), random_state=RANDOM_STATE)
            shap_values = explainer.shap_values(sample)
            print("Mean |SHAP| per feature (higher = more influence on fraud calls):")
            importance = np.abs(shap_values).mean(axis=0)
            for feat, imp in sorted(
                zip(feature_cols, importance), key=lambda t: t[1], reverse=True
            ):
                print(f"  {feat:<22} {imp:.4f}")
    except ImportError:
        print("\n[skip] xgboost not installed — run `pip install xgboost` to include it.")


if __name__ == "__main__":
    main()
