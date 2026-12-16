"""
German Credit Rating — three-model comparison:
Logistic Regression vs Decision Tree vs Random Forest.
Target: 1 = BAD credit (the risk event we want to catch), 0 = good.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ml", "german_credit.csv")
TARGET = "Credit class"          # 1 = good, 0 = bad in the raw file
DROP = ["Credit classification", "Check ACCT"]   # label text; duplicate of CHK_ACCT dummy


def load_german(path: str = DATA_PATH):
    df = pd.read_csv(path)
    for c in df.select_dtypes(include=["object", "string"]):
        df[c] = df[c].astype(str).str.strip()
    y = (df[TARGET] == 0).astype(int).rename("Bad credit")       # 1 = bad
    X = pd.get_dummies(df.drop(columns=[TARGET, *DROP]), drop_first=True, dtype=float)
    return df, X, y


def build_models(seed: int = 42, max_depth: int = 4, n_trees: int = 500, balanced: bool = True):
    cw = "balanced" if balanced else None
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=cw)),
        "Decision Tree": DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20,
                                                class_weight=cw, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=n_trees, max_features="sqrt", min_samples_leaf=5,
                                                class_weight=cw, random_state=seed, n_jobs=-1),
    }


def metrics_at(y_true, prob, cut):
    pred = (prob >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Cut-off": cut,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Sensitivity (Recall)": recall_score(y_true, pred),
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "F1": f1_score(y_true, pred, zero_division=0),
        "AUC": roc_auc_score(y_true, prob),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }


def youden_cutoff(y_true, prob):
    fpr, tpr, thr = roc_curve(y_true, prob)
    j = tpr - fpr
    return float(min(thr[np.argmax(j)], 1.0))


def gain_lift(y_true, prob, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y_true), "p": prob}).sort_values("p", ascending=False)
    d["decile"] = np.ceil(np.arange(1, len(d) + 1) / len(d) * bins).astype(int)
    g = d.groupby("decile")["y"].agg(["count", "sum"])
    g["Cumulative % of bads captured (Gain)"] = g["sum"].cumsum() / g["sum"].sum() * 100
    g["% of population"] = g["count"].cumsum() / g["count"].sum() * 100
    g["Lift"] = g["Cumulative % of bads captured (Gain)"] / g["% of population"]
    return g.rename(columns={"count": "Customers", "sum": "Bad customers"})


def run_comparison(test_size=0.3, seed=42, max_depth=4, n_trees=500, balanced=True):
    df, X, y = load_german()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    models = build_models(seed, max_depth, n_trees, balanced)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = {"X": X, "y": y, "X_te": X_te, "y_te": y_te, "models": {}, "table_05": {}, "table_youden": {}}
    for name_, m in models.items():
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
        cut = youden_cutoff(y_te, prob)
        fpr, tpr, _ = roc_curve(y_te, prob)
        out["models"][name_] = {
            "model": m, "prob": prob, "youden": cut, "fpr": fpr, "tpr": tpr,
            "cv_auc": cross_val_score(models[name_], X, y, cv=cv, scoring="roc_auc").mean(),
            "gain": gain_lift(y_te, prob),
        }
        out["table_05"][name_] = metrics_at(y_te, prob, 0.5)
        out["table_youden"][name_] = metrics_at(y_te, prob, cut)
    out["table_05"] = pd.DataFrame(out["table_05"]).T
    out["table_youden"] = pd.DataFrame(out["table_youden"]).T
    for name_ in models:
        out["table_youden"].loc[name_, "5-fold CV AUC"] = out["models"][name_]["cv_auc"]

    # Interpretability
    lr = out["models"]["Logistic Regression"]["model"][-1]
    out["lr_coef"] = pd.DataFrame({"Coefficient (standardised)": lr.coef_[0],
                                   "Odds ratio per 1 SD": np.exp(lr.coef_[0])},
                                  index=X.columns).sort_values("Coefficient (standardised)", key=abs, ascending=False)
    out["rf_importance"] = pd.Series(out["models"]["Random Forest"]["model"].feature_importances_,
                                     index=X.columns).sort_values(ascending=False)
    out["dt_importance"] = pd.Series(out["models"]["Decision Tree"]["model"].feature_importances_,
                                     index=X.columns).sort_values(ascending=False)
    out["class_balance"] = y.value_counts().rename({0: "Good", 1: "Bad"})
    out["raw"] = df
    return out


def tree_rules(out, max_depth=4) -> str:
    from sklearn.tree import export_text
    return export_text(out["models"]["Decision Tree"]["model"], feature_names=list(out["X"].columns),
                       max_depth=max_depth)
