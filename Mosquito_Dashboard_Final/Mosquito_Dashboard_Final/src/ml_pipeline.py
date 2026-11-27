"""
ml_pipeline.py
==============
End-to-end Machine Learning pipeline for the Mosquito Dashboard project.

Task
----
Binary classification: predict **Outbreak_Risk** (1 = High Risk, 0 = Not High
Risk) for a given day/region from climate + epidemiological features. The
label is derived from the historic Mosquito_Population distribution
(top tertile = High Risk), which is exactly the same "risk" concept the
dashboard already visualizes on its Outbreak Risk Map.

The module is organised as small, independently-testable functions so it can
be:
    1. imported by app.py (dashboard) to retrain / re-use artifacts, or
    2. run directly:  `python src/ml_pipeline.py`

All artifacts (cleaned data, normalized data, splits, trained model,
metrics, predictions, graphs) are written to disk so the dashboard never has
to retrain on every page load.

Folder layout produced by this module (relative to project root):
    data/cleaned_dataset.xlsx
    data/normalized_dataset.xlsx
    data/training_data.xlsx
    data/testing_data.xlsx
    models/best_model.pkl
    models/preprocessing.pkl
    reports/model_metrics.xlsx
    reports/predictions.xlsx
    graphs/confusion_matrix.png
    graphs/roc_curve.png
    graphs/feature_importance.png
"""

from __future__ import annotations

import os
import pickle
import warnings
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend so this works inside Streamlit / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# XGBoost is optional - the pipeline degrades gracefully if it isn't installed.
try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    XGBOOST_AVAILABLE = False

# ----------------------------------------------------------------------
# PROJECT PATHS
# ----------------------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
GRAPHS_DIR = os.path.join(PROJECT_ROOT, "graphs")

RAW_EXCEL_PATH = os.path.join(DATA_DIR, "Mosquito_Dashboard_Data.xlsx")
RAW_SHEET_NAME = "Climate_Data"

# Columns of the raw dataset
NUMERIC_COLS = [
    "Temperature_C", "Humidity_pct", "Rainfall_mm", "WindSpeed_kmh",
    "Mosquito_Population", "Dengue_Cases",
]
CATEGORICAL_COLS = ["Country", "State"]
DATE_COL = "Date"
TARGET_COL = "Outbreak_Risk"

# Features actually fed to the models (Mosquito_Population is EXCLUDED
# because the target is derived from it - using it would leak the answer).
FEATURE_COLS = [
    "Temperature_C", "Humidity_pct", "Rainfall_mm", "WindSpeed_kmh",
    "Dengue_Cases", "Country", "State", "Month",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
RISK_QUANTILE = 0.66  # top tertile of historical Mosquito_Population = "High Risk"


def _ensure_dirs() -> None:
    """Create all output directories if they do not already exist."""
    for d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, GRAPHS_DIR):
        os.makedirs(d, exist_ok=True)


# ----------------------------------------------------------------------
# 1. DATA LOADING
# ----------------------------------------------------------------------
def load_raw_data(path: str = RAW_EXCEL_PATH, sheet: str = RAW_SHEET_NAME) -> pd.DataFrame:
    """Load the raw climate/mosquito dataset from the uploaded Excel workbook."""
    try:
        df = pd.read_excel(path, sheet_name=sheet)
    except Exception as exc:
        raise RuntimeError(f"Could not read dataset '{path}' (sheet '{sheet}'): {exc}") from exc

    # Standardise the Date column to a proper datetime dtype.
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    return df


# ----------------------------------------------------------------------
# 2. CLEANING: missing values, duplicates, outliers
# ----------------------------------------------------------------------
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numeric columns, mode for
    categorical columns. Rows with a missing Date are dropped since the
    date cannot be sensibly imputed."""
    df = df.copy()

    if DATE_COL in df.columns:
        df = df.dropna(subset=[DATE_COL])

    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"[clean] Removed {removed} duplicate row(s).")
    return df


def remove_outliers_iqr(df: pd.DataFrame, cols: List[str], multiplier: float = 3.0) -> pd.DataFrame:
    """Remove rows containing outliers in any of `cols`, using the IQR rule:
    a value is an outlier if it falls outside [Q1 - k*IQR, Q3 + k*IQR].
    A conservative multiplier (3.0) is used so that only genuinely extreme,
    likely-erroneous readings are dropped rather than natural variance."""
    df = df.copy()
    mask = pd.Series(True, index=df.index)

    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
        mask &= df[col].between(lower, upper)

    before = len(df)
    df = df[mask].reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"[clean] Removed {removed} outlier row(s).")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning stage: missing values -> duplicates -> outliers."""
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = remove_outliers_iqr(df, cols=["Temperature_C", "Humidity_pct", "Rainfall_mm",
                                       "WindSpeed_kmh", "Mosquito_Population", "Dengue_Cases"])
    return df


# ----------------------------------------------------------------------
# 3. FEATURE ENGINEERING + TARGET CREATION
# ----------------------------------------------------------------------
def add_target_and_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """Create the Month feature and the binary Outbreak_Risk target.

    Outbreak_Risk = 1 ("High Risk") if Mosquito_Population is in the top
    tertile of the historical distribution, else 0. The threshold is
    returned so it can be reused consistently at prediction time.
    """
    df = df.copy()
    df["Month"] = df[DATE_COL].dt.month

    threshold = float(df["Mosquito_Population"].quantile(RISK_QUANTILE))
    df[TARGET_COL] = (df["Mosquito_Population"] >= threshold).astype(int)
    return df, threshold


# ----------------------------------------------------------------------
# 4. ENCODING + SCALING
# ----------------------------------------------------------------------
def new_preprocessing(risk_threshold: float = 0.0) -> dict:
    """Return a plain ``dict`` holding every fitted object needed to
    transform raw new input the exact same way the training data was
    transformed, so predictions are consistent.

    IMPORTANT: this is a deliberately plain built-in ``dict`` rather than a
    custom class/dataclass. Any custom class or function pickles a
    reference to the module it was *defined* in at dump-time - which is
    ``__main__`` if this file is executed directly
    (``python src/ml_pipeline.py``) but ``src.ml_pipeline`` when imported by
    ``app.py``. Loading a pickle created in one context from the other
    would then fail with an ``AttributeError``/``ModuleNotFoundError``.
    ``dict`` is a built-in type with no such ambiguity, so
    ``preprocessing.pkl`` can always be loaded safely from either entry
    point. Fields are accessed with dict-key syntax, e.g. ``prep["scaler"]``.

    Keys:
        encoders            dict[str, LabelEncoder]  (Country, State)
        scaler              fitted MinMaxScaler
        feature_cols        list[str] - the model's expected feature order
        numeric_scale_cols  list[str] - columns the scaler was fit on
        risk_threshold      float - Mosquito_Population cutoff for High Risk
        country_options     dict[str, list[str]] - Country -> sorted States
    """
    return {
        "encoders": {},
        "scaler": None,
        "feature_cols": list(FEATURE_COLS),
        "numeric_scale_cols": [],
        "risk_threshold": risk_threshold,
        "country_options": {},
    }


def encode_categoricals(df: pd.DataFrame, prep: dict) -> pd.DataFrame:
    """Label-encode Country and State so tree/linear models can consume
    them. Encoders are stored on `prep` so the dashboard's manual-input
    form can encode new values identically."""
    df = df.copy()
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        prep["encoders"][col] = le
    return df


def scale_numeric(df: pd.DataFrame, prep: dict) -> pd.DataFrame:
    """Apply Min-Max scaling (0-1) to every numeric feature column used by
    the models (categoricals already encoded to integers are left as-is;
    the target column is never scaled)."""
    df = df.copy()
    scale_cols = [c for c in ["Temperature_C", "Humidity_pct", "Rainfall_mm",
                               "WindSpeed_kmh", "Dengue_Cases", "Month"] if c in df.columns]
    scaler = MinMaxScaler()
    df[scale_cols] = scaler.fit_transform(df[scale_cols])
    prep["scaler"] = scaler
    prep["numeric_scale_cols"] = scale_cols
    return df


# ----------------------------------------------------------------------
# 5. MAIN DATA-PROCESSING ENTRY POINT
# ----------------------------------------------------------------------
def process_data() -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Runs steps 1-4 end to end and writes cleaned_dataset.xlsx /
    normalized_dataset.xlsx. Returns (cleaned_df, normalized_df, prep)."""
    _ensure_dirs()

    raw_df = load_raw_data()
    cleaned_df = clean_dataset(raw_df)
    cleaned_df, threshold = add_target_and_features(cleaned_df)

    # Persist the cleaned (human-readable, still un-encoded) dataset.
    cleaned_out = cleaned_df.drop(columns=[]).copy()
    cleaned_out.to_excel(os.path.join(DATA_DIR, "cleaned_dataset.xlsx"), index=False)

    # Build the normalized dataset (encoded categoricals + scaled numerics).
    prep = new_preprocessing(risk_threshold=threshold)
    prep["country_options"] = (
        cleaned_df.groupby("Country")["State"].unique().apply(sorted).to_dict()
    )

    normalized_df = cleaned_df[FEATURE_COLS + [TARGET_COL]].copy()
    normalized_df = encode_categoricals(normalized_df, prep)
    normalized_df = scale_numeric(normalized_df, prep)

    normalized_df.to_excel(os.path.join(DATA_DIR, "normalized_dataset.xlsx"), index=False)

    return cleaned_df, normalized_df, prep


# ----------------------------------------------------------------------
# 6. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------
def split_and_save(normalized_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 train-test split (random_state=42) with stratification on the
    target so class balance is preserved in both splits. Saves both splits
    as Excel files."""
    train_df, test_df = train_test_split(
        normalized_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=normalized_df[TARGET_COL],
    )
    train_df.to_excel(os.path.join(DATA_DIR, "training_data.xlsx"), index=False)
    test_df.to_excel(os.path.join(DATA_DIR, "testing_data.xlsx"), index=False)
    return train_df, test_df


# ----------------------------------------------------------------------
# 7. MODEL TRAINING + EVALUATION
# ----------------------------------------------------------------------
def _build_candidate_models() -> Dict[str, object]:
    """Instantiate every candidate classifier. XGBoost is only included if
    the package is installed."""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, use_label_encoder=False, eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    else:
        print("[train] xgboost is not installed - skipping the XGBoost model.")
    return models


def train_and_evaluate(
    train_df: pd.DataFrame, test_df: pd.DataFrame, prep: dict
) -> Tuple[object, str, pd.DataFrame, pd.DataFrame]:
    """Train every candidate model, evaluate on the test split, pick the
    best model by F1 score, and persist all evaluation artifacts
    (model_metrics.xlsx, predictions.xlsx, best_model.pkl, graphs).

    Returns (best_model, best_model_name, metrics_df, predictions_df).
    """
    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    models = _build_candidate_models()
    metrics_rows = []
    fitted_models = {}
    proba_by_model = {}

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]

            metrics_rows.append({
                "Model Name": name,
                "Accuracy": accuracy_score(y_test, preds),
                "Precision": precision_score(y_test, preds, zero_division=0),
                "Recall": recall_score(y_test, preds, zero_division=0),
                "F1 Score": f1_score(y_test, preds, zero_division=0),
            })
            fitted_models[name] = model
            proba_by_model[name] = proba
        except Exception as exc:  # keep going even if one model fails
            print(f"[train] Skipping '{name}' due to an error: {exc}")

    if not fitted_models:
        raise RuntimeError("No model could be trained successfully.")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    metrics_df.to_excel(os.path.join(REPORTS_DIR, "model_metrics.xlsx"), index=False)

    # ---- pick the best model (highest F1 score) ----
    best_name = metrics_df.iloc[0]["Model Name"]
    best_model = fitted_models[best_name]
    best_proba = proba_by_model[best_name]
    best_preds = best_model.predict(X_test)

    # ---- predictions.xlsx ----
    predictions_df = pd.DataFrame({
        "Actual Value": y_test.values,
        "Predicted Value": best_preds,
        "Prediction Probability": best_proba,
    })
    predictions_df.to_excel(os.path.join(REPORTS_DIR, "predictions.xlsx"), index=False)

    # ---- graphs ----
    _save_confusion_matrix(y_test, best_preds, best_name)
    _save_roc_curve(y_test, best_proba, best_name)
    _save_feature_importance(best_model, best_name, FEATURE_COLS)

    # ---- persist model + preprocessing artifacts ----
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "wb") as f:
        pickle.dump({"model": best_model, "name": best_name}, f)
    with open(os.path.join(MODELS_DIR, "preprocessing.pkl"), "wb") as f:
        pickle.dump(prep, f)

    return best_model, best_name, metrics_df, predictions_df


# ----------------------------------------------------------------------
# 8. GRAPHS
# ----------------------------------------------------------------------
def _save_confusion_matrix(y_true, y_pred, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not High Risk", "High Risk"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def _save_roc_curve(y_true, y_proba, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})", color="#00BBF9", linewidth=2.5)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig)


def _save_feature_importance(model, model_name: str, feature_names: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    order = np.argsort(importances)
    ax.barh(np.array(feature_names)[order], importances[order], color="#7B2FF7")
    ax.set_xlabel("Relative Importance")
    ax.set_title(f"Feature Importance — {model_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPHS_DIR, "feature_importance.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# 9. FULL PIPELINE ENTRY POINT
# ----------------------------------------------------------------------
def run_full_pipeline() -> dict:
    """Runs the complete pipeline end-to-end and returns a summary dict.
    Safe to call repeatedly (e.g. from a Streamlit 'Retrain' button)."""
    try:
        cleaned_df, normalized_df, prep = process_data()
        train_df, test_df = split_and_save(normalized_df)
        best_model, best_name, metrics_df, predictions_df = train_and_evaluate(train_df, test_df, prep)

        return {
            "success": True,
            "total_records": len(cleaned_df),
            "train_records": len(train_df),
            "test_records": len(test_df),
            "best_model_name": best_name,
            "metrics_df": metrics_df,
            "predictions_df": predictions_df,
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def load_artifacts() -> dict:
    """Load every artifact the dashboard needs to display results and run
    live predictions. Returns a dict that always has an 'ok' flag and never
    raises, so the dashboard can show a friendly message instead of
    crashing if some artifact is missing (e.g. before the first training
    run)."""
    artifacts: dict = {"ok": True, "errors": []}

    def _safe(label, fn):
        try:
            return fn()
        except Exception as exc:
            artifacts["errors"].append(f"{label}: {exc}")
            return None

    artifacts["metrics_df"] = _safe(
        "model_metrics.xlsx", lambda: pd.read_excel(os.path.join(REPORTS_DIR, "model_metrics.xlsx"))
    )
    artifacts["predictions_df"] = _safe(
        "predictions.xlsx", lambda: pd.read_excel(os.path.join(REPORTS_DIR, "predictions.xlsx"))
    )
    artifacts["cleaned_df"] = _safe(
        "cleaned_dataset.xlsx", lambda: pd.read_excel(os.path.join(DATA_DIR, "cleaned_dataset.xlsx"))
    )
    artifacts["train_df"] = _safe(
        "training_data.xlsx", lambda: pd.read_excel(os.path.join(DATA_DIR, "training_data.xlsx"))
    )
    artifacts["test_df"] = _safe(
        "testing_data.xlsx", lambda: pd.read_excel(os.path.join(DATA_DIR, "testing_data.xlsx"))
    )

    def _load_model():
        with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
            return pickle.load(f)

    def _load_prep():
        with open(os.path.join(MODELS_DIR, "preprocessing.pkl"), "rb") as f:
            return pickle.load(f)

    model_bundle = _safe("best_model.pkl", _load_model)
    artifacts["model"] = model_bundle["model"] if model_bundle else None
    artifacts["model_name"] = model_bundle["name"] if model_bundle else None
    artifacts["prep"] = _safe("preprocessing.pkl", _load_prep)

    for graph in ("confusion_matrix.png", "roc_curve.png", "feature_importance.png"):
        path = os.path.join(GRAPHS_DIR, graph)
        artifacts[graph] = path if os.path.exists(path) else None

    artifacts["ok"] = artifacts["model"] is not None and artifacts["prep"] is not None
    return artifacts


def transform_manual_input(input_dict: dict, prep: dict) -> pd.DataFrame:
    """Transform a single manual-input record (raw, human-readable values)
    into the exact encoded + scaled feature row the trained model expects.

    input_dict keys: Country, State, Temperature_C, Humidity_pct,
    Rainfall_mm, WindSpeed_kmh, Dengue_Cases, Month
    """
    row = {col: input_dict[col] for col in FEATURE_COLS}
    df = pd.DataFrame([row])

    # Encode categoricals using the SAME encoders fitted during training.
    for col in CATEGORICAL_COLS:
        le = prep["encoders"][col]
        raw_val = str(df.at[0, col])
        if raw_val in le.classes_:
            df[col] = le.transform([raw_val])
        else:
            # Unseen category at inference time - fall back to the most
            # frequent (first) known class rather than crashing.
            df[col] = le.transform([le.classes_[0]])

    # Scale numeric columns with the SAME fitted scaler.
    df[prep["numeric_scale_cols"]] = prep["scaler"].transform(df[prep["numeric_scale_cols"]])

    return df[FEATURE_COLS]


if __name__ == "__main__":
    summary = run_full_pipeline()
    if summary["success"]:
        print("\n✅ Pipeline completed successfully.")
        print(f"   Total records   : {summary['total_records']}")
        print(f"   Training records: {summary['train_records']}")
        print(f"   Testing records : {summary['test_records']}")
        print(f"   Best model      : {summary['best_model_name']}")
        print("\nModel comparison:")
        print(summary["metrics_df"].to_string(index=False))
    else:
        print(f"\n❌ Pipeline failed: {summary['error']}")
