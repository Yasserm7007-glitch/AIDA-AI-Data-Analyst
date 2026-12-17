import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import json
import html
from datetime import datetime
import plotly.express as px
from dotenv import load_dotenv
from google import genai
from io import BytesIO

# Machine Learning
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    classification_report, mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.inspection import permutation_importance

load_dotenv()

# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AIDA | AI Data Analyst",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. CUSTOM STYLE
# ==================================================

st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #4F8BF9;
    }

    .subtitle {
        font-size: 17px;
        color: #888888;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🦅 AIDA</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Autonomous Intelligent Data Analyst'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==================================================
# 4. DATA LOADING ENGINE
# ==================================================

@st.cache_data
def load_data(file):

    filename = file.name.lower()

    if filename.endswith(".csv"):

        encodings = [
            "utf-8-sig",
            "utf-8",
            "cp1252",
            "latin1"
        ]

        last_error = None

        for encoding in encodings:

            try:
                file.seek(0)

                df = pd.read_csv(
                    file,
                    sep=None,
                    engine="python",
                    encoding=encoding
                )

                if df.empty:
                    raise ValueError(
                        "The uploaded CSV is empty."
                    )

                return df

            except UnicodeDecodeError as error:
                last_error = error

        raise ValueError(
            f"Unable to decode CSV file: {last_error}"
        )

    elif filename.endswith((".xlsx", ".xls")):

        file.seek(0)
        return pd.read_excel(file)

    else:
        raise ValueError(
            "Unsupported file format."
        )


# ==================================================
# 5. DATA CLEANING
# ==================================================

def clean_column_names(df):

    df = df.copy()

    df.columns = (
        df.columns.astype(str)
        .str.strip()
    )

    return df


def get_data_quality(df):

    blank_strings = df.apply(
        lambda col: col.astype("string").str.strip().eq("").fillna(False)
    )
    missing_mask = df.isna() | blank_strings

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing": int(missing_mask.sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "memory": round(
            df.memory_usage(deep=True).sum() / 1024**2,
            2
        )
    }


def get_categorical_columns(df):
    return [
        col for col in df.columns
        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(df[col])
        )
    ]


def analyze_data_quality(df):
    """Profile data-quality issues without modifying the uploaded dataset."""

    def is_non_analytical_column(col):
        name = str(col).strip().lower()
        return (
            name.startswith("unnamed:")
            or name in {"id", "index", "record_id", "participant_id", "user_id"}
            or name.endswith("_id")
        )

    analysis_df = df[[c for c in df.columns if not is_non_analytical_column(c)]].copy()
    blank_strings = df.apply(
        lambda col: col.astype("string").str.strip().eq("").fillna(False)
    )
    missing_mask = df.isna() | blank_strings
    missing_by_column = missing_mask.sum()
    duplicate_rows = int(df.duplicated().sum())

    possible_numeric_text = []
    numeric_series = {}
    numeric_text_details = {}

    for col in analysis_df.columns:
        series = analysis_df[col]
        if pd.api.types.is_numeric_dtype(series):
            numeric_series[col] = pd.to_numeric(series, errors="coerce")
        elif (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            cleaned = (
                series.astype("string")
                .str.strip()
                .str.replace(",", "", regex=False)
                .str.replace(r"[$£€]", "", regex=True)
            )
            converted = pd.to_numeric(cleaned, errors="coerce")
            non_missing_count = int(series.notna().sum())
            numeric_count = int(converted.notna().sum())

            # Flag columns that are predominantly numeric, even if a few
            # invalid strings (e.g. "many" or "5 units") are present.
            if non_missing_count >= 4 and numeric_count / non_missing_count >= 0.50:
                possible_numeric_text.append(col)
                numeric_series[col] = converted
                numeric_text_details[col] = {
                    "Numeric-looking values": numeric_count,
                    "Non-numeric values": non_missing_count - numeric_count,
                }

    outlier_counts = {}
    for col, series in numeric_series.items():
        values = series.dropna()
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            outlier_counts[col] = 0
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_counts[col] = int(((values < lower) | (values > upper)).sum())

    inconsistent_values = {}
    for col in get_categorical_columns(analysis_df):
        values = analysis_df[col].dropna().astype(str)
        normalized = values.str.strip().str.casefold()
        variants = pd.DataFrame({"raw": values, "normalized": normalized})
        variant_counts = variants.groupby("normalized")["raw"].nunique()
        count = int((variant_counts > 1).sum())
        if count:
            inconsistent_values[col] = count

    # Email validation: only inspect columns whose names indicate email.
    email_columns = [
        col for col in df.columns
        if any(token in str(col).strip().lower() for token in ("email", "e-mail"))
    ]
    invalid_emails = {}
    email_pattern = r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
    for col in email_columns:
        values = df[col].dropna().astype(str).str.strip()
        values = values[values.ne("")]
        invalid = values[~values.str.match(email_pattern, na=False)]
        if not invalid.empty:
            invalid_emails[col] = {
                "count": int(len(invalid)),
                "examples": invalid.head(5).tolist(),
            }

    # Date validation: inspect columns with date/time-like names and object
    # columns containing date-looking values. Known date columns are parsed
    # with errors='coerce'; original data is never changed.
    date_columns = [
        col for col in df.columns
        if any(token in str(col).strip().lower() for token in ("date", "time", "timestamp"))
    ]
    invalid_dates = {}
    for col in date_columns:
        series = df[col]
        present = series.dropna()
        if present.empty:
            continue
        parsed = pd.to_datetime(present, errors="coerce", format="mixed")
        invalid = present[parsed.isna()]
        if not invalid.empty:
            invalid_dates[col] = {
                "count": int(len(invalid)),
                "examples": invalid.astype(str).head(5).tolist(),
            }

    # Built-in domain/business rules. These checks flag suspicious values;
    # they never modify the uploaded dataframe.
    business_rule_issues = {}
    for col in df.columns:
        name = str(col).strip().lower()
        values = pd.to_numeric(df[col], errors="coerce")
        present = values.notna()
        invalid = pd.Series(False, index=df.index)
        rule = None

        if name in {"age", "customer_age"}:
            invalid = present & ((values < 0) | (values > 120))
            rule = "Age should be between 0 and 120."
        elif name in {"membership_years", "tenure_years", "years_of_membership"}:
            invalid = present & (values < 0)
            rule = "Membership duration should not be negative."
        elif name in {"quantity", "qty", "units", "visits_per_month",
                      "returns_count", "support_tickets"}:
            invalid = present & (values < 0)
            rule = "Count/quantity values should not be negative."
        elif name in {"sales_amount", "amount", "revenue", "price",
                      "average_basket_value", "basket_value"}:
            invalid = present & (values < 0)
            rule = "Monetary values should not be negative."
        elif name in {"discount_usage_rate", "discount_rate", "conversion_rate"}:
            invalid = present & ((values < 0) | (values > 1))
            rule = "Rate values should be between 0 and 1."

        if rule and invalid.any():
            business_rule_issues[col] = {
                "count": int(invalid.sum()),
                "rule": rule,
                "examples": values[invalid].head(5).tolist(),
            }

    total_cells = max(df.shape[0] * max(df.shape[1], 1), 1)
    missing_ratio = float(missing_by_column.sum()) / total_cells
    duplicate_ratio = duplicate_rows / max(len(df), 1)
    numeric_total = sum(int(series.notna().sum()) for series in numeric_series.values())
    outlier_ratio = sum(outlier_counts.values()) / max(numeric_total, 1)
    type_ratio = len(possible_numeric_text) / max(len(analysis_df.columns), 1)

    consistency_denominator = sum(
        int(analysis_df[col].notna().sum()) for col in inconsistent_values
    )
    consistency_ratio = sum(inconsistent_values.values()) / max(consistency_denominator, 1)

    invalid_email_count = sum(item["count"] for item in invalid_emails.values())
    email_total = sum(int(df[col].notna().sum()) for col in email_columns)
    email_ratio = invalid_email_count / max(email_total, 1)

    invalid_date_count = sum(item["count"] for item in invalid_dates.values())
    date_total = sum(int(df[col].notna().sum()) for col in date_columns)
    date_ratio = invalid_date_count / max(date_total, 1)

    business_issue_count = sum(item["count"] for item in business_rule_issues.values())
    business_total = max(len(df), 1) * max(len(business_rule_issues), 1)
    business_ratio = business_issue_count / business_total

    # Weighted screening score: every detected issue class contributes.
    penalties = (
        0.25 * min(missing_ratio, 1)
        + 0.15 * min(duplicate_ratio, 1)
        + 0.15 * min(outlier_ratio, 1)
        + 0.10 * min(type_ratio, 1)
        + 0.10 * min(consistency_ratio, 1)
        + 0.10 * min(email_ratio, 1)
        + 0.075 * min(date_ratio, 1)
        + 0.075 * min(business_ratio, 1)
    )
    score = round(max(0.0, min(100.0, 100 * (1 - penalties))), 1)

    return {
        "missing_by_column": missing_by_column,
        "duplicate_rows": duplicate_rows,
        "outlier_counts": outlier_counts,
        "possible_numeric_text": possible_numeric_text,
        "numeric_text_details": numeric_text_details,
        "inconsistent_values": inconsistent_values,
        "invalid_emails": invalid_emails,
        "invalid_dates": invalid_dates,
        "business_rule_issues": business_rule_issues,
        "score": score,
    }


def build_detailed_issue_report(data, dq):
    """Create row-level, explainable findings for the cleaned dataset."""
    findings = []

    def add(row_pos, column, issue, value, reason, recommendation):
        findings.append({
            "Issue": issue,
            "Excel Row": int(row_pos) + 2,
            "DataFrame Index": str(data.index[int(row_pos)]),
            "Column": str(column),
            "Observed Value": "<missing>" if pd.isna(value) else str(value)[:250],
            "Why Flagged": reason,
            "Recommended Action": recommendation,
        })

    # Missing values (including whitespace-only strings).
    blank_mask = data.apply(
        lambda col: col.astype("string").str.strip().eq("").fillna(False)
    )
    missing_mask = data.isna() | blank_mask
    for col in data.columns:
        positions = np.flatnonzero(missing_mask[col].to_numpy())
        for pos in positions:
            add(pos, col, "Missing value", data.iloc[pos][col],
                "The cleaned value is empty or null.",
                "Check the source record; impute only when the field's business meaning supports it, otherwise retain as missing.")

    # Fully duplicated records (report the repeated occurrence, not the first copy).
    duplicate_mask = data.duplicated(keep="first")
    for pos in np.flatnonzero(duplicate_mask.to_numpy()):
        add(pos, "Multiple columns", "Duplicate row", "Full row repeated",
            "This row duplicates an earlier complete record.",
            "Compare both records with the source system before removing either one.")

    # Numerical outliers using the same 1.5 x IQR screening rule.
    for col, flagged_count in dq.get("outlier_counts", {}).items():
        if not flagged_count or col not in data.columns:
            continue
        raw = data[col]
        if pd.api.types.is_numeric_dtype(raw):
            values = pd.to_numeric(raw, errors="coerce")
        else:
            cleaned = (raw.astype("string").str.strip()
                       .str.replace(",", "", regex=False)
                       .str.replace(r"[$£€]", "", regex=True))
            values = pd.to_numeric(cleaned, errors="coerce")
        valid = values.dropna()
        if len(valid) < 4:
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = values.lt(lower) | values.gt(upper)
        for pos in np.flatnonzero(mask.fillna(False).to_numpy()):
            add(pos, col, "Potential outlier", data.iloc[pos][col],
                f"Value is outside the 1.5 × IQR bounds ({lower:.4g} to {upper:.4g}). This is a review flag, not proof of an error.",
                "Validate against the source system and business context; do not cap or delete automatically.")

    # Built-in business-rule violations.
    for col in data.columns:
        name = str(col).strip().lower()
        values = pd.to_numeric(data[col], errors="coerce")
        present = values.notna()
        mask = pd.Series(False, index=data.index)
        rule = None
        if name in {"age", "customer_age"}:
            mask = present & ((values < 0) | (values > 120))
            rule = "Age should be between 0 and 120."
        elif name in {"membership_years", "tenure_years", "years_of_membership", "quantity", "qty", "units", "visits_per_month", "returns_count", "support_tickets"}:
            mask = present & (values < 0)
            rule = "Count/duration values should not be negative."
        elif name in {"sales_amount", "amount", "revenue", "price", "average_basket_value", "basket_value"}:
            mask = present & (values < 0)
            rule = "Monetary values should not be negative."
        elif name in {"discount_usage_rate", "discount_rate", "conversion_rate"}:
            mask = present & ((values < 0) | (values > 1))
            rule = "Rate values should be between 0 and 1."
        if rule:
            for pos in np.flatnonzero(mask.fillna(False).to_numpy()):
                add(pos, col, "Business-rule violation", data.iloc[pos][col], rule,
                    "Confirm the correct value and applicable business rule with the data owner before correcting it.")

    # Invalid email values.
    email_pattern = r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
    for col in data.columns:
        if not any(token in str(col).strip().lower() for token in ("email", "e-mail")):
            continue
        for pos, value in enumerate(data[col].tolist()):
            if pd.isna(value) or str(value).strip() == "":
                continue
            if not re.fullmatch(email_pattern, str(value).strip()):
                add(pos, col, "Invalid email", value,
                    "The value does not match the expected email address structure.",
                    "Verify the address against the customer/source record; do not invent a replacement.")

    # Invalid dates.
    for col in data.columns:
        if not any(token in str(col).strip().lower() for token in ("date", "time", "timestamp")):
            continue
        present_positions = [i for i, v in enumerate(data[col].tolist()) if pd.notna(v) and str(v).strip()]
        if not present_positions:
            continue
        present_values = data.iloc[present_positions][col]
        parsed = pd.to_datetime(present_values, errors="coerce", format="mixed")
        for pos in present_positions:
            if pd.isna(parsed.loc[data.index[pos]]):
                add(pos, col, "Invalid date/time", data.iloc[pos][col],
                    "The value could not be parsed as a valid date/time.",
                    "Confirm the intended date and format from the source record; retain as missing if unknown.")

    # Numeric-looking text that still contains non-numeric values.
    for col in dq.get("possible_numeric_text", []):
        if col not in data.columns:
            continue
        raw = data[col]
        cleaned = (raw.astype("string").str.strip()
                   .str.replace(",", "", regex=False)
                   .str.replace(r"[$£€]", "", regex=True))
        converted = pd.to_numeric(cleaned, errors="coerce")
        bad = raw.notna() & cleaned.ne("") & converted.isna()
        for pos in np.flatnonzero(bad.fillna(False).to_numpy()):
            add(pos, col, "Unconverted numeric-looking text", data.iloc[pos][col],
                "The column is mostly numeric, but this value could not be converted safely.",
                "Check units and source documentation; enter a correction only when the true numeric value is known.")

    # Text variants that differ only by case or surrounding whitespace.
    categorical = get_categorical_columns(data)
    for col in categorical:
        values = data[col]
        present = values.notna()
        normalized = values.astype("string").str.strip().str.casefold()
        pairs = pd.DataFrame({"raw": values.astype("string"), "normalized": normalized})
        variant_groups = pairs[present].groupby("normalized")["raw"].nunique()
        variant_keys = set(variant_groups[variant_groups > 1].index.tolist())
        variant_mask = present & normalized.isin(variant_keys)
        for pos in np.flatnonzero(variant_mask.fillna(False).to_numpy()):
            add(pos, col, "Inconsistent text variant", data.iloc[pos][col],
                "This category has capitalization/whitespace variants elsewhere in the same column.",
                "Standardize only after confirming the variants represent the same category.")

    columns = ["Issue", "Excel Row", "DataFrame Index", "Column", "Observed Value", "Why Flagged", "Recommended Action"]
    return pd.DataFrame(findings, columns=columns)

# ==================================================
# 6. MACHINE LEARNING ENGINE
# ==================================================

def suggest_target_column(data):
    """Suggest a likely target using transparent name and structure heuristics."""
    excluded = {"id", "index", "record_id", "user_id", "customer_id", "participant_id"}
    usable = [c for c in data.columns if c.lower().strip() not in excluded and not c.lower().strip().startswith("unnamed:") and not c.lower().strip().endswith("_id")]
    if not usable:
        return None, 0.0, "No eligible target column was found."

    preferred_names = [
        "target", "label", "class", "outcome", "result", "status",
        "churn", "default", "survived", "approved", "is_fraud",
        "sales_amount", "revenue", "price", "sales", "profit", "score"
    ]
    by_name = {c.lower().strip(): c for c in usable}
    for name in preferred_names:
        if name in by_name:
            return by_name[name], 0.95, f"Matched a common target name: {name}."

    # A final column is only a weak suggestion, never treated as certainty.
    candidate = usable[-1]
    non_null = data[candidate].dropna()
    if len(non_null) < 2 or non_null.nunique() < 2:
        return None, 0.0, "No target with at least two distinct values was found."
    return candidate, 0.45, "Suggested the last eligible column as a low-confidence candidate. Please verify it."


def parse_numeric_text(series):
    """Parse numbers stored as text with simple trailing units (e.g. '10 KM')."""
    text = series.astype("string").str.strip()
    # Only accept a number at the beginning and optional alphabetic/unit suffix.
    # Colon-based times such as 00:42:59 and 4:17 min/km are intentionally not parsed.
    pattern = r"^([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:[A-Za-z%/]+)?$"
    extracted = text.str.extract(pattern, expand=False)
    return pd.to_numeric(extracted.str.replace(",", "", regex=False), errors="coerce")


def infer_ml_task(target):
    values = target.dropna()
    if values.empty or values.nunique() < 2:
        return None

    # Numeric strings with units (e.g. '10 KM') are numeric targets, not classes.
    numeric_values = (
        pd.to_numeric(values, errors="coerce")
        if pd.api.types.is_numeric_dtype(values)
        else parse_numeric_text(values)
    )
    numeric_ratio = float(numeric_values.notna().mean()) if len(values) else 0.0

    if numeric_ratio >= 0.80:
        clean_numeric = numeric_values.dropna()
        unique_count = clean_numeric.nunique()
        # Small-cardinality integer targets are more likely categories.
        is_integer_like = np.all(np.isclose(clean_numeric % 1, 0))
        if is_integer_like and unique_count <= min(20, max(2, int(len(clean_numeric) * 0.05))):
            return "Classification"
        return "Regression"

    return "Classification"


def prepare_ml_features(X):
    """Normalize mixed Excel/CSV columns before sklearn preprocessing."""
    X = X.copy()
    for col in X.columns:
        series = X[col]
        if (pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)):
            text = series.astype("string").str.strip()
            numeric = parse_numeric_text(text)
            non_missing = int(text.notna().sum())
            numeric_count = int(numeric.notna().sum())
            # Convert genuinely numeric-looking text, including values with units.
            if non_missing and numeric_count / non_missing >= 0.80:
                X[col] = numeric
            else:
                # Mixed Python types can break most_frequent imputation; use strings.
                X[col] = text.astype(object).where(text.notna(), np.nan)
    return X


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    transformers = []
    if numeric_features:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipe, numeric_features))
    if categorical_features:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipe, categorical_features))
    if not transformers:
        raise ValueError("No usable feature columns remain after excluding the target and identifiers.")
    return ColumnTransformer(transformers, remainder="drop")


def predict_with_decision_threshold(model, X, threshold=None, positive_label=None):
    """Predict labels with an optional training-selected binary decision threshold."""
    if threshold is None or positive_label is None or not hasattr(model, "predict_proba"):
        return model.predict(X)

    classes = list(getattr(model, "classes_", []))
    if len(classes) != 2 or positive_label not in classes:
        return model.predict(X)

    probabilities = model.predict_proba(X)
    positive_index = classes.index(positive_label)
    positive_probabilities = probabilities[:, positive_index]
    negative_label = next(label for label in classes if label != positive_label)

    return np.where(positive_probabilities >= float(threshold), positive_label, negative_label)


def run_ml_experiment(data, target_col, task, feature_cols, test_size=0.2, random_state=42):
    """Compare models using CV on training data, then evaluate once on a holdout set."""
    if not feature_cols:
        raise ValueError("Select at least one feature column.")
    if target_col in feature_cols:
        raise ValueError("The target column cannot also be selected as a feature.")

    work = data[feature_cols + [target_col]].copy()
    work = work.replace(r"^\s*$", np.nan, regex=True)
    work = work.dropna(subset=[target_col])
    if len(work) < 12:
        raise ValueError("At least 12 rows with a non-missing target are required for a reliable train/test split.")

    X = prepare_ml_features(work[feature_cols].copy())
    y = work[target_col].copy()
    usable_features = [c for c in X.columns if X[c].notna().any() and X[c].nunique(dropna=True) > 1]
    X = X[usable_features]
    if X.shape[1] == 0:
        raise ValueError("All selected features are empty or constant.")

    if task == "Classification":
        y = y.astype(str)
        class_counts = y.value_counts()
        if len(class_counts) < 2:
            raise ValueError("Classification requires at least two target classes.")
        if class_counts.min() < 2:
            rare_classes = class_counts[class_counts < 2].index.astype(str).tolist()
            raise ValueError("Classification cannot proceed because a class has fewer than 2 rows: " + ", ".join(rare_classes[:5]))
        n_classes = len(class_counts)
        expected_test_rows = int(np.ceil(len(y) * test_size))
        expected_train_rows = len(y) - expected_test_rows
        if expected_test_rows < n_classes or expected_train_rows < n_classes:
            raise ValueError(f"The selected test size leaves too few rows for {n_classes} classes.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight="balanced", n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=random_state, class_weight="balanced", n_jobs=-1),
        }
        n_splits = min(5, int(y_train.value_counts().min()))
        if n_splits < 2:
            raise ValueError("Not enough examples per class in the training split for cross-validation.")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_scoring = "f1_macro"
        cv_label = "CV Macro F1"
        higher_is_better = True
    else:
        y = parse_numeric_text(y)
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if len(y) < 12:
            raise ValueError("Not enough valid numeric target values for regression.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(),
            "Decision Tree": DecisionTreeRegressor(random_state=random_state),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
            "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
        }
        n_splits = min(5, len(X_train))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_scoring = "neg_root_mean_squared_error"
        cv_label = "CV RMSE"
        higher_is_better = False

    results, fitted, cv_values = [], {}, {}
    for model_name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator)
        ])
        try:
            # Model selection happens only inside the training partition.
            scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=1)
            score_values = scores if higher_is_better else -scores
            cv_mean = float(np.mean(score_values))
            cv_std = float(np.std(score_values))

            # Fit on the full training partition; holdout is used only for final reporting.
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            row = {"Model": model_name, cv_label: cv_mean, "CV Std": cv_std}
            if task == "Classification":
                row.update({
                    "Accuracy": accuracy_score(y_test, predictions),
                    "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
                    "Precision (macro)": precision_score(y_test, predictions, average="macro", zero_division=0),
                    "Recall (macro)": recall_score(y_test, predictions, average="macro", zero_division=0),
                    "F1 (macro)": f1_score(y_test, predictions, average="macro", zero_division=0),
                    "F1 (weighted)": f1_score(y_test, predictions, average="weighted", zero_division=0),
                })
            else:
                row.update({
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
                    "R²": r2_score(y_test, predictions) if len(y_test) > 1 else np.nan,
                })
            results.append(row)
            fitted[model_name] = pipeline
            cv_values[model_name] = {"mean": cv_mean, "std": cv_std}
        except Exception as exc:
            results.append({"Model": model_name, "Error": str(exc)[:180]})

    metrics = pd.DataFrame(results)
    successful = metrics[~metrics.get("Error", pd.Series(index=metrics.index, dtype=object)).notna()].copy()
    if successful.empty:
        errors = metrics[metrics.get("Error", pd.Series(index=metrics.index, dtype=object)).notna()]
        details_text = "; ".join(f"{r['Model']}: {r['Error']}" for _, r in errors.iterrows())
        raise ValueError("All candidate models failed. " + (details_text or "Check target and feature columns."))

    successful = successful.sort_values(cv_label, ascending=not higher_is_better)
    failed = metrics[metrics.get("Error", pd.Series(index=metrics.index, dtype=object)).notna()].copy()
    metrics = pd.concat([successful, failed], ignore_index=True)
    best_name = successful.iloc[0]["Model"]
    best_model = fitted[best_name]

    # Tune a binary decision threshold using out-of-fold probabilities from the
    # training partition only. The untouched holdout remains reserved for evaluation.
    decision_threshold = None
    positive_label = None
    if task == "Classification" and len(pd.Series(y_train).unique()) == 2 and hasattr(best_model, "predict_proba"):
        class_counts_train = y_train.value_counts()
        yes_like = [label for label in class_counts_train.index if str(label).strip().casefold() in {"yes", "true", "1", "churn"}]
        positive_label = yes_like[0] if yes_like else class_counts_train.idxmin()
        try:
            oof_probabilities = cross_val_predict(
                Pipeline([
                    ("preprocessor", build_preprocessor(X_train)),
                    ("model", models[best_name])
                ]),
                X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
            )
            class_order = list(best_model.classes_)
            positive_index = class_order.index(positive_label)
            positive_oof = oof_probabilities[:, positive_index]
            candidate_thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
            threshold_scores = []
            for candidate in candidate_thresholds:
                candidate_predictions = np.where(
                    positive_oof >= candidate,
                    positive_label,
                    next(label for label in class_order if label != positive_label)
                )
                threshold_scores.append(
                    f1_score(y_train, candidate_predictions, average="macro", zero_division=0)
                )
            best_threshold_index = int(np.argmax(threshold_scores))
            decision_threshold = float(candidate_thresholds[best_threshold_index])
        except Exception:
            decision_threshold = 0.50

    best_predictions = predict_with_decision_threshold(
        best_model, X_test, decision_threshold, positive_label
    )

    if task == "Classification":
        metrics["Decision Threshold"] = np.nan
        selected_row = metrics["Model"].eq(best_name)
        metrics.loc[selected_row, "Accuracy"] = accuracy_score(y_test, best_predictions)
        metrics.loc[selected_row, "Balanced Accuracy"] = balanced_accuracy_score(y_test, best_predictions)
        metrics.loc[selected_row, "Precision (macro)"] = precision_score(
            y_test, best_predictions, average="macro", zero_division=0
        )
        metrics.loc[selected_row, "Recall (macro)"] = recall_score(
            y_test, best_predictions, average="macro", zero_division=0
        )
        metrics.loc[selected_row, "F1 (macro)"] = f1_score(
            y_test, best_predictions, average="macro", zero_division=0
        )
        metrics.loc[selected_row, "F1 (weighted)"] = f1_score(
            y_test, best_predictions, average="weighted", zero_division=0
        )
        metrics.loc[selected_row, "Decision Threshold"] = (
            decision_threshold if decision_threshold is not None else np.nan
        )

    prediction_results = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": pd.Series(best_predictions).reset_index(drop=True),
    })

    confusion = None
    class_report = None
    if task == "Classification":
        class_labels = sorted(pd.Series(y).astype(str).unique().tolist())
        confusion_values = confusion_matrix(y_test, best_predictions, labels=class_labels)
        confusion = pd.DataFrame(confusion_values,
            index=[f"Actual: {label}" for label in class_labels],
            columns=[f"Predicted: {label}" for label in class_labels])
        report = classification_report(y_test, best_predictions, labels=class_labels,
            output_dict=True, zero_division=0)
        class_report = pd.DataFrame(report).T.reset_index().rename(columns={"index": "Class"})

    best_cv = cv_values[best_name]
    cv_summary = {"metric": "Macro F1" if task == "Classification" else "RMSE",
                  "mean": best_cv["mean"], "std": best_cv["std"], "folds": n_splits,
                  "selection": "Models ranked by cross-validation on training data only."}

    importance_df = pd.DataFrame()
    try:
        scoring = "f1_macro" if task == "Classification" else "neg_root_mean_squared_error"
        perm = permutation_importance(best_model, X_test, y_test, n_repeats=5,
            random_state=random_state, scoring=scoring, n_jobs=1)
        importance_df = pd.DataFrame({"Feature": X_test.columns,
            "Importance": perm.importances_mean,
            "Importance Std": perm.importances_std}).sort_values("Importance", ascending=False)
    except Exception:
        pass

    # Keep a compact training-data profile so prediction uploads can be checked
    # for out-of-range numeric values and unseen categorical levels.
    feature_profile = {}
    for column in X_train.columns:
        series = X_train[column]
        if pd.api.types.is_numeric_dtype(series):
            numeric_values = pd.to_numeric(series, errors="coerce").dropna()
            feature_profile[column] = {
                "kind": "numeric",
                "min": float(numeric_values.min()) if not numeric_values.empty else None,
                "max": float(numeric_values.max()) if not numeric_values.empty else None,
            }
        else:
            levels = series.dropna().astype(str).unique().tolist()
            feature_profile[column] = {"kind": "categorical", "levels": levels}

    details = {"confusion_matrix": confusion, "class_report": class_report,
        "cv_summary": cv_summary, "importance": importance_df,
        "predictions": prediction_results, "feature_profile": feature_profile,
        "decision_threshold": decision_threshold, "positive_label": positive_label}
    return metrics, best_name, best_model, len(X_train), len(X_test), usable_features, details


def make_ml_run_signature(data, target_col, task, feature_cols, test_size):
    """Fingerprint the dataset and ML configuration to prevent stale results."""
    import hashlib
    data_hash = pd.util.hash_pandas_object(data, index=True).values.tobytes()
    payload = repr((tuple(data.columns), target_col, task, tuple(feature_cols), float(test_size))).encode("utf-8")
    return hashlib.sha256(data_hash + payload).hexdigest()


# ==================================================
# 6. REPORTING & SMART INSIGHTS HELPERS
# ==================================================

def make_export_filename(original_name, export_type, extension):
    """Build consistent export names from the uploaded source filename."""
    base = os.path.splitext(os.path.basename(str(original_name or "Dataset")))[0].strip()
    base = re.sub(r"[\\/:*?\"<>|]+", "_", base).strip(" ._") or "Dataset"
    suffix = str(export_type).strip().replace(" ", "_")
    ext = str(extension).lstrip(".")
    return f"{base}_AIDA_{suffix}.{ext}"


def build_analysis_summary(data, quality_info):
    """Build factual analysis insights locally; no external AI calls are made here."""
    numeric = data.select_dtypes(include=np.number)
    categorical = data.select_dtypes(include=["object", "category", "bool"])
    quality_details = analyze_data_quality(data)
    def is_identifier(column):
        name = str(column).strip().lower()
        return name.startswith("unnamed:") or name in {"id", "index", "record_id", "participant_id", "user_id"} or name.endswith("_id")
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "missing_values": int(quality_info.get("missing", data.isna().sum().sum())) if isinstance(quality_info, dict) else int(data.isna().sum().sum()),
        "duplicate_rows": int(quality_info.get("duplicates", data.duplicated().sum())) if isinstance(quality_info, dict) else int(data.duplicated().sum()),
        "quality_score": (quality_details.get("score") if isinstance(quality_details, dict) else None),
        "numeric": {},
        "categorical": {},
        "correlations": [],
        "ml": None,
    }
    for col in numeric.columns:
        series = numeric[col].dropna()
        if not series.empty:
            summary["numeric"][str(col)] = {
                "sum": float(series.sum()),
                "mean": float(series.mean()),
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
            }
    for col in [c for c in categorical.columns if not is_identifier(c)][:8]:
        counts = data[col].fillna("(Missing)").astype(str).value_counts().head(10)
        summary["categorical"][str(col)] = [
            {"value": str(k), "count": int(v)} for k, v in counts.items()
        ]
    if len(numeric.columns) >= 2:
        corr = numeric.corr(numeric_only=True)
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                value = corr.iloc[i, j]
                if pd.notna(value):
                    summary["correlations"].append({
                        "column_1": str(cols[i]), "column_2": str(cols[j]),
                        "correlation": float(value)
                    })
        summary["correlations"].sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return summary


def build_report_payload(data, quality_info):
    summary = build_analysis_summary(data, quality_info)
    dq = analyze_data_quality(data)
    issue_report = build_detailed_issue_report(data, dq)
    summary["data_quality"] = {
        "score": dq.get("score"),
        "missing_by_column": {str(k): int(v) for k, v in dq.get("missing_by_column", {}).items() if int(v) > 0},
        "duplicate_rows": int(dq.get("duplicate_rows", 0)),
        "outlier_counts": {str(k): int(v) for k, v in dq.get("outlier_counts", {}).items() if int(v) > 0},
        "possible_numeric_text": list(dq.get("possible_numeric_text", [])),
        "numeric_text_details": dq.get("numeric_text_details", {}),
        "inconsistent_values": dq.get("inconsistent_values", {}),
        "invalid_emails": dq.get("invalid_emails", {}),
        "invalid_dates": dq.get("invalid_dates", {}),
        "business_rule_issues": dq.get("business_rule_issues", {}),
        "detailed_issues": issue_report.head(500).to_dict(orient="records"),
        "detailed_issue_count": int(len(issue_report)),
    }
    ml = st.session_state.get("aida_ml_results")
    summary["ml_status"] = "completed" if ml else "not_run_in_this_session"
    if ml:
        details = ml.get("details", {}) or {}
        metrics = ml.get("metrics")
        def frame_records(value):
            return value.to_dict(orient="records") if isinstance(value, pd.DataFrame) else None
        summary["ml"] = {
            "task": ml.get("task"), "target": ml.get("target"),
            "best_model": ml.get("best_name"),
            "train_rows": ml.get("train_rows"), "test_rows": ml.get("test_rows"),
            "features": ml.get("features", []),
            "metrics": frame_records(metrics) if isinstance(metrics, pd.DataFrame) else metrics,
            "cross_validation": details.get("cv_summary"),
            "decision_threshold": details.get("decision_threshold"),
            "positive_label": details.get("positive_label"),
            "confusion_matrix": details.get("confusion_matrix").to_dict() if isinstance(details.get("confusion_matrix"), pd.DataFrame) else None,
            "per_class_metrics": frame_records(details.get("class_report")),
            "feature_importance": frame_records(details.get("importance")),
            "holdout_predictions_sample": frame_records(details.get("predictions").head(100)) if isinstance(details.get("predictions"), pd.DataFrame) else None,
        }
    return {
        "application": "AIDA | AI Data Analyst",
        "generated_at": summary["created_at"],
        "source_filename": st.session_state.get("aida_source_filename", "Dataset"),
        "dataset": {"rows": int(data.shape[0]), "columns": [str(c) for c in data.columns]},
        "analysis_summary": summary,
        "ai_conversation": st.session_state.get("aida_chat_history", []),
    }



def build_docx_report(payload):
    """Create an editable Word report with analysis, ML results, and chat history."""
    from docx import Document
    from docx.shared import Inches, Pt

    def display_report_value(value):
        if value is None:
            return "N/A"
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(float(value)):
                return "N/A"
            return f"{float(value):.3f}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, str) and value.strip().lower() in {"nan", "none", "null", "inf", "-inf"}:
            return "N/A"
        return str(value)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)

    title = doc.add_heading("AIDA | Complete Analysis Report", 0)
    title.alignment = 1
    doc.add_paragraph(f"Generated: {payload.get('generated_at', 'N/A')}")

    dataset = payload.get("dataset", {})
    doc.add_heading("Dataset Overview", level=1)
    doc.add_paragraph(f"Rows: {dataset.get('rows', 'N/A')}")
    doc.add_paragraph(f"Columns: {', '.join(dataset.get('columns', []))}")

    summary = payload.get("analysis_summary", {})
    doc.add_heading("Analysis Summary", level=1)
    for key, value in summary.items():
        if key in ("created_at", "numeric", "categorical", "correlations", "ml"):
            continue
        doc.add_paragraph(f"{key.replace('_', ' ').title()}: {value}")

    numeric = summary.get("numeric", {})
    if numeric:
        doc.add_heading("Numeric Summary", level=1)
        for column, stats in numeric.items():
            doc.add_heading(str(column), level=2)
            doc.add_paragraph("; ".join(f"{k}: {v}" for k, v in stats.items()))

    categorical = summary.get("categorical", {})
    if categorical:
        doc.add_heading("Categorical Distributions", level=1)
        for column, values in categorical.items():
            doc.add_heading(str(column), level=2)
            for item in values:
                doc.add_paragraph(f"{item.get('value')}: {item.get('count')}", style="List Bullet")

    correlations = summary.get("correlations", [])
    if correlations:
        doc.add_heading("Top Correlations", level=1)
        for item in correlations:
            doc.add_paragraph(
                f"{item.get('column_1')} ↔ {item.get('column_2')}: "
                f"{item.get('correlation')}", style="List Bullet"
            )

    dq = summary.get("data_quality", {})
    doc.add_heading("Data Quality Assessment", level=1)
    doc.add_paragraph(f"Data-quality screening score: {dq.get('score', 'N/A')}/100")
    doc.add_paragraph("Interpretation: this is a weighted screening indicator, not a certification of data readiness or model suitability. Review missing values, duplicates, outliers, and business context separately.")
    doc.add_paragraph(f"Detailed issues detected: {dq.get('detailed_issue_count', 0)} (up to 500 are retained in the report payload).")
    for key in ("missing_by_column", "outlier_counts", "inconsistent_values", "invalid_emails", "invalid_dates", "business_rule_issues"):
        values = dq.get(key) or {}
        if values:
            doc.add_heading(key.replace('_', ' ').title(), level=2)
            for column, value in values.items():
                doc.add_paragraph(f"{column}: {value}", style="List Bullet")
    issue_rows = dq.get("detailed_issues", [])
    if issue_rows:
        doc.add_heading("Detailed Issue Register (first 500 rows)", level=2)
        headers = list(issue_rows[0].keys())
        table = doc.add_table(rows=1, cols=len(headers)); table.style = "Light Shading Accent 1"
        for cell, header in zip(table.rows[0].cells, headers): cell.text = str(header)
        for item in issue_rows[:100]:
            cells = table.add_row().cells
            for cell, header in zip(cells, headers): cell.text = str(item.get(header, ""))[:250]

    ml = summary.get("ml")
    doc.add_heading("Machine Learning Results", level=1)
    if ml:
        for key in ("task", "target", "best_model", "train_rows", "test_rows", "decision_threshold", "positive_label", "cross_validation"):
            if ml.get(key) is not None: doc.add_paragraph(f"{key.replace('_', ' ').title()}: {display_report_value(ml[key])}")
        doc.add_paragraph("Features: " + ", ".join(map(str, ml.get("features", []))))
        for title_text, key in (("Model Comparison", "metrics"), ("Per-Class Metrics", "per_class_metrics"), ("Feature Importance", "feature_importance"), ("Holdout Actual vs Predicted (sample)", "holdout_predictions_sample")):
            records = ml.get(key) or []
            if records:
                doc.add_heading(title_text, level=2)
                headers = list(records[0].keys()); table = doc.add_table(rows=1, cols=len(headers)); table.style = "Light Shading Accent 1"
                for cell, header in zip(table.rows[0].cells, headers): cell.text = str(header)
                for item in records[:100]:
                    cells = table.add_row().cells
                    for cell, header in zip(cells, headers): cell.text = display_report_value(item.get(header, ""))[:180]
        if ml.get("confusion_matrix"):
            doc.add_heading("Confusion Matrix", level=2)
            doc.add_paragraph(str(ml["confusion_matrix"]))
    else:
        doc.add_paragraph("No Machine Learning experiment was run in this session. Train and evaluate a model from the Machine Learning page, then export the report again to include its actual metrics, validation results, threshold, and predictions.")

    doc.add_heading("AI Assistant Conversation", level=1)
    conversation = payload.get("ai_conversation", [])
    if conversation:
        for message in conversation:
            speaker = "User" if message.get("role") == "user" else "AIDA"
            para = doc.add_paragraph()
            para.add_run(f"{speaker}: ").bold = True
            para.add_run(str(message.get("content", "")))
    else:
        doc.add_paragraph("No conversation messages were recorded in this session.")

    output = BytesIO()
    doc.save(output)
    output.seek(0)
    return output.getvalue()


def build_pdf_report(payload):
    """Create a polished Arabic/English PDF with charts, tables and readable chat."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
        TableStyle, Image, PageBreak, KeepTogether)
    import arabic_reshaper
    from bidi.algorithm import get_display

    font_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".fonts",
    "NotoSansArabic_Condensed-Regular.ttf"
    )

    if not os.path.exists(font_path):
        raise RuntimeError(f"Arabic font not found: {font_path}")

    if "AIDAArabic" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("AIDAArabic", font_path))

    def rtl(value):
        text = html.unescape(str(value if value is not None else ""))
        if re.search(r"[\u0600-\u06FF]", text):
            return get_display(arabic_reshaper.reshape(text))
        return text

    def clean_markdown(value):
        text = html.unescape(str(value if value is not None else ""))
        text = re.sub(r"```.*?```", "[code omitted]", text, flags=re.S)
        text = re.sub(r"`([^`]*)`", r"\1", text)
        text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
        text = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), text)
        text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)|_([^_]+)_", lambda m: m.group(1) or m.group(2), text)
        text = re.sub(r"^\s*[-*+]\s+", "• ", text, flags=re.M)
        text = re.sub(r"^\s*\d+[.)]\s+", "• ", text, flags=re.M)
        text = text.replace("&quot;", '"').replace("&amp;", "&")
        return text.strip()

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="AidaTitle", parent=styles["Title"], fontName="AIDAArabic",
        fontSize=21, leading=27, alignment=TA_CENTER, textColor=colors.HexColor("#2457A6"), spaceAfter=8))
    styles.add(ParagraphStyle(name="AidaH1", parent=styles["Heading1"], fontName="AIDAArabic",
        fontSize=14, leading=19, textColor=colors.HexColor("#2457A6"), spaceBefore=12, spaceAfter=7))
    styles.add(ParagraphStyle(name="AidaH2", parent=styles["Heading2"], fontName="AIDAArabic",
        fontSize=11, leading=15, spaceBefore=7, spaceAfter=4))
    styles.add(ParagraphStyle(name="AidaBody", parent=styles["BodyText"], fontName="AIDAArabic",
        fontSize=8.5, leading=13, spaceAfter=5, alignment=TA_RIGHT))
    styles.add(ParagraphStyle(name="AidaSmall", parent=styles["BodyText"], fontName="AIDAArabic",
        fontSize=7.5, leading=10, textColor=colors.HexColor("#555555")))
    # Dedicated high-contrast table header style: Paragraph text colors override
    # ReportLab TableStyle TEXTCOLOR, so header cells need their own white style.
    styles.add(ParagraphStyle(name="AidaTableHeader", parent=styles["BodyText"], fontName="AIDAArabic",
        fontSize=8.5, leading=11, textColor=colors.white, alignment=TA_CENTER,
        spaceBefore=0, spaceAfter=0))

    def para(value, style="AidaBody"):
        escaped = html.escape(rtl(value)).replace("\n", "<br/>")
        return Paragraph(escaped, styles[style])

    def display_value(value):
        """Format report values clearly; missing numeric values appear as N/A."""
        if value is None:
            return "N/A"
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(float(value)):
                return "N/A"
            return f"{float(value):.3f}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, str) and value.strip().lower() in {"nan", "none", "null", "inf", "-inf"}:
            return "N/A"
        return str(value)

    def make_table(rows, widths=None, compact=False):
        shaped = []
        for row_index, row in enumerate(rows):
            cell_style = "AidaTableHeader" if row_index == 0 else "AidaSmall"
            shaped.append([para(display_value(cell), cell_style) for cell in row])
        t = Table(shaped, colWidths=widths, repeatRows=1, hAlign="LEFT")
        pad = 5 if compact else 7
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), "AIDAArabic"),
            ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#D5DCE5")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F5FA")]),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING", (0,0), (-1,-1), 4), ("RIGHTPADDING", (0,0), (-1,-1), 4),
            ("TOPPADDING", (0,0), (-1,0), 7), ("BOTTOMPADDING", (0,0), (-1,0), 7),
            ("TOPPADDING", (0,1), (-1,-1), pad), ("BOTTOMPADDING", (0,1), (-1,-1), pad),
        ]))
        return t

    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=38, leftMargin=38,
        topMargin=38, bottomMargin=42, title="AIDA Complete Analysis Report", author="AIDA")
    story = []
    summary = payload.get("analysis_summary", {}) or {}
    dataset = payload.get("dataset", {}) or {}
    story += [para("AIDA | Complete Analysis Report", "AidaTitle"),
              para(f"Generated: {payload.get('generated_at', 'N/A')}", "AidaSmall"), Spacer(1, 10)]

    story.append(para("1. Executive Summary", "AidaH1"))
    rows = [["Metric", "Result"], ["Dataset rows", f"{dataset.get('rows', 'N/A'):,}" if isinstance(dataset.get('rows'), (int,float)) else dataset.get('rows','N/A')],
        ["Columns", len(dataset.get("columns", []))], ["Missing values", summary.get("missing_values", "N/A")],
        ["Duplicate rows", summary.get("duplicate_rows", "N/A")],
        ["Data quality score", (f"{summary['quality_score']:.1f}/100" if isinstance(summary.get("quality_score"), (int,float)) else "Not available")]]
    story.append(make_table(rows, [3.0*inch, 3.0*inch]))

    dq = summary.get("data_quality", {}) or {}
    story.append(para("2. Data Quality Assessment", "AidaH1"))
    story.append(para(f"Data-quality screening score: {dq.get('score', 'N/A')}/100 | Detailed flagged issues: {dq.get('detailed_issue_count', 0)}", "AidaBody"))
    story.append(para("Important: this weighted screening score is not a certification of data readiness or ML suitability. Assess missingness mechanisms, duplicates, outliers, target definition, leakage risk, and business context before modeling.", "AidaSmall"))
    dq_rows = [["Check", "Findings"]]
    for label, key in (("Missing by column", "missing_by_column"), ("Duplicates", "duplicate_rows"), ("Potential outliers", "outlier_counts"), ("Numeric-looking text", "numeric_text_details"), ("Inconsistent categories", "inconsistent_values"), ("Invalid emails", "invalid_emails"), ("Invalid dates", "invalid_dates"), ("Business-rule issues", "business_rule_issues")):
        value = dq.get(key)
        if value:
            dq_rows.append([label, str(value)[:1200]])
    if len(dq_rows) > 1: story.append(make_table(dq_rows, [1.65*inch, 4.35*inch]))
    issue_rows = dq.get("detailed_issues", []) or []
    if issue_rows:
        story.append(para("Detailed Issue Register (first 100 findings)", "AidaH2"))
        issue_headers = ["Excel Row", "Column", "Issue", "Observed Value", "Recommended Action"]
        issue_table = [["Excel Row", "Column", "Issue", "Observed Value", "Recommended Action"]]
        for item in issue_rows[:100]: issue_table.append([str(item.get(k, ""))[:180] for k in issue_headers])
        story.append(make_table(issue_table, [0.55*inch, 0.9*inch, 1.0*inch, 1.3*inch, 2.25*inch]))

    numeric = summary.get("numeric", {}) or {}
    if numeric:
        story.append(para("3. Numeric Analysis", "AidaH1"))
        rows = [["Column", "Total", "Average", "Minimum", "Maximum"]]
        for col, stats in numeric.items():
            rows.append([str(col), *[f"{stats.get(k, 0):,.2f}" for k in ("sum", "mean", "min", "max")]])
        story.append(make_table(rows, [1.45*inch, 1.15*inch, 1.15*inch, 1.1*inch, 1.1*inch]))

    categorical = summary.get("categorical", {}) or {}
    chart_images = []
    for col, values in list(categorical.items())[:5]:
        if not values:
            continue
        labels = [str(v.get("value", ""))[:24] for v in values[:10]]
        counts = [int(v.get("count", 0)) for v in values[:10]]
        fig, ax = plt.subplots(figsize=(7.0, 2.8))
        ax.bar(labels, counts)
        ax.set_title(f"{col} distribution")
        ax.set_ylabel("Records")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        buff = BytesIO(); fig.savefig(buff, format="png", dpi=150, bbox_inches="tight"); plt.close(fig); buff.seek(0)
        chart_images.append(Image(buff, width=6.3*inch, height=2.5*inch))
    if chart_images:
        story.append(para("4. Visual Analysis", "AidaH1"))
        for chart in chart_images:
            story.append(chart); story.append(Spacer(1, 6))

    correlations = summary.get("correlations", []) or []
    if correlations:
        story.append(para("5. Strongest Numeric Correlations", "AidaH1"))
        rows = [["Variable 1", "Variable 2", "Correlation"]]
        rows += [[x.get("column_1", ""), x.get("column_2", ""), f"{x.get('correlation', 0):.3f}"] for x in correlations[:8]]
        story.append(make_table(rows, [2.2*inch, 2.2*inch, 1.3*inch]))

    ml = summary.get("ml")
    story.append(para("6. Machine Learning Results", "AidaH1"))
    if ml:
        for key in ("task", "target", "best_model", "train_rows", "test_rows"):
            if ml.get(key) is not None:
                story.append(para(f"{key.replace('_',' ').title()}: {ml[key]}", "AidaBody"))
        if ml.get("features"):
            story.append(para("Features: " + ", ".join(map(str, ml["features"])), "AidaSmall"))
        if ml.get("cross_validation"):
            story.append(para("Cross-validation: " + str(ml["cross_validation"]), "AidaSmall"))
        if ml.get("decision_threshold") is not None:
            story.append(para(f"Decision threshold for {ml.get('positive_label')}: {ml['decision_threshold']:.3f} (selected using training-only out-of-fold predictions).", "AidaSmall"))
        metrics = ml.get("metrics")
        if isinstance(metrics, list) and metrics:
            # Split wide model-comparison output into two compact tables so labels
            # and model names remain readable on A4 portrait pages.
            keys = list(metrics[0].keys())
            normalized = {str(k).lower().replace("_", " ").replace("(", "").replace(")", "").strip(): k for k in keys}
            def find_key(*names):
                return next((normalized[n.lower()] for n in names if n.lower() in normalized), None)
            model_key = find_key("model", "estimator", "model name") or keys[0]
            validation_keys = [k for k in (find_key("cv macro f1", "cross validation macro f1"), find_key("cv std", "cross validation std"), find_key("accuracy"), find_key("balanced accuracy")) if k is not None]
            quality_keys = [k for k in (find_key("precision macro", "macro precision"), find_key("recall macro", "macro recall"), find_key("f1 macro", "macro f1"), find_key("f1 weighted", "weighted f1"), find_key("decision threshold", "threshold")) if k is not None]
            story.append(para("Model Comparison (scores rounded to 3 decimals)", "AidaH2"))
            for subtitle, selected in (("Validation & Accuracy", validation_keys), ("Class-Metric Summary", quality_keys)):
                selected = [k for k in selected if k != model_key]
                if selected:
                    rows = [["Model"] + [str(k).replace("_", " ") for k in selected]]
                    rows += [[str(item.get(model_key, ""))] + [display_value(item.get(k, "")) for k in selected] for item in metrics]
                    story.append(para(subtitle, "AidaSmall"))
                    first_width = 1.35*inch
                    remaining = max(0.5*inch, (6.25*inch-first_width)/len(selected))
                    story.append(make_table(rows, [first_width]+[remaining]*len(selected), compact=True))
        elif metrics:
            story.append(para(clean_markdown(metrics), "AidaSmall"))

        # Serialized confusion matrix uses predicted labels as outer keys and
        # actual labels as inner keys. Strip existing prefixes before rendering.
        matrix = ml.get("confusion_matrix")
        if isinstance(matrix, dict) and matrix:
            def axis_label(value):
                value = str(value).strip()
                value = re.sub(r"^(actual|predicted)\s*:\s*", "", value, flags=re.I)
                return value
            predicted_labels = list(matrix.keys())
            first_inner = next(iter(matrix.values()))
            actual_labels = list(first_inner.keys()) if isinstance(first_inner, dict) else []
            if actual_labels:
                rows = [["Actual \\ Predicted", *[axis_label(x) for x in predicted_labels]]]
                for actual in actual_labels:
                    rows.append([axis_label(actual), *[matrix.get(pred, {}).get(actual, 0) for pred in predicted_labels]])
                story.append(para("Confusion Matrix", "AidaH2"))
                story.append(make_table(rows, [1.7*inch] + [2.25*inch]*len(predicted_labels), compact=True))

        for title_text, key in (("Per-Class Metrics", "per_class_metrics"), ("Feature Importance", "feature_importance"), ("Holdout Actual vs Predicted (sample)", "holdout_predictions_sample")):
            value = ml.get(key)
            if isinstance(value, list) and value:
                keys = list(value[0].keys())
                rows = [[str(k).replace("_", " ") for k in keys]]
                rows += [[display_value(item.get(k, ""))[:100] for k in keys] for item in value[:100]]
                story.append(para(title_text, "AidaH2"))
                story.append(make_table(rows, [6.25*inch/max(1, len(keys))]*len(keys), compact=True))
        story.append(para("Interpretation note: Model metrics are estimates on the available sample. Validate on larger, representative real-world data before operational use. The decision threshold, when present, must be selected using training-only out-of-fold predictions or a dedicated validation set—not the final test set.", "AidaSmall"))
    else:
        story.append(para("No Machine Learning experiment was run in this session. Train and evaluate a model from the Machine Learning page, then export the report again to include actual model comparison, train/test sizes, cross-validation, class-wise metrics, confusion matrix, feature importance, and holdout predictions.", "AidaBody"))

    # Actionable observations are generated only from facts present in the report.
    story.append(para("7. Key Findings & Recommendations", "AidaH1"))
    recommendations = []
    if summary.get("missing_values", 0) == 0:
        recommendations.append("No missing values were detected. Keep the same validation checks in the data-ingestion process.")
    if summary.get("duplicate_rows", 0) == 0:
        recommendations.append("No duplicate rows were detected. Continue monitoring duplicates when new files are imported.")
    if correlations:
        c = correlations[0]
        recommendations.append(f"Review the relationship between {c.get('column_1')} and {c.get('column_2')} (correlation {c.get('correlation', 0):.3f}); correlation alone does not establish causation.")
    if ml:
        recommendations.append("Treat machine-learning predictions as decision support and monitor model errors after deployment.")
    if not recommendations:
        recommendations.append("Review the visual and numeric findings above, then validate business actions against additional operational data.")
    for i, item in enumerate(recommendations, 1):
        story.append(para(f"{i}. {item}"))

    story.append(para("8. AI Assistant Conversation", "AidaH1"))
    conversation = payload.get("ai_conversation", []) or []
    if conversation:
        for message in conversation:
            speaker = "User" if message.get("role") == "user" else "AIDA"
            content = clean_markdown(message.get("content", ""))
            if content:
                story.append(KeepTogether([para(speaker, "AidaH2"), para(content, "AidaBody"), Spacer(1, 4)]))
    else:
        story.append(para("No conversation messages were recorded in this session."))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("AIDAArabic", 7)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(38, 22, "AIDA | AI Data Analyst")
        canvas.drawRightString(A4[0]-38, 22, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    output.seek(0)
    return output.getvalue()

def render_smart_dashboard(data, summary):
    st.header("✨ Smart Dashboard & Analysis Summary")
    st.caption("AIDA builds these indicators directly from the currently uploaded dataset.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{summary['rows']:,}")
    k2.metric("Columns", f"{summary['columns']:,}")
    k3.metric("Missing values", f"{summary['missing_values']:,}")
    k4.metric("Duplicate rows", f"{summary['duplicate_rows']:,}")

    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = data.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if numeric_cols:
        st.subheader("Numeric performance")
        selected_metric = st.selectbox("Choose a numeric column", numeric_cols, key="aida_dashboard_numeric")
        metric_info = summary["numeric"].get(str(selected_metric), {})
        a, b, c, d = st.columns(4)
        a.metric("Total", f"{metric_info.get('sum', 0):,.3f}")
        b.metric("Average", f"{metric_info.get('mean', 0):,.3f}")
        c.metric("Minimum", f"{metric_info.get('min', 0):,.3f}")
        d.metric("Maximum", f"{metric_info.get('max', 0):,.3f}")
        if categorical_cols:
            group_col = st.selectbox("Break down by category", categorical_cols, key="aida_dashboard_group")
            grouped = data.groupby(group_col, dropna=False)[selected_metric].sum().sort_values(ascending=False).head(15)
            if not grouped.empty:
                chart_df = grouped.rename("Total").reset_index()
                chart_df[group_col] = chart_df[group_col].astype(str)
                st.plotly_chart(px.bar(chart_df, x=group_col, y="Total", title=f"{selected_metric} by {group_col}"), use_container_width=True)
                st.dataframe(chart_df, use_container_width=True, hide_index=True)
    else:
        st.info("No numeric columns were detected, so numeric KPIs and charts are unavailable.")

    st.subheader("Automated findings")
    findings = []
    if summary["missing_values"]:
        findings.append(f"The dataset contains {summary['missing_values']:,} missing values; review their impact before modeling.")
    else:
        findings.append("No missing values were detected in the uploaded dataset.")
    if summary["duplicate_rows"]:
        findings.append(f"There are {summary['duplicate_rows']:,} duplicate rows to review.")
    else:
        findings.append("No duplicate rows were detected.")
    if summary["numeric"]:
        findings.append(f"AIDA calculated exact totals and descriptive statistics for {len(summary['numeric'])} numeric columns.")
    for item in summary["correlations"][:3]:
        strength = "stronger" if abs(item["correlation"]) >= 0.7 else "moderate" if abs(item["correlation"]) >= 0.4 else "weak"
        findings.append(f"{strength.capitalize()} linear association between {item['column_1']} and {item['column_2']} (correlation = {item['correlation']:.3f}); this is not evidence of causation.")
    for finding in findings:
        st.markdown(f"- {finding}")

    with st.expander("View complete analysis summary"):
        st.json(summary, expanded=False)


# ==================================================
# 6. SIDEBAR
# ==================================================

st.sidebar.title("🦅 AIDA Navigation")

st.sidebar.caption(
    "AI Data Analysis Platform"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Your Dataset",
    type=["csv", "xlsx", "xls"]
)


# ==================================================
# 7. MAIN APPLICATION
# ==================================================

if uploaded_file is not None:

    try:

        st.session_state["aida_source_filename"] = uploaded_file.name
        df = load_data(uploaded_file)

        df = clean_column_names(df)

        if df.empty or len(df.columns) == 0:

            st.error(
                "The dataset contains no usable data."
            )

            st.stop()

        quality = get_data_quality(df)

        st.sidebar.success(
            "Dataset Loaded Successfully"
        )

        page = st.sidebar.radio(
            "Navigation",
            [
                "Overview",
                "Data Explorer",
                "EDA",
                "Data Quality",
                "Machine Learning",
                "Smart Dashboard & Report",
                "AI Assistant"
            ]
        )

        # ==========================================
        # PAGE 1: OVERVIEW
        # ==========================================

        if page == "Overview":

            st.header("📊 Dataset Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Rows",
                f"{quality['rows']:,}"
            )

            col2.metric(
                "Total Columns",
                f"{quality['columns']:,}"
            )

            col3.metric(
                "Missing Values",
                f"{quality['missing']:,}"
            )

            col4.metric(
                "Duplicates",
                f"{quality['duplicates']:,}"
            )

            st.divider()

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(20),
                width="stretch"
            )

            st.subheader("Column Information")

            column_info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Unique Values": df.nunique().values
            })

            st.dataframe(
                column_info,
                width="stretch"
            )

            st.caption(
                f"Dataset Memory Usage: "
                f"{quality['memory']} MB"
            )

        # ==========================================
        # PAGE 2: DATA EXPLORER
        # ==========================================

        elif page == "Data Explorer":

            st.header("🔍 Data Explorer")

            selected_column = st.selectbox(
                "Select a Column",
                df.columns.tolist()
            )

            column = df[selected_column]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Data Type",
                str(column.dtype)
            )

            col2.metric(
                "Unique Values",
                f"{column.nunique():,}"
            )

            col3.metric(
                "Missing Values",
                f"{column.isna().sum():,}"
            )

            st.divider()

            st.subheader("Column Statistics")

            if pd.api.types.is_numeric_dtype(column):

                st.write(
                    column.describe()
                )

            else:

                st.write(
                    column.value_counts().head(20)
                )

            st.subheader("Column Data")

            st.dataframe(
                column.head(100),
                width="stretch"
            )

        # ==========================================
        # PAGE 3: EXPLORATORY DATA ANALYSIS
        # ==========================================

        elif page == "EDA":

            st.header(
                "📈 Exploratory Data Analysis"
            )

            # Identify ID columns

            id_columns = [
                col for col in df.columns
                if col.lower().strip() in [
                    "id",
                    "index",
                    "record_id",
                    "participant_id",
                    "user_id"
                ]
            ]

            # Numerical features excluding identifiers

            numeric_columns = [
                col for col in df.select_dtypes(
                    include="number"
                ).columns
                if col not in id_columns
            ]

            # Categorical features

            categorical_columns = [
                col for col in get_categorical_columns(df)
                if col.lower().strip() not in [
                    "name",
                    "full_name",
                    "id",
                    "participant_id",
                    "user_id"
                ]
            ]

            st.subheader(
                "Dataset Composition"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Numerical Features",
                len(numeric_columns)
            )

            col2.metric(
                "Categorical Features",
                len(categorical_columns)
            )

            # --------------------------------------
            # Numerical Analysis
            # --------------------------------------

            if numeric_columns:

                st.divider()

                st.subheader(
                    "Statistical Summary"
                )

                st.dataframe(
                    df[numeric_columns].describe(),
                    width="stretch"
                )

                selected_feature = st.selectbox(
                    "Select Numerical Feature",
                    numeric_columns
                )

                fig = px.histogram(
                    df,
                    x=selected_feature,
                    title=f"Distribution of {selected_feature}",
                    marginal="box"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

                # Correlation Analysis

                if len(numeric_columns) >= 2:

                    st.subheader(
                        "Correlation Matrix"
                    )

                    correlation = df[
                        numeric_columns
                    ].corr()

                    fig = px.imshow(
                        correlation,
                        text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        title="Feature Correlation"
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

            else:

                st.info(
                    "No numerical features found."
                )

            # --------------------------------------
            # Categorical Analysis
            # --------------------------------------

            if categorical_columns:

                st.divider()

                st.subheader(
                    "Categorical Analysis"
                )

                selected_category = st.selectbox(
                    "Select Categorical Feature",
                    categorical_columns
                )

                category_counts = (
                    df[selected_category]
                    .value_counts()
                    .head(15)
                    .reset_index()
                )

                category_counts.columns = [
                    "Category",
                    "Count"
                ]

                fig = px.bar(
                    category_counts,
                    x="Category",
                    y="Count",
                    title=f"Distribution of {selected_category}"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            # ======================================
            # ADDITIONAL RACE ANALYTICS
            # ======================================

            st.divider()

            st.header(
                "🏁 Race Performance Analytics"
            )

            # 1. Gender Distribution

            if "Gender" in df.columns:

                st.subheader(
                    "Gender Distribution"
                )

                gender_data = (
                    df["Gender"]
                    .fillna("Unknown")
                    .value_counts()
                    .reset_index()
                )

                gender_data.columns = [
                    "Gender",
                    "Participants"
                ]

                fig = px.pie(
                    gender_data,
                    names="Gender",
                    values="Participants",
                    hole=0.55,
                    title="Participants by Gender"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            # 2. Top 10 Nationalities

            if "Nationality" in df.columns:

                st.subheader(
                    "Top 10 Nationalities"
                )

                nationality_data = (
                    df["Nationality"]
                    .fillna("Unknown")
                    .value_counts()
                    .head(10)
                    .reset_index()
                )

                nationality_data.columns = [
                    "Nationality",
                    "Participants"
                ]

                fig = px.bar(
                    nationality_data,
                    x="Participants",
                    y="Nationality",
                    orientation="h",
                    title="Top 10 Participating Nationalities",
                    text="Participants"
                )

                fig.update_layout(
                    yaxis={
                        "categoryorder": "total ascending"
                    }
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            # 3. Race Speed Distribution

            if "Speed" in df.columns:

                st.subheader(
                    "Speed Distribution"
                )

                speed = pd.to_numeric(
                    df["Speed"].astype(str).str.replace(
                        r"[^0-9.\-]",
                        "",
                        regex=True
                    ),
                    errors="coerce"
                )

                speed_data = pd.DataFrame({
                    "Speed": speed
                }).dropna()

                if not speed_data.empty:

                    fig = px.histogram(
                        speed_data,
                        x="Speed",
                        nbins=30,
                        title="Distribution of Running Speed"
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

            # 4. Finish Time Distribution

            time_column = next(
                (
                    col for col in [
                        "Chip Time",
                        "Gun Time"
                    ]
                    if col in df.columns
                ),
                None
            )

            if time_column:

                st.subheader(
                    "Finish Time Distribution"
                )

                finish_time = pd.to_timedelta(
                    df[time_column].astype(str),
                    errors="coerce"
                )

                finish_minutes = (
                    finish_time.dt.total_seconds() / 60
                )

                time_data = pd.DataFrame({
                    "Finish Time (Minutes)": finish_minutes
                }).dropna()

                if not time_data.empty:

                    fig = px.histogram(
                        time_data,
                        x="Finish Time (Minutes)",
                        nbins=30,
                        title="Race Finish Time Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

                # 5. Finish Time by Category

                if "Category" in df.columns:

                    performance = pd.DataFrame({
                        "Category": df["Category"],
                        "Finish Time": finish_minutes
                    }).dropna()

                    if not performance.empty:

                        fig = px.box(
                            performance,
                            x="Category",
                            y="Finish Time",
                            color="Category",
                            title="Finish Time by Race Category"
                        )

                        st.plotly_chart(
                            fig,
                            width="stretch"
                        )

            # 6. Speed vs Distance

            if (
                "Speed" in df.columns
                and "Distance" in df.columns
            ):

                st.subheader(
                    "Speed vs Distance"
                )

                speed = pd.to_numeric(
                    df["Speed"].astype(str).str.replace(
                        r"[^0-9.\-]",
                        "",
                        regex=True
                    ),
                    errors="coerce"
                )

                distance = pd.to_numeric(
                    df["Distance"].astype(str).str.replace(
                        r"[^0-9.\-]",
                        "",
                        regex=True
                    ),
                    errors="coerce"
                )

                scatter_data = pd.DataFrame({
                    "Speed": speed,
                    "Distance": distance
                }).dropna()

                if not scatter_data.empty:

                    fig = px.scatter(
                        scatter_data,
                        x="Distance",
                        y="Speed",
                        title="Relationship Between Speed and Distance",
                        opacity=0.6
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

        # ==========================================
        # PAGE 4: DATA QUALITY
        # ==========================================

        elif page == "Data Quality":

            st.header("🛡️ AIDA Data Quality Agent")
            st.caption(
                "Automated checks for missing data, duplicates, outliers, "
                "potential type issues, and inconsistent text values."
            )

            dq = analyze_data_quality(df)
            current_data_signature = int(pd.util.hash_pandas_object(df, index=True).sum())
            if st.session_state.get("aida_quality_data_signature") != current_data_signature:
                st.session_state.pop("aida_cleaned_preview", None)
                st.session_state.pop("aida_custom_rule_result", None)
                st.session_state["aida_quality_data_signature"] = current_data_signature

            st.subheader("Overall Data Quality Score")
            score_col1, score_col2, score_col3, score_col4 = st.columns(4)

            score_col1.metric("Quality Score", f"{dq['score']:.1f}/100")
            score_col2.metric("Missing Values", f"{quality['missing']:,}")
            score_col3.metric("Duplicate Rows", f"{dq['duplicate_rows']:,}")
            score_col4.metric(
                "Potential Outliers",
                f"{sum(dq['outlier_counts'].values()):,}"
            )

            st.progress(dq["score"] / 100)

            if dq["score"] >= 90:
                st.success("Good data quality based on the checks performed.")
            elif dq["score"] >= 70:
                st.warning("Fair data quality. Review the issues listed below.")
            else:
                st.error("Data quality needs attention. Review the findings below.")

            st.caption(
                "Score is an indicative screening metric using weighted checks; "
                "it is not an industry-standard certification."
            )

            st.divider()
            st.subheader("1. Missing Values by Column")

            missing_counts = dq["missing_by_column"]
            missing_percentages = (
                missing_counts / max(len(df), 1) * 100
            ).round(2)
            missing_report = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": missing_counts.reindex(df.columns).values,
                "Missing %": missing_percentages.reindex(df.columns).values,
                "Present Values": (len(df) - missing_counts.reindex(df.columns)).values,
            }).sort_values("Missing %", ascending=False)

            st.dataframe(missing_report, width="stretch")

            st.divider()
            st.subheader("2. Duplicate Records")

            st.metric("Duplicate Rows", f"{dq['duplicate_rows']:,}")
            if dq["duplicate_rows"] > 0:
                st.warning(
                    f"Found {dq['duplicate_rows']:,} fully duplicated rows. "
                    "The original dataset has not been changed."
                )
                with st.expander("Preview duplicate rows"):
                    st.dataframe(df[df.duplicated(keep=False)].head(100), width="stretch")
            else:
                st.success("No fully duplicated rows detected.")

            st.divider()
            st.subheader("3. Potential Numerical Outliers")
            st.caption(
                "Outliers are flagged using the 1.5 × IQR rule. "
                "Some outliers may be valid observations."
            )

            outlier_report = pd.DataFrame([
                {"Column": col, "Potential Outliers": count}
                for col, count in dq["outlier_counts"].items()
            ])
            if not outlier_report.empty:
                outlier_report = outlier_report.sort_values(
                    "Potential Outliers", ascending=False
                )
                st.dataframe(outlier_report, width="stretch")
                with st.expander("Investigate flagged outlier records"):
                    outlier_columns = [
                        col for col, count in dq["outlier_counts"].items()
                        if count > 0 and pd.api.types.is_numeric_dtype(df[col])
                    ]
                    if outlier_columns:
                        selected_outlier_col = st.selectbox(
                            "Choose a column", outlier_columns,
                            key="aida_outlier_column"
                        )
                        values = pd.to_numeric(df[selected_outlier_col], errors="coerce")
                        valid = values.dropna()
                        q1, q3 = valid.quantile([0.25, 0.75])
                        iqr = q3 - q1
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr
                        flagged_mask = values.lt(lower_bound) | values.gt(upper_bound)
                        details = df.loc[flagged_mask].copy()
                        details.insert(0, "Original Row", details.index.astype(str))
                        st.caption(
                            f"IQR bounds for {selected_outlier_col}: "
                            f"{lower_bound:.4g} to {upper_bound:.4g}. "
                            "These are review flags, not proof of incorrect data."
                        )
                        st.dataframe(details, width="stretch")
                    else:
                        st.info("Detailed record investigation is available for numeric columns.")
            else:
                st.info("No eligible numerical columns with enough values for IQR analysis.")

            st.divider()
            st.subheader("4. Potential Data Type Issues")

            if dq["possible_numeric_text"]:
                st.warning(
                    "These columns contain values that look mostly numeric "
                    "but are stored as text:"
                )
                st.write(dq["possible_numeric_text"])
            else:
                st.success("No likely numeric-as-text columns detected.")

            st.divider()
            st.subheader("5. Inconsistent Text Values")

            if dq["inconsistent_values"]:
                consistency_report = pd.DataFrame([
                    {"Column": col, "Normalization Groups with Variants": count}
                    for col, count in dq["inconsistent_values"].items()
                ])
                st.dataframe(consistency_report, width="stretch")
                st.caption(
                    "Examples include values that differ only by capitalization "
                    "or leading/trailing spaces. They are flagged, not automatically merged."
                )
            else:
                st.success("No capitalization/whitespace variants detected in text columns.")

            st.divider()
            st.subheader("6. Email Validation")

            if dq["invalid_emails"]:
                email_report = pd.DataFrame([
                    {
                        "Column": col,
                        "Invalid Emails": details["count"],
                        "Examples": ", ".join(details["examples"]),
                    }
                    for col, details in dq["invalid_emails"].items()
                ])
                st.dataframe(email_report, width="stretch")
            elif any("email" in str(col).lower() for col in df.columns):
                st.success("No invalid email addresses detected.")
            else:
                st.info("No email column detected.")

            st.divider()
            st.subheader("7. Date Validation")

            if dq["invalid_dates"]:
                date_report = pd.DataFrame([
                    {
                        "Column": col,
                        "Invalid Dates": details["count"],
                        "Examples": ", ".join(details["examples"]),
                    }
                    for col, details in dq["invalid_dates"].items()
                ])
                st.dataframe(date_report, width="stretch")
            elif any(
                token in str(col).lower()
                for col in df.columns
                for token in ("date", "time", "timestamp")
            ):
                st.success("No invalid date/time values detected in the inspected columns.")
            else:
                st.info("No date/time columns detected.")

            st.divider()
            st.subheader("8. Business Rules Validation")

            if dq["business_rule_issues"]:
                rules_report = pd.DataFrame([
                    {
                        "Column": col,
                        "Invalid Values": details["count"],
                        "Rule": details["rule"],
                        "Examples": ", ".join(map(str, details["examples"])),
                    }
                    for col, details in dq["business_rule_issues"].items()
                ])
                st.dataframe(rules_report, width="stretch")
            else:
                st.success("No violations found in the built-in age, quantity, and amount checks.")

            st.divider()
            st.subheader("9. Custom Business Rules")
            st.caption(
                "Create optional validation rules for a numeric column. "
                "Rules only flag records; they never change the uploaded data."
            )
            numeric_rule_columns = [
                col for col in df.columns
                if pd.api.types.is_numeric_dtype(df[col])
            ]
            if numeric_rule_columns:
                with st.form("aida_custom_rule_form"):
                    rule_col = st.selectbox("Column", numeric_rule_columns)
                    rule_type = st.selectbox(
                        "Rule type",
                        ["Minimum value", "Maximum value", "Allowed range", "Must be non-negative"]
                    )
                    min_value = st.number_input("Minimum / lower bound", value=0.0)
                    max_value = st.number_input("Maximum / upper bound", value=100.0)
                    add_rule = st.form_submit_button("Validate rule")
                if add_rule:
                    rule_values = pd.to_numeric(df[rule_col], errors="coerce")
                    if rule_type == "Minimum value":
                        invalid_rule_mask = rule_values.notna() & rule_values.lt(min_value)
                        rule_description = f"Must be at least {min_value:g}"
                    elif rule_type == "Maximum value":
                        invalid_rule_mask = rule_values.notna() & rule_values.gt(max_value)
                        rule_description = f"Must not exceed {max_value:g}"
                    elif rule_type == "Allowed range":
                        if min_value > max_value:
                            st.error("The lower bound must not exceed the upper bound.")
                            invalid_rule_mask = pd.Series(False, index=df.index)
                        else:
                            invalid_rule_mask = rule_values.notna() & (
                                rule_values.lt(min_value) | rule_values.gt(max_value)
                            )
                        rule_description = f"Must be between {min_value:g} and {max_value:g}"
                    else:
                        invalid_rule_mask = rule_values.notna() & rule_values.lt(0)
                        rule_description = "Must be non-negative"
                    st.session_state["aida_custom_rule_result"] = {
                        "column": rule_col,
                        "rule": rule_description,
                        "count": int(invalid_rule_mask.sum()),
                        "rows": df.loc[invalid_rule_mask].copy(),
                    }
                custom_result = st.session_state.get("aida_custom_rule_result")
                if custom_result:
                    st.write(f"**{custom_result['column']}** — {custom_result['rule']}")
                    if custom_result["count"]:
                        st.warning(f"{custom_result['count']} record(s) violate this rule.")
                        st.dataframe(custom_result["rows"], width="stretch")
                    else:
                        st.success("No violations found for this custom rule.")
            else:
                st.info("Custom numeric rules require at least one numeric column.")

            st.divider()
            st.subheader("10. Data Cleaning Studio")
            st.caption(
                "Create a separate cleaned copy. The uploaded dataset is never overwritten. "
                "Choose transformations, build a preview, review remaining issues, then download."
            )

            clean_trim_text = st.checkbox(
                "Trim leading/trailing spaces in text values", value=True,
                key="aida_clean_trim_text"
            )
            clean_collapse_spaces = st.checkbox(
                "Normalize repeated spaces in text values", value=True,
                key="aida_clean_collapse_spaces"
            )
            clean_standardize_text = st.checkbox(
                "Standardize case variants (e.g. riyadh/Riyadh, MALE/Male)",
                value=False, key="aida_clean_standardize_text"
            )
            clean_drop_duplicates = st.checkbox(
                "Remove fully duplicated rows", value=False,
                key="aida_clean_drop_duplicates"
            )
            clean_numeric_text = st.checkbox(
                "Convert numeric-looking text columns detected by AIDA", value=False,
                disabled=not bool(dq["possible_numeric_text"]),
                key="aida_clean_numeric_text"
            )
            clean_invalid_emails = st.checkbox(
                "Set invalid email values to missing (review before filling)",
                value=False, disabled=not bool(dq["invalid_emails"]),
                key="aida_clean_invalid_emails"
            )
            clean_invalid_dates = st.checkbox(
                "Convert date columns to datetime and set invalid dates to missing",
                value=False, disabled=not bool(dq["invalid_dates"]),
                key="aida_clean_invalid_dates"
            )
            clean_invalid_domain = st.checkbox(
                "Replace values violating built-in business rules with missing values",
                value=False, disabled=not bool(dq["business_rule_issues"]),
                key="aida_clean_invalid_domain"
            )
            clean_missing_numeric = st.checkbox(
                "Fill missing numeric values with the median (review business meaning)",
                value=False, key="aida_clean_missing_median"
            )
            clean_missing_text = st.checkbox(
                'Fill missing text/category values with "Unknown"', value=False,
                key="aida_clean_missing_text"
            )

            # IQR clipping can distort IDs, labels, and other coded fields. Only
            # offer it when there are detected outliers in eligible numeric columns.
            def _is_protected_numeric_column(column_name):
                name = str(column_name).strip().lower()
                return (
                    name in {"target", "label", "class", "id", "index", "code", "zip", "zipcode", "postal_code"}
                    or name.endswith(("_id", "_code", "_zip", "_postal_code"))
                )

            eligible_outlier_columns = [
                col for col, count in dq["outlier_counts"].items()
                if count > 0 and col in df.columns and not _is_protected_numeric_column(col)
                and pd.api.types.is_numeric_dtype(df[col])
            ]
            clean_cap_outliers = st.checkbox(
                "Cap detected numerical outliers using IQR bounds (review carefully)",
                value=False, disabled=not bool(eligible_outlier_columns),
                key="aida_clean_cap_outliers"
            )
            if eligible_outlier_columns:
                st.caption(
                    "IQR clipping will only be applied to these detected numeric columns: "
                    + ", ".join(map(str, eligible_outlier_columns))
                    + ". Identifier/code/target columns are excluded."
                )

            build_clean_copy = st.button(
                "Build cleaned preview", key="aida_build_cleaned_preview",
                type="primary", use_container_width=True
            )

            if build_clean_copy:
                cleaned = df.copy(deep=True)
                change_log = []

                def record_change(action, column, count):
                    if count:
                        change_log.append({
                            "Transformation": action,
                            "Column": str(column),
                            "Cells / Rows Affected": int(count),
                        })

                text_cols = get_categorical_columns(cleaned)

                # Normalize blank-only text to missing in the cleaned copy.
                for col in text_cols:
                    blank_mask = cleaned[col].map(
                        lambda value: isinstance(value, str) and value.strip() == ""
                    )
                    blank_count = int(blank_mask.sum())
                    if blank_count:
                        cleaned.loc[blank_mask, col] = np.nan
                        record_change("Blank text -> missing", col, blank_count)

                if clean_trim_text:
                    for col in text_cols:
                        before = cleaned[col].copy()
                        cleaned[col] = cleaned[col].map(
                            lambda value: value.strip() if isinstance(value, str) else value
                        )
                        changed = int((before.astype("string") != cleaned[col].astype("string")).fillna(False).sum())
                        record_change("Trim whitespace", col, changed)

                if clean_collapse_spaces:
                    for col in text_cols:
                        before = cleaned[col].copy()
                        cleaned[col] = cleaned[col].map(
                            lambda value: " ".join(value.split()) if isinstance(value, str) else value
                        )
                        changed = int((before.astype("string") != cleaned[col].astype("string")).fillna(False).sum())
                        record_change("Normalize repeated spaces", col, changed)

                if clean_standardize_text:
                    for col in text_cols:
                        present = cleaned[col].dropna().astype(str)
                        if present.empty:
                            continue
                        normalized = present.str.strip().str.casefold()
                        representatives = (
                            pd.DataFrame({"normalized": normalized, "raw": present})
                            .groupby("normalized")["raw"]
                            .agg(lambda items: items.value_counts().index[0])
                            .to_dict()
                        )
                        before = cleaned[col].copy()
                        mask = cleaned[col].notna()
                        cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).map(
                            lambda value: representatives.get(value.strip().casefold(), value)
                        )
                        changed = int((before.astype("string") != cleaned[col].astype("string")).fillna(False).sum())
                        record_change("Standardize text variants", col, changed)

                if clean_drop_duplicates:
                    before_rows = len(cleaned)
                    cleaned = cleaned.drop_duplicates().copy()
                    record_change("Remove duplicate rows", "All columns", before_rows - len(cleaned))

                if clean_numeric_text:
                    for col in dq["possible_numeric_text"]:
                        before = cleaned[col].copy()
                        converted = (
                            cleaned[col].astype("string").str.strip()
                            .str.replace(",", "", regex=False)
                            .str.replace(r"[$£€]", "", regex=True)
                        )
                        cleaned[col] = pd.to_numeric(converted, errors="coerce")
                        changed = int((before.astype("string") != cleaned[col].astype("string")).fillna(False).sum())
                        record_change("Convert numeric-looking text", col, changed)

                if clean_invalid_emails:
                    email_pattern = r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
                    for col in dq["invalid_emails"]:
                        values = cleaned[col].astype("string").str.strip()
                        present = values.notna() & values.ne("")
                        invalid_mask = present & ~values.str.match(email_pattern, na=False)
                        count = int(invalid_mask.sum())
                        if count:
                            cleaned.loc[invalid_mask, col] = np.nan
                            record_change("Invalid email -> missing", col, count)

                if clean_invalid_dates:
                    for col in dq["invalid_dates"]:
                        before = cleaned[col].copy()
                        # format='mixed' supports columns containing more than one valid date format.
                        parsed = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
                        invalid_mask = before.notna() & parsed.isna()
                        invalid_count = int(invalid_mask.sum())
                        cleaned[col] = parsed
                        converted_count = int((before.notna() & parsed.notna()).sum())
                        record_change("Invalid date -> missing", col, invalid_count)
                        record_change("Convert valid dates to datetime", col, converted_count)

                if clean_invalid_domain:
                    for col in dq["business_rule_issues"]:
                        name = str(col).strip().lower()
                        values = pd.to_numeric(cleaned[col], errors="coerce")
                        if name in {"age", "customer_age"}:
                            invalid_mask = values.notna() & ((values < 0) | (values > 120))
                        elif name in {"discount_usage_rate", "discount_rate", "conversion_rate"}:
                            invalid_mask = values.notna() & ((values < 0) | (values > 1))
                        else:
                            invalid_mask = values.notna() & (values < 0)
                        count = int(invalid_mask.sum())
                        if count:
                            cleaned.loc[invalid_mask, col] = np.nan
                            record_change("Invalid business-rule value -> missing", col, count)

                if clean_missing_numeric:
                    # Do not impute identifiers or target/label columns.
                    for col in cleaned.select_dtypes(include=np.number).columns:
                        if _is_protected_numeric_column(col):
                            continue
                        if cleaned[col].isna().any():
                            median_value = cleaned[col].median()
                            if pd.notna(median_value):
                                count = int(cleaned[col].isna().sum())
                                cleaned[col] = cleaned[col].fillna(median_value)
                                record_change("Fill missing numeric with median", col, count)

                if clean_missing_text:
                    for col in get_categorical_columns(cleaned):
                        if _is_protected_numeric_column(col):
                            continue
                        count = int(cleaned[col].isna().sum())
                        if count:
                            cleaned[col] = cleaned[col].fillna("Unknown")
                            record_change('Fill missing category with "Unknown"', col, count)

                if clean_cap_outliers:
                    for col in eligible_outlier_columns:
                        values = pd.to_numeric(cleaned[col], errors="coerce").dropna()
                        if len(values) < 4:
                            continue
                        q1, q3 = values.quantile([0.25, 0.75])
                        iqr = q3 - q1
                        if pd.isna(iqr) or iqr == 0:
                            continue
                        lower = q1 - 1.5 * iqr
                        upper = q3 + 1.5 * iqr
                        before = pd.to_numeric(cleaned[col], errors="coerce").copy()
                        cleaned[col] = before.clip(lower=lower, upper=upper)
                        changed = int((before != cleaned[col]).fillna(False).sum())
                        record_change("Cap detected outliers at IQR bounds", col, changed)

                st.session_state["aida_cleaned_preview"] = cleaned
                st.session_state["aida_cleaning_change_log"] = change_log
                st.session_state["aida_cleaning_source_signature"] = current_data_signature

            cleaned_preview = st.session_state.get("aida_cleaned_preview")
            if (
                cleaned_preview is not None
                and st.session_state.get("aida_cleaning_source_signature") == current_data_signature
            ):
                st.write(
                    f"Original: {df.shape[0]:,} rows × {df.shape[1]:,} columns | "
                    f"Cleaned copy: {cleaned_preview.shape[0]:,} rows × {cleaned_preview.shape[1]:,} columns"
                )
                cleaning_log = st.session_state.get("aida_cleaning_change_log", [])
                if cleaning_log:
                    st.markdown("**Cleaning change log**")
                    st.dataframe(pd.DataFrame(cleaning_log), width="stretch")
                    total_changes = sum(item["Cells / Rows Affected"] for item in cleaning_log)
                    st.success(f"Preview created. {total_changes:,} cell/row changes recorded.")
                else:
                    st.info("Preview created. No changes were needed for the selected options.")


                # Review values that could not be converted to numeric values.
                # Suggestions are deliberately conservative; users approve or edit them.
                review_rows = []
                number_words = {
                    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
                    "fourteen": 14, "fifteen": 15, "sixteen": 16,
                    "seventeen": 17, "eighteen": 18, "nineteen": 19,
                    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                    "one hundred": 100,
                }
                for col in dq["possible_numeric_text"]:
                    if col not in df.columns or col not in cleaned_preview.columns:
                        continue
                    for pos in range(len(df)):
                        original_value = df.iloc[pos][col]
                        cleaned_value = cleaned_preview.iloc[pos][col]
                        if pd.isna(original_value) or pd.notna(cleaned_value):
                            continue
                        raw = str(original_value).strip().casefold()
                        suggestion = ""
                        if raw in number_words:
                            suggestion = str(number_words[raw])
                        else:
                            # Suggest only when a value starts with a clear number
                            # followed by a common unit label (e.g. "5 units").
                            unit_match = re.fullmatch(
                                r"([+-]?\\d+(?:\\.\\d+)?)\\s+(?:units?|items?|pieces?)",
                                raw
                            )
                            if unit_match:
                                suggestion = unit_match.group(1)
                        review_rows.append({
                            "Row position": pos,
                            "Column": str(col),
                            "Original value": str(original_value),
                            "Suggested / corrected value": suggestion,
                            "Approve": False,
                        })

                if review_rows:
                    st.markdown("**Review values that could not be converted**")
                    st.caption(
                        "Suggestions are conservative examples, not automatic AI decisions. "
                        "Edit a proposed value if you know the correct value, tick Approve, then apply."
                    )
                    review_df = pd.DataFrame(review_rows)
                    edited_review = st.data_editor(
                        review_df,
                        hide_index=True,
                        use_container_width=True,
                        disabled=["Row position", "Column", "Original value"],
                        column_config={
                            "Suggested / corrected value": st.column_config.TextColumn(
                                "Suggested / corrected value",
                                help="Enter a numeric value, or leave blank if it cannot be determined."
                            ),
                            "Approve": st.column_config.CheckboxColumn(
                                "Approve", help="Only approved numeric corrections are applied."
                            ),
                        },
                        key="aida_numeric_correction_review",
                    )
                    if st.button(
                        "Apply approved corrections",
                        key="aida_apply_numeric_corrections",
                        disabled=not bool(edited_review["Approve"].any()),
                    ):
                        applied = 0
                        for _, correction in edited_review.iterrows():
                            if not bool(correction["Approve"]):
                                continue
                            proposed = pd.to_numeric(
                                str(correction["Suggested / corrected value"]).strip(),
                                errors="coerce"
                            )
                            if pd.isna(proposed):
                                continue
                            row_pos = int(correction["Row position"])
                            col_name = correction["Column"]
                            cleaned_preview.iat[row_pos, cleaned_preview.columns.get_loc(col_name)] = proposed
                            applied += 1
                        if applied:
                            st.session_state["aida_cleaned_preview"] = cleaned_preview
                            updated_log = st.session_state.get("aida_cleaning_change_log", [])
                            updated_log.append({
                                "Transformation": "User-approved numeric correction",
                                "Column": "Multiple columns",
                                "Cells / Rows Affected": int(applied),
                            })
                            st.session_state["aida_cleaning_change_log"] = updated_log
                            st.success(f"Applied {applied} approved correction(s).")
                            st.rerun()
                        else:
                            st.warning("No valid approved numeric corrections were applied.")

                # Re-run the exact same quality checks on the cleaned copy.
                cleaned_dq = analyze_data_quality(cleaned_preview)
                st.markdown("**Before & after quality comparison**")
                compare_cols = st.columns(3)
                compare_cols[0].metric("Quality score", f"{dq['score']:.1f}", delta=f"{cleaned_dq['score'] - dq['score']:+.1f}")
                compare_cols[1].metric("Invalid emails", sum(x["count"] for x in dq["invalid_emails"].values()), delta=sum(x["count"] for x in cleaned_dq["invalid_emails"].values()) - sum(x["count"] for x in dq["invalid_emails"].values()), delta_color="inverse")
                compare_cols[2].metric("Invalid dates", sum(x["count"] for x in dq["invalid_dates"].values()), delta=sum(x["count"] for x in cleaned_dq["invalid_dates"].values()) - sum(x["count"] for x in dq["invalid_dates"].values()), delta_color="inverse")

                remaining = []
                remaining_missing = int(cleaned_dq["missing_by_column"].sum())
                if remaining_missing:
                    remaining.append({"Issue": "Missing values", "Remaining": remaining_missing})
                if cleaned_dq["duplicate_rows"]:
                    remaining.append({"Issue": "Duplicate rows", "Remaining": cleaned_dq["duplicate_rows"]})
                for label, key in [
                    ("Potential outliers", "outlier_counts"),
                    ("Invalid emails", "invalid_emails"),
                    ("Invalid dates", "invalid_dates"),
                    ("Business-rule violations", "business_rule_issues"),
                ]:
                    items = cleaned_dq[key]
                    count = sum(v["count"] if isinstance(v, dict) and "count" in v else v for v in items.values())
                    if count:
                        remaining.append({"Issue": label, "Remaining": int(count)})
                if cleaned_dq["possible_numeric_text"]:
                    remaining.append({"Issue": "Numeric-looking text columns", "Remaining": len(cleaned_dq["possible_numeric_text"])})
                if cleaned_dq["inconsistent_values"]:
                    remaining.append({"Issue": "Inconsistent text groups", "Remaining": sum(cleaned_dq["inconsistent_values"].values())})

                st.markdown("**Remaining issues after cleaning**")
                if remaining:
                    st.warning("Some issues remain. Review the detailed findings before using the cleaned dataset for analysis.")
                    st.dataframe(pd.DataFrame(remaining), hide_index=True, width="stretch")
                else:
                    st.success("No issues were detected by the current automated checks after cleaning.")

                # Row-level issue register: every finding includes its Excel row,
                # column, observed value, reason, and a conservative next action.
                detailed_issues = build_detailed_issue_report(cleaned_preview, cleaned_dq)
                st.markdown("**Detailed issue register**")
                if not detailed_issues.empty:
                    st.caption("Excel Row is the worksheet row number, including the header row. Review recommendations before changing source values.")
                    st.dataframe(detailed_issues, hide_index=True, width="stretch")
                else:
                    st.success("No row-level issues remain under the current automated checks.")

                st.dataframe(cleaned_preview.head(100), width="stretch")
                csv_bytes = cleaned_preview.to_csv(index=False).encode("utf-8-sig")
                excel_buffer = BytesIO()
                with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                    cleaned_preview.to_excel(writer, index=False, sheet_name="Cleaned Data")
                    pd.DataFrame(cleaning_log or [{
                        "Transformation": "No changes",
                        "Column": "—",
                        "Cells / Rows Affected": 0,
                    }]).to_excel(writer, index=False, sheet_name="Change Log")
                    pd.DataFrame(remaining or [{"Issue": "No detected issues", "Remaining": 0}]).to_excel(
                        writer, index=False, sheet_name="Remaining Issues"
                    )
                    detailed_issues.to_excel(writer, index=False, sheet_name="Issue Details")
                download_col1, download_col2 = st.columns(2)
                download_col1.download_button(
                    "Download cleaned CSV", data=csv_bytes,
                    file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Cleaned_Data", "csv"), mime="text/csv",
                    key="aida_download_cleaned_csv"
                )
                download_col2.download_button(
                    "Download cleaned Excel", data=excel_buffer.getvalue(),
                    file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Cleaned_Data", "xlsx"),
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="aida_download_cleaned_excel"
                )
            elif cleaned_preview is not None:
                st.info("The uploaded dataset has changed. Build a new cleaned preview for this dataset.")

            st.divider()
            st.subheader("11. Agent Recommendations")

            recommendations = []
            if quality["missing"] > 0:
                recommendations.append(
                    "Review missing values by column and decide whether to impute, "
                    "remove, or retain them based on the business meaning."
                )
            if dq["duplicate_rows"] > 0:
                recommendations.append(
                    "Inspect duplicate records before deciding whether they should be removed."
                )
            if sum(dq["outlier_counts"].values()) > 0:
                recommendations.append(
                    "Validate flagged outliers against the source system; do not remove them automatically."
                )
            if dq["possible_numeric_text"]:
                recommendations.append(
                    "Check numeric-looking text columns and convert them only after confirming formats and units."
                )
            if dq["inconsistent_values"]:
                recommendations.append(
                    "Standardize capitalization and surrounding spaces where the values represent the same category."
                )
            if dq["invalid_emails"]:
                recommendations.append(
                    "Review invalid email addresses and confirm them against the original customer records."
                )
            if dq["invalid_dates"]:
                recommendations.append(
                    "Review date/time values that could not be parsed; confirm the expected date format before conversion."
                )
            if dq["business_rule_issues"]:
                recommendations.append(
                    "Review values that violate the built-in business rules (age, quantity, or amount); confirm them with the data owner."
                )
            custom_result = st.session_state.get("aida_custom_rule_result")
            if custom_result and custom_result["count"] > 0:
                recommendations.append(
                    "Review records flagged by the custom business rule before using them in downstream analysis."
                )

            if recommendations:
                for item in recommendations:
                    st.markdown(f"- {item}")
            else:
                st.success(
                    "No issues were identified by the current automated checks."
                )

            st.info(
                "Safety: AIDA only reports findings and recommendations. "
                "It does not modify or overwrite your uploaded dataset."
            )

        # ==========================================
        # PAGE 5: MACHINE LEARNING AGENT
        # ==========================================

        elif page == "Machine Learning":
            st.header("🧠 AIDA Machine Learning Agent")
            st.caption("Build and compare machine-learning models with automatic or manual control.")

            mode = st.radio(
                "Choose your workflow",
                ["Automatic Mode", "Manual Mode"],
                horizontal=True,
                help="Automatic Mode suggests the target and task. Manual Mode lets you configure them."
            )

            suggested_target, confidence, reason = suggest_target_column(df)
            excluded_ids = [
                c for c in df.columns
                if c.lower().strip().startswith("unnamed:")
                or c.lower().strip() in {"id", "index", "record_id", "user_id", "customer_id", "participant_id"}
                or c.lower().strip().endswith("_id")
            ]
            eligible_targets = [c for c in df.columns if c not in excluded_ids]

            if not eligible_targets:
                st.error("No eligible columns are available for a target. Check the uploaded dataset.")
                st.stop()

            if mode == "Automatic Mode":
                st.info("AIDA will suggest a target and infer the task type. Review the suggestion before training.")
                if suggested_target is None:
                    st.warning(reason)
                    target_col = st.selectbox("Choose target column", eligible_targets)
                else:
                    default_index = eligible_targets.index(suggested_target)
                    target_col = st.selectbox("AIDA target suggestion", eligible_targets, index=default_index)
                    st.caption(f"Suggestion confidence: {confidence:.0%}. {reason}")
                inferred_task = infer_ml_task(df[target_col])
                if inferred_task is None:
                    st.error("AIDA cannot infer a valid task because the selected target has fewer than two distinct non-missing values.")
                    st.stop()
                task = inferred_task
                st.metric("Detected task", task)
                st.caption("Automatic mode suggests the target and task, but you should verify both before training. Numeric text with simple units (e.g. 10 KM) is treated as numeric.")
            else:
                target_col = st.selectbox("Select target column", eligible_targets)
                task = st.selectbox("Select problem type", ["Classification", "Regression"])

            default_features = [c for c in df.columns if c != target_col and c not in excluded_ids]
            if mode == "Automatic Mode":
                feature_cols = default_features
                st.write(f"**Features selected automatically:** {len(feature_cols)}")
                with st.expander("Review selected features"):
                    st.write(feature_cols)
            else:
                feature_cols = st.multiselect(
                    "Select feature columns",
                    [c for c in df.columns if c != target_col and c not in excluded_ids],
                    default=default_features
                )

            test_size = st.slider("Test data size", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
            st.caption("AIDA keeps the test split separate from model training. Missing feature values are imputed inside each training pipeline.")

            current_ml_signature = make_ml_run_signature(df, target_col, task, feature_cols, test_size)
            if st.button("🚀 Train and Compare Models", type="primary", use_container_width=True):
                try:
                    with st.spinner("AIDA is comparing models using cross-validation on training data..."):
                        metrics, best_name, best_model, train_rows, test_rows, used_features, details = run_ml_experiment(
                            df, target_col, task, feature_cols, test_size=test_size
                        )
                    st.session_state["aida_ml_results"] = {
                        "metrics": metrics,
                        "best_name": best_name,
                        "task": task,
                        "target": target_col,
                        "train_rows": train_rows,
                        "test_rows": test_rows,
                        "features": used_features,
                        "details": details,
                        "best_model": best_model,
                        "signature": current_ml_signature,
                    }
                    st.success(f"Training completed. Best model selected by cross-validation: {best_name}")
                except Exception as exc:
                    st.error(f"Unable to train models: {exc}")

            result = st.session_state.get("aida_ml_results")
            if result is not None and result.get("signature") != current_ml_signature:
                st.session_state.pop("aida_ml_results", None)
                result = None
                st.info("ML settings or dataset changed. Previous results were cleared; train again to avoid using a stale model.")
            if result is not None:
                st.divider()
                st.subheader("Model Comparison")
                st.caption(f"Latest run — Target: {result['target']} | Task: {result['task']} | Train rows: {result['train_rows']:,} | Test rows: {result['test_rows']:,}")
                st.dataframe(result["metrics"], width="stretch", hide_index=True)
                st.success(f"Recommended model: {result['best_name']}")
                if result["task"] == "Classification":
                    st.caption("Imbalance-aware training is enabled with class weights. Models are ranked by Macro F1. The selected binary model's decision threshold is tuned using out-of-fold training predictions; its holdout metrics reflect that threshold.")
                else:
                    st.caption("Models are ranked by the lowest cross-validation RMSE on training data. Holdout MAE, RMSE, and R² are reported only for final evaluation.")
                st.info("Model selection uses cross-validation within the training split. The held-out test split is reserved for final evaluation and is not used to choose the winner.")

                details = result.get("details", {})
                st.divider()
                st.subheader("Advanced Model Evaluation")

                cv_info = details.get("cv_summary")
                if cv_info and "error" not in cv_info:
                    st.metric(
                        f"Cross-Validation {cv_info['metric']} ({cv_info['folds']} folds)",
                        f"{cv_info['mean']:.4f}",
                        help=f"Standard deviation across folds: {cv_info['std']:.4f}. CV uses training data only."
                    )
                    st.caption(f"Cross-validation standard deviation: {cv_info['std']:.4f}")
                    if result["task"] == "Classification" and details.get("decision_threshold") is not None:
                        st.info(
                            f"Decision threshold for class {details.get('positive_label')}: "
                            f"{details['decision_threshold']:.2f}. Threshold was selected using "
                            "out-of-fold training predictions; the holdout set was not used for tuning."
                        )
                elif cv_info:
                    st.info(cv_info["error"])

                if result["task"] == "Classification" and details.get("confusion_matrix") is not None:
                    st.markdown("#### Confusion Matrix")
                    st.caption("Rows are actual classes; columns are predicted classes.")
                    st.dataframe(details["confusion_matrix"], width="stretch")
                    class_report = details.get("class_report")
                    if class_report is not None:
                        st.markdown("#### Per-Class Performance")
                        st.caption("Check the precision, recall, and F1 for each class separately, especially the minority class (for example, Churn = Yes).")
                        st.dataframe(class_report, width="stretch", hide_index=True)

                importance = details.get("importance")
                if importance is not None and not importance.empty:
                    st.markdown("#### Feature Importance")
                    st.caption("Permutation importance measured on the held-out test set. Higher values indicate greater contribution to the selected metric.")
                    importance_chart = importance.head(15).sort_values("Importance", ascending=True)
                    fig_importance = px.bar(
                        importance_chart, x="Importance", y="Feature",
                        orientation="h", error_x="Importance Std",
                        title="Top Feature Importance"
                    )
                    st.plotly_chart(fig_importance, width="stretch")

                predictions = details.get("predictions")
                if predictions is not None and not predictions.empty:
                    st.markdown("#### Actual vs Predicted")
                    if result["task"] == "Regression":
                        fig_predictions = px.scatter(
                            predictions, x="Actual", y="Predicted",
                            title="Actual vs Predicted Values"
                        )
                        st.plotly_chart(fig_predictions, width="stretch")
                    st.dataframe(predictions.head(100), width="stretch", hide_index=True)

                st.markdown("#### Download Results")
                export_buffer = BytesIO()
                with pd.ExcelWriter(export_buffer, engine="openpyxl") as writer:
                    result["metrics"].to_excel(writer, sheet_name="Model Comparison", index=False)
                    if predictions is not None:
                        predictions.to_excel(writer, sheet_name="Predictions", index=False)
                    if importance is not None and not importance.empty:
                        importance.to_excel(writer, sheet_name="Feature Importance", index=False)
                    confusion_export = details.get("confusion_matrix")
                    if confusion_export is not None:
                        confusion_export.to_excel(writer, sheet_name="Confusion Matrix")
                    class_report_export = details.get("class_report")
                    if class_report_export is not None:
                        class_report_export.to_excel(writer, sheet_name="Per-Class Metrics", index=False)
                st.download_button(
                    "📥 Download ML Results (Excel)",
                    data=export_buffer.getvalue(),
                    file_name=make_export_filename(st.session_state.get("aida_source_filename"), "ML_Results", "xlsx"),
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

                # Predict on a completely new dataset using the already-fitted best model.
                st.divider()
                st.subheader("🔮 Predict New Data")
                st.caption(
                    "Upload a new CSV or Excel file containing the same feature columns used during training. "
                    "AIDA will reuse the trained model without retraining it."
                )
                new_data_file = st.file_uploader(
                    "Upload new data for prediction",
                    type=["csv", "xlsx", "xls"],
                    key="aida_new_prediction_upload",
                )

                if new_data_file is not None:
                    try:
                        new_data = clean_column_names(load_data(new_data_file))
                        required_features = result["features"]
                        missing_features = [c for c in required_features if c not in new_data.columns]

                        if missing_features:
                            st.error(
                                "The new dataset is missing required feature columns: "
                                + ", ".join(missing_features)
                            )
                            st.info(
                                "Upload a file with the same feature columns used during training. "
                                "The target column is not required."
                            )
                        else:
                            prediction_input = new_data[required_features].copy()
                            prediction_input = prepare_ml_features(prediction_input)

                            # Compare uploaded values with the feature ranges/categories
                            # observed during training before trusting the predictions.
                            profile = result.get("details", {}).get("feature_profile", {})
                            range_warnings = []
                            unseen_warnings = []
                            for column in required_features:
                                info = profile.get(column, {})
                                if info.get("kind") == "numeric":
                                    values = pd.to_numeric(prediction_input[column], errors="coerce").dropna()
                                    lower, upper = info.get("min"), info.get("max")
                                    if not values.empty and lower is not None and upper is not None:
                                        outside = int(((values < lower) | (values > upper)).sum())
                                        if outside:
                                            range_warnings.append(
                                                f"{column}: {outside} value(s) outside training range [{lower:.3g}, {upper:.3g}]"
                                            )
                                elif info.get("kind") == "categorical":
                                    known = set(info.get("levels", []))
                                    observed = set(prediction_input[column].dropna().astype(str).unique())
                                    unseen = sorted(observed - known)
                                    if unseen:
                                        unseen_warnings.append(f"{column}: {', '.join(unseen[:5])}")

                            prediction_details = result.get("details", {})
                            new_predictions = predict_with_decision_threshold(
                                result["best_model"],
                                prediction_input,
                                prediction_details.get("decision_threshold"),
                                prediction_details.get("positive_label"),
                            )
                            prediction_output = new_data.copy()
                            prediction_output["AIDA_Prediction"] = new_predictions

                            if result["task"] == "Classification":
                                model = result["best_model"]
                                if hasattr(model, "predict_proba"):
                                    probabilities = model.predict_proba(prediction_input)
                                    classes = getattr(model, "classes_", [])
                                    for class_index, class_name in enumerate(classes):
                                        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", str(class_name)).strip("_") or f"class_{class_index}"
                                        prediction_output[f"AIDA_Probability_{safe_name}"] = probabilities[:, class_index]
                                    predicted_class_confidence = []
                                    for row_index, predicted_class in enumerate(new_predictions):
                                        if predicted_class in classes:
                                            predicted_class_confidence.append(
                                                float(probabilities[row_index, list(classes).index(predicted_class)])
                                            )
                                        else:
                                            predicted_class_confidence.append(float(probabilities[row_index].max()))
                                    # This is the probability assigned to the selected label, not a
                                    # calibrated confidence score. Use an explicit column name.
                                    prediction_output["AIDA_Predicted_Class_Probability"] = predicted_class_confidence
                                if prediction_details.get("decision_threshold") is not None:
                                    prediction_output["AIDA_Decision_Threshold"] = float(
                                        prediction_details["decision_threshold"]
                                    )
                                prediction_counts = pd.Series(new_predictions).astype(str).value_counts()
                                st.write("**Prediction distribution**")
                                st.dataframe(
                                    prediction_counts.rename_axis("Predicted class").reset_index(name="Rows"),
                                    width="stretch", hide_index=True
                                )

                            if range_warnings or unseen_warnings:
                                st.warning("The uploaded data contains values not well represented in the training data. Interpret predictions with caution.")
                                if range_warnings:
                                    st.caption("Numeric range checks: " + "; ".join(range_warnings[:8]))
                                if unseen_warnings:
                                    st.caption("Unseen category checks: " + "; ".join(unseen_warnings[:8]))
                            else:
                                st.success("All uploaded feature values fall within the observed training ranges/categories.")

                            if result["task"] == "Classification" and "AIDA_Predicted_Class_Probability" in prediction_output.columns:
                                st.caption("Predicted-class probability is the model probability for the assigned label; it is not a guarantee of correctness. The applied decision threshold is included in the downloaded file.")

                            st.success(
                                f"Prediction completed using {result['best_name']} "
                                f"({result['task']}). No retraining was performed."
                            )
                            st.dataframe(prediction_output.head(100), width="stretch", hide_index=True)

                            prediction_buffer = BytesIO()
                            if new_data_file.name.lower().endswith(".csv"):
                                download_data = prediction_output.to_csv(index=False).encode("utf-8-sig")
                                download_mime = "text/csv"
                                download_name = make_export_filename(new_data_file.name, "Predictions", "csv")
                            else:
                                with pd.ExcelWriter(prediction_buffer, engine="openpyxl") as writer:
                                    prediction_output.to_excel(writer, sheet_name="Predictions", index=False)
                                download_data = prediction_buffer.getvalue()
                                download_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                                download_name = make_export_filename(new_data_file.name, "Predictions", "xlsx")

                            st.download_button(
                                "📥 Download New Predictions",
                                data=download_data,
                                file_name=download_name,
                                mime=download_mime,
                                use_container_width=True,
                                key="aida_download_new_predictions",
                            )
                    except Exception as prediction_error:
                        st.error(f"Unable to generate predictions: {prediction_error}")

        # ==========================================
        # PAGE 6: AI ASSISTANT
        # ==========================================

        elif page == "Smart Dashboard & Report":
            summary = build_analysis_summary(df, quality)
            render_smart_dashboard(df, summary)
            st.divider()
            st.subheader("📥 Download complete analysis and conversation")
            st.caption("The report includes dataset statistics, detected patterns, available ML results, and the AI chat history. Chat messages are included only if they exist in this session.")
            payload = build_report_payload(df, quality)
            pdf_bytes = build_pdf_report(payload)
            st.download_button(
                "📕 Download visual analysis report (PDF)", pdf_bytes,
                file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Analysis_Report", "pdf"),
                mime="application/pdf", use_container_width=True
            )
            json_bytes = json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")
            st.download_button(
                "Download complete report (JSON)", json_bytes,
                file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Complete_Analysis", "json"),
                mime="application/json", use_container_width=True
            )
            docx_bytes = build_docx_report(payload)
            st.download_button(
                "Download editable report (Word)", docx_bytes,
                file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Analysis_Report", "docx"),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
            )
            summary_lines = [
                "# AIDA | Complete Analysis Report",
                f"Generated: {payload['generated_at']}",
                "",
                "## Dataset overview",
                f"- Rows: {summary['rows']}",
                f"- Columns: {summary['columns']}",
                f"- Missing values: {summary['missing_values']}",
                f"- Duplicate rows: {summary['duplicate_rows']}",
                "",
                "## Numeric summary",
            ]
            for col, stats in summary["numeric"].items():
                summary_lines.append(f"### {col}")
                summary_lines.append("; ".join(f"{k}: {v:,.3f}" for k, v in stats.items()))
            summary_lines += ["", "## Categorical distributions"]
            for col, values in summary["categorical"].items():
                summary_lines.append(f"### {col}")
                summary_lines.extend(f"- {v['value']}: {v['count']}" for v in values)
            summary_lines += ["", "## AI conversation"]
            for message in payload["ai_conversation"]:
                speaker = "User" if message.get("role") == "user" else "AIDA"
                summary_lines.append(f"### {speaker}")
                summary_lines.append(message.get("content", ""))
                summary_lines.append("")
            md_bytes = "\n".join(summary_lines).encode("utf-8-sig")
            st.download_button(
                "Download readable report (Markdown)", md_bytes,
                file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Analysis_Report", "md"),
                mime="text/markdown", use_container_width=True
            )
            st.info("Tip: Open the Markdown report in Word or a Markdown editor. The JSON file preserves the structured results and full conversation for future reuse.")

        elif page == "AI Assistant":

            st.header("🤖 AI Data Analyst Assistant")
            st.caption(
                "Ask questions in Arabic or English. AIDA will reply in the language you use."
            )

            # Keep report downloads accessible from the assistant conversation itself.
            assistant_payload = build_report_payload(df, quality)
            assistant_docx = build_docx_report(assistant_payload)
            assistant_pdf = build_pdf_report(assistant_payload)
            assistant_json = json.dumps(
                assistant_payload, ensure_ascii=False, indent=2, default=str
            ).encode("utf-8")
            download_cols = st.columns(3)
            with download_cols[0]:
                st.download_button(
                    "📕 PDF report + charts", assistant_pdf,
                    file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Analysis_and_Conversation", "pdf"),
                    mime="application/pdf", use_container_width=True,
                    key="aida_assistant_download_pdf",
                )
            with download_cols[1]:
                st.download_button(
                    "📄 Editable report (Word)", assistant_docx,
                    file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Analysis_and_Conversation", "docx"),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True, key="aida_assistant_download_docx",
                )
            with download_cols[2]:
                st.download_button(
                    "🗂️ Full archive (JSON)", assistant_json,
                    file_name=make_export_filename(st.session_state.get("aida_source_filename"), "Analysis_and_Conversation", "json"),
                    mime="application/json", use_container_width=True,
                    key="aida_assistant_download_json",
                )

            try:
             api_key = st.secrets.get("GEMINI_API_KEY", "")
            except (FileNotFoundError, KeyError):
             api_key = ""

            api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()

            if not api_key:
                st.error(
                    "Gemini API key was not found. Add GEMINI_API_KEY to your local .env file, "
                    "then restart the Streamlit app."
                )
                st.stop()

            st.warning(
                "Privacy: Your prompt is sent to Google Gemini. Dataset details are only "
                "included when you enable the data-context option below. Do not share "
                "sensitive or personally identifiable data."
            )

            include_data_context = st.checkbox(
                "Allow AIDA to send the analysis summary, selected statistics, and up to 5 sample rows to Gemini",
                value=False,
                key="aida_allow_dataset_context",
            )

            if include_data_context:
                st.caption(
                    "AIDA will send column names, data-quality counts, locally calculated analysis summaries, "
                    "available ML results, and up to 5 sample rows (first 10 columns)."
                )
            else:
                st.caption(
                    "Dataset content is not sent. The assistant can still answer general questions."
                )

            if "aida_chat_history" not in st.session_state:
                st.session_state.aida_chat_history = []

            chat_controls = st.columns([1, 5])
            with chat_controls[0]:
                if st.button("🗑️ Clear chat", key="aida_clear_chat"):
                    st.session_state.aida_chat_history = []
                    st.rerun()

            for message in st.session_state.aida_chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            user_question = st.chat_input(
                "Ask AIDA about your data..." if include_data_context
                else "Ask AIDA a question..."
            )

            if user_question:
                st.session_state.aida_chat_history.append(
                    {"role": "user", "content": user_question}
                )

                with st.chat_message("user"):
                    st.markdown(user_question)

                dataset_context = "Dataset context was not enabled by the user."
                if include_data_context:
                    try:
                        context_parts = [
                            f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns.",
                            "EXACT DATASET COLUMN NAMES (case-sensitive; authoritative):\n"
                            + json.dumps([str(c) for c in df.columns], ensure_ascii=False),
                            "Column data types:\n" + df.dtypes.astype(str).to_string(),
                            "Missing values per column:\n" + df.isna().sum().to_string(),
                            f"Duplicate rows: {int(df.duplicated().sum())}.",
                        ]

                        # Include a compact, locally calculated analysis summary so the assistant
                        # can use the same verified dataset context throughout the conversation.
                        full_summary = build_analysis_summary(df, quality)
                        context_parts.append(
                            "AIDA ANALYSIS SUMMARY (calculated locally):\n"
                            + json.dumps(full_summary, ensure_ascii=False, indent=2, default=str)
                        )
                        ml_result = st.session_state.get("aida_ml_results")
                        if ml_result:
                            ml_context = {
                                "task": ml_result.get("task"),
                                "target": ml_result.get("target"),
                                "best_model": ml_result.get("best_name"),
                                "train_rows": ml_result.get("train_rows"),
                                "test_rows": ml_result.get("test_rows"),
                                "metrics": ml_result.get("metrics").to_dict(orient="records")
                                    if isinstance(ml_result.get("metrics"), pd.DataFrame) else str(ml_result.get("metrics")),
                            }
                            context_parts.append(
                                "LATEST MACHINE LEARNING RESULTS:\n"
                                + json.dumps(ml_context, ensure_ascii=False, indent=2, default=str)
                            )

                        numeric_df = df.select_dtypes(include=np.number)
                        if len(numeric_df.columns) >= 2:
                            exact_corr = numeric_df.corr(numeric_only=True).round(6)
                            context_parts.append(
                                "FULL PEARSON CORRELATION MATRIX (calculated locally; exact column pairs only):\n"
                                + exact_corr.to_string()
                            )
                        if not numeric_df.empty:
                            context_parts.append(
                                "Numeric summary statistics:\n"
                                + numeric_df.describe().round(3).to_string()
                            )

                            # Exact numeric calculations (calculated locally)
                            exact_stats = numeric_df.agg(
                                ["sum", "mean", "min", "max"]
                            ).round(3)
                            context_parts.append(
                                "Exact numeric calculations (calculated locally):\n"
                                + exact_stats.to_string()
                            )

                            # Group numeric totals by a limited number of categorical columns
                            categorical_cols = df.select_dtypes(
                                include=["object", "category", "bool"]
                            ).columns[:5]
                            numeric_cols = list(numeric_df.columns[:5])

                            for col in categorical_cols:
                                if numeric_cols:
                                    grouped = (
                                        df.groupby(col, dropna=False)[numeric_cols]
                                        .sum()
                                        .sort_values(
                                            by=numeric_cols[0], ascending=False
                                        )
                                        .head(10)
                                        .round(3)
                                    )
                                    context_parts.append(
                                        f"Numeric totals grouped by {col} "
                                        "(top 10 groups):\n"
                                        + grouped.to_string()
                                    )

                        sample_df = df.iloc[:5, :10].copy()
                        context_parts.append(
                            "Sample rows (maximum 5 rows and 10 columns):\n"
                            + sample_df.to_csv(index=False)
                        )
                        dataset_context = "\n\n".join(context_parts)
                    except Exception as context_error:
                        dataset_context = (
                            "Dataset context could not be prepared: "
                            + str(context_error)
                        )

                recent_history = st.session_state.aida_chat_history[-8:]
                conversation_text = "\n".join(
                    f"{'User' if item['role'] == 'user' else 'AIDA'}: {item['content']}"
                    for item in recent_history
                )

                prompt = f"""
You are AIDA, a rigorous, evidence-grounded data analyst assistant.
Reply in the same language as the user's latest question. Use clear Arabic for Arabic
questions and English for English questions.

NON-NEGOTIABLE DATA-GROUNDING RULES:
1. Treat the supplied dataset context and locally calculated results as the only source
   of truth for claims about the uploaded dataset. General ML/statistical knowledge may
   explain concepts, but must be clearly separated from dataset-specific findings.
2. Match column names EXACTLY. Never silently replace a requested column with a similar
   name (for example, Sales is not Monthly_Sales). If a requested column does not exist,
   say so explicitly and ask whether the user meant a different existing column.
3. For a requested statistic or relationship, locate the exact column/pair in the
   supplied statistics or full correlation matrix. Quote the exact value and its sign.
   Never borrow a value from another pair. If it is not available, say it is unavailable.
4. Address every part of a multi-part question. Use a short numbered structure and do
   not skip requested analyses, caveats, or validation steps.
5. Never invent dataset values, column names, model results, calculations, or actions.
   Do not imply you calculated something unless it appears in the supplied context.
6. If the user gives a hypothetical number or scenario (for example, 96% accuracy),
   answer that hypothetical separately. Do not present it as a result of the uploaded data.
7. Distinguish correlation from causation. Do not infer causation from correlation.
8. If earlier chat messages conflict with the current verified dataset context, prefer
   the current context and explicitly correct the earlier statement.
9. When discussing model performance, identify the task, target, split/validation
   method, and metric where available. Do not call a model reliable based on accuracy
   alone; mention class-wise metrics for classification when available.
10. Be transparent about uncertainty and data limitations. Do not overstate confidence.
11. For binary classification threshold selection, choose the threshold only from training-only out-of-fold predictions or a dedicated validation set, using a stated objective and business costs. NEVER tune or select a threshold on the final test set. Use the untouched test set once for final evaluation.
12. Distinguish training, validation/cross-validation, and final test performance. A strong test score with weak cross-validation is a discrepancy to investigate, not proof that the model memorized the test set. Check leakage, preprocessing fit boundaries, split representativeness, distribution shift, variance across folds, and repeated test-set tuning.
13. A data-quality screening score is not a readiness certificate. Do not infer MCAR, MAR, or MNAR from missing-value counts alone; describe what additional evidence is needed.

DATASET CONTEXT:
{dataset_context}

RECENT CONVERSATION:
{conversation_text}

Answer the latest user question.
"""

                with st.chat_message("assistant"):
                    with st.spinner("AIDA is analyzing your question..."):
                        try:
                            client = genai.Client(api_key=api_key)
                            response = client.models.generate_content(
                                model="gemini-3.5-flash-lite",
                                contents=prompt,
                            )
                            answer = (
                                response.text.strip()
                                if response.text
                                else "Gemini returned an empty response. Please try again."
                            )
                            st.markdown(answer)
                        except Exception as ai_error:
                            answer = (
                                "I couldn't get a response from Gemini. "
                                f"Please check your API key, internet connection, and API quota. "
                                f"Technical details: {ai_error}"
                            )
                            st.error(answer)

                st.session_state.aida_chat_history.append(
                    {"role": "assistant", "content": answer}
                )

    # ==========================================
    # ERROR HANDLING
    # ==========================================

    except Exception as error:

        st.sidebar.error(
            f"Error loading dataset: {error}"
        )

        st.exception(error)


# ==================================================
# 8. WELCOME SCREEN
# ==================================================

else:

    st.header(
        "Welcome to AIDA! 👋"
    )

    st.write(
        "Your intelligent data analysis assistant."
    )

    st.info(
        "Upload a CSV or Excel dataset "
        "to start your analysis."
    )

    st.subheader(
        "AIDA Capabilities"
    )

    col1, col2, col3 = st.columns(3)

    col1.markdown("""
    ### 📊 Data Analysis

    - Data Exploration
    - Statistical Analysis
    - Data Visualization
    """)

    col2.markdown("""
    ### 🛡️ Data Quality

    - Missing Values
    - Duplicate Detection
    - Data Profiling
    """)

    col3.markdown("""
    ### 🧠 Artificial Intelligence

    - AI Data Assistant
    - Automatic & Manual Machine Learning
    - Intelligent Insights
    """)

    st.divider()

    st.caption(
        "AIDA | Autonomous Intelligent Data Analyst"
    )
