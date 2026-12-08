from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_models.joblib"


class DataValidationError(ValueError):
    """Raised when an uploaded file is not usable as a tabular dataset."""


class ModelValidationError(ValueError):
    """Raised when the selected dataset cannot train or run the classifiers."""


def read_tabular_file(source: Any, filename: str | None = None) -> pd.DataFrame:
    """Read CSV, Excel, or JSON data from a path or Streamlit upload."""
    name = filename or getattr(source, "name", None) or str(source)
    suffix = Path(name).suffix.lower()
    if hasattr(source, "getvalue"):
        source = BytesIO(source.getvalue())

    try:
        if suffix == ".csv":
            frame = pd.read_csv(source)
        elif suffix in {".xlsx", ".xls"}:
            frame = pd.read_excel(source)
        elif suffix == ".json":
            if hasattr(source, "read"):
                raw = source.read()
                if hasattr(source, "seek"):
                    source.seek(0)
                payload = json.loads(raw.decode("utf-8-sig"))
            else:
                with open(source, "r", encoding="utf-8-sig") as file:
                    payload = json.load(file)
            if isinstance(payload, dict):
                records = payload.get("data", payload.get("records", payload))
                if isinstance(records, dict):
                    frame = pd.DataFrame(records)
                elif isinstance(records, list):
                    frame = pd.DataFrame(records)
                else:
                    raise DataValidationError(
                        "JSON must contain a list of row objects or a tabular data object."
                    )
            elif isinstance(payload, list):
                frame = pd.DataFrame(payload)
            else:
                raise DataValidationError(
                    "JSON must contain a list of row objects or a tabular data object."
                )
        else:
            raise DataValidationError("Use a CSV, XLSX, XLS, or JSON file.")
    except DataValidationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OSError, ImportError) as exc:
        raise DataValidationError(f"Could not read this {suffix or 'data'} file: {exc}") from exc
    except Exception as exc:
        raise DataValidationError(f"Could not read this file: {exc}") from exc

    if frame.empty:
        raise DataValidationError("The file contains no data rows.")
    if frame.columns.empty or len(frame.columns) < 2:
        raise DataValidationError("The file needs at least two columns to be useful.")
    if frame.columns.duplicated().any():
        raise DataValidationError("Column names must be unique. Rename duplicate columns and try again.")

    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.columns.duplicated().any():
        raise DataValidationError("Column names must remain unique after trimming whitespace.")
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        non_missing = frame[column].notna()
        if non_missing.any() and converted[non_missing].notna().mean() >= 0.95:
            frame[column] = converted
    return frame


def detect_target_column(columns: list[str] | pd.Index) -> str | None:
    """Return the most likely binary outcome column without requiring its exact name."""
    normalized = {str(column).strip().lower().replace("_", " "): str(column) for column in columns}
    candidates = ("churn", "exited", "attrition", "target", "label", "outcome")
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    for candidate in candidates:
        match = next((original for key, original in normalized.items() if candidate in key), None)
        if match:
            return match
    return None


def detect_positive_label(values: pd.Series) -> Any:
    """Guess the positive class for common churn labels, otherwise use the last class."""
    labels = list(values.dropna().unique())
    if len(labels) != 2:
        return labels[-1] if labels else None
    positive_words = {"yes", "true", "1", "churn", "churned", "exited", "left"}
    for label in labels:
        if str(label).strip().lower() in positive_words:
            return label
    return sorted(labels, key=lambda value: str(value))[-1]


def infer_feature_types(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into numeric and categorical feature lists."""
    numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in frame.columns if column not in numeric]
    return numeric, categorical


def _make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))
    if not transformers:
        raise ModelValidationError("Select at least one usable feature column.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _make_pipeline(
    estimator: Any, numeric_features: list[str], categorical_features: list[str]
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _make_preprocessor(numeric_features, categorical_features)),
            ("classifier", estimator),
        ]
    )


def _positive_probability(model: Pipeline, features: pd.DataFrame, positive_label: Any) -> np.ndarray:
    probabilities = model.predict_proba(features)
    classes = list(model.named_steps["classifier"].classes_)
    if positive_label not in classes:
        raise ModelValidationError("The selected churn label was not present in the training split.")
    return probabilities[:, classes.index(positive_label)]


def _score_predictions(
    actual: pd.Series, predicted: np.ndarray, probability: np.ndarray, positive_label: Any
) -> dict[str, Any]:
    labels = list(pd.unique(actual))
    negative_labels = [label for label in labels if label != positive_label]
    if len(negative_labels) != 1:
        raise ModelValidationError("The target must contain exactly two classes.")
    negative_label = negative_labels[0]
    report = classification_report(
        actual,
        predicted,
        labels=[negative_label, positive_label],
        target_names=[f"Stay ({negative_label})", f"Churn ({positive_label})"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Precision": float(precision_score(actual, predicted, pos_label=positive_label, zero_division=0)),
        "Recall": float(recall_score(actual, predicted, pos_label=positive_label, zero_division=0)),
        "F1 Score": float(f1_score(actual, predicted, pos_label=positive_label, zero_division=0)),
        "ROC-AUC": float(roc_auc_score((actual == positive_label).astype(int), probability)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[negative_label, positive_label]),
        "classification_report": report,
        "negative_label": negative_label,
        "positive_label": positive_label,
    }


def train_models(
    frame: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    positive_label: Any,
    max_depth: int | None = 5,
    selected_k: int = 5,
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    """Train Decision Tree and KNN pipelines using one stratified holdout split."""
    missing_columns = [column for column in [target_column, *feature_columns] if column not in frame.columns]
    if missing_columns:
        raise ModelValidationError(f"Selected columns are missing: {', '.join(missing_columns)}")
    if not feature_columns:
        raise ModelValidationError("Select at least one feature column.")

    data = frame[[target_column, *feature_columns]].copy().dropna(subset=[target_column])
    feature_columns = [column for column in feature_columns if data[column].notna().any()]
    if not feature_columns:
        raise ModelValidationError("All selected feature columns are empty.")
    data = data[[target_column, *feature_columns]]

    labels = list(pd.unique(data[target_column]))
    if len(labels) != 2:
        raise ModelValidationError("Churn prediction requires exactly two target classes.")
    if positive_label not in labels:
        raise ModelValidationError("The chosen positive (churn) label is not present in the target column.")
    counts = data[target_column].value_counts()
    if len(data) < 10 or counts.min() < 2:
        raise ModelValidationError("Provide at least 10 labelled rows and at least 2 rows in each class.")

    numeric_features = data[feature_columns].select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in feature_columns if column not in numeric_features]
    predictors = data[feature_columns]
    target = data[target_column]
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            predictors, target, test_size=0.2, random_state=42, stratify=target
        )
    except ValueError as exc:
        raise ModelValidationError(f"Could not create a stratified train/test split: {exc}") from exc

    if selected_k < 1 or selected_k > len(x_train):
        raise ModelValidationError(
            f"K must be between 1 and the {len(x_train)} training rows in this split."
        )

    tree = _make_pipeline(
        DecisionTreeClassifier(max_depth=max_depth, random_state=42), numeric_features, categorical_features
    )
    tree.fit(x_train, y_train)
    tree_prediction = tree.predict(x_test)
    tree_probability = _positive_probability(tree, x_test, positive_label)

    if k_values is None:
        k_values = list(range(1, min(16, len(x_train) + 1), 2))
    valid_k_values = sorted({int(value) for value in k_values if 1 <= int(value) <= len(x_train)})
    if selected_k not in valid_k_values:
        valid_k_values.append(selected_k)
        valid_k_values.sort()

    knn_sweep = []
    selected_knn = None
    for neighbors in valid_k_values:
        candidate = _make_pipeline(
            KNeighborsClassifier(n_neighbors=neighbors), numeric_features, categorical_features
        )
        candidate.fit(x_train, y_train)
        candidate_prediction = candidate.predict(x_test)
        candidate_probability = _positive_probability(candidate, x_test, positive_label)
        candidate_metrics = _score_predictions(y_test, candidate_prediction, candidate_probability, positive_label)
        knn_sweep.append(
            {"K": neighbors, "F1 Score": candidate_metrics["F1 Score"], "Accuracy": candidate_metrics["Accuracy"]}
        )
        if neighbors == selected_k:
            selected_knn = (candidate, candidate_prediction, candidate_probability)

    if selected_knn is None:
        raise ModelValidationError("The selected K value could not be trained.")
    knn, knn_prediction, knn_probability = selected_knn
    models = {
        "Decision Tree": (tree, tree_prediction, tree_probability),
        "K-Nearest Neighbour": (knn, knn_prediction, knn_probability),
    }
    evaluations = {
        name: _score_predictions(y_test, prediction, probability, positive_label)
        for name, (_, prediction, probability) in models.items()
    }
    best_model = max(evaluations, key=lambda name: evaluations[name]["F1 Score"])
    return {
        "models": {name: values[0] for name, values in models.items()},
        "evaluations": evaluations,
        "best_model": best_model,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_defaults": {
            column: (
                float(data[column].median())
                if column in numeric_features
                else data[column].mode(dropna=True).iloc[0]
            )
            for column in feature_columns
        },
        "category_options": {
            column: data[column].dropna().drop_duplicates().tolist()[:50]
            for column in categorical_features
        },
        "positive_label": positive_label,
        "negative_label": next(label for label in labels if label != positive_label),
        "selected_k": selected_k,
        "max_depth": max_depth,
        "k_sweep": knn_sweep,
        "test_actual": y_test.reset_index(drop=True),
        "test_predictions": {
            name: pd.Series(values[1]).reset_index(drop=True) for name, values in models.items()
        },
    }


def prepare_features(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Select and coerce incoming columns to the schema seen during training."""
    required = bundle["feature_columns"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ModelValidationError(f"Missing required feature columns: {', '.join(missing)}")
    features = frame[required].copy()
    for column in bundle["numeric_features"]:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    return features


def predict_customers(
    bundle: dict[str, Any], frame: pd.DataFrame, model_name: str | None = None
) -> pd.DataFrame:
    """Return predictions and class probabilities while retaining input row order."""
    chosen_model = model_name or bundle["best_model"]
    if chosen_model not in bundle["models"]:
        raise ModelValidationError(f"Unknown model: {chosen_model}")
    features = prepare_features(bundle, frame)
    model = bundle["models"][chosen_model]
    churn_probability = _positive_probability(model, features, bundle["positive_label"])
    predictions = model.predict(features)
    stay_probability = 1 - churn_probability
    risk = np.where(churn_probability >= 0.7, "High", np.where(churn_probability >= 0.4, "Medium", "Low"))
    return pd.DataFrame(
        {
            "Predicted_Churn": predictions,
            "Churn_Probability": churn_probability,
            "Stay_Probability": stay_probability,
            "Risk_Level": risk,
        },
        index=frame.index,
    )


def evaluate_labelled_data(
    bundle: dict[str, Any], frame: pd.DataFrame, model_name: str | None = None
) -> dict[str, Any]:
    """Calculate metrics for new labelled records."""
    target_column = bundle["target_column"]
    if target_column not in frame.columns:
        raise ModelValidationError(f"The labelled data needs target column '{target_column}'.")
    usable = frame.loc[frame[target_column].notna()]
    if usable.empty:
        raise ModelValidationError("No rows have a known target value to evaluate.")
    predictions = predict_customers(bundle, usable, model_name)
    actual = usable[target_column]
    if actual.nunique() != 2:
        raise ModelValidationError("Evaluation requires both target classes in the uploaded data.")
    return _score_predictions(
        actual,
        predictions["Predicted_Churn"].to_numpy(),
        predictions["Churn_Probability"].to_numpy(),
        bundle["positive_label"],
    )


def save_model_bundle(bundle: dict[str, Any], path: Path = MODEL_PATH) -> None:
    """Persist trained pipelines and their metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model_bundle(path: Path = MODEL_PATH) -> dict[str, Any] | None:
    """Load saved models, returning None when no valid bundle is available."""
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except (OSError, EOFError, ValueError, KeyError):
        return None


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = APP_DIR / "data" / "telco_churn.csv"
MODEL_NAMES = ["Decision Tree", "K-Nearest Neighbour"]

st.set_page_config(
    page_title="AI Customer Churn Prediction & Retention System",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_default_dataset() -> pd.DataFrame | None:
    if not DEFAULT_DATA_PATH.exists():
        return None
    try:
        return read_tabular_file(DEFAULT_DATA_PATH, DEFAULT_DATA_PATH.name)
    except DataValidationError:
        return None


def apply_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root { --ink: #192c2a; --muted: #61716e; --green: #187b68; --mint: #e1f1eb; --coral: #df765d; --line: #dfe8e4; }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
        .stApp { background: #f5f8f6; }
        [data-testid="stSidebar"] { background: #18332f; }
        [data-testid="stSidebar"] * { color: #eef6f2; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .32rem .1rem; }
        .main .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1440px; }
        h1, h2, h3 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: 0; }
        h1 { font-size: 2rem !important; font-weight: 800 !important; }
        h2 { font-size: 1.35rem !important; font-weight: 700 !important; }
        h3 { font-size: 1.05rem !important; font-weight: 700 !important; }
        .hero { background: linear-gradient(112deg, #183b35 0%, #225b4d 63%, #287465 100%); color: #fff; border-radius: 12px; padding: 1.45rem 1.7rem; margin-bottom: 1.4rem; }
        .hero h1 { color: #fff; margin: 0 0 .2rem 0; font-size: 1.75rem !important; }
        .hero p { color: #d7e9e1; margin: 0; font-size: .98rem; }
        .eyebrow { color: #9ed9c4; font-weight: 700; font-size: .72rem; text-transform: uppercase; letter-spacing: .12em; margin-bottom: .45rem; }
        .panel { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 1rem 1.15rem; }
        .risk-high { color: #9d392e; background: #fce8e3; border-left: 5px solid #d65645; padding: .8rem 1rem; border-radius: 4px; font-weight: 800; }
        .risk-medium { color: #815c17; background: #fff3d5; border-left: 5px solid #d4a43a; padding: .8rem 1rem; border-radius: 4px; font-weight: 800; }
        .risk-low { color: #17634f; background: #e1f3e9; border-left: 5px solid #33966f; padding: .8rem 1rem; border-radius: 4px; font-weight: 800; }
        div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: .75rem .9rem; }
        div[data-testid="stMetricLabel"] { color: var(--muted); }
        .small-note { color: var(--muted); font-size: .88rem; }
        .stButton > button, .stDownloadButton > button { border-radius: 6px; font-weight: 700; }
        @media (max-width: 700px) { .hero { padding: 1.1rem; } .hero h1 { font-size: 1.35rem !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_initial_state() -> None:
    if "model_bundle" not in st.session_state:
        st.session_state.model_bundle = load_model_bundle()
    if "training_frame" not in st.session_state:
        starter = load_default_dataset()
        st.session_state.training_frame = starter
        st.session_state.training_name = "Included Telco Customer Churn data" if starter is not None else ""


def page_heading(title: str, caption: str | None = None) -> None:
    st.title(title)
    if caption:
        st.caption(caption)


def metric_table(bundle: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Algorithm": name, **{key: values[key] for key in ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC")}}
            for name, values in bundle["evaluations"].items()
        ]
    ).set_index("Algorithm")


def find_column(columns: list[str], fragments: tuple[str, ...]) -> str | None:
    for column in columns:
        normalized = "".join(character.lower() for character in str(column) if character.isalnum())
        if any(fragment in normalized for fragment in fragments):
            return column
    return None


def churn_status(frame: pd.DataFrame, target: str, positive_label: Any) -> pd.Series:
    return np.where(frame[target] == positive_label, "Churn", "Stay")


def render_charts(frame: pd.DataFrame, target: str, positive_label: Any) -> None:
    data = frame.loc[frame[target].notna()].copy()
    data["Customer status"] = churn_status(data, target, positive_label)
    left, right = st.columns(2)

    with left:
        counts = data["Customer status"].value_counts().rename_axis("Status").reset_index(name="Customers")
        chart = px.pie(counts, names="Status", values="Customers", hole=0.62, color="Status", color_discrete_map={"Churn": "#df765d", "Stay": "#279679"})
        chart.update_layout(height=320, margin=dict(t=15, b=10, l=10, r=10), legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)

    contract = find_column(list(data.columns), ("contract",))
    service = find_column(list(data.columns), ("internetservice", "internetplan"))
    if contract:
        with right:
            grouped = data.groupby([contract, "Customer status"], dropna=False).size().reset_index(name="Customers")
            chart = px.bar(grouped, x=contract, y="Customers", color="Customer status", barmode="group", color_discrete_map={"Churn": "#df765d", "Stay": "#279679"})
            chart.update_layout(height=320, margin=dict(t=15, b=10, l=10, r=10), legend_title_text="")
            st.plotly_chart(chart, use_container_width=True)
    elif service:
        with right:
            grouped = data.groupby([service, "Customer status"], dropna=False).size().reset_index(name="Customers")
            chart = px.bar(grouped, x=service, y="Customers", color="Customer status", barmode="group", color_discrete_map={"Churn": "#df765d", "Stay": "#279679"})
            chart.update_layout(height=320, margin=dict(t=15, b=10, l=10, r=10), legend_title_text="")
            st.plotly_chart(chart, use_container_width=True)

    if contract and service:
        grouped = data.groupby([service, contract, "Customer status"], dropna=False).size().reset_index(name="Customers")
        chart = px.bar(grouped, x=service, y="Customers", color="Customer status", barmode="group", facet_col=contract, color_discrete_map={"Churn": "#df765d", "Stay": "#279679"})
        chart.update_layout(height=320, margin=dict(t=30, b=10, l=10, r=10), legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)

    tenure = find_column(list(data.columns), ("tenure", "monthswithcompany"))
    if tenure and pd.api.types.is_numeric_dtype(data[tenure]):
        left, right = st.columns(2)
        with left:
            chart = px.box(data, x="Customer status", y=tenure, color="Customer status", color_discrete_map={"Churn": "#df765d", "Stay": "#279679"}, points=False)
            chart.update_layout(height=330, showlegend=False, margin=dict(t=15, b=10, l=10, r=10))
            st.plotly_chart(chart, use_container_width=True)
        charges = find_column(list(data.columns), ("monthlycharges", "monthlyfee"))
        if charges and pd.api.types.is_numeric_dtype(data[charges]):
            with right:
                chart = px.box(data, x="Customer status", y=charges, color="Customer status", color_discrete_map={"Churn": "#df765d", "Stay": "#279679"}, points=False)
                chart.update_layout(height=330, showlegend=False, margin=dict(t=15, b=10, l=10, r=10))
                st.plotly_chart(chart, use_container_width=True)


def render_dashboard() -> None:
    page_heading("Dashboard", "A current view of customer outcomes and model readiness.")
    frame = st.session_state.training_frame
    bundle = st.session_state.model_bundle
    if frame is None:
        st.info("Load a labelled table from Train Model to populate the dashboard and begin analysis.")
        return

    target = bundle["target_column"] if bundle and bundle["target_column"] in frame.columns else detect_target_column(frame.columns)
    total = len(frame)
    if target:
        positive = bundle["positive_label"] if bundle and bundle["target_column"] == target else detect_positive_label(frame[target])
        churned = int((frame[target] == positive).sum())
        retained = int(frame[target].notna().sum() - churned)
        rate = churned / max(1, int(frame[target].notna().sum()))
    else:
        churned, retained, rate = None, None, None

    metrics = st.columns(6)
    metrics[0].metric("Total customers", f"{total:,}")
    metrics[1].metric("Churned", f"{churned:,}" if churned is not None else "N/A")
    metrics[2].metric("Retained", f"{retained:,}" if retained is not None else "N/A")
    metrics[3].metric("Churn rate", f"{rate:.1%}" if rate is not None else "N/A")
    metrics[4].metric("Best algorithm", bundle["best_model"] if bundle else "Not trained")
    best_f1 = bundle["evaluations"][bundle["best_model"]]["F1 Score"] if bundle else None
    metrics[5].metric("Best F1 score", f"{best_f1:.3f}" if best_f1 is not None else "N/A")

    st.markdown(f"**Data source:** {st.session_state.training_name or 'Loaded training data'}  ·  **Shape:** {frame.shape[0]:,} rows × {frame.shape[1]} columns")
    if not target:
        st.warning("No likely target column was detected. Select it on Train Model; dashboard churn charts need a labelled target.")
    else:
        st.subheader("Customer patterns")
        render_charts(frame, target, positive)


def render_training() -> None:
    page_heading("Train Model", "Select a labelled table, confirm the target and features, then compare both syllabus models.")
    starter = load_default_dataset()
    source_options = (["Included Telco dataset"] if starter is not None else []) + ["Upload labelled data"]
    source = st.radio("Training data source", source_options, horizontal=True, key="training_source")

    frame = None
    if source == "Included Telco dataset":
        frame = starter
        st.session_state.training_frame = frame
        st.session_state.training_name = "Included Telco Customer Churn data"
    else:
        uploaded = st.file_uploader("Choose a labelled table", type=["csv", "xlsx", "xls", "json"], key="training_upload")
        if uploaded is not None:
            try:
                frame = read_tabular_file(uploaded)
                st.session_state.training_frame = frame
                st.session_state.training_name = uploaded.name
            except DataValidationError as exc:
                st.error(str(exc))
                return
        else:
            frame = st.session_state.training_frame
            if frame is not None and st.session_state.training_name == "Included Telco Customer Churn data":
                frame = None
            if frame is None:
                st.info("Upload a labelled CSV, XLSX, XLS, or JSON table to continue.")
                return

    if frame is None:
        st.error("The selected data could not be loaded.")
        return

    st.caption(f"{st.session_state.training_name} · {len(frame):,} rows × {len(frame.columns)} columns")
    with st.expander("Preview data and missing values", expanded=True):
        preview_tab, missing_tab = st.tabs(["Preview", "Missing values"])
        with preview_tab:
            st.dataframe(frame.head(12), use_container_width=True, hide_index=True)
        with missing_tab:
            missing = frame.isna().sum().rename("Missing values")
            missing = missing[missing > 0].sort_values(ascending=False)
            if missing.empty:
                st.success("No missing values found in the source table.")
            else:
                st.dataframe(missing.to_frame(), use_container_width=True)

    guessed_target = detect_target_column(frame.columns)
    target_options = list(frame.columns)
    target_index = target_options.index(guessed_target) if guessed_target in target_options else 0
    target = st.selectbox("Target column", target_options, index=target_index, help="Select the column containing the two outcome classes.")
    labels = list(frame[target].dropna().unique())
    if len(labels) != 2:
        st.error(f"The selected target has {len(labels)} distinct non-empty values. Churn classification requires exactly two.")
        return

    feature_candidates = [column for column in frame.columns if column != target]
    default_features = [column for column in feature_candidates if str(column).strip().lower() not in {"customerid", "customer id", "id"}]
    feature_columns = st.multiselect("Feature columns", feature_candidates, default=default_features, help="All selected columns are used by both models. Identifier columns are excluded by default.")
    detected_positive = detect_positive_label(frame[target])
    positive_index = labels.index(detected_positive) if detected_positive in labels else len(labels) - 1
    positive_label = st.selectbox("Which target value means churn?", labels, index=positive_index)

    param_left, param_right = st.columns(2)
    with param_left:
        max_depth_choice = st.selectbox("Decision Tree max_depth", [None, 2, 3, 4, 5, 8, 12, 20], index=5, format_func=lambda value: "Unlimited" if value is None else str(value))
    with param_right:
        max_k = max(1, min(15, int(len(frame) * 0.8)))
        default_k = min(5, max_k)
        selected_k = st.slider("KNN neighbours (K)", min_value=1, max_value=max_k, value=default_k, step=1, help="KNN uses the selected number of nearby training customers.")

    if st.button("Train and compare models", type="primary", use_container_width=False):
        try:
            with st.spinner("Fitting preprocessing and both classifiers on the training split..."):
                bundle = train_models(
                    frame,
                    target,
                    feature_columns,
                    positive_label,
                    max_depth=max_depth_choice,
                    selected_k=selected_k,
                    k_values=list(range(1, min(16, int(len(frame) * 0.8) + 1), 2)),
                )
                save_model_bundle(bundle)
            st.session_state.model_bundle = bundle
            st.session_state.training_frame = frame
            st.session_state.training_name = st.session_state.training_name or "Uploaded training data"
            st.success(f"Training complete. Best F1: {bundle['best_model']} ({bundle['evaluations'][bundle['best_model']]['F1 Score']:.3f}). Model saved to {MODEL_PATH.relative_to(APP_DIR)}.")
        except (ModelValidationError, ValueError, TypeError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Training could not finish. Check the selected feature data and try again. Details: {exc}")

    bundle = st.session_state.model_bundle
    if bundle:
        st.subheader("Latest model comparison")
        table = metric_table(bundle).style.format("{:.3f}")
        st.dataframe(table, use_container_width=True)
        st.info(f"Best model by F1 Score: **{bundle['best_model']}**")


def retention_recommendation(row: dict[str, Any], churn_probability: float, predicted_churn: bool) -> str:
    normalized = {"".join(character.lower() for character in key if character.isalnum()): value for key, value in row.items()}
    contract = str(next((value for key, value in normalized.items() if "contract" in key), "")).lower()
    tenure = next((value for key, value in normalized.items() if "tenure" in key), None)
    charges = next((value for key, value in normalized.items() if "monthlycharges" in key or "monthlyfee" in key), None)
    suggestions = []
    if predicted_churn:
        suggestions.append("Prioritize a personal outreach and ask about the service issue before proposing an offer.")
        if "month" in contract:
            suggestions.append("Review a suitable longer-term plan or loyalty benefit with the customer.")
        if isinstance(tenure, (int, float, np.number)) and tenure < 12:
            suggestions.append("Offer an onboarding check-in and resolve early experience friction.")
        if isinstance(charges, (int, float, np.number)) and charges > 80:
            suggestions.append("Review plan usage and explain lower-cost options that preserve valued services.")
    else:
        suggestions.append("Maintain the current service experience and use a relevant loyalty check-in.")
        if "month" in contract:
            suggestions.append("Consider a clear, optional longer-term plan benefit at the next renewal point.")
    qualifier = "High" if churn_probability >= 0.7 else "Moderate" if churn_probability >= 0.4 else "Lower"
    return f"{qualifier} model-estimated risk. " + " ".join(suggestions)


def render_manual_prediction() -> None:
    page_heading("Predict Customer", "Enter one customer's values using the schema from the trained model.")
    bundle = st.session_state.model_bundle
    if not bundle:
        st.info("Train or load a saved model before making customer predictions.")
        return
    model_name = st.selectbox("Prediction model", MODEL_NAMES, index=MODEL_NAMES.index(bundle["best_model"]))
    values: dict[str, Any] = {}
    with st.form("manual_customer_form"):
        form_columns = st.columns(2)
        other_values: dict[str, str] = {}
        for index, feature in enumerate(bundle["feature_columns"]):
            with form_columns[index % 2]:
                if feature in bundle["numeric_features"]:
                    default = float(bundle["feature_defaults"].get(feature, 0.0))
                    values[feature] = st.number_input(feature, value=default, format="%.4f", key=f"manual_{feature}")
                else:
                    options = bundle["category_options"].get(feature, [])
                    default = bundle["feature_defaults"].get(feature)
                    if options:
                        ordered = list(options)
                        if default in ordered:
                            ordered.remove(default)
                            ordered.insert(0, default)
                        choices = ordered + ["Other (enter a value)"]
                        chosen = st.selectbox(feature, choices, key=f"manual_choice_{feature}")
                        if chosen == "Other (enter a value)":
                            other_values[feature] = st.text_input(f"New value for {feature}", key=f"manual_other_{feature}")
                            values[feature] = other_values[feature]
                        else:
                            values[feature] = chosen
                    else:
                        values[feature] = st.text_input(feature, value=str(default or ""), key=f"manual_text_{feature}")
        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        try:
            result = predict_customers(bundle, pd.DataFrame([values]), model_name).iloc[0]
            probability = float(result["Churn_Probability"])
            stay_probability = float(result["Stay_Probability"])
            is_churn = result["Predicted_Churn"] == bundle["positive_label"]
            risk = str(result["Risk_Level"])
            headline = "HIGH CHURN RISK" if is_churn and risk == "High" else "CHURN PREDICTED" if is_churn else "STAY PREDICTED"
            st.markdown(f'<div class="risk-{risk.lower()}">{headline} · {risk.upper()} RISK</div>', unsafe_allow_html=True)
            score_cols = st.columns(3)
            score_cols[0].metric("Churn probability", f"{probability:.1%}")
            score_cols[1].metric("Stay probability", f"{stay_probability:.1%}")
            score_cols[2].metric("Confidence", f"{max(probability, stay_probability):.1%}")
            st.subheader("Retention recommendation")
            st.write(retention_recommendation(values, probability, is_churn))
            st.caption("This is a model-assisted business suggestion, not a guaranteed outcome.")
        except (ModelValidationError, ValueError, TypeError) as exc:
            st.error(f"Prediction could not be made: {exc}")


def render_bulk_upload() -> None:
    page_heading("Upload Data", "Score new customer records or evaluate an upload that includes the training target.")
    bundle = st.session_state.model_bundle
    if not bundle:
        st.info("Train or load a saved model before uploading records for prediction.")
        return
    model_name = st.selectbox("Prediction model", MODEL_NAMES, index=MODEL_NAMES.index(bundle["best_model"]), key="bulk_model")
    uploaded = st.file_uploader("Upload customer records", type=["csv", "xlsx", "xls", "json"], key="bulk_upload")
    if uploaded is None:
        st.caption("Accepted formats: CSV, XLSX, XLS, JSON. Extra columns are retained in the downloaded results.")
        return
    try:
        frame = read_tabular_file(uploaded)
    except DataValidationError as exc:
        st.error(str(exc))
        return

    st.subheader("Preview")
    st.dataframe(frame.head(10), use_container_width=True, hide_index=True)
    missing = [column for column in bundle["feature_columns"] if column not in frame.columns]
    if missing:
        st.error(f"This table is missing required model features: {', '.join(missing)}")
        return
    confirmed = st.multiselect(
        "Confirm model feature columns",
        options=[column for column in frame.columns if column in bundle["feature_columns"]],
        default=bundle["feature_columns"],
        key="bulk_confirmed_features",
    )
    if set(confirmed) != set(bundle["feature_columns"]):
        st.warning("Select every trained feature column to continue. Extra input columns will be preserved but not used by the model.")
        return
    target_present = bundle["target_column"] in frame.columns
    if target_present:
        st.info(f"Target column '{bundle['target_column']}' is present. The app will report metrics for rows with known labels.")
    else:
        st.info("No training target column was found. This upload will be scored without evaluation metrics.")

    if st.button("Predict all rows", type="primary"):
        try:
            predictions = predict_customers(bundle, frame, model_name)
            output = frame.copy()
            output_names = ["Predicted_Churn", "Churn_Probability", "Stay_Probability", "Risk_Level"]
            for column in output_names:
                if column in output.columns:
                    output.rename(columns={column: f"Input_{column}"}, inplace=True)
            for column in output_names:
                output[column] = predictions[column]
            st.session_state.bulk_output = output
            st.session_state.bulk_eval = None
            if target_present:
                try:
                    st.session_state.bulk_eval = evaluate_labelled_data(bundle, frame, model_name)
                except ModelValidationError as exc:
                    st.warning(f"Predictions are ready, but labelled-upload metrics were unavailable: {exc}")
            st.success(f"Predictions completed for {len(output):,} rows.")
        except (ModelValidationError, ValueError, TypeError) as exc:
            st.error(f"Could not score this file: {exc}")
        except Exception as exc:
            st.error(f"Could not score this file. Check the column values and try again. Details: {exc}")

    output = st.session_state.get("bulk_output")
    if output is not None:
        st.subheader("Prediction results")
        st.dataframe(output, use_container_width=True, hide_index=True)
        csv = output.to_csv(index=False).encode("utf-8")
        st.download_button("Download Predictions CSV", csv, file_name="customer_churn_predictions.csv", mime="text/csv")
        evaluation = st.session_state.get("bulk_eval")
        if evaluation:
            st.subheader("Labelled upload performance")
            selected_metrics = {key: evaluation[key] for key in ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC")}
            cols = st.columns(5)
            for column, (label, value) in zip(cols, selected_metrics.items()):
                column.metric(label, f"{value:.3f}")


def render_model_comparison() -> None:
    page_heading("Model Comparison", "Both syllabus classifiers are evaluated on the same stratified test split.")
    bundle = st.session_state.model_bundle
    if not bundle:
        st.info("Train a model to see a dynamic comparison.")
        return
    st.dataframe(metric_table(bundle).style.format("{:.3f}"), use_container_width=True)
    st.success(f"Selected by primary metric (F1 Score): **{bundle['best_model']}**")
    st.caption(f"Decision Tree max_depth: {bundle['max_depth'] if bundle['max_depth'] is not None else 'Unlimited'} · KNN selected K: {bundle['selected_k']}")
    sweep = pd.DataFrame(bundle["k_sweep"])
    if not sweep.empty:
        st.subheader("KNN: effect of K")
        chart = px.line(sweep, x="K", y=["F1 Score", "Accuracy"], markers=True, color_discrete_sequence=["#187b68", "#df765d"])
        chart.update_layout(height=340, yaxis_range=[0, 1], legend_title_text="Metric", margin=dict(t=15, b=10, l=10, r=10))
        st.plotly_chart(chart, use_container_width=True)
        st.caption("Each K uses the same holdout split. The selected K is the value used in the saved KNN model.")


def render_performance() -> None:
    page_heading("Performance", "Holdout metrics, error types, and short viva-friendly explanations.")
    bundle = st.session_state.model_bundle
    if not bundle:
        st.info("Train a model to review the evaluation metrics.")
        return
    model_name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(bundle["best_model"]), key="performance_model")
    evaluation = bundle["evaluations"][model_name]
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    columns = st.columns(5)
    for column, name in zip(columns, metrics):
        column.metric(name, f"{evaluation[name]:.3f}")

    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("Confusion matrix")
        matrix = evaluation["confusion_matrix"]
        labels = [f"Stay ({bundle['negative_label']})", f"Churn ({bundle['positive_label']})"]
        chart = go.Figure(data=go.Heatmap(z=matrix, x=["Predicted stay", "Predicted churn"], y=["Actual stay", "Actual churn"], text=matrix, texttemplate="%{text}", colorscale=[[0, "#e8f2ed"], [1, "#187b68"]], showscale=False))
        chart.update_layout(height=340, margin=dict(t=15, b=10, l=10, r=10), xaxis_title="Prediction", yaxis_title="Actual")
        st.plotly_chart(chart, use_container_width=True)
        st.caption(f"Class order: {labels[0]} then {labels[1]}.")
    with right:
        st.subheader("Classification report")
        report = pd.DataFrame(evaluation["classification_report"]).T
        st.dataframe(report.style.format(precision=3), use_container_width=True)

    with st.expander("Confusion matrix terms"):
        st.markdown(
            "- **TP:** correctly predicted churn.\n"
            "- **TN:** correctly predicted stay.\n"
            "- **FP:** predicted churn but actually stay.\n"
            "- **FN:** predicted stay but actually churn."
        )


def render_explainability(bundle: dict[str, Any]) -> None:
    st.subheader("Decision Tree")
    tree_pipeline = bundle["models"]["Decision Tree"]
    classifier = tree_pipeline.named_steps["classifier"]
    preprocessor = tree_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.DataFrame({"Feature": feature_names, "Importance": classifier.feature_importances_}).sort_values("Importance", ascending=False).head(15)
    if not importances.empty:
        chart = px.bar(importances.sort_values("Importance"), x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#187b68"])
        chart.update_layout(height=max(330, 24 * len(importances)), margin=dict(t=10, b=10, l=10, r=10), yaxis_title="", xaxis_title="Feature importance")
        st.plotly_chart(chart, use_container_width=True)
    fig, axis = plt.subplots(figsize=(15, 7))
    plot_tree(
        classifier,
        feature_names=list(feature_names),
        class_names=[str(label) for label in classifier.classes_],
        max_depth=3,
        filled=True,
        rounded=True,
        fontsize=7,
        ax=axis,
    )
    axis.set_title("Decision Tree preview (first three levels)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("K-Nearest Neighbour")
    st.write(f"The saved KNN model uses **K = {bundle['selected_k']}**. It predicts from nearby training customers after preprocessing.")
    st.write("Numeric columns are scaled because KNN is distance-based; otherwise large-unit features could dominate the distance.")


def make_segmentation_preprocessor(frame: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    numeric, categorical = infer_feature_types(frame[features])
    parts = []
    if numeric:
        parts.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        parts.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    return ColumnTransformer(parts)


def render_segmentation() -> None:
    page_heading("Customer Segmentation", "Optional Unit IV: group customers without using the churn target.")
    frame = st.session_state.training_frame
    if frame is None:
        st.info("Load a customer table from Train Model or provide the included Telco data first.")
        return
    bundle = st.session_state.model_bundle
    target = (
        bundle["target_column"]
        if bundle and bundle["target_column"] in frame.columns
        else detect_target_column(frame.columns)
    )
    candidates = [column for column in frame.columns if column != target]
    defaults = [column for column in candidates if str(column).strip().lower() not in {"customerid", "customer id", "id"} and frame[column].notna().any()]
    features = st.multiselect("Segmentation features", candidates, default=defaults, key="segmentation_features")
    usable = frame[features].dropna(axis=1, how="all") if features else pd.DataFrame(index=frame.index)
    usable_features = list(usable.columns)
    maximum_k = min(8, len(usable) - 1)
    if not usable_features or len(usable_features) < 1:
        st.warning("Select at least one non-empty customer feature.")
        return
    if maximum_k < 2:
        st.warning("Provide at least three customer rows for clustering and silhouette analysis.")
        return
    cluster_count = st.slider("Number of clusters", 2, maximum_k, min(3, maximum_k), key="cluster_count")

    if st.button("Run K-Means segmentation", type="primary"):
        try:
            preprocessor = make_segmentation_preprocessor(frame, usable_features)
            transformed = preprocessor.fit_transform(frame[usable_features])
            dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
            if dense.shape[1] < 2:
                st.error("PCA visualization needs at least two encoded feature dimensions. Add another feature column.")
                return
            if not np.isfinite(dense).all():
                st.error("Some selected columns could not be prepared for clustering. Check their data types and missing values.")
                return
            elbow_records = []
            upper = min(8, len(frame) - 1)
            for count in range(1, upper + 1):
                candidate = KMeans(n_clusters=count, random_state=42, n_init=10)
                candidate.fit(dense)
                elbow_records.append({"Clusters": count, "Inertia": float(candidate.inertia_)})
            model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
            clusters = model.fit_predict(dense)
            silhouette = silhouette_score(dense, clusters) if len(np.unique(clusters)) > 1 and len(frame) > cluster_count else float("nan")
            pca = PCA(n_components=2, random_state=42)
            coordinates = pca.fit_transform(dense)
            st.session_state.segmentation_result = {
                "clusters": clusters,
                "centroids": model.cluster_centers_,
                "feature_names": preprocessor.get_feature_names_out(),
                "coordinates": coordinates,
                "elbow": pd.DataFrame(elbow_records),
                "silhouette": silhouette,
                "cluster_count": cluster_count,
                "pca": pca,
            }
        except (ValueError, TypeError, MemoryError) as exc:
            st.error(f"Segmentation could not run on these features: {exc}")

    result = st.session_state.get("segmentation_result")
    if result:
        st.subheader("Segmentation summary")
        metric_cols = st.columns(2)
        metric_cols[0].metric("Clusters", result["cluster_count"])
        metric_cols[1].metric("Silhouette score", f"{result['silhouette']:.3f}" if np.isfinite(result["silhouette"]) else "N/A")
        elbow_chart = px.line(result["elbow"], x="Clusters", y="Inertia", markers=True, color_discrete_sequence=["#df765d"])
        elbow_chart.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(elbow_chart, use_container_width=True)
        st.caption("The elbow curve shows within-cluster sum of squares; look for a bend rather than treating it as an automatic answer.")

        coordinates = pd.DataFrame(result["coordinates"], columns=["PCA 1", "PCA 2"])
        coordinates["Cluster"] = result["clusters"].astype(str)
        chart = px.scatter(coordinates, x="PCA 1", y="PCA 2", color="Cluster", opacity=0.7, color_discrete_sequence=px.colors.qualitative.Safe)
        centers = result["pca"].transform(result["centroids"])
        chart.add_trace(go.Scatter(x=centers[:, 0], y=centers[:, 1], mode="markers", name="Centroids", marker=dict(symbol="x", size=14, color="#172d28", line=dict(width=2))))
        chart.update_layout(height=430, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(chart, use_container_width=True)

        sizes = pd.Series(result["clusters"], name="Cluster").value_counts().sort_index().rename("Customers").to_frame()
        st.subheader("Cluster sizes")
        st.dataframe(sizes, use_container_width=True)
        st.subheader("Cluster centroids (encoded/scaled features)")
        centroid_table = pd.DataFrame(result["centroids"], columns=result["feature_names"], index=[f"Cluster {index}" for index in range(result["cluster_count"])])
        st.dataframe(centroid_table, use_container_width=True)


def render_about() -> None:
    page_heading("About", "College CCE machine-learning project")
    st.markdown(
        """
        **AI Customer Churn Prediction & Retention System**  
        *Predict • Analyze • Retain*

        This app compares two Unit III classifiers: **Decision Tree Classifier** and **K-Nearest Neighbour (KNN)**. It chooses the comparison winner by churn-class F1 Score and keeps imputation, encoding, and KNN scaling inside each model pipeline.

        The optional **Customer Segmentation** page is a separate Unit IV K-Means workflow. It excludes the detected target and does not alter classification models.
        """
    )
    st.info("Predictions and retention suggestions are decision-support signals, not guarantees. Validate data quality and use appropriate human review.")
    st.caption("Algorithms: Decision Tree · K-Nearest Neighbour · optional K-Means clustering")


def main() -> None:
    apply_style()
    set_initial_state()
    st.markdown(
        '<div class="hero"><div class="eyebrow">Predict · Analyze · Retain</div><h1>AI Customer Churn Prediction &amp; Retention System</h1><p>Understand Risk · Predict Churn · Improve Retention</p></div>',
        unsafe_allow_html=True,
    )
    with st.sidebar:
        page = st.radio(
            "Navigation",
            ["Dashboard", "Train Model", "Predict Customer", "Upload Data", "Model Comparison", "Performance", "Customer Segmentation", "About"],
            label_visibility="collapsed",
        )
        st.divider()
        bundle = st.session_state.model_bundle
        if bundle:
            st.success(f"Model ready · {bundle['best_model']}")
            st.caption(f"F1 Score {bundle['evaluations'][bundle['best_model']]['F1 Score']:.3f}")
        else:
            st.warning("Train a model to enable predictions")

    if page == "Dashboard":
        render_dashboard()
    elif page == "Train Model":
        render_training()
    elif page == "Predict Customer":
        render_manual_prediction()
    elif page == "Upload Data":
        render_bulk_upload()
    elif page == "Model Comparison":
        render_model_comparison()
        bundle = st.session_state.model_bundle
        if bundle:
            st.divider()
            render_explainability(bundle)
    elif page == "Performance":
        render_performance()
    elif page == "Customer Segmentation":
        render_segmentation()
    else:
        render_about()


if __name__ == "__main__":
    main()
