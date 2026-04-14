from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[2]
APP_DIR = BASE_DIR / "app"
DATA_PATH = APP_DIR / "data" / "cat_training_dataset.csv"
MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "cat_model.joblib"
METRICS_PATH = MODEL_DIR / "cat_training_metrics.json"


NUMERIC_FEATURES = [
    # Для кошек нет числовых признаков
]

CATEGORICAL_FEATURES = [
    "woolLength",
    "woolColor",
    "woolType",
    "earType",
    "eyeColor",
    "eyeShape",
    "physique",
    "tail",
    "paws",
]

TARGET_COLUMN = "breed"


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    for column in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        df[column] = df[column].astype(str).str.strip().str.upper()

    return df


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train() -> None:
    df = load_dataset(DATA_PATH)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model,
        "class_names": model.named_steps["classifier"].classes_.tolist(),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
    }
    joblib.dump(payload, MODEL_PATH)

    metrics = {
        "dataset_path": str(DATA_PATH),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": accuracy,
        "classes_count": int(y.nunique()),
        "classification_report": report,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    train()
