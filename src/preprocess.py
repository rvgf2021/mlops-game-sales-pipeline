"""
Data preprocessing pipeline for Video Game Sales dataset.

This module handles cleaning, feature engineering, and train/test splitting
of the raw video game sales data.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import logging

from utils import ensure_dirs, find_raw_csv, get_data_hash, save_metadata, PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Columns in the dataset
df = pd.read_csv(find_raw_csv()) if list((PROCESSED_DIR.parent / "raw").glob("*.csv")) else None

NUMERIC_FEATURES = ["critic_score", "release_year"]
CATEGORICAL_FEATURES = ["console", "genre", "publisher", "developer"]
TARGET = "total_sales"
DROP_FEATURES = ["title"]  # Identifier column - drop to prevent data leakage


def load_raw_data(filepath: str = None) -> pd.DataFrame:
    """Load raw CSV data from the raw directory."""
    if filepath is None:
        filepath = find_raw_csv()
    logger.info(f"Loading raw data from: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data by handling missing values and duplicates."""
    logger.info("Cleaning data...")
    df = df.copy()

    # Drop duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    logger.info(f"Dropped {before - len(df)} duplicate rows")

    # Drop rows where target is missing or zero/negative
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]
    logger.info(f"Rows after dropping invalid target values: {len(df)}")

    # Ensure release_year is numeric
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")

    # Ensure critic_score is numeric
    df["critic_score"] = pd.to_numeric(df["critic_score"], errors="coerce")

    # Fill missing numeric features with median
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Fill missing categorical features with 'Unknown'
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)

    logger.info(f"Rows after cleaning: {len(df)}")
    return df


def reduce_cardinality(df: pd.DataFrame, col: str, threshold: int = 50) -> pd.DataFrame:
    """Group rare categories into 'Other' to reduce high cardinality."""
    value_counts = df[col].value_counts()
    rare = value_counts[value_counts < threshold].index
    df[col] = df[col].apply(lambda x: "Other" if x in rare else x)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features from existing data."""
    logger.info("Engineering features...")
    df = df.copy()

    # Game age (years since release, using 2020 as max year in dataset)
    df["game_age"] = 2020 - df["release_year"]

    # Release decade
    df["release_decade"] = (df["release_year"] / 10).astype(int) * 10

    # Critic score bucket
    df["score_bucket"] = pd.cut(
        df["critic_score"],
        bins=[0, 5, 7, 8, 9, 10],
        labels=["poor", "average", "good", "great", "excellent"],
        include_lowest=True
    ).astype(str)

    # Is modern game (2005+)
    df["is_modern"] = (df["release_year"] >= 2005).astype(int)

    # Reduce cardinality for high-cardinality categoricals
    df = reduce_cardinality(df, "publisher", threshold=30)
    df = reduce_cardinality(df, "developer", threshold=20)

    logger.info(f"Final feature count: {len(df.columns)}")
    return df


def encode_categoricals(df: pd.DataFrame, categorical_cols: list,
                        fit: bool = True, encoders: dict = None) -> tuple:
    """Encode categorical features using LabelEncoder."""
    df = df.copy()
    if fit:
        encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            if fit:
                encoders[col] = LabelEncoder()
                df[col] = encoders[col].fit_transform(df[col].astype(str))
            else:
                le = encoders[col]
                df[col] = df[col].apply(
                    lambda x: le.transform([str(x)])[0]
                    if str(x) in le.classes_ else -1
                )
    return df, encoders


def prepare_features(df: pd.DataFrame, fit_encoders: bool = True,
                     encoders: dict = None) -> tuple:
    """Prepare feature matrix and target vector."""
    # Drop identifier columns
    features_to_drop = [f for f in DROP_FEATURES if f in df.columns]
    df = df.drop(columns=features_to_drop, errors="ignore")

    # Separate target
    y = df[TARGET].values if TARGET in df.columns else None
    X = df.drop(columns=[TARGET], errors="ignore")

    # Encode categoricals (including engineered categorical features)
    cat_cols = [c for c in CATEGORICAL_FEATURES + ["score_bucket"] if c in X.columns]
    X, encoders = encode_categoricals(X, cat_cols, fit=fit_encoders, encoders=encoders)

    # Ensure all columns are numeric
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    return X, y, encoders, list(X.columns)


def split_data(X: pd.DataFrame, y: np.ndarray, test_size: float = 0.2,
               random_state: int = 42) -> tuple:
    """Split data into training and testing sets."""
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state)


def run_preprocessing(raw_path: str = None, test_size: float = 0.2) -> dict:
    """Run the full preprocessing pipeline."""
    ensure_dirs()

    # Load
    df = load_raw_data(raw_path)
    data_hash = get_data_hash(raw_path or find_raw_csv())

    # Clean
    df = clean_data(df)

    # Feature engineering
    df = engineer_features(df)

    # Prepare features
    X, y, encoders, feature_names = prepare_features(df, fit_encoders=True)

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)

    # Save processed data
    train_path = PROCESSED_DIR / "train.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    train_df = X_train.copy()
    train_df["target"] = y_train
    train_df.to_parquet(train_path, index=False)

    test_df = X_test.copy()
    test_df["target"] = y_test
    test_df.to_parquet(test_path, index=False)

    # Save encoders
    encoders_path = PROCESSED_DIR / "encoders.joblib"
    joblib.dump(encoders, encoders_path)

    # Save feature names
    feature_names_path = PROCESSED_DIR / "feature_names.txt"
    with open(feature_names_path, "w") as f:
        f.write("\n".join(feature_names))

    # Save metadata
    metadata = {
        "raw_data_hash": data_hash,
        "num_train_samples": int(len(X_train)),
        "num_test_samples": int(len(X_test)),
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "target": TARGET,
        "test_size": test_size,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "engineered_features": ["game_age", "release_decade", "score_bucket", "is_modern"],
    }
    save_metadata(metadata, str(PROCESSED_DIR / "preprocessing_metadata.json"))

    logger.info(f"Preprocessing complete. Train: {len(X_train)}, Test: {len(X_test)}")
    logger.info(f"Features: {feature_names}")

    return metadata


if __name__ == "__main__":
    run_preprocessing()
