"""
Data Validation, Feature Extraction, and Train/Test Split Pipeline.

Loads the raw PhiUSIIL CSV, validates URLs and labels, removes duplicate URLs
to prevent train/test leakage, extracts pure URL lexical features using
src/feature_extraction.py, and writes stratified 80/20 train and test CSVs.

Run from the project root:
    python -m src.preprocess
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_extraction import FEATURE_NAMES, extract_features_batch


RAW_DATA_PATH = Path("data/PhiUSIIL_Phishing_URL_Dataset.csv")
PROCESSED_DIR = Path("data/processed")
SUMMARY_PATH = Path("outputs/preprocessing_summary.txt")

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_and_validate_raw(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load raw URL and label columns, validate integrity, and deduplicate URLs."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    df = pd.read_csv(path, usecols=["URL", "label"])
    initial_rows = len(df)

    # Check for missing values or unexpected labels
    if df["URL"].isnull().any():
        raise ValueError("Dataset contains null URL values.")
    if df["label"].isnull().any():
        raise ValueError("Dataset contains null label values.")

    unique_labels = set(df["label"].unique())
    if unique_labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, found: {unique_labels}")

    # Ensure duplicate URLs do not have conflicting labels before deduplicating
    conflicting = int(df.groupby("URL")["label"].nunique().gt(1).sum())
    if conflicting > 0:
        raise ValueError(f"Found {conflicting} URLs with conflicting labels.")

    df = df.drop_duplicates(subset=["URL"], keep="first").reset_index(drop=True)
    dedup_rows = len(df)

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": initial_rows - dedup_rows,
        "dedup_rows": dedup_rows,
    }
    return df, stats


def validate_features(X: pd.DataFrame) -> list[str]:
    """Ensure extracted features contain no NaNs, infinities, or constant columns."""
    if list(X.columns) != FEATURE_NAMES:
        raise ValueError("Feature columns do not match FEATURE_NAMES.")
    if X.isnull().any().any():
        raise ValueError("Extracted features contain NaN values.")
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Extracted features contain infinite values.")

    constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
    return constant_cols


def main() -> None:
    start_time = time.perf_counter()
    print(f"Loading and validating {RAW_DATA_PATH}...")
    df, raw_stats = load_and_validate_raw(RAW_DATA_PATH)

    print(f"Extracting {len(FEATURE_NAMES)} URL lexical features for {len(df):,} unique URLs...")
    X = extract_features_batch(df["URL"])
    y = df["label"].astype(int)

    constant_cols = validate_features(X)
    if constant_cols:
        print(f"Warning: constant feature columns found: {constant_cols}")

    # Combine into one clean frame for stratified splitting
    full_df = X.copy()
    full_df["label"] = y.values

    train_df, test_df = train_test_split(
        full_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=full_df["label"],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    elapsed = time.perf_counter() - start_time

    train_counts = train_df["label"].value_counts().sort_index()
    test_counts = test_df["label"].value_counts().sort_index()

    summary_lines = [
        "=" * 65,
        "PREPROCESSING SUMMARY",
        "=" * 65,
        f"Raw rows loaded:        {raw_stats['initial_rows']:,}",
        f"Duplicate URLs removed: {raw_stats['duplicates_removed']:,}",
        f"Unique URLs retained:   {raw_stats['dedup_rows']:,}",
        f"Extracted features:     {len(FEATURE_NAMES)}",
        f"Constant features:      {constant_cols}",
        f"Nulls in feature matrix: 0",
        f"Infs in feature matrix:  0",
        "",
        f"Train set ({1 - TEST_SIZE:.0%}): {train_df.shape[0]:,} rows x {train_df.shape[1]} cols",
        f"  Phishing (0):   {train_counts[0]:,} ({train_counts[0] / len(train_df) * 100:.2f}%)",
        f"  Legitimate (1): {train_counts[1]:,} ({train_counts[1] / len(train_df) * 100:.2f}%)",
        "",
        f"Test set  ({TEST_SIZE:.0%}): {test_df.shape[0]:,} rows x {test_df.shape[1]} cols",
        f"  Phishing (0):   {test_counts[0]:,} ({test_counts[0] / len(test_df) * 100:.2f}%)",
        f"  Legitimate (1): {test_counts[1]:,} ({test_counts[1] / len(test_df) * 100:.2f}%)",
        "",
        f"Saved train CSV: {train_path}",
        f"Saved test CSV:  {test_path}",
        f"Elapsed time:    {elapsed:.2f} seconds",
    ]

    summary_text = "\n".join(summary_lines)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
