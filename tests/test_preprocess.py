"""
Unit tests for the data preprocessing pipeline.
Tests data cleaning, feature engineering, and overall workflow.
"""
import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import (
    clean_data, engineer_features, prepare_features,
    encode_categoricals, split_data,
)


def make_test_df(n=50):
    """Create a synthetic video game sales DataFrame matching the actual schema."""
    np.random.seed(42)
    return pd.DataFrame({
        "title": [f"Game_{i}" for i in range(n)],
        "console": np.random.choice(["PS4", "X360", "PC", "Wii"], n),
        "genre": np.random.choice(["Action", "RPG", "Sports"], n),
        "publisher": np.random.choice(["Sony", "Nintendo", "EA"], n),
        "developer": np.random.choice(["DevA", "DevB", "DevC"], n),
        "critic_score": np.random.uniform(1.0, 10.0, n),
        "total_sales": np.random.uniform(0.01, 5.0, n),
        "release_year": np.random.randint(1980, 2021, n),
    })


class TestCleanData:
    def test_drops_zero_target(self):
        df = make_test_df(20)
        df.loc[0, "total_sales"] = 0.0
        cleaned = clean_data(df)
        assert (cleaned["total_sales"] > 0).all()

    def test_drops_negative_target(self):
        df = make_test_df(20)
        df.loc[0, "total_sales"] = -1.0
        cleaned = clean_data(df)
        assert (cleaned["total_sales"] > 0).all()

    def test_drops_duplicates(self):
        df = make_test_df(10)
        df = pd.concat([df, df.iloc[:2]], ignore_index=True)
        cleaned = clean_data(df)
        assert len(cleaned) <= len(df) - 1

    def test_numeric_types_preserved(self):
        df = make_test_df(10)
        cleaned = clean_data(df)
        assert pd.api.types.is_numeric_dtype(cleaned["critic_score"])
        assert pd.api.types.is_numeric_dtype(cleaned["release_year"])

    def test_no_missing_after_clean(self):
        df = make_test_df(20)
        df.loc[0, "publisher"] = np.nan
        cleaned = clean_data(df)
        assert cleaned["publisher"].notna().all()


class TestFeatureEngineering:
    def test_game_age_created(self):
        df = make_test_df(10)
        df = clean_data(df)
        result = engineer_features(df)
        assert "game_age" in result.columns
        assert (result["game_age"] >= 0).all()

    def test_release_decade_created(self):
        df = make_test_df(10)
        df = clean_data(df)
        result = engineer_features(df)
        assert "release_decade" in result.columns

    def test_score_bucket_created(self):
        df = make_test_df(10)
        df = clean_data(df)
        result = engineer_features(df)
        assert "score_bucket" in result.columns

    def test_is_modern_created(self):
        df = make_test_df(10)
        df = clean_data(df)
        result = engineer_features(df)
        assert "is_modern" in result.columns
        assert set(result["is_modern"].unique()).issubset({0, 1})


class TestPrepareFeatures:
    def test_returns_correct_shapes(self):
        df = make_test_df(20)
        df = clean_data(df)
        df = engineer_features(df)
        X, y, encoders, features = prepare_features(df)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, np.ndarray)
        assert len(features) > 0
        assert len(X) == len(y)

    def test_title_dropped(self):
        df = make_test_df(20)
        df = clean_data(df)
        df = engineer_features(df)
        X, _, _, _ = prepare_features(df)
        assert "title" not in X.columns

    def test_target_separated(self):
        df = make_test_df(20)
        df = clean_data(df)
        df = engineer_features(df)
        X, _, _, _ = prepare_features(df)
        assert "total_sales" not in X.columns

    def test_all_numeric(self):
        df = make_test_df(20)
        df = clean_data(df)
        df = engineer_features(df)
        X, _, _, _ = prepare_features(df)
        for col in X.columns:
            assert pd.api.types.is_numeric_dtype(X[col])


class TestSplitData:
    def test_split_sizes(self):
        df = make_test_df(100)
        df = clean_data(df)
        df = engineer_features(df)
        X, y, _, _ = prepare_features(df)
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        assert len(X_test) == 20
        assert len(X_train) == 80


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
