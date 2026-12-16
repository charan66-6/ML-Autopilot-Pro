
import pandas as pd

from src.eda.analysis import (
    get_numeric_columns,
    get_categorical_columns,
    get_numeric_summary,
    get_categorical_summary,
    get_correlation_matrix,
    get_outlier_summary
)


def sample_data():

    return pd.DataFrame({
        "Age": [20, 25, 30, 35, 100],
        "Salary": [20000, 25000, 30000, 35000, 150000],
        "City": ["Delhi", "Mumbai", "Delhi", "Pune", "Mumbai"]
    })


def test_numeric_columns():

    df = sample_data()

    result = get_numeric_columns(df)

    assert result == ["Age", "Salary"]


def test_categorical_columns():

    df = sample_data()

    result = get_categorical_columns(df)

    assert result == ["City"]


def test_numeric_summary():

    df = sample_data()

    result = get_numeric_summary(df)

    assert "mean" in result.columns


def test_categorical_summary():

    df = sample_data()

    result = get_categorical_summary(df)

    assert len(result) == 1

    assert result.iloc[0]["Column"] == "City"


def test_correlation_matrix():

    df = sample_data()

    result = get_correlation_matrix(df)

    assert result.shape == (2, 2)


def test_outlier_summary():

    df = sample_data()

    result = get_outlier_summary(df)

    assert "Outlier Count" in result.columns

    assert result["Outlier Count"].sum() > 0
