
import pandas as pd

from src.data.validator import (
    profile_dataset,
    validate_dataset,
    remove_duplicates
)


def sample_dataframe():

    return pd.DataFrame({

        "age": [20, 30, 30, None],

        "city": [
            "Pune",
            "Delhi",
            "Delhi",
            "Mumbai"
        ]

    })


def test_profile_dataset():

    df = sample_dataframe()

    result = profile_dataset(df)

    assert len(result) == 2

    assert result["Column"].tolist() == [
        "age",
        "city"
    ]


def test_validate_dataset():

    df = sample_dataframe()

    warnings = validate_dataset(df)

    assert any(
        "Missing values found" in warning
        for warning in warnings
    ) or any(
        "Missing values:" in warning
        for warning in warnings
    )

    assert any(
        "Duplicate rows detected" in warning
        for warning in warnings
    )


def test_remove_duplicates():

    df = sample_dataframe()

    cleaned_df, removed = remove_duplicates(df)

    assert removed == 1

    assert len(cleaned_df) == 3
