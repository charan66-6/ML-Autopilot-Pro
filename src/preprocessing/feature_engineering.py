
import pandas as pd


def create_interaction_feature(df, column1, column2, new_column):
    """Create an interaction feature by multiplying two numerical columns."""

    result = df.copy()

    if column1 not in result.columns or column2 not in result.columns:
        raise ValueError("Selected columns do not exist.")

    if not (
        pd.api.types.is_numeric_dtype(result[column1])
        and pd.api.types.is_numeric_dtype(result[column2])
    ):
        raise ValueError("Both columns must be numerical.")

    if new_column in result.columns:
        raise ValueError("A column with this name already exists.")

    result[new_column] = result[column1] * result[column2]

    return result


def create_date_features(df, column):
    """Extract year, month, day and weekday from a date column."""

    result = df.copy()

    if column not in result.columns:
        raise ValueError("Selected date column does not exist.")

    dates = pd.to_datetime(result[column], errors="coerce")

    result[f"{column}_year"] = dates.dt.year
    result[f"{column}_month"] = dates.dt.month
    result[f"{column}_day"] = dates.dt.day
    result[f"{column}_weekday"] = dates.dt.dayofweek

    return result


def create_log_feature(df, column, new_column):
    """Create a log-transformed feature using log1p."""

    import numpy as np

    result = df.copy()

    if column not in result.columns:
        raise ValueError("Selected column does not exist.")

    if not pd.api.types.is_numeric_dtype(result[column]):
        raise ValueError("Selected column must be numerical.")

    if new_column in result.columns:
        raise ValueError("A column with this name already exists.")

    if (result[column].dropna() < 0).any():
        raise ValueError("Log1p requires values greater than or equal to zero.")

    result[new_column] = np.log1p(result[column])

    return result


def rename_feature(df, old_name, new_name):
    """Rename an existing column."""

    result = df.copy()

    if old_name not in result.columns:
        raise ValueError("Selected column does not exist.")

    if not new_name.strip():
        raise ValueError("New column name cannot be empty.")

    if new_name != old_name and new_name in result.columns:
        raise ValueError("New column name already exists.")

    return result.rename(columns={old_name: new_name})


def remove_features(df, columns):
    """Remove selected columns."""

    result = df.copy()

    missing_columns = [
        column for column in columns
        if column not in result.columns
    ]

    if missing_columns:
        raise ValueError(f"Columns not found: {missing_columns}")

    return result.drop(columns=columns)


def get_feature_summary(df):
    """Return a summary of the current features."""

    return pd.DataFrame({
        "Feature": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique(dropna=True).values
    })
