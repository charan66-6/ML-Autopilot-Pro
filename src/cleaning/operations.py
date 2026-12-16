
import pandas as pd


def remove_duplicates(df):
    """Remove duplicate rows and return cleaned data and count."""
    duplicate_count = int(df.duplicated().sum())
    cleaned_df = df.drop_duplicates().reset_index(drop=True)

    return cleaned_df, duplicate_count


def fill_missing_values(df, columns, strategy="mean", constant_value=None):
    """
    Fill missing values in selected columns.

    Strategies:
    - mean
    - median
    - mode
    - constant
    """
    cleaned_df = df.copy()

    for column in columns:

        if column not in cleaned_df.columns:
            continue

        series = cleaned_df[column]

        if series.isna().sum() == 0:
            continue

        if strategy == "mean":

            if pd.api.types.is_numeric_dtype(series):
                cleaned_df[column] = series.fillna(series.mean())

        elif strategy == "median":

            if pd.api.types.is_numeric_dtype(series):
                cleaned_df[column] = series.fillna(series.median())

        elif strategy == "mode":

            modes = series.mode(dropna=True)

            if not modes.empty:
                cleaned_df[column] = series.fillna(modes.iloc[0])

        elif strategy == "constant":

            cleaned_df[column] = series.fillna(constant_value)

    return cleaned_df


def treat_outliers_iqr(df, columns, factor=1.5, method="cap"):
    """
    Detect and treat outliers using the IQR method.

    method:
    - cap: replace outliers with lower/upper IQR boundaries
    - remove: remove rows containing outliers in selected columns
    """
    cleaned_df = df.copy()
    outlier_counts = {}

    for column in columns:

        if column not in cleaned_df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
            continue

        series = cleaned_df[column]

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - factor * iqr
        upper_bound = q3 + factor * iqr

        mask = (
            (series < lower_bound) |
            (series > upper_bound)
        )

        outlier_counts[column] = int(mask.sum())

        if method == "cap":
            cleaned_df[column] = series.clip(
                lower=lower_bound,
                upper=upper_bound
            )

        elif method == "remove":
            cleaned_df = cleaned_df.loc[~mask].copy()

    cleaned_df.reset_index(drop=True, inplace=True)

    return cleaned_df, outlier_counts


def convert_column_type(df, column, target_type):
    """Convert a selected column to the requested data type."""

    cleaned_df = df.copy()

    if column not in cleaned_df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if target_type == "Numeric":
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column],
            errors="coerce"
        )

    elif target_type == "Integer":
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column],
            errors="coerce"
        ).astype("Int64")

    elif target_type == "Datetime":
        cleaned_df[column] = pd.to_datetime(
            cleaned_df[column],
            errors="coerce"
        )

    elif target_type == "String":
        cleaned_df[column] = cleaned_df[column].astype("string")

    elif target_type == "Category":
        cleaned_df[column] = cleaned_df[column].astype("category")

    return cleaned_df


def get_cleaning_report(original_df, cleaned_df):
    """Compare original and cleaned dataset quality."""

    report = {
        "Metric": [
            "Total Rows",
            "Total Columns",
            "Missing Values",
            "Duplicate Rows"
        ],

        "Before Cleaning": [
            original_df.shape[0],
            original_df.shape[1],
            int(original_df.isna().sum().sum()),
            int(original_df.duplicated().sum())
        ],

        "After Cleaning": [
            cleaned_df.shape[0],
            cleaned_df.shape[1],
            int(cleaned_df.isna().sum().sum()),
            int(cleaned_df.duplicated().sum())
        ]
    }

    return pd.DataFrame(report)
