
import pandas as pd


def get_missing_summary(df):
    """Return missing-value count and percentage for each column."""

    summary = pd.DataFrame({
        "Missing Values": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().sum() / max(len(df), 1) * 100
        ).round(2)
    })

    return summary.sort_values(
        by="Missing Values",
        ascending=False
    )


def get_duplicate_count(df):
    """Return the number of duplicate rows."""

    return int(df.duplicated().sum())


def remove_duplicate_rows(df):
    """Remove duplicate rows and return a new DataFrame."""

    return df.drop_duplicates().reset_index(drop=True)


def handle_missing_values(df, column, strategy, custom_value=None):
    """Handle missing values in a selected column."""

    result = df.copy()

    if column not in result.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if strategy == "Drop rows":
        result = result.dropna(subset=[column])

    elif strategy == "Mean":
        if not pd.api.types.is_numeric_dtype(result[column]):
            raise ValueError("Mean can only be used for numerical columns.")

        result[column] = result[column].fillna(
            result[column].mean()
        )

    elif strategy == "Median":
        if not pd.api.types.is_numeric_dtype(result[column]):
            raise ValueError("Median can only be used for numerical columns.")

        result[column] = result[column].fillna(
            result[column].median()
        )

    elif strategy == "Mode":
        modes = result[column].mode(dropna=True)

        if not modes.empty:
            result[column] = result[column].fillna(modes.iloc[0])

    elif strategy == "Constant":
        if custom_value is None:
            raise ValueError("Please provide a replacement value.")

        result[column] = result[column].fillna(custom_value)

    else:
        raise ValueError("Invalid missing-value strategy.")

    return result


def drop_columns_with_missing_values(df, threshold):
    """Drop columns whose missing percentage exceeds the threshold."""

    result = df.copy()

    missing_percentage = result.isnull().mean() * 100

    columns_to_drop = missing_percentage[
        missing_percentage > threshold
    ].index.tolist()

    return result.drop(columns=columns_to_drop), columns_to_drop


def get_iqr_bounds(series):
    """Calculate IQR lower and upper bounds."""

    numeric_series = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if numeric_series.empty:
        raise ValueError("No valid numerical values found.")

    q1 = numeric_series.quantile(0.25)
    q3 = numeric_series.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    return lower_bound, upper_bound


def get_outlier_details(df, column):
    """Return outlier count and IQR boundaries."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("Outlier detection requires a numerical column.")

    lower, upper = get_iqr_bounds(df[column])

    outlier_mask = (
        (df[column] < lower) |
        (df[column] > upper)
    )

    return {
        "column": column,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": int(outlier_mask.sum()),
        "outlier_percentage": round(
            outlier_mask.mean() * 100, 2
        )
    }


def treat_outliers(df, column, method):
    """Remove or cap outliers using IQR boundaries."""

    result = df.copy()

    details = get_outlier_details(result, column)

    lower = details["lower_bound"]
    upper = details["upper_bound"]

    if method == "Remove":
        result = result[
            (result[column] >= lower) &
            (result[column] <= upper)
        ]

    elif method == "Cap":
        result[column] = result[column].clip(
            lower=lower,
            upper=upper
        )

    else:
        raise ValueError("Invalid outlier treatment method.")

    return result.reset_index(drop=True)


def convert_column_type(df, column, target_type):
    """Convert a selected column to a different data type."""

    result = df.copy()

    if column not in result.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if target_type == "Numeric":
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    elif target_type == "Text":
        result[column] = result[column].astype("string")

    elif target_type == "Datetime":
        result[column] = pd.to_datetime(
            result[column],
            errors="coerce"
        )

    else:
        raise ValueError("Unsupported data type.")

    return result


def get_cleaning_report(before_df, after_df):
    """Compare dataset quality before and after cleaning."""

    return pd.DataFrame({
        "Metric": [
            "Total Rows",
            "Total Columns",
            "Missing Values",
            "Duplicate Rows"
        ],
        "Before Cleaning": [
            len(before_df),
            before_df.shape[1],
            int(before_df.isnull().sum().sum()),
            get_duplicate_count(before_df)
        ],
        "After Cleaning": [
            len(after_df),
            after_df.shape[1],
            int(after_df.isnull().sum().sum()),
            get_duplicate_count(after_df)
        ]
    })
