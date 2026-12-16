
import pandas as pd
import numpy as np


def get_numeric_columns(df):
    """Return numerical columns."""
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df):
    """Return categorical and text columns."""
    return df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()


def get_numeric_summary(df):
    """Generate descriptive statistics for numerical columns."""
    numeric_df = df[get_numeric_columns(df)]

    if numeric_df.empty:
        return pd.DataFrame()

    return numeric_df.describe().T.round(3)


def get_categorical_summary(df):
    """Generate summary for categorical columns."""
    categorical_columns = get_categorical_columns(df)

    results = []

    for column in categorical_columns:
        series = df[column]

        mode = series.mode(dropna=True)

        results.append({
            "Column": column,
            "Unique Values": int(series.nunique(dropna=True)),
            "Missing Values": int(series.isna().sum()),
            "Most Frequent Value": (
                str(mode.iloc[0]) if not mode.empty else "N/A"
            ),
            "Most Frequent Count": (
                int(series.value_counts().iloc[0])
                if not series.value_counts().empty else 0
            )
        })

    return pd.DataFrame(results)


def get_correlation_matrix(df):
    """Calculate Pearson correlations between numerical columns."""
    numeric_df = df[get_numeric_columns(df)]

    if numeric_df.shape[1] < 2:
        return pd.DataFrame()

    return numeric_df.corr(method="pearson").round(3)


def get_outlier_summary(df):
    """Calculate IQR-based outlier counts for numerical columns."""
    results = []

    for column in get_numeric_columns(df):

        series = df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outlier_count = int(
            ((series < lower_limit) | (series > upper_limit)).sum()
        )

        results.append({
            "Column": column,
            "Q1": round(float(q1), 3),
            "Q3": round(float(q3), 3),
            "IQR": round(float(iqr), 3),
            "Lower Bound": round(float(lower_limit), 3),
            "Upper Bound": round(float(upper_limit), 3),
            "Outlier Count": outlier_count,
            "Outlier Percentage": round(
                outlier_count / len(series) * 100, 2
            )
        })

    return pd.DataFrame(results)
