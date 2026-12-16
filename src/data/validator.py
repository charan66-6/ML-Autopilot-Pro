
import pandas as pd


def profile_dataset(df):

    """
    Generate a column-wise dataset profile.
    """

    results = []

    for column in df.columns:

        series = df[column]

        non_null = series.dropna()

        sample_values = (
            non_null.astype(str)
            .drop_duplicates()
            .head(3)
            .tolist()
        )

        results.append({

            "Column": str(column),

            "Data Type": str(series.dtype),

            "Non-Null Count": int(
                series.notna().sum()
            ),

            "Missing Count": int(
                series.isna().sum()
            ),

            "Missing %": round(
                series.isna().mean() * 100, 2
            ),

            "Unique Values": int(
                series.nunique(dropna=True)
            ),

            "Sample Values": ", ".join(sample_values)

        })

    return pd.DataFrame(results)


def validate_dataset(df):

    """
    Identify basic data-quality issues.
    """

    warnings = []

    # Duplicate column names
    if df.columns.duplicated().any():

        duplicate_names = (
            df.columns[df.columns.duplicated()]
            .astype(str)
            .tolist()
        )

        warnings.append(
            "Duplicate column names: "
            + ", ".join(duplicate_names)
        )

    # Missing values
    missing_count = int(
        df.isna().sum().sum()
    )

    if missing_count > 0:

        missing_percentage = (
            df.isna().mean().mean() * 100
        )

        warnings.append(
            f"Missing values: {missing_count} cells "
            f"({missing_percentage:.2f}% of all cells)."
        )

    # Duplicate rows
    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        warnings.append(
            f"Duplicate rows detected: {duplicate_count}"
        )

    # Entirely empty columns
    empty_columns = (
        df.columns[df.isna().all()]
        .astype(str)
        .tolist()
    )

    if empty_columns:

        warnings.append(
            "Completely empty columns: "
            + ", ".join(empty_columns)
        )

    # Constant columns
    constant_columns = [

        str(column)

        for column in df.columns

        if df[column].nunique(dropna=False) <= 1

    ]

    if constant_columns:

        warnings.append(
            "Constant columns: "
            + ", ".join(constant_columns)
        )

    # Blank column names
    blank_columns = [

        str(column)

        for column in df.columns

        if isinstance(column, str)
        and not column.strip()

    ]

    if blank_columns:

        warnings.append(
            "Blank column names detected."
        )

    return warnings


def remove_duplicates(df):

    """
    Remove duplicate rows without modifying the original DataFrame.
    """

    before = len(df)

    cleaned_df = (
        df.drop_duplicates()
        .reset_index(drop=True)
    )

    removed = before - len(cleaned_df)

    return cleaned_df, removed
