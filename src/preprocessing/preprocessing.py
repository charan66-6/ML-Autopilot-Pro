
import numpy as np
import pandas as pd

from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder
)
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessor(
    X,
    numeric_strategy="Mean",
    categorical_strategy="Most Frequent",
    encoding="One-Hot",
    scaling="StandardScaler"
):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    datetime_columns = X.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns.tolist()

    if datetime_columns:
        raise ValueError(
            "Datetime columns found: "
            f"{datetime_columns}. Create date features "
            "in Feature Engineering Studio before preprocessing."
        )

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    transformers = []

    # ----------------------------------------------
    # NUMERICAL PIPELINE
    # ----------------------------------------------

    if numeric_columns:

        if numeric_strategy == "Mean":
            imputer_strategy = "mean"

        elif numeric_strategy == "Median":
            imputer_strategy = "median"

        elif numeric_strategy == "Most Frequent":
            imputer_strategy = "most_frequent"

        else:
            raise ValueError("Invalid numerical imputation strategy.")

        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=imputer_strategy,
                    keep_empty_features=True
                )
            )
        ]

        if scaling == "StandardScaler":

            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        elif scaling == "MinMaxScaler":

            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

        elif scaling == "None":
            pass

        else:
            raise ValueError("Invalid scaling method.")

        numeric_pipeline = Pipeline(
            steps=numeric_steps
        )

        transformers.append(
            (
                "numerical",
                numeric_pipeline,
                numeric_columns
            )
        )

    # ----------------------------------------------
    # CATEGORICAL PIPELINE
    # ----------------------------------------------

    if categorical_columns:

        if categorical_strategy == "Most Frequent":

            categorical_imputer = SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True
            )

        elif categorical_strategy == "Constant":

            categorical_imputer = SimpleImputer(
                strategy="constant",
                fill_value="Missing",
                keep_empty_features=True
            )

        else:
            raise ValueError(
                "Invalid categorical imputation strategy."
            )

        if encoding == "One-Hot":

            encoder = OneHotEncoder(
                handle_unknown="ignore"
            )

        elif encoding == "Ordinal":

            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )

        else:
            raise ValueError("Invalid encoding method.")

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", categorical_imputer),
                ("encoder", encoder)
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    if not transformers:
        raise ValueError(
            "No numerical or categorical features were found."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True
    )

    return preprocessor


# --------------------------------------------------
# SPLIT FEATURES AND TARGET
# --------------------------------------------------

def split_features_target(
    df,
    target_column,
    test_size=0.2,
    random_state=42,
    task_type="Classification"
):

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found."
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "Test size must be between 0 and 1."
        )

    # Remove rows with missing target values
    data = df.dropna(
        subset=[target_column]
    ).copy()

    if data.empty:
        raise ValueError(
            "No rows remain after removing missing target values."
        )

    X = data.drop(
        columns=[target_column]
    )

    y = data[target_column]

    if X.shape[1] == 0:
        raise ValueError(
            "No input features available after removing target."
        )

    # ----------------------------------------------
    # CLASSIFICATION
    # ----------------------------------------------

    if task_type == "Classification":

        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        class_counts = y.value_counts()

        # Stratification requires at least two samples per class
        if (
            class_counts.min() >= 2
            and int(np.ceil(len(y) * test_size)) >= len(class_counts)
            and int(np.ceil(len(y) * (1 - test_size))) >= len(class_counts)
        ):
            stratify = y

        else:
            stratify = None

    # ----------------------------------------------
    # REGRESSION
    # ----------------------------------------------

    elif task_type == "Regression":

        y = pd.to_numeric(
            y,
            errors="coerce"
        )

        valid_rows = y.notna()

        X = X.loc[valid_rows]
        y = y.loc[valid_rows]

        stratify = None

    else:
        raise ValueError(
            "Task type must be Classification or Regression."
        )

    if len(X) < 2:
        raise ValueError(
            "At least two valid rows are required for splitting."
        )

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )

    except ValueError as error:

        raise ValueError(
            f"Unable to split dataset: {error}"
        )

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# CONVERT TRANSFORMED DATA TO DATAFRAME
# --------------------------------------------------

def convert_to_dataframe(
    transformed_data,
    feature_names,
    index
):

    if sparse.issparse(transformed_data):

        result = pd.DataFrame.sparse.from_spmatrix(
            transformed_data,
            index=index,
            columns=feature_names
        )

    else:

        result = pd.DataFrame(
            transformed_data,
            index=index,
            columns=feature_names
        )

    return result


# --------------------------------------------------
# FIT AND TRANSFORM PREPROCESSOR
# --------------------------------------------------

def fit_preprocessor(
    preprocessor,
    X_train,
    X_test
):

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # Transform test data using training-fitted preprocessing
    X_test_processed = preprocessor.transform(
        X_test
    )

    feature_names = get_feature_names(
        preprocessor
    )

    # Preserve transformed feature names and row indexes
    X_train_df = convert_to_dataframe(
        X_train_processed,
        feature_names,
        X_train.index
    )

    X_test_df = convert_to_dataframe(
        X_test_processed,
        feature_names,
        X_test.index
    )

    return X_train_df, X_test_df


# --------------------------------------------------
# GET TRANSFORMED FEATURE NAMES
# --------------------------------------------------

def get_feature_names(preprocessor):

    try:

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        return [
            str(name)
            for name in feature_names
        ]

    except Exception as error:

        raise ValueError(
            f"Could not extract transformed feature names: {error}"
        )
