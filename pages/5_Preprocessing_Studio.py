
import os
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

from src.preprocessing.preprocessing import (
    split_features_target,
    build_preprocessor,
    fit_preprocessor,
    get_feature_names
)


st.set_page_config(
    page_title="Preprocessing Studio",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Preprocessing Studio")

st.write(
    "Split your dataset, configure preprocessing, "
    "and prepare features for machine learning."
)


# --------------------------------------------------
# CHECK DATASET
# --------------------------------------------------

if "working_df" not in st.session_state:
    st.error("Please upload a dataset in Data Intelligence Studio.")
    st.stop()

df = st.session_state.working_df.copy()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

if df.shape[1] < 2:
    st.error("At least two columns are required.")
    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Missing Values", int(df.isnull().sum().sum()))

st.dataframe(df.head(), use_container_width=True)


# --------------------------------------------------
# PREPROCESSING SETTINGS
# --------------------------------------------------

st.divider()
st.subheader("Configure Preprocessing")

target_column = st.selectbox(
    "Select Target Column",
    options=df.columns.tolist(),
    key="preprocessing_target"
)

task_type = st.selectbox(
    "Select Task Type",
    ["Classification", "Regression"],
    key="preprocessing_task"
)

test_size = st.slider(
    "Test Dataset Percentage",
    min_value=10,
    max_value=40,
    value=20,
    step=5,
    key="preprocessing_test_size"
)

random_state = st.number_input(
    "Random State",
    min_value=0,
    value=42,
    step=1,
    key="preprocessing_random_state"
)


# --------------------------------------------------
# IMPUTATION SETTINGS
# --------------------------------------------------

st.subheader("Missing Value Handling")

c1, c2 = st.columns(2)

with c1:
    numeric_strategy = st.selectbox(
        "Numerical Imputation",
        ["Mean", "Median", "Most Frequent"],
        key="numeric_imputation"
    )

with c2:
    categorical_strategy = st.selectbox(
        "Categorical Imputation",
        ["Most Frequent", "Constant"],
        key="categorical_imputation"
    )


# --------------------------------------------------
# ENCODING AND SCALING
# --------------------------------------------------

st.subheader("Encoding and Scaling")

c1, c2 = st.columns(2)

with c1:
    encoding = st.selectbox(
        "Categorical Encoding",
        ["One-Hot", "Ordinal"],
        key="preprocessing_encoding"
    )

with c2:
    scaling = st.selectbox(
        "Numerical Scaling",
        ["StandardScaler", "MinMaxScaler", "None"],
        key="preprocessing_scaling"
    )


# --------------------------------------------------
# RUN PREPROCESSING
# --------------------------------------------------

if st.button(
    "Run Preprocessing",
    type="primary",
    key="run_preprocessing"
):

    try:
        with st.spinner("Preparing your dataset..."):

            # Split raw features and target
            (
                X_train_raw,
                X_test_raw,
                y_train,
                y_test
            ) = split_features_target(
                df,
                target_column,
                test_size=test_size / 100,
                random_state=int(random_state),
                task_type=task_type
            )

            # Build preprocessor
            preprocessor = build_preprocessor(
                X_train_raw,
                numeric_strategy=numeric_strategy,
                categorical_strategy=categorical_strategy,
                encoding=encoding,
                scaling=scaling
            )

            # Fit on training data and transform both sets
            X_train, X_test = fit_preprocessor(
                preprocessor,
                X_train_raw,
                X_test_raw
            )

            feature_names = get_feature_names(preprocessor)

            if X_train.shape[1] != len(feature_names):
                raise ValueError(
                    "Training feature count does not match feature names."
                )

            if X_test.shape[1] != len(feature_names):
                raise ValueError(
                    "Testing feature count does not match feature names."
                )

            if X_train.shape[1] == 0:
                raise ValueError("No features remain after preprocessing.")

            raw_feature_names = list(X_train_raw.columns)

            # Confirm the fitted preprocessor matches the raw inputs
            if list(preprocessor.feature_names_in_) != raw_feature_names:
                raise ValueError(
                    "Preprocessor input columns do not match training columns."
                )

            # --------------------------------------------------
            # SAVE PREPROCESSOR ATOMICALLY
            # --------------------------------------------------

            preprocessor_directory = Path("artifacts/preprocessors")
            preprocessor_directory.mkdir(parents=True, exist_ok=True)

            preprocessor_path = (
                preprocessor_directory / "preprocessing_pipeline.joblib"
            )

            temporary_preprocessor_path = (
                preprocessor_directory / "preprocessing_pipeline.tmp"
            )

            joblib.dump(preprocessor, temporary_preprocessor_path)
            os.replace(temporary_preprocessor_path, preprocessor_path)

            # --------------------------------------------------
            # REMOVE OLD MODEL ARTIFACT
            # A new preprocessing run invalidates the old model.
            # --------------------------------------------------

            model_path = Path("artifacts/models/best_model.joblib")

            if model_path.exists():
                model_path.unlink()

            # --------------------------------------------------
            # UPDATE SESSION STATE
            # --------------------------------------------------

            state_keys_to_clear = [
                "trained_models",
                "model_results",
                "best_model_name",
                "model_training_errors",
                "optimized_model",
                "shap_values",
                "shap_summary"
            ]

            for key in state_keys_to_clear:
                st.session_state.pop(key, None)

            st.session_state.X_train = X_train
            st.session_state.X_test = X_test

            st.session_state.y_train = y_train
            st.session_state.y_test = y_test

            st.session_state.preprocessor = preprocessor
            st.session_state.feature_names = feature_names
            st.session_state.raw_feature_names = raw_feature_names

            st.session_state.target_column = target_column
            st.session_state.task_type = task_type

            st.session_state.preprocessing_config = {
                "numeric_strategy": numeric_strategy,
                "categorical_strategy": categorical_strategy,
                "encoding": encoding,
                "scaling": scaling,
                "test_size": test_size / 100,
                "random_state": int(random_state)
            }

            st.session_state.preprocessing_completed = True

        st.success("Preprocessing completed successfully!")

        st.info(
            "The previous model artifact has been invalidated. "
            "Train and save a new model before making predictions."
        )

    except Exception as error:
        st.error(f"Preprocessing failed: {error}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if st.session_state.get("preprocessing_completed", False):

    X_train = st.session_state.X_train
    X_test = st.session_state.X_test

    y_train = st.session_state.y_train
    y_test = st.session_state.y_test

    feature_names = st.session_state.feature_names

    st.divider()
    st.subheader("Training and Testing Shapes")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("X_train", str(X_train.shape))
    c2.metric("X_test", str(X_test.shape))
    c3.metric("y_train", str(y_train.shape))
    c4.metric("y_test", str(y_test.shape))

    st.subheader("Transformed Feature Names")

    st.write(f"Total transformed features: **{len(feature_names)}**")

    st.dataframe(
        pd.DataFrame({"Feature Name": feature_names}),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Transformed Training Data")
    st.dataframe(X_train.head(), use_container_width=True)

    st.subheader("Transformed Testing Data")
    st.dataframe(X_test.head(), use_container_width=True)

    st.subheader("Target Preview")

    st.dataframe(
        pd.DataFrame({
            "Training Target": y_train.head(10).reset_index(drop=True)
        }),
        use_container_width=True
    )

    st.success(
        "Preprocessing results are saved. "
        "The original dataset remains unchanged."
    )
