
import streamlit as st
import pandas as pd

from pathlib import Path

from src.training.trainer import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    train_models,
    save_best_model
)


st.set_page_config(
    page_title="Model Training",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Model Training Engine")

st.write(
    "Train multiple machine learning models, compare their performance, "
    "and save the best model for prediction."
)


# --------------------------------------------------
# CHECK PREPROCESSING
# --------------------------------------------------

required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "preprocessor",
    "target_column",
    "task_type",
    "feature_names",
    "raw_feature_names"
]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:
    st.error(
        "Preprocessing is incomplete. "
        "Please complete Preprocessing Studio first."
    )
    st.write("Missing information:", missing_keys)
    st.stop()

if not st.session_state.get("preprocessing_completed", False):
    st.error("Please run Preprocessing Studio before training.")
    st.stop()


# --------------------------------------------------
# LOAD PREPROCESSING DATA
# --------------------------------------------------

X_train = st.session_state.X_train
X_test = st.session_state.X_test

y_train = st.session_state.y_train
y_test = st.session_state.y_test

preprocessor = st.session_state.preprocessor

task_type = st.session_state.task_type
target_column = st.session_state.target_column

feature_names = st.session_state.feature_names
raw_feature_names = st.session_state.raw_feature_names


# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

if X_train.shape[1] != len(feature_names):
    st.error("Training data and feature names do not match.")
    st.stop()

if X_test.shape[1] != len(feature_names):
    st.error("Testing data and feature names do not match.")
    st.stop()

if len(preprocessor.get_feature_names_out()) != X_train.shape[1]:
    st.error(
        "The fitted preprocessor does not match the current "
        "training data. Run Preprocessing Studio again."
    )
    st.stop()


# --------------------------------------------------
# DATA OVERVIEW
# --------------------------------------------------

st.divider()
st.subheader("Training Dataset Information")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Training Rows", f"{len(X_train):,}")
c2.metric("Testing Rows", f"{len(X_test):,}")
c3.metric("Input Features", len(raw_feature_names))
c4.metric("Transformed Features", X_train.shape[1])

st.write(f"**Task:** {task_type}")
st.write(f"**Target:** {target_column}")

st.write("Training data preview")
st.dataframe(X_train.head(), use_container_width=True)


# --------------------------------------------------
# SELECT MODELS
# --------------------------------------------------

st.divider()
st.subheader("Select Models")

model_dictionary = (
    CLASSIFICATION_MODELS
    if task_type == "Classification"
    else REGRESSION_MODELS
)

default_models = (
    ["Logistic Regression", "Decision Tree", "Linear SVM"]
    if task_type == "Classification"
    else ["Linear Regression", "Decision Tree", "Ridge Regression"]
)

default_models = [
    name for name in default_models
    if name in model_dictionary
]

selected_models = st.multiselect(
    "Choose machine learning models",
    options=list(model_dictionary.keys()),
    default=default_models
)


# --------------------------------------------------
# TRAIN MODELS
# --------------------------------------------------

if st.button(
    "Start Model Training",
    type="primary",
    key="start_model_training"
):

    if not selected_models:
        st.warning("Please select at least one model.")

    else:
        try:
            with st.spinner("Training machine learning models..."):

                (
                    results_df,
                    trained_models,
                    best_model_name,
                    errors
                ) = train_models(
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    task_type,
                    selected_models
                )

                st.session_state.model_results = results_df
                st.session_state.trained_models = trained_models
                st.session_state.best_model_name = best_model_name
                st.session_state.model_training_errors = errors

                # A newly trained model must be saved explicitly.
                st.session_state.model_saved = False

            st.success("Model training completed!")

        except Exception as error:
            st.error(f"Model training failed: {error}")


# --------------------------------------------------
# DISPLAY MODEL RESULTS
# --------------------------------------------------

if "model_results" in st.session_state:

    results_df = st.session_state.model_results

    st.divider()
    st.subheader("Model Comparison")

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    best_model_name = st.session_state.best_model_name
    trained_models = st.session_state.trained_models

    best_result = trained_models[best_model_name]
    best_metrics = best_result["metrics"]

    st.subheader("Best Model")

    st.success(f"Best Model: {best_model_name}")

    if task_type == "Classification":

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{best_metrics['Accuracy']:.4f}"
        )
        c2.metric(
            "Precision",
            f"{best_metrics['Precision']:.4f}"
        )
        c3.metric(
            "Recall",
            f"{best_metrics['Recall']:.4f}"
        )
        c4.metric(
            "F1 Score",
            f"{best_metrics['F1 Score']:.4f}"
        )

        st.subheader("Confusion Matrix")

        confusion_df = pd.DataFrame(
            best_metrics["Confusion Matrix"]
        )

        st.dataframe(
            confusion_df,
            use_container_width=True
        )

    else:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("MAE", f"{best_metrics['MAE']:.4f}")
        c2.metric("MSE", f"{best_metrics['MSE']:.4f}")
        c3.metric("RMSE", f"{best_metrics['RMSE']:.4f}")
        c4.metric("R² Score", f"{best_metrics['R2 Score']:.4f}")

    # --------------------------------------------------
    # TRAINING ERRORS
    # --------------------------------------------------

    errors = st.session_state.get(
        "model_training_errors",
        {}
    )

    if errors:
        with st.expander("Models with training errors"):
            for model_name, error in errors.items():
                st.warning(f"{model_name}: {error}")

    # --------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------

    st.divider()
    st.subheader("Save Best Model")

    st.write(
        "The fitted preprocessor and best trained model "
        "will be stored together in one deployment artifact."
    )

    if st.button(
        "Save Best Model",
        type="primary",
        key="save_best_model"
    ):

        try:
            with st.spinner("Saving model and preprocessing pipeline..."):

                model_path = save_best_model(
                    model=best_result["model"],
                    model_name=best_model_name,
                    task_type=task_type,
                    metrics=best_metrics,
                    target_column=target_column,
                    preprocessor=preprocessor,
                    raw_feature_names=raw_feature_names,
                    transformed_feature_names=feature_names
                )

                st.session_state.model_saved = True
                st.session_state.saved_model_path = model_path

            st.success("Model and preprocessor saved successfully!")

            st.write(f"**Artifact:** `{model_path}`")

            file_size = Path(model_path).stat().st_size

            st.metric(
                "Saved Artifact Size",
                f"{file_size:,} bytes"
            )

        except Exception as error:
            st.session_state.model_saved = False
            st.error(f"Unable to save model: {error}")


# --------------------------------------------------
# SAVED MODEL STATUS
# --------------------------------------------------

model_path = Path("artifacts/models/best_model.joblib")

if model_path.exists() and model_path.stat().st_size > 0:

    st.divider()
    st.subheader("Saved Model Status")

    st.success("A non-empty model artifact exists.")

    st.write(f"Path: `{model_path}`")
    st.write(f"Size: {model_path.stat().st_size:,} bytes")

else:
    st.info(
        "No valid saved model is available yet. "
        "Train and save your best model."
    )
