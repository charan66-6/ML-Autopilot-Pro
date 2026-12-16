
import streamlit as st
import pandas as pd
import numpy as np

from src.prediction.predictor import (
    load_prediction_artifacts,
    make_predictions,
    get_model_information
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Prediction Studio",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Prediction Studio")

st.write(
    "Generate predictions using your trained machine learning model. "
    "Supports single-record and batch predictions."
)


# ==================================================
# LOAD MODEL
# ==================================================

try:

    artifacts = load_prediction_artifacts()

    model = artifacts["model"]
    preprocessor = artifacts["preprocessor"]

    feature_names = artifacts["raw_feature_names"]

    if not feature_names:
        raise ValueError("Required input features are unavailable.")

except Exception as error:

    st.error(f"Unable to load prediction artifacts: {error}")

    st.info(
        "Complete Preprocessing Studio and Model Training first. "
        "Save the best model before opening Prediction Studio."
    )

    st.stop()


# ==================================================
# MODEL INFORMATION
# ==================================================

st.divider()
st.subheader("Loaded Model")

model_info = get_model_information(artifacts)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Model",
    model_info["Model Name"]
)

col2.metric(
    "Task",
    model_info["Task Type"]
)

col3.metric(
    "Required Features",
    model_info["Required Features"]
)

with st.expander("View required input features"):

    st.dataframe(
        pd.DataFrame({
            "Required Features": feature_names
        }),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# MODEL PERFORMANCE
# ==================================================

with st.expander("View Model Performance"):

    metrics = model_info["Metrics"]

    for metric_name, metric_value in metrics.items():

        if isinstance(metric_value, (int, float, np.number)):

            st.metric(
                metric_name,
                f"{metric_value:.4f}"
            )


# ==================================================
# GET SOURCE DATA
# ==================================================

if "working_df" not in st.session_state:

    st.warning(
        "Upload your dataset in Data Intelligence Studio "
        "to use its values as input suggestions."
    )

    st.stop()


source_df = st.session_state.working_df.copy()

target_column = artifacts.get("target_column")

if target_column in source_df.columns:

    source_df = source_df.drop(
        columns=[target_column]
    )


missing_source_columns = [
    col for col in feature_names
    if col not in source_df.columns
]

if missing_source_columns:

    st.error(
        "Some required input features are missing from the current "
        f"dataset: {missing_source_columns}"
    )

    st.info(
        "Use the same feature engineering steps and raw input columns "
        "used during preprocessing."
    )

    st.stop()


source_df = source_df[feature_names]


# ==================================================
# PREDICTION TABS
# ==================================================

single_tab, batch_tab = st.tabs([
    "Single Prediction",
    "Batch Prediction"
])


# ==================================================
# SINGLE PREDICTION
# ==================================================

with single_tab:

    st.subheader("Single Record Prediction")

    st.write(
        "Enter the feature values below and click Predict."
    )

    with st.form("single_prediction_form"):

        input_values = {}

        columns = st.columns(2)

        for index, col in enumerate(feature_names):

            with columns[index % 2]:

                series = source_df[col]

                if pd.api.types.is_numeric_dtype(series):

                    numeric_values = pd.to_numeric(
                        series,
                        errors="coerce"
                    ).dropna()

                    default_value = (
                        float(numeric_values.median())
                        if not numeric_values.empty
                        else 0.0
                    )

                    if pd.api.types.is_integer_dtype(series):

                        input_values[col] = st.number_input(
                            col,
                            value=int(round(default_value)),
                            step=1,
                            key=f"single_input_{index}"
                        )

                    else:

                        input_values[col] = st.number_input(
                            col,
                            value=default_value,
                            format="%.4f",
                            key=f"single_input_{index}"
                        )

                else:

                    options = (
                        series.dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if not options:
                        options = ["Unknown"]

                    input_values[col] = st.selectbox(
                        col,
                        options=options,
                        key=f"single_input_{index}"
                    )

        submitted = st.form_submit_button(
            "Predict",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            input_df = pd.DataFrame([input_values])

            with st.spinner("Generating prediction..."):

                result = make_predictions(
                    input_df,
                    artifacts
                )

            st.success("Prediction generated successfully!")

            st.subheader("Prediction Result")

            st.metric(
                "Predicted Output",
                str(result["Prediction"].iloc[0])
            )

            if "Prediction_Probability" in result.columns:

                probability = result[
                    "Prediction_Probability"
                ].iloc[0]

                st.metric(
                    "Probability of Second Class",
                    f"{probability:.2%}"
                )

            elif "Prediction_Confidence" in result.columns:

                confidence = result[
                    "Prediction_Confidence"
                ].iloc[0]

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2%}"
                )

            st.dataframe(
                result,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Prediction",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="single_prediction.csv",
                mime="text/csv",
                key="download_single_prediction"
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==================================================
# BATCH PREDICTION
# ==================================================

with batch_tab:

    st.subheader("Batch Prediction")

    st.write(
        "Upload a CSV file containing multiple records. "
        "The file must contain all required input features."
    )

    template = source_df.head(5).copy()

    st.download_button(
        "Download Input Template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="prediction_input_template.csv",
        mime="text/csv",
        key="download_prediction_template"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        key="batch_prediction_upload"
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            st.write("Uploaded Dataset Preview")

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            st.metric(
                "Uploaded Records",
                len(batch_df)
            )

            if st.button(
                "Run Batch Prediction",
                type="primary",
                key="run_batch_prediction"
            ):

                if (
                    target_column is not None
                    and target_column in batch_df.columns
                ):

                    batch_df = batch_df.drop(
                        columns=[target_column]
                    )

                with st.spinner("Predicting uploaded records..."):

                    results = make_predictions(
                        batch_df,
                        artifacts
                    )

                st.success(
                    f"Successfully predicted {len(results)} records!"
                )

                st.subheader("Batch Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download All Predictions",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                    key="download_batch_predictions"
                )

        except Exception as error:

            st.error(
                f"Batch prediction failed: {error}"
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "ML Autopilot Pro | Prediction Studio"
)
