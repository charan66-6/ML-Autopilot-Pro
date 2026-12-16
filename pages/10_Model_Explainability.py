
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Model Explainability",
    page_icon="💡",
    layout="wide"
)

st.title("💡 Model Explainability Studio")

st.write(
    "Understand how your machine learning model makes predictions "
    "using SHAP feature importance and individual explanations."
)


# ============================================================
# 2. PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR
    / "artifacts"
    / "models"
    / "best_model.joblib"
)


# ============================================================
# 3. LOAD MODEL ARTIFACT
# ============================================================

@st.cache_resource
def load_model_artifact():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):

        model_pipeline = artifact.get("pipeline")

        if model_pipeline is None:
            raise ValueError(
                "Saved artifact does not contain a pipeline."
            )

        feature_names = artifact.get(
            "raw_feature_names", []
        )

        return model_pipeline, feature_names, artifact

    return artifact, [], {}


try:

    pipeline, raw_features, artifact = load_model_artifact()

    st.success("Model pipeline loaded successfully.")

except Exception as error:

    st.error(f"Unable to load model: {error}")
    st.stop()


# ============================================================
# 4. FIND ORIGINAL DATASET
# ============================================================

def get_explanation_data():

    preferred_keys = [
        "original_df",
        "working_df",
        "uploaded_df",
        "data",
        "df",
        "X_train",
        "X_test"
    ]

    available_dataframes = {}

    # Search preferred session variables.
    for key in preferred_keys:

        candidate = st.session_state.get(key)

        if isinstance(candidate, pd.DataFrame):

            available_dataframes[key] = candidate

            if candidate.empty:
                continue

            if not raw_features or all(
                col in candidate.columns
                for col in raw_features
            ):

                return candidate.copy()

    # Search remaining session variables.
    for key, candidate in st.session_state.items():

        if isinstance(candidate, pd.DataFrame):

            available_dataframes[key] = candidate

            if candidate.empty:
                continue

            if not raw_features or all(
                col in candidate.columns
                for col in raw_features
            ):

                return candidate.copy()

    st.error(
        "Original dataset containing the required model features "
        "could not be found."
    )

    st.write("### Required model features")
    st.write(raw_features)

    st.write("### Available datasets")

    for key, dataframe in available_dataframes.items():

        with st.expander(f"{key} - {dataframe.shape}"):

            st.write(list(dataframe.columns))

    return None


data = get_explanation_data()

if data is None:

    st.warning(
        "Load your original dataset in Data Intelligence "
        "before opening Model Explainability."
    )

    st.stop()


# ============================================================
# 5. VALIDATE MODEL FEATURES
# ============================================================

if raw_features:

    missing_features = [
        col for col in raw_features
        if col not in data.columns
    ]

    if missing_features:

        st.error(
            f"Missing required model features: {missing_features}"
        )

        st.stop()

    data = data[raw_features].copy()

if data.empty:

    st.error("Dataset is empty.")
    st.stop()


# Remove incomplete rows.
data = data.dropna().reset_index(drop=True)

if data.empty:

    st.error("No complete rows available for SHAP analysis.")
    st.stop()


# ============================================================
# 6. MODEL INFORMATION
# ============================================================

st.success("Original model features found successfully.")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset Rows", f"{len(data):,}")

with col2:
    st.metric("Model Features", len(data.columns))

with col3:
    st.metric("Model Type", type(pipeline).__name__)


with st.expander("View model input features"):

    st.write(list(data.columns))

    st.dataframe(
        data.head(),
        use_container_width=True
    )


# ============================================================
# 7. CONVERT DATA INTO NUMERIC SHAP REPRESENTATION
# ============================================================

# Keep original values separately.
original_data = data.copy()

# SHAP's tabular maskers require numeric data for
# operations such as np.isclose().
shap_data = pd.DataFrame(index=data.index)

# Store categorical mappings.
categorical_mappings = {}

for column in data.columns:

    if pd.api.types.is_numeric_dtype(data[column]):

        shap_data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    else:

        # Encode categorical values as integer codes.
        codes, unique_values = pd.factorize(
            data[column],
            sort=False
        )

        categorical_mappings[column] = {
            index: value
            for index, value in enumerate(unique_values)
        }

        shap_data[column] = codes.astype(float)


# Remove rows that could not be encoded.
valid_rows = shap_data.notna().all(axis=1)

shap_data = shap_data.loc[
    valid_rows
].reset_index(drop=True)

original_data = original_data.loc[
    valid_rows
].reset_index(drop=True)

if shap_data.empty:

    st.error("No valid data available for SHAP analysis.")
    st.stop()


# ============================================================
# 8. SHAP DATA SETTINGS
# ============================================================

st.divider()

st.subheader("SHAP Analysis Settings")

col1, col2 = st.columns(2)

with col1:

    background_size = st.slider(
        "Background sample size",
        min_value=1,
        max_value=min(100, len(shap_data)),
        value=min(10, len(shap_data))
    )

with col2:

    explanation_size = st.slider(
        "Rows to explain",
        min_value=1,
        max_value=min(20, len(shap_data)),
        value=min(5, len(shap_data))
    )


# Select background and explanation rows.
background_indices = shap_data.sample(
    n=background_size,
    random_state=42
).index

explanation_indices = shap_data.sample(
    n=explanation_size,
    random_state=21
).index


background = shap_data.loc[
    background_indices
].reset_index(drop=True)

explain_data = shap_data.loc[
    explanation_indices
].reset_index(drop=True)

original_explain_data = original_data.loc[
    explanation_indices
].reset_index(drop=True)


# ============================================================
# 9. CONVERT SHAP INPUT BACK TO ORIGINAL DATA
# ============================================================

def decode_shap_input(input_data):

    if isinstance(input_data, pd.DataFrame):

        encoded_df = input_data.copy()

    else:

        input_array = np.asarray(input_data)

        if input_array.ndim == 1:
            input_array = input_array.reshape(1, -1)

        encoded_df = pd.DataFrame(
            input_array,
            columns=shap_data.columns
        )

    decoded_df = pd.DataFrame(
        index=encoded_df.index
    )

    for column in encoded_df.columns:

        if column in categorical_mappings:

            mapping = categorical_mappings[column]

            def decode_category(value):

                if pd.isna(value) or not mapping:
                    return np.nan

                # SHAP may supply numeric values.
                # Map to the nearest valid category code.
                code = int(round(float(value)))

                code = int(
                    np.clip(
                        code,
                        0,
                        len(mapping) - 1
                    )
                )

                return mapping[code]

            decoded_df[column] = (
                encoded_df[column].apply(decode_category)
            )

        else:

            decoded_df[column] = pd.to_numeric(
                encoded_df[column],
                errors="coerce"
            )

    if raw_features:
        decoded_df = decoded_df[raw_features]

    return decoded_df


# ============================================================
# 10. MODEL PREDICTION FUNCTION
# ============================================================

def model_predict(input_data):

    original_input = decode_shap_input(input_data)

    if hasattr(pipeline, "predict_proba"):

        probabilities = pipeline.predict_proba(
            original_input
        )

        probabilities = np.asarray(probabilities)

        if probabilities.shape[1] == 2:

            # Binary classification:
            # Explain positive class probability.
            return probabilities[:, 1]

        # Multiclass classification:
        # Return probability for each class.
        return probabilities

    predictions = pipeline.predict(
        original_input
    )

    return np.asarray(predictions).reshape(-1)


# ============================================================
# 11. RUN SHAP ANALYSIS
# ============================================================

if st.button(
    "🚀 Run SHAP Analysis",
    type="primary",
    use_container_width=True
):

    try:

        with st.spinner(
            "Calculating SHAP values. Please wait..."
        ):

            # Background data and explanation data
            # are now entirely numeric.
            masker = shap.maskers.Independent(
                background
            )

            explainer = shap.Explainer(
                model_predict,
                masker,
                algorithm="permutation"
            )

            max_evaluations = max(
                2 * len(shap_data.columns) + 1,
                100
            )

            shap_values = explainer(
                explain_data,
                max_evals=max_evaluations
            )

        # Store results.
        st.session_state["shap_values"] = shap_values

        st.session_state["shap_explain_data"] = (
            explain_data.copy()
        )

        st.session_state["shap_original_explain_data"] = (
            original_explain_data.copy()
        )

        st.success(
            "SHAP analysis completed successfully!"
        )

    except Exception as error:

        st.error(
            f"SHAP analysis failed: {error}"
        )

        st.exception(error)


# ============================================================
# 12. DISPLAY SHAP RESULTS
# ============================================================

if "shap_values" in st.session_state:

    shap_values = st.session_state["shap_values"]

    explain_data = st.session_state[
        "shap_explain_data"
    ]

    original_explain_data = st.session_state[
        "shap_original_explain_data"
    ]

    values = np.asarray(shap_values.values)

    st.divider()


    # ========================================================
    # 12A. GLOBAL FEATURE IMPORTANCE
    # ========================================================

    st.subheader("1. Global Feature Importance")

    if values.ndim == 3:

        importance = np.mean(
            np.abs(values),
            axis=(0, 2)
        )

    else:

        importance = np.mean(
            np.abs(values),
            axis=0
        )

    importance = np.asarray(
        importance
    ).reshape(-1)

    importance_df = pd.DataFrame({
        "Feature": explain_data.columns,
        "Mean Absolute SHAP Value": importance
    }).sort_values(
        "Mean Absolute SHAP Value",
        ascending=False
    )

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    plot_df = importance_df.head(15).sort_values(
        "Mean Absolute SHAP Value"
    )

    ax.barh(
        plot_df["Feature"],
        plot_df["Mean Absolute SHAP Value"]
    )

    ax.set_title("Top 15 SHAP Features")
    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_ylabel("Feature")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


    # ========================================================
    # 12B. SHAP SUMMARY PLOT
    # ========================================================

    st.divider()

    st.subheader("2. SHAP Summary Plot")

    try:

        if values.ndim == 3:

            summary_values = values[:, :, 0]

        else:

            summary_values = values

        shap.summary_plot(
            summary_values,
            explain_data,
            show=False,
            max_display=15
        )

        st.pyplot(plt.gcf())
        plt.close("all")

    except Exception as error:

        st.warning(
            f"Summary plot unavailable: {error}"
        )


    # ========================================================
    # 12C. INDIVIDUAL PREDICTION
    # ========================================================

    st.divider()

    st.subheader("3. Individual Prediction Explanation")

    selected_row = st.selectbox(
        "Select a row to explain",
        options=list(range(len(explain_data))),
        format_func=lambda x: f"Row {x + 1}"
    )

    # Correct row indexing.
    selected_input = original_explain_data.iloc[
        [selected_row]
    ].copy()

    selected_shap_input = explain_data.iloc[
        [selected_row]
    ].copy()

    st.write("### Original Input")

    st.dataframe(
        selected_input,
        use_container_width=True
    )


    # ========================================================
    # 12D. MODEL PREDICTION
    # ========================================================

    st.write("### Model Prediction")

    prediction = model_predict(
        selected_shap_input
    )

    prediction = np.asarray(prediction)

    predicted_class_index = None

    if prediction.ndim == 2:

        predicted_class_index = int(
            np.argmax(prediction[0])
        )

        classes = getattr(
            pipeline,
            "classes_",
            list(range(prediction.shape[1]))
        )

        st.metric(
            "Predicted Class",
            str(classes[predicted_class_index])
        )

        st.metric(
            "Prediction Probability",
            f"{prediction[0][predicted_class_index] * 100:.2f}%"
        )

    else:

        st.metric(
            "Predicted Output",
            str(prediction[0])
        )


    # ========================================================
    # 12E. INDIVIDUAL WATERFALL PLOT
    # ========================================================

    st.write("### Feature Contribution")

    try:

        row_values = shap_values[selected_row]

        # For multiclass output, select the predicted class.
        if np.asarray(row_values.values).ndim == 2:

            class_index = (
                predicted_class_index
                if predicted_class_index is not None
                else 0
            )

            base_values = np.asarray(
                row_values.base_values
            ).reshape(-1)

            row_values = shap.Explanation(
                values=row_values.values[:, class_index],
                base_values=base_values[class_index],
                data=row_values.data,
                feature_names=explain_data.columns.tolist()
            )

        shap.plots.waterfall(
            row_values,
            max_display=15,
            show=False
        )

        st.pyplot(plt.gcf())
        plt.close("all")

    except Exception as error:

        st.warning(
            f"Waterfall plot unavailable: {error}"
        )


# ============================================================
# 13. INTERPRETATION GUIDE
# ============================================================

with st.expander("📘 How to Interpret SHAP Results"):

    st.markdown("""
    ### Global Feature Importance

    - Identifies features with the greatest overall influence.
    - Higher absolute SHAP values indicate stronger influence.

    ### SHAP Summary Plot

    - Each point represents one observation.
    - Positive SHAP values increase the explained model output.
    - Negative SHAP values decrease the explained model output.

    ### Individual Prediction

    - Explains the contribution of each feature to one prediction.
    - Shows which features push the output higher or lower.

    ### Important Notes

    - Binary classification explains the probability of class index 1.
    - Multiclass global importance aggregates contributions across classes.
    - Categorical features are numerically represented for SHAP masking.
    - Original categorical values are passed back to the model pipeline.
    """)
