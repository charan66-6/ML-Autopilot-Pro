
import joblib
import pandas as pd

from pathlib import Path


MODEL_PATH = Path("artifacts/models/best_model.joblib")


# ==================================================
# LOAD MODEL ARTIFACTS
# ==================================================

def load_prediction_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Saved model not found. "
            "Please train and save your best model."
        )

    if MODEL_PATH.stat().st_size == 0:
        raise ValueError(
            "The saved model file is empty. "
            "Please retrain and save your model."
        )

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError("Invalid model artifact format.")

    if "pipeline" not in artifact:
        raise ValueError(
            "Deployment pipeline is missing. "
            "Please retrain using the updated trainer.py."
        )

    pipeline = artifact["pipeline"]

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Preprocessor is missing from pipeline.")

    if "model" not in pipeline.named_steps:
        raise ValueError("Trained model is missing from pipeline.")

    # Maintain compatibility with Prediction Studio.
    artifact["model"] = pipeline.named_steps["model"]

    artifact["preprocessor"] = pipeline.named_steps["preprocessor"]

    return artifact


# ==================================================
# GET MODEL INFORMATION
# ==================================================

def get_model_information(artifacts=None):

    if artifacts is None:
        artifacts = load_prediction_artifacts()

    raw_features = artifacts.get("raw_feature_names", [])

    transformed_features = artifacts.get(
        "transformed_feature_names", []
    )

    return {
        "Model Name": artifacts.get(
            "model_name", "Unknown Model"
        ),

        "Task Type": artifacts.get(
            "task_type", "Unknown"
        ),

        "Required Features": len(raw_features),

        "Raw Features": raw_features,

        "Transformed Features": transformed_features,

        "Target Column": artifacts.get(
            "target_column", "Unknown"
        ),

        "Metrics": artifacts.get("metrics", {})
    }


# ==================================================
# PREPARE INPUT DATA
# ==================================================

def prepare_prediction_input(input_data, artifacts):

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame or dictionary."
        )

    if input_data.empty:
        raise ValueError("Prediction input is empty.")

    required_features = artifacts.get("raw_feature_names", [])

    if not required_features:
        raise ValueError("Required input features are missing.")

    missing_columns = [
        col for col in required_features
        if col not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Keep the exact training column order.
    return input_data[required_features].copy()


# ==================================================
# MAKE PREDICTIONS
# ==================================================

def make_predictions(input_data, artifacts=None):

    if artifacts is None:
        artifacts = load_prediction_artifacts()

    pipeline = artifacts["pipeline"]

    raw_input = prepare_prediction_input(
        input_data,
        artifacts
    )

    # Pipeline automatically applies preprocessing once.
    predictions = pipeline.predict(raw_input)

    results = pd.DataFrame({
        "Prediction": predictions
    })

    # Probability of the second class for classification.
    if hasattr(pipeline, "predict_proba"):

        try:

            probabilities = pipeline.predict_proba(raw_input)

            if probabilities.shape[1] == 2:

                results["Prediction_Probability"] = probabilities[:, 1]

            else:

                results["Prediction_Confidence"] = (
                    probabilities.max(axis=1)
                )

        except Exception:
            pass

    return results
